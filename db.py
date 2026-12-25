import csv
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

import matching
from core import NotFound, Refused
from matching import Evidence, Field, Values

ROOT = Path(__file__).parent
DATE = (
    "(SELECT max(n.key) FROM facts n JOIN fields g ON g.id = n.field_id WHERE n.document_id = d.id "
    "AND g.owner = 'document' AND g.role = 'newest' AND g.type = 'date' AND n.key BETWEEN '1900-01-01' AND to_char(now(), 'YYYY-MM-DD'))"
)
NEWEST = "date DESC NULLS LAST, d.created_at DESC, d.id DESC"
SPECIMENS = ("oocyte", "embryo", "sperm", "fetus")
MOST_REFERENCE = 20_000
Fact = tuple[int, str, int | None]
Choice = int | Literal["new", "none"]


class Outdated(Exception):
    def __init__(self, owner: str):
        super().__init__(owner)
        self.owner = owner


def problem(error: Exception) -> str:
    if isinstance(error, psycopg.OperationalError):
        return "Немає з'єднання з базою даних. Перевірте, чи запущено PostgreSQL і чи правильний DATABASE_URL у .env."
    return f"Помилка бази даних: {error}"


def url() -> str:
    return os.environ.get("DATABASE_URL", "").strip()


def connect() -> psycopg.Connection:
    return psycopg.connect(url(), row_factory=dict_row, connect_timeout=5)


def prepare() -> None:
    with connect() as db:
        lock(db)
        db.execute((ROOT / "schema.sql").read_text(encoding="utf-8"))
        if db.execute("SELECT 1 FROM mentions WHERE owner = 'specimen' AND specimen_id IS NULL LIMIT 1").fetchone():
            join_specimens(db)


def lock(db) -> None:
    db.execute("SELECT pg_advisory_xact_lock(726572)")


def load_fields(db, owner: str | None = None) -> list[Field]:
    rows = db.execute(
        "SELECT id, name, hint, owner, type, role, multiple, group_id FROM fields WHERE %s::text IS NULL OR owner = %s ORDER BY id", (owner, owner)
    )
    return [Field(**row) for row in rows]


def wanted() -> list[Field]:
    with connect() as db:
        rows = db.execute("SELECT id, name, hint, owner, type, role, multiple, group_id FROM fields WHERE active ORDER BY id")
        return [Field(**row) for row in rows]


def fields() -> list[dict]:
    with connect() as db:
        return db.execute(
            "SELECT id, name, hint, owner, type, role, multiple, active, group_id, "
            "(SELECT count(DISTINCT document_id) FROM facts WHERE field_id = fields.id) AS documents FROM fields ORDER BY id"
        ).fetchall()


def save_field(number: int | None, group_id: int | None = None, **data) -> None:
    data["group_id"] = group_id
    columns = ("name", "hint", "owner", "type", "role", "multiple", "active", "group_id")
    values = [data[column] for column in columns]
    try:
        with connect() as db:
            lock(db)
            if number is None:
                db.execute(f"INSERT INTO fields ({', '.join(columns)}) VALUES ({', '.join(['%s'] * len(columns))})", values)
                return
            before = next((one for one in load_fields(db) if one.id == number), None)
            if before and before.group_id != data["group_id"] and db.execute("SELECT 1 FROM facts WHERE field_id = %s LIMIT 1", (number,)).fetchone():
                raise Refused("У цього поля вже є збережені значення, тому перенести його не можна. Вимкніть його і створіть нове в потрібному місці.")
            changed = db.execute(f"UPDATE fields SET {', '.join(f'{column} = %s' for column in columns)} WHERE id = %s", (*values, number))
            if not changed.rowcount:
                raise NotFound
            field = next(one for one in load_fields(db) if one.id == number)
            rows = db.execute("SELECT id, value FROM facts WHERE field_id = %s", (number,)).fetchall()
            with db.cursor() as cursor:
                cursor.executemany("UPDATE facts SET key = %s WHERE id = %s", [(matching.key(field, row["value"]), row["id"]) for row in rows])
            if "specimen" in (field.owner, data["owner"]):
                join_specimens(db)
    except psycopg.errors.UniqueViolation as error:
        raise Refused(f"Поле «{data['name']}» тут уже є.") from error
    except psycopg.errors.ForeignKeyViolation as error:
        raise Refused("Цієї групи вже немає. Оновіть сторінку.") from error


def delete_field(number: int) -> None:
    with connect() as db:
        lock(db)
        if not db.execute("DELETE FROM fields WHERE id = %s", (number,)).rowcount:
            raise NotFound
        db.execute("DELETE FROM mentions m WHERE m.owner = 'group' AND NOT EXISTS (SELECT FROM facts f WHERE f.mention_id = m.id)")
        join_specimens(db)


def groups() -> list[dict]:
    with connect() as db:
        return db.execute("SELECT id, name, hint, multiple, coalesce(jsonb_array_length(reference->'rows'), 0) AS reference FROM field_groups ORDER BY id").fetchall()


def wanted_groups(wanted: list[Field]) -> list[dict]:
    used = {field.group_id for field in wanted}
    return [{key: group[key] for key in ("id", "name", "hint", "multiple")} for group in groups() if group["id"] in used]


def save_group(number: int | None, name: str, hint: str, multiple: bool) -> None:
    try:
        with connect() as db:
            if number is None:
                db.execute("INSERT INTO field_groups (name, hint, multiple) VALUES (%s, %s, %s)", (name, hint, multiple))
            elif not db.execute("UPDATE field_groups SET name = %s, hint = %s, multiple = %s WHERE id = %s", (name, hint, multiple, number)).rowcount:
                raise NotFound
    except psycopg.errors.UniqueViolation as error:
        raise Refused(f"Група «{name}» уже є.") from error


def reference(number: int) -> dict:
    with connect() as db:
        row = db.execute("SELECT reference FROM field_groups WHERE id = %s", (number,)).fetchone()
        if not row:
            raise NotFound
        names = {field.id: field.name for field in load_fields(db) if field.group_id == number}
    found = row["reference"] or {"fields": [], "rows": []}
    kept = [n for n, field in enumerate(found["fields"]) if field in names]
    if not kept or kept[0] != 0:
        return {"fields": [], "names": [], "rows": []}
    return {"fields": [found["fields"][n] for n in kept], "names": [names[found["fields"][n]] for n in kept], "rows": [[row[n] for n in kept] for row in found["rows"]]}


def save_reference(number: int, text: str) -> None:
    with connect() as db:
        names = {field.name.casefold(): field.id for field in load_fields(db) if field.group_id == number}
        found = read_reference(text, names) if text.strip() else None
        if not db.execute("UPDATE field_groups SET reference = %s WHERE id = %s", (Jsonb(found) if found else None, number)).rowcount:
            raise NotFound


def read_reference(text: str, names: dict[str, int]) -> dict:
    lines = text.lstrip("\ufeff").strip().splitlines()
    mark = max("\t;,", key=lines[0].count)
    rows = [[cell.strip() for cell in row] for row in csv.reader(lines, delimiter=mark) if any(cell.strip() for cell in row)]
    head = [name.casefold() for name in rows[0]]
    unknown = [name for name in rows[0] if name.casefold() not in names]
    if unknown or len(set(head)) != len(head):
        raise Refused(f"У першому рядку довідника мають бути назви полів групи, кожна один раз. Немає такого поля: {', '.join(name or '(порожньо)' for name in unknown) or 'назва повторюється'}.")
    wrong = next((n for n, row in enumerate(rows[1:], 2) if len(row) != len(head) or not row[0]), None)
    if wrong:
        raise Refused(f"У рядку {wrong} довідника має бути стільки ж значень, як у першому, і перше не може бути порожнім: {mark.join(rows[wrong - 1])[:80]}")
    if len(rows) < 2:
        raise Refused("У довіднику немає жодного рядка, крім назв полів.")
    if len(rows) > MOST_REFERENCE:
        raise Refused(f"Довідник завеликий: найбільше {MOST_REFERENCE} рядків.")
    return {"fields": [names[name] for name in head], "rows": [list(row) for row in dict.fromkeys(map(tuple, rows[1:]))]}


def delete_group(number: int) -> None:
    try:
        with connect() as db:
            if not db.execute("DELETE FROM field_groups WHERE id = %s", (number,)).rowcount:
                raise NotFound
    except psycopg.errors.ForeignKeyViolation as error:
        raise Refused("У групі ще є поля. Спершу видаліть їх або перенесіть до іншої групи.") from error


def values_of(db, owner: str, ids: list[int]) -> dict[int, Values]:
    rows = db.execute(
        f"SELECT m.{owner}_id AS id, f.field_id, f.value FROM facts f JOIN mentions m ON m.id = f.mention_id "
        f"WHERE m.owner = %s AND m.{owner}_id = ANY(%s)",
        (owner, ids),
    )
    result: dict[int, Values] = {number: {} for number in ids}
    for row in rows:
        result[row["id"]].setdefault(row["field_id"], []).append(row["value"])
    return result


def similar(db, owner: str, fields: list[Field], values: Values, without: int) -> dict[int, Values]:
    equal = {k for one in fields for k in matching.keys(one, values, names=False)}
    equal |= {matching.swapped(k) for one in fields if one.type == "date" for k in matching.keys(one, values, names=False)}
    starts = {word[:3] for word in matching.name_words(fields, values)}
    rows = db.execute(
        f"SELECT DISTINCT m.{owner}_id AS id FROM facts f JOIN mentions m ON m.id = f.mention_id JOIN fields g ON g.id = f.field_id "
        f"WHERE m.owner = %s AND m.{owner}_id IS NOT NULL AND m.document_id <> %s AND g.role = 'identify' AND (f.key = ANY(%s) "
        "OR (g.type = 'varchar' AND EXISTS (SELECT FROM unnest(string_to_array(f.key, ' ')) word WHERE left(word, 3) = ANY(%s))))",
        (owner, without, list(equal - {""}), list(starts)),
    )
    return values_of(db, owner, [row["id"] for row in rows])


def record(db, owner: str, number: int) -> list[dict]:
    rows = db.execute(
        f"SELECT g.id AS field, g.name, g.role, g.type, g.multiple, f.value, f.key, d.id AS document, {DATE} AS date "
        f"FROM facts f JOIN mentions m ON m.id = f.mention_id JOIN documents d ON d.id = f.document_id JOIN fields g ON g.id = f.field_id "
        f"WHERE m.owner = %s AND m.{owner}_id = %s ORDER BY g.id, {NEWEST}, f.id",
        (owner, number),
    )
    known = {field.id: field for field in load_fields(db, owner)}
    entries: dict[tuple, dict] = {}
    for row in rows:
        comparable = row["key"] or row["value"]
        entry = {"value": row["value"], "document": row["document"], "date": row["date"]}
        place = (row["field"], comparable if row["multiple"] else "")
        about = {name: row[name] for name in ("field", "name", "role", "type", "multiple")}
        about["is_name"] = matching.is_name(known[row["field"]], row["value"])
        found = entries.setdefault(place, {**about, **entry, "own": place[1], "earlier": [], "keys": {comparable}})
        if comparable not in found["keys"]:
            found["earlier"].append(entry)
            found["keys"].add(comparable)
    return [{k: v for k, v in entry.items() if k != "keys"} for entry in entries.values()]


def named(entries: list[dict]) -> str:
    texts = [entry for entry in entries if entry["role"] == "identify" and entry["type"] == "varchar"]
    return " ".join(entry["value"] for entry in texts if entry["is_name"]) or (texts[0]["value"] if texts else "")


def brief(db, number: int) -> dict:
    entries = record(db, "patient", number)
    name = named(entries)
    about = [f"{e['name']}: {e['value']}" for e in entries if e["role"] == "identify" and not e["is_name"] and not e["multiple"] and e["type"] not in ("phone", "email")]
    return {"id": number, "name": name or f"Без імені (№ {number})", "about": ", ".join(about), "clinics": clinics_of(db, number)}


def clinics_of(db, patient: int) -> list[dict]:
    rows = db.execute(
        f"SELECT m.clinic_id AS id, {DATE} AS date FROM mentions m JOIN documents d ON d.id = m.document_id "
        f"WHERE m.owner = 'patient' AND m.patient_id = %s AND m.clinic_id IS NOT NULL ORDER BY {NEWEST}",
        (patient,),
    ).fetchall()
    return [clinic(db, number) for number in dict.fromkeys(row["id"] for row in rows)]


def clinic(db, number: int | None) -> dict | None:
    if number is None:
        return None
    name = named(record(db, "clinic", number))
    return {"id": number, "name": name or f"Без назви (№ {number})"}


def options(db, candidates: dict[int, Evidence], owner: str = "patient") -> list[dict]:
    about = brief if owner == "patient" else clinic
    return [{**about(db, number), "agree": found.agree, "differ": found.differ} for number, found in candidates.items()]


def new_row(db, table: str) -> int:
    return db.execute(f"INSERT INTO {table} DEFAULT VALUES RETURNING id").fetchone()["id"]


def drop_unused(db) -> None:
    for owner in ("patient", "clinic", "specimen"):
        db.execute(f"DELETE FROM {owner}s o WHERE NOT EXISTS (SELECT FROM mentions m WHERE m.{owner}_id = o.id)")


def join_specimens(db, patients: list[int] | None = None) -> None:
    known = {field.id: field for field in load_fields(db, "specimen")}
    rows = db.execute(
        "SELECT m.id, m.document_id, m.kind, m.specimen_id, p.patient_id, array(SELECT f.field_id || ' ' || f.value FROM facts f WHERE f.mention_id = m.id) AS facts "
        "FROM mentions m LEFT JOIN mentions p ON p.id = m.parent_id "
        "WHERE m.owner = 'specimen' AND (%s::integer[] IS NULL OR p.patient_id = ANY(%s) OR m.specimen_id IS NULL) ORDER BY m.id",
        (patients, patients),
    ).fetchall()
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        facts = [fact.split(" ", 1) for fact in row["facts"]]
        data = frozenset((int(number), matching.exact(known[int(number)], value)) for number, value in facts if int(number) in known)
        if row["patient_id"] is None or not data:
            groups[(row["id"],)] = [row]
            continue
        place, repeat = (row["patient_id"], row["kind"], data), 0
        while any(one["document_id"] == row["document_id"] for one in groups.get((*place, repeat), [])):
            repeat += 1
        groups.setdefault((*place, repeat), []).append(row)
    taken: set[int] = set()
    for group in groups.values():
        number = next((row["specimen_id"] for row in group if row["specimen_id"] and row["specimen_id"] not in taken), None) or new_row(db, "specimens")
        taken.add(number)
        changed = [row["id"] for row in group if row["specimen_id"] != number]
        if changed:
            db.execute("UPDATE mentions SET specimen_id = %s WHERE id = ANY(%s)", (number, changed))
    drop_unused(db)


def saved_by_others(db, file_hash: str, upload: str | None, after: str | None = None) -> list[dict]:
    return db.execute(
        "SELECT id, file_name, saved_at FROM documents WHERE file_hash = %s AND upload IS DISTINCT FROM %s "
        "AND (%s::timestamptz IS NULL OR saved_at > %s::timestamptz) ORDER BY saved_at DESC, id", (file_hash, upload, after, after)
    ).fetchall()


def compared(known: dict[int, Field], entries: list[tuple[str, str | None, list[Fact]]], several: set[str]) -> dict[tuple, dict]:
    result: dict[tuple, dict] = {}
    for owner, kind, facts in entries:
        values: dict[int, list[str]] = {}
        for field, value, _ in known_facts(known, facts):
            values.setdefault(field.id, []).append(value)
        if owner != "specimen" and not values:
            continue
        codes = [value for number, found in values.items() if owner == "specimen" and known[number].role == "identify" for value in found]
        place = (owner, *sorted(matching.exact(known[number], value) for number, found in values.items() if known[number].role == "identify" for value in found)) if codes else (owner, kind)
        if owner == "group" and kind in several:
            codes = [", ".join(value for number in sorted(values) for value in values[number])]
            place = (owner, kind, *sorted((number, *sorted(matching.exact(known[number], value) for value in found)) for number, found in values.items()))
        repeat = 0
        while (place, repeat) in result:
            repeat += 1
        result[place, repeat] = {"owner": owner, "kind": kind, "code": ", ".join(codes), "values": values}
    return result


def replaced(file_hash: str, upload: str, entries: list[tuple[str, str | None, list[Fact]]]) -> dict | None:
    with connect() as db:
        rows = saved_by_others(db, file_hash, upload)
        if not rows:
            return None
        ids = [row["id"] for row in rows]
        facts = db.execute(
            "SELECT m.id, m.owner, coalesce(m.kind, g.name) AS kind, f.field_id, f.value FROM mentions m LEFT JOIN field_groups g ON g.id = m.group_id LEFT JOIN facts f ON f.mention_id = m.id WHERE m.document_id = ANY(%s) "
            "UNION ALL SELECT 0, 'document', NULL, field_id, value FROM facts WHERE document_id = ANY(%s) AND mention_id IS NULL ORDER BY 1", (ids, ids)
        ).fetchall()
        known = {field.id: field for field in load_fields(db)}
        several = {row["name"] for row in db.execute("SELECT name FROM field_groups WHERE multiple")}
    mentions: dict[int, tuple] = {}
    for row in facts:
        found = mentions.setdefault(row["id"], (row["owner"], row["kind"], []))[2]
        if row["field_id"]:
            found.append((row["field_id"], row["value"], None))
    before, after = compared(known, list(mentions.values()), several), compared(known, entries, several)
    differ = []
    for place in dict.fromkeys((*before, *after)):
        old, new = before.get(place), after.get(place)
        about = {key: (new or old)[key] for key in ("owner", "kind", "code")}
        if not old or not new:
            differ.append({**about, "only": "new" if new else "old"})
            continue
        if old["kind"] != new["kind"]:
            differ.append({**about, "name": None, "old": old["kind"], "new": new["kind"]})
        for number in sorted({*old["values"], *new["values"]}):
            texts = [one["values"].get(number, []) for one in (old, new)]
            if len({frozenset(matching.exact(known[number], value) for value in found) for found in texts}) > 1:
                differ.append({**about, "name": known[number].name, "old": ", ".join(texts[0]), "new": ", ".join(texts[1])})
    return {"at": rows[0]["saved_at"].isoformat(), "file_name": rows[0]["file_name"], "differ": differ, "replace": False}


def saved_file(file_hash: str) -> dict | None:
    with connect() as db:
        rows = db.execute("SELECT id, saved_at FROM documents WHERE file_hash = %s ORDER BY saved_at DESC", (file_hash,)).fetchall()
        if not rows:
            return None
        people = db.execute(
            "SELECT DISTINCT patient_id AS id FROM mentions WHERE document_id = ANY(%s) AND patient_id IS NOT NULL ORDER BY 1", ([row["id"] for row in rows],)
        ).fetchall()
        return {"at": rows[0]["saved_at"].isoformat(), "patients": [brief(db, row["id"]) for row in people]}


def savers(hashes: list[str]) -> dict[str, set[str | None]]:
    result: dict[str, set[str | None]] = {}
    with connect() as db:
        for row in db.execute("SELECT DISTINCT file_hash, upload FROM documents WHERE file_hash = ANY(%s)", (hashes,)):
            result.setdefault(row["file_hash"], set()).add(row["upload"])
    return result


def keep_only(file_hash: str, ranges: list[tuple[int, int]], upload: str | None = None, seen: str | None = None) -> None:
    with connect() as db:
        lock(db)
        if saved_by_others(db, file_hash, upload, seen):
            raise Outdated("document")
        rows = db.execute("SELECT id, first_sheet, last_sheet FROM documents WHERE file_hash = %s", (file_hash,)).fetchall()
        for row in rows:
            if (row["first_sheet"], row["last_sheet"]) not in ranges:
                db.execute("DELETE FROM documents WHERE id = %s", (row["id"],))
        drop_unused(db)


def known_facts(known: dict[int, Field], facts: list[Fact]) -> list[tuple[Field, str, int | None]]:
    return [
        (known[number], (matching.iso_date(value) if known[number].type == "date" else "") or value, page)
        for number, value, page in facts if number in known and value
    ]


def stored(db, file_hash: str, first: int, last: int) -> int:
    row = db.execute("SELECT id FROM documents WHERE file_hash = %s AND first_sheet = %s AND last_sheet = %s", (file_hash, first, last)).fetchone()
    return row["id"] if row else 0


def about(owner: str, known: dict[int, Field], facts: list) -> tuple[list[Field], Values]:
    values: Values = {}
    for field, value, _ in facts:
        if field.owner == owner:
            values.setdefault(field.id, []).append(value)
    return [field for field in known.values() if field.owner == owner], values


def decide(db, owner: str, known: dict[int, Field], facts: list, document: int) -> tuple[str, int | None, dict[int, Evidence]]:
    fields, values = about(owner, known, facts)
    decision = matching.decide_patient if owner == "patient" else matching.decide_clinic
    return decision(fields, values, similar(db, owner, fields, values, document))


def before(db, owner: str, document: int, entries: list[list]) -> list[dict | None]:
    old = db.execute(
        "SELECT m.id, m.patient_id, m.clinic_id, m.status, array(SELECT f.field_id || ' ' || f.key FROM facts f JOIN fields g ON g.id = f.field_id "
        "WHERE f.mention_id = m.id AND g.role = 'identify') AS keys FROM mentions m WHERE m.document_id = %s AND m.owner = %s ORDER BY m.id",
        (document, owner),
    ).fetchall()
    if len(old) == len(entries) == 1:
        return old
    result = []
    for facts in entries:
        keys = {f"{field.id} {matching.key(field, value)}" for field, value, _ in facts if field.role == "identify"}
        same = next((one for one in old if keys and set(one["keys"]) == keys), None)
        if same:
            old.remove(same)
        result.append(same)
    return result


def propose(owner: str, file_hash: str, first: int, last: int, entries: list[list[Fact]]) -> list[dict]:
    with connect() as db:
        known = {field.id: field for field in load_fields(db)}
        document = stored(db, file_hash, first, last)
        entries = [known_facts(known, facts) for facts in entries]
        result = []
        for facts, old in zip(entries, before(db, owner, document, entries)):
            status, number, candidates = decide(db, owner, known, facts, document)
            if owner == "patient" and old and old["status"] == "confirmed" and old["patient_id"]:
                status, number = "confirmed", old["patient_id"]
                if number not in candidates:
                    candidates[number] = matching.compare_patient(*about(owner, known, facts), values_of(db, owner, [number])[number])
            result.append({"status": status, "choice": number or ("new" if status == "created" else None), "options": options(db, candidates, owner)})
        return result


@dataclass
class Entry:
    facts: list[Fact]
    choice: Choice
    seen: list[int]
    clinic: int | None = None


@dataclass
class Specimen:
    kind: str
    facts: list[Fact]
    patient: int | None = None
    page: int | None = None


@dataclass
class Grouped:
    group: int
    facts: list[Fact]
    patient: int | None = None
    page: int | None = None


def save(
    file_hash: str, file_name: str, first: int, last: int, title: str, content: list, facts: list[Fact], clinics: list[Entry], patients: list[Entry],
    specimens: list[Specimen] = [], groups: list[Grouped] = [], upload: str | None = None, seen: str | None = None,
) -> list[dict]:
    with connect() as db:
        lock(db)
        if saved_by_others(db, file_hash, upload, seen):
            raise Outdated("document")
        known = {field.id: field for field in load_fields(db)}
        document = stored(db, file_hash, first, last)
        rows = []
        for owner, entries in (("clinic", clinics), ("patient", patients)):
            own = [[fact for fact in known_facts(known, entry.facts) if fact[0].owner == owner] for entry in entries]
            taken = {entry.choice for entry in entries}
            for entry, values, old in zip(entries, own, before(db, owner, document, own)):
                status, number, candidates = decide(db, owner, known, values, document)
                gone = isinstance(entry.choice, int) and not db.execute(f"SELECT 1 FROM {owner}s WHERE id = %s", (entry.choice,)).fetchone()
                appeared = entry.choice == "new" and set(candidates) - set(entry.seen)
                if appeared and owner == "clinic" and number in appeared:
                    entry.choice = number
                elif gone or appeared:
                    raise Outdated(owner)
                chosen = own_row(db, owner, document, old, taken) if entry.choice == "new" else None if entry.choice == "none" else entry.choice
                taken.add(chosen)
                if owner == "clinic":
                    rows.append({"owner": owner, "clinic": chosen, "patient": None, "status": None, "facts": values})
                    continue
                if entry.choice == "none":
                    status = status if status in ("review", "unidentified") else "review"
                elif old and old["status"] == "confirmed" and entry.choice == old["patient_id"]:
                    status = "confirmed"
                elif entry.choice != (number or ("new" if status == "created" else None)):
                    status = "confirmed"
                clinic = None if entry.clinic is None else rows[entry.clinic]["clinic"]
                rows.append({"owner": owner, "clinic": clinic, "patient": chosen, "status": status, "facts": values, "before": current(db, chosen)})
        if document:
            db.execute("DELETE FROM mentions WHERE document_id = %s", (document,))
            db.execute("DELETE FROM facts WHERE document_id = %s", (document,))
            db.execute("UPDATE documents SET file_name = %s, title = %s, content = %s, upload = %s, saved_at = clock_timestamp() WHERE id = %s", (file_name, title, Jsonb(content), upload, document))
        else:
            document = db.execute(
                "INSERT INTO documents (file_hash, file_name, first_sheet, last_sheet, title, content, upload, saved_at) VALUES (%s, %s, %s, %s, %s, %s, %s, clock_timestamp()) RETURNING id",
                (file_hash, file_name, first, last, title, Jsonb(content), upload),
            ).fetchone()["id"]
        add_facts(db, document, None, [fact for fact in known_facts(known, facts) if fact[0].owner == "document"])
        for row in rows:
            if row["owner"] == "clinic" and not row["clinic"] and not row["facts"]:
                continue
            row["id"] = db.execute(
                "INSERT INTO mentions (document_id, owner, clinic_id, patient_id, status) VALUES (%s, %s, %s, %s, %s) RETURNING id",
                (document, row["owner"], row["clinic"], row["patient"], row["status"]),
            ).fetchone()["id"]
            add_facts(db, document, row["id"], row["facts"])
        people = [row["id"] for row in rows if row["owner"] == "patient"]
        for one in specimens:
            number = db.execute(
                "INSERT INTO mentions (document_id, owner, parent_id, kind, page) VALUES (%s, 'specimen', %s, %s, %s) RETURNING id",
                (document, None if one.patient is None else people[one.patient], one.kind, one.page),
            ).fetchone()["id"]
            add_facts(db, document, number, [fact for fact in known_facts(known, one.facts) if fact[0].owner == "specimen"])
        for one in groups:
            found = [fact for fact in known_facts(known, one.facts) if fact[0].group_id == one.group]
            if not found:
                continue
            number = db.execute(
                "INSERT INTO mentions (document_id, owner, group_id, parent_id, page) VALUES (%s, 'group', %s, %s, %s) RETURNING id",
                (document, one.group, None if one.patient is None else people[one.patient], one.page),
            ).fetchone()["id"]
            add_facts(db, document, number, found)
        join_specimens(db, [row["patient"] for row in rows if row["patient"]])
        return [{**result(db, row["id"]), "changes": changes(row["before"], current(db, row["patient"]))} for row in rows if row["owner"] == "patient"]


def add_facts(db, document: int, mention: int | None, facts: list[tuple[Field, str, int | None]]) -> None:
    with db.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO facts (document_id, mention_id, field_id, value, page, key) VALUES (%s, %s, %s, %s, %s, %s)",
            [(document, mention, field.id, value, page, matching.key(field, value)) for field, value, page in facts],
        )


def own_row(db, owner: str, document: int, old: dict | None, taken: set) -> int:
    number = old and old[f"{owner}_id"]
    if number and number not in taken and not db.execute(f"SELECT 1 FROM mentions WHERE {owner}_id = %s AND document_id <> %s", (number, document)).fetchone():
        return number
    return new_row(db, f"{owner}s")


def current(db, patient: int | None) -> dict[tuple[int, str], dict]:
    return {} if patient is None else {(entry["field"], entry["own"]): entry for entry in record(db, "patient", patient)}


def changes(before: dict, after: dict) -> list[dict]:
    if not before:
        return []
    result = []
    for place, entry in after.items():
        old = before.get(place)
        if not old or matching.squash(old["value"]) != matching.squash(entry["value"]) and not entry["multiple"]:
            result.append({"name": entry["name"], "old": old and old["value"], "new": entry["value"]})
    return result


def result(db, mention: int) -> dict:
    row = db.execute(
        f"SELECT m.id, d.id AS document, file_name, title, {DATE} AS date, status, patient_id, clinic_id "
        "FROM mentions m JOIN documents d ON d.id = m.document_id WHERE m.id = %s AND m.owner = 'patient'", (mention,)
    ).fetchone()
    if not row:
        raise NotFound
    facts = db.execute(
        "SELECT g.id, g.owner, g.name, f.value, f.page FROM facts f JOIN fields g ON g.id = f.field_id "
        "WHERE f.mention_id = %s OR (f.document_id = %s AND f.mention_id IS NULL) ORDER BY g.id, f.id",
        (mention, row["document"]),
    ).fetchall()
    candidates = []
    if row["patient_id"] is None:
        values: Values = {}
        for fact in facts:
            if fact["owner"] == "patient":
                values.setdefault(fact["id"], []).append(fact["value"])
        fields = load_fields(db, "patient")
        candidates = options(db, matching.decide_patient(fields, values, similar(db, "patient", fields, values, row["document"]))[2])
    shown = {owner: [{k: f[k] for k in ("name", "value", "page")} for f in facts if f["owner"] == owner] for owner in ("document", "patient")}
    return {
        **{k: row[k] for k in ("id", "document", "file_name", "title", "date", "status")},
        "patient": brief(db, row["patient_id"]) if row["patient_id"] else None,
        "clinic": clinic(db, row["clinic_id"]),
        "fields": shown["document"],
        "facts": shown["patient"],
        "candidates": candidates,
        "specimens": specimens_of(db, mention, row["document"]),
        "groups": groups_of(db, mention, row["document"]),
    }


FIELDS_OF = (
    "coalesce((SELECT json_agg(json_build_object('id', g.id, 'name', g.name, 'value', f.value, 'page', f.page) ORDER BY g.id, f.id) "
    "FROM facts f JOIN fields g ON g.id = f.field_id WHERE f.mention_id = m.id), '[]') AS fields"
)


def groups_of(db, patient: int, document: int) -> list[dict]:
    return db.execute(
        f"SELECT m.id, o.name AS group, m.page, m.parent_id IS NULL AS loose, {FIELDS_OF} FROM mentions m JOIN field_groups o ON o.id = m.group_id "
        "WHERE m.document_id = %s AND (m.parent_id = %s OR m.parent_id IS NULL) ORDER BY loose, o.id, m.id", (document, patient)
    ).fetchall()


def groups_of_patient(db, patient: int) -> list[dict]:
    rows = db.execute(
        f"SELECT m.group_id, o.name, m.document_id AS document, m.page, {DATE} AS date, {FIELDS_OF} "
        "FROM mentions m JOIN field_groups o ON o.id = m.group_id JOIN mentions p ON p.id = m.parent_id JOIN documents d ON d.id = m.document_id "
        f"WHERE p.patient_id = %s ORDER BY o.id, {NEWEST}, m.id", (patient,)
    ).fetchall()
    known = {field.id: field for field in load_fields(db, "group")}
    result: dict[int, dict] = {}
    found: dict[tuple, list[dict]] = {}
    for row in rows:
        if not row["fields"]:
            continue
        group = result.setdefault(row["group_id"], {"name": row["name"], "columns": {}, "entries": []})
        values: dict[int, list[str]] = {}
        for field in row["fields"]:
            group["columns"][field["id"]] = field["name"]
            values.setdefault(field["id"], []).append(field["value"])
        same = found.setdefault((row["group_id"], *sorted((number, *sorted(matching.exact(known[number], one) for one in given)) for number, given in values.items())), [])
        source = {"document": row["document"], "page": row["page"]}
        entry = next((one for one in same if all(old["document"] != row["document"] for old in one["sources"])), None)
        if entry:
            entry["sources"].append(source)
            continue
        same.append({"values": values, "sources": [source]})
        group["entries"].append(same[-1])
    return [
        {
            "name": group["name"], "columns": [group["columns"][number] for number in sorted(group["columns"])],
            "entries": [{"values": [", ".join(entry["values"].get(number, [])) for number in sorted(group["columns"])], "sources": entry["sources"]} for entry in group["entries"]],
        }
        for group in result.values()
    ]


def specimens_of(db, patient: int, document: int) -> list[dict]:
    return db.execute(
        "SELECT m.id, m.kind, m.page, m.parent_id IS NULL AS loose, coalesce((SELECT json_agg(json_build_object('name', g.name, 'value', f.value, 'page', f.page) "
        "ORDER BY g.id, f.id) FROM facts f JOIN fields g ON g.id = f.field_id WHERE f.mention_id = m.id), '[]') AS fields "
        "FROM mentions m WHERE m.owner = 'specimen' AND m.document_id = %s AND (m.parent_id = %s OR m.parent_id IS NULL) ORDER BY loose, m.id",
        (document, patient),
    ).fetchall()


def specimens_of_patient(db, patient: int) -> list[dict]:
    rows = db.execute(
        "SELECT m.specimen_id AS id, m.kind, m.document_id AS document, m.page, coalesce((SELECT json_agg(json_build_object('name', g.name, 'value', f.value, 'role', g.role) "
        "ORDER BY g.id, f.id) FROM facts f JOIN fields g ON g.id = f.field_id WHERE f.mention_id = m.id), '[]') AS fields "
        "FROM mentions m JOIN mentions p ON p.id = m.parent_id WHERE m.owner = 'specimen' AND p.patient_id = %s ORDER BY m.id",
        (patient,),
    )
    found: dict[int, dict] = {}
    for row in rows:
        one = found.setdefault(row["id"], {"id": row["id"], "kind": row["kind"], "fields": row["fields"], "sources": []})
        one["sources"].append({"document": row["document"], "page": row["page"]})

    def place(one: dict) -> tuple:
        code = next((field["value"] for field in one["fields"] if field["role"] == "identify"), "")
        return SPECIMENS.index(one["kind"]), [(not part.isdigit(), int(part) if part.isdigit() else 0, part) for part in re.findall(r"[0-9]+|[^0-9]+", code.lstrip("#№ "))], one["id"]

    return sorted(found.values(), key=place)


def refreshed(records: list[list[dict]]) -> list[list[dict]]:
    with connect() as db:
        def fresh(record: dict) -> dict:
            try:
                return {**record, **result(db, record["id"])}
            except NotFound:
                return record

        return [[fresh(record) for record in found] for found in records]


def option(owner: str, number: int) -> dict:
    with connect() as db:
        if not db.execute(f"SELECT 1 FROM {owner}s WHERE id = %s", (number,)).fetchone():
            raise NotFound
        return options(db, {number: Evidence()}, owner)[0]


def choose(mention: int, patient: int | None) -> dict:
    with connect() as db:
        lock(db)
        if not db.execute("SELECT 1 FROM mentions WHERE id = %s AND owner = 'patient'", (mention,)).fetchone():
            raise NotFound
        if patient is None:
            patient = new_row(db, "patients")
        elif not db.execute("SELECT 1 FROM patients WHERE id = %s", (patient,)).fetchone():
            raise NotFound
        before = current(db, patient)
        db.execute("UPDATE mentions SET patient_id = %s, status = 'confirmed' WHERE id = %s", (patient, mention))
        db.execute("UPDATE mentions SET specimen_id = NULL WHERE parent_id = %s", (mention,))
        join_specimens(db, [patient])
        return {**result(db, mention), "changes": changes(before, current(db, patient))}


def waiting() -> list[dict]:
    with connect() as db:
        rows = db.execute(
            "SELECT m.id FROM mentions m JOIN documents d ON d.id = m.document_id WHERE m.owner = 'patient' AND m.patient_id IS NULL "
            "ORDER BY d.created_at DESC, d.id DESC, m.id LIMIT 200"
        ).fetchall()
        return [result(db, row["id"]) for row in rows]


def patients(query: str) -> list[dict]:
    words = [word for word in map(matching.squash, query.split()) if word]
    with connect() as db:
        rows = db.execute(
            "SELECT p.id, count(DISTINCT d.id) AS documents, max(d.created_at) AS latest "
            "FROM patients p JOIN mentions m ON m.patient_id = p.id JOIN documents d ON d.id = m.document_id "
            "WHERE NOT EXISTS (SELECT FROM unnest(%s::text[]) word WHERE NOT EXISTS ("
            "  SELECT FROM facts f JOIN mentions x ON x.id = f.mention_id WHERE (x.patient_id = p.id OR x.parent_id IN (SELECT id FROM mentions z WHERE z.patient_id = p.id) OR x.owner = 'clinic' "
            "  AND x.clinic_id IN (SELECT clinic_id FROM mentions y WHERE y.patient_id = p.id)) AND strpos(regexp_replace(f.key, '[ @._+-]', '', 'g'), word) > 0)) "
            "GROUP BY p.id ORDER BY latest DESC, p.id DESC LIMIT 200",
            (words,),
        ).fetchall()
        return [{**brief(db, row["id"]), "documents": row["documents"]} for row in rows]


def patient(number: int) -> dict:
    with connect() as db:
        documents = db.execute(
            f"SELECT m.id, {DATE} AS date FROM mentions m JOIN documents d ON d.id = m.document_id WHERE m.patient_id = %s ORDER BY {NEWEST}, m.id", (number,)
        ).fetchall()
        if not documents:
            raise NotFound
        listed = [{k: v for k, v in result(db, row["id"]).items() if k not in ("patient", "facts", "candidates")} for row in documents]
        return {**brief(db, number), "fields": record(db, "patient", number), "specimens": specimens_of_patient(db, number), "groups": groups_of_patient(db, number), "documents": listed}


def content(mention: int) -> dict:
    with connect() as db:
        row = db.execute("SELECT title, file_name, content FROM documents WHERE id = (SELECT document_id FROM mentions WHERE id = %s)", (mention,)).fetchone()
    if not row:
        raise NotFound
    return row
