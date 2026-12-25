import datetime
import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal
from difflib import SequenceMatcher


@dataclass(frozen=True)
class Field:
    id: int
    name: str
    hint: str = ""
    owner: str = "document"
    type: str = "varchar"
    role: str = ""
    multiple: bool = False
    group_id: int | None = None

    @property
    def lasting(self) -> bool:
        return self.role == "identify" and not self.multiple and self.type not in ("phone", "email")


Values = dict[int, list[str]]
COMPANY = {"llc", "inc", "ltd", "pc", "pllc", "corp", "co", "the", "тов", "тзов", "пп", "фоп"}


def squash(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).casefold()
    return "".join(char for char in text if char.isalnum())


def words(text: str) -> list[str]:
    return [word for word in map(squash, re.split(r"[\s,;.()/-]+", text)) if word]


def iso_date(value: str) -> str:
    value = value.strip()
    if match := re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", value):
        year, month, day = map(int, match.groups())
    elif match := re.fullmatch(r"(\d{1,2})\.(\d{1,2})\.(\d{4})", value):
        day, month, year = map(int, match.groups())
    else:
        return ""
    try:
        return datetime.date(year, month, day).isoformat()
    except ValueError:
        return ""


def is_name(what: Field, value: str) -> bool:
    return what.role == "identify" and what.type == "varchar" and not re.search(r"\d", value)


def key(what: Field, value: str) -> str:
    if what.type == "phone":
        digits = re.sub(r"\D", "", value)
        return digits[-10:] if len(digits) >= 7 else ""
    if what.type == "email":
        return value.strip().casefold() if "@" in value else ""
    if what.type == "date":
        return iso_date(value)
    if is_name(what, value):
        if what.owner == "clinic":
            return "".join(word for word in words(value.replace(".", "")) if word not in COMPANY)
        return " ".join(words(value))
    result = squash(value)
    if what.role == "identify" and what.owner != "specimen":
        return result if len(result) >= 4 else ""
    return result


def exact(what: Field, value: str) -> str:
    if what.type in ("date", "phone", "email"):
        return key(what, value) or squash(value)
    text = "".join(unicodedata.normalize("NFKC", value).casefold().split())
    text = text.lstrip("#№") or text
    number = text.replace(",", ".")
    if re.fullmatch(r"[+-]?\d+", number) or what.type == "decimal" and re.fullmatch(r"[+-]?\d+\.\d+", number):
        return str(Decimal(number).normalize())
    return text


def swapped(date: str) -> str:
    year, month, day = date.split("-")
    return f"{year}-{day}-{month}" if int(day) <= 12 else ""


def alike(a: str, b: str) -> bool:
    return min(len(a), len(b)) >= 4 and SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.75


def keys(what: Field, values: Values, names: bool) -> set[str]:
    if what.role != "identify":
        return set()
    return {k for value in values.get(what.id, []) if is_name(what, value) == names and (k := key(what, value))}


def name_words(fields: list[Field], values: Values) -> set[str]:
    return {word for one in fields for k in keys(one, values, names=True) for word in k.split()}


@dataclass
class Evidence:
    level: str = ""
    agree: list[str] = field(default_factory=list)
    differ: list[str] = field(default_factory=list)


def compare_names(new: set[str], known: set[str]) -> str:
    if not new or not known:
        return ""
    few, many = sorted((new, known), key=len)
    equal = {word for word in few if len(word) > 1 and word in many}
    initials = {word for word in few - equal if any(min(len(word), len(o)) == 1 and (word.startswith(o) or o.startswith(word)) for o in many)}
    near = {word for word in few - equal - initials if any(alike(word, other) for other in many)}
    if len(equal) >= 2 and equal | initials == few:
        return "same"
    if len(equal | near) >= 2 or (equal | near and initials):
        return "alike"
    return "partly" if equal | near else "other"


def compare_patient(fields: list[Field], new: Values, known: Values) -> Evidence:
    result = Evidence()
    conflict, proofs, lasting = False, 0, False
    for one in fields:
        a, b = keys(one, new, names=False), keys(one, known, names=False)
        if a & b:
            result.agree.append(one.name)
            proofs += 1
            lasting |= one.lasting
        elif a and b and one.lasting:
            result.differ.append(one.name)
            conflict = True
        a, b = keys(one, new, names=True), keys(one, known, names=True)
        if a and b:
            (result.agree if a & b else result.differ).append(one.name)

    words_new, words_known = name_words(fields, new), name_words(fields, known)
    name = compare_names(words_new, words_known)
    if not words_new and not words_known:
        result.level = "" if not proofs else "maybe" if conflict else "same"
    elif name == "same" and proofs and not conflict:
        result.level = "same"
    elif name in ("same", "alike") or (name in ("partly", "") and proofs):
        result.level = "maybe"
    elif name == "other" and lasting and proofs >= 2 and not conflict:
        result.level = "maybe"
    return result


def identifies(fields: list[Field], values: Values) -> bool:
    return any(keys(one, values, names) for one in fields for names in (True, False))


def same_in_document(fields: list[Field], new: Values, known: Values) -> bool:
    if fields[0].owner == "clinic":
        return same_clinic(fields, new, {1: known}) == 1
    pairs = [(one, keys(one, new, names=False), keys(one, known, names=False)) for one in fields]
    if any(one.lasting and a and b and not a & b for one, a, b in pairs):
        return False
    proven = any(a & b for _, a, b in pairs)
    few, many = sorted((name_words(fields, new), name_words(fields, known)), key=len)
    return few <= many if few and not proven else proven and (not few or few <= many or compare_names(few, many) in ("same", "alike"))


def decide_patient(fields: list[Field], new: Values, known: dict[int, Values]) -> tuple[str, int | None, dict[int, Evidence]]:
    found = {number: evidence for number, values in known.items() if (evidence := compare_patient(fields, new, values)).level}
    order = sorted(found, key=lambda n: (found[n].level != "same", len(found[n].differ) - len(found[n].agree), n))
    candidates = {number: found[number] for number in order[:5]}
    if [e.level for e in found.values()].count("same") == 1:
        return "matched", order[0], candidates
    if found:
        return "review", None, candidates
    return ("created" if identified(fields, new) else "unidentified"), None, {}


def identified(fields: list[Field], values: Values) -> bool:
    texts = [one for one in fields if one.role == "identify" and one.type == "varchar"]
    if words := name_words(fields, values):
        return texts[0].owner == "clinic" or len(words) >= min(2, len(texts))
    return any(keys(one, values, names=False) for one in fields) and all(keys(one, values, names=False) for one in texts)


def decide_clinic(fields: list[Field], new: Values, known: dict[int, Values]) -> tuple[str, int | None, dict[int, Evidence]]:
    number = same_clinic(fields, new, known)
    names = clinic_names(fields, new)
    found = {
        n: evidence for n, values in known.items()
        if (evidence := compare_patient(fields, new, values)).level or n == number or any(alike(a, b) for a in names for b in clinic_names(fields, values))
    }
    candidates = {n: found[n] for n in sorted(found, key=lambda n: (n != number, -len(found[n].agree), n))[:5]}
    status = "matched" if number else "review" if found else "created" if identified(fields, new) else "unidentified"
    return status, number, candidates


def clinic_names(fields: list[Field], values: Values) -> set[str]:
    return {k for one in fields for k in keys(one, values, names=True)}


def same_clinic(fields: list[Field], new: Values, known: dict[int, Values]) -> int | None:
    names = clinic_names(fields, new)
    for number, values in known.items():
        if names & clinic_names(fields, values):
            return number
    for number, values in known.items():
        proven = any(keys(one, new, names=False) & keys(one, values, names=False) for one in fields)
        others = clinic_names(fields, values)
        if proven and (not names or not others or any(alike(a, b) for a in names for b in others)):
            return number
    return None


SURE = 0.6
LIKELY = 0.45
AHEAD = 0.04
TAKEN = 0.15


@dataclass
class Advice:
    known: bool
    row: int | None = None


def _spelled(text: str) -> str:
    return re.sub(r" ?([^\w ]) ?", r"\1", " ".join(unicodedata.normalize("NFKC", text).casefold().split()))


def _ratio(a: str, b: str) -> float:
    return 1.0 if a == b else SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


def _near(given: list[str], row: list[str]) -> float | None:
    ratios = [_ratio(one, other) for one, other in zip(given[1:], row[1:]) if one and other]
    return sum(ratios) / len(ratios) if ratios else None


def advise(reference: list[list[str]], given: list[list[str]]) -> tuple[list[Advice | None], list[int]]:
    rows, entries = [[squash(cell) for cell in row] for row in reference], [[squash(cell.replace("[illegible]", "")) for cell in row] for row in given]
    by_key: dict[str, list[int]] = {}
    by_rest: dict[tuple[str, ...], list[int]] = {}
    for n, row in enumerate(rows):
        by_key.setdefault(row[0], []).append(n)
        if any(row[1:]):
            by_rest.setdefault(tuple(row[1:]), []).append(n)
    result: list[Advice | None] = [None] * len(entries)
    used: set[int] = set()
    for at, entry in enumerate(entries):
        same = by_key.get(entry[0], []) if entry[0] else []
        if not same:
            continue
        whole = ["" if "[illegible]" in cell else text for cell, text in zip(given[at], entry)]
        near = {n: _near(whole, rows[n]) for n in same}
        best = max(same, key=lambda n: near[n] or 0)
        twins = by_rest.get(tuple(whole[1:]), []) if any(whole[1:]) else []
        if (near[best] is None or near[best] >= SURE) and (not twins or best in twins):
            result[at] = Advice(_spelled(given[at][0]) == _spelled(reference[best][0]), best)
            used.add(best)
    for at, entry in enumerate(entries):
        if result[at] or not any(entry):
            continue
        scores = []
        for n, row in enumerate(rows):
            near, key = _near(entry, row), _ratio(entry[0], row[0]) if entry[0] else None
            parts = [part for part in (near, key) if part is not None]
            scores.append((sum(parts) / len(parts) - (TAKEN if n in used else 0) if parts else 0, n))
        scores.sort(reverse=True)
        sure = scores and scores[0][0] >= LIKELY and (len(scores) < 2 or scores[0][0] - scores[1][0] >= AHEAD)
        result[at] = Advice(False, scores[0][1] if sure else None)
    met = used | {advice.row for advice in result if advice and advice.row is not None}
    return result, [n for n in range(len(rows)) if n not in met]
