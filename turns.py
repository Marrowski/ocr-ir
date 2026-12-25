import json

import db
import matching
from matching import Field, Values

Row = dict


def rows_of(connection) -> list[Row]:
    return connection.execute("SELECT upload, file_hash, step, people, waiting FROM workflow.turns ORDER BY place").fetchall()


def same_patient(fields: list[Field], one: Row, other: Row) -> bool:
    if one["file_hash"] == other["file_hash"]:
        return True
    ours, theirs = ([{int(number): values for number, values in person.items()} for person in row["people"]] for row in (one, other))
    return any(matching.compare_patient(fields, a, b).level for a in ours for b in theirs)


def before(fields: list[Field], rows: list[Row]) -> dict[str, list[str]]:
    return {row["upload"]: [other["upload"] for other in rows[:n] if same_patient(fields, row, other)] for n, row in enumerate(rows)}


def enter(upload: str, file_hash: str, step: str, people: list[Values]) -> bool:
    with db.connect() as connection:
        db.lock(connection)
        connection.execute(
            "INSERT INTO workflow.turns (upload, file_hash, step, people) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (upload) DO UPDATE SET step = excluded.step, people = excluded.people",
            (upload, file_hash, step, json.dumps(people, ensure_ascii=False)),
        )
        first = not before(db.load_fields(connection, "patient"), rows_of(connection))[upload]
        connection.execute("UPDATE workflow.turns SET waiting = %s WHERE upload = %s", (not first, upload))
        return first


def leave(upload: str) -> None:
    with db.connect() as connection:
        connection.execute("DELETE FROM workflow.turns WHERE upload = %s", (upload,))


def ahead() -> dict[str, list[str]]:
    with db.connect() as connection:
        return before(db.load_fields(connection, "patient"), rows_of(connection))


def ready() -> list[tuple[str, str]]:
    with db.connect() as connection:
        rows = rows_of(connection)
        others = before(db.load_fields(connection, "patient"), rows)
        return [(row["upload"], row["step"]) for row in rows if row["waiting"] and not others[row["upload"]]]
