import uuid
from typing import Annotated, Literal

import psycopg
from langgraph.config import get_config
from pydantic import BaseModel, TypeAdapter

import db
import pipeline
import turns
from core import Failed, Outdated, Refused, ReviewState, Step, merge
from core.llm import ModelError
from matching import Field, is_name


class State(pipeline.State, ReviewState, total=False):
    name: str
    hash: str
    text: Annotated[dict[pipeline.Sheet, list[dict]], merge]
    clinics: list[list[dict]]
    patients: list[list[dict]]
    fields: list[list[dict]]
    specimens: list[list[dict]]
    groups: list[list[dict]]
    group_list: list[dict]
    clinic_choices: list[list[dict]]
    patient_choices: list[list[dict]]
    records: list[list[dict]]
    saved: dict | None


class FieldEntry(BaseModel):
    id: int
    name: str
    type: str = "varchar"
    identify: bool = False
    multiple: bool = False
    value: str = ""
    page: int | None = None
    edited: bool = False


class Entry(BaseModel):
    key: str
    clinic: str | None = None
    patient: str | None = None
    group: int | None = None
    kind: Literal[tuple(pipeline.KINDS)] | None = None
    page: int | None = None
    moved: bool = False
    fields: list[FieldEntry]


Entries = TypeAdapter(list[list[Entry]])
Choices = TypeAdapter(list[list[db.Choice | None]])
Answer = TypeAdapter(bool)
Sheets = TypeAdapter(list[pipeline.SheetText])


def filled(entry: dict) -> bool:
    return any(field["value"].strip() for field in entry["fields"])


def joined(old: list[dict] | None, fresh: list[dict]) -> list[dict]:
    if old is None:
        return fresh
    kept = [
        old[n] if n < len(old) and old[n]["type"] == block["type"] and (block["type"] == "text" or old[n].get("columns")) else block
        for n, block in enumerate(fresh)
    ]
    return kept + old[len(fresh):]


def keep_typed(old: list[dict], fresh: list[dict], link: str, known: set[str]) -> list[dict]:
    left, single = list(old), len(old) == len(fresh) == 1
    specimens = link == "patient"

    def compare(known: dict, found: dict) -> bool:
        values = {field["id"]: field["value"] for field in found["fields"]}
        own = [field for field in known["fields"] if not field["edited"] and field["value"].strip()]
        marks = [field for field in own if field["identify"]]
        if specimens:
            if not known["moved"] and known["kind"] != found["kind"] or known["page"] is None:
                return False
            marks = marks or own
            if not marks:
                return known["page"] == found["page"]
        pairs = [(field["value"], values.get(field["id"], "")) for field in marks]
        return any(a == b for a, b in pairs) and not any(b.strip() and a != b for a, b in pairs)

    result = []
    for entry in fresh:
        before = next((one for one in left if single and not specimens or compare(one, entry)), None)
        if before is None:
            result.append(entry)
            continue
        left.remove(before)
        typed = {field["id"]: field for field in before["fields"] if field["edited"] and field["value"].strip()}
        kept = before["moved"] and (before[link] is None or before[link] in known)
        result.append({
            **entry, "key": before["key"], **({link: before[link], "kind": before["kind"], "moved": True} if kept else {}),
            "fields": [typed.get(field["id"], field) for field in entry["fields"]],
        })
    typed = [entry for entry in left if specimens and entry["moved"] or any(field["edited"] and field["value"].strip() for field in entry["fields"])]
    if specimens:
        return result + [entry if entry["patient"] in known else {**entry, "patient": None} for entry in typed]
    return [entry for entry in result if not typed or filled(entry) or not entry["fields"]] + typed


def keep_in_group(old: list[dict], fresh: list[dict], group: dict, known: set[str]) -> list[dict]:
    old = [entry for entry in old if entry["group"] == group["id"]]
    if group["multiple"]:
        return keep_typed(old, fresh, "patient", known)
    result, single = [], len(old) == len(fresh) == 1
    for entry in fresh:
        before = next((one for one in old if single or one["patient"] == entry["patient"]), None)
        if before is None:
            result.append(entry)
            continue
        old.remove(before)
        typed = {field["id"]: field for field in before["fields"] if field["edited"] and field["value"].strip()}
        kept = {"patient": before["patient"], "moved": True} if before["moved"] and before["patient"] in known else {}
        result.append({**entry, "key": before["key"], **kept, "fields": [typed.get(field["id"], field) for field in entry["fields"]]})
    typed = [entry for entry in old if any(field["edited"] and field["value"].strip() for field in entry["fields"])]
    result = [entry for entry in result if not typed or filled(entry)]
    return result + [entry if entry["patient"] in known else {**entry, "patient": None} for entry in typed]


def documents_of(state: State) -> list[dict]:
    order = sorted(state["layouts"])
    result = []
    for document in state["documents"]:
        sheets = [{"page": page, "part": part, "blocks": cleaned(state["text"][page, part])} for page, part in order[document.first - 1 : document.last]]
        result.append({"title": document.title, "first": document.first, "last": document.last, "sheets": sheets})
    return result


def cleaned(blocks: list[dict]) -> list[dict]:
    result = []
    for block in blocks:
        if block["type"] == "text":
            if block["text"].strip():
                result.append(block)
        elif not block.get("rows"):
            result.append(block)
        else:
            kept = [n for n, row in enumerate(block["rows"]) if any(cell.strip() for cell in row)]
            result.append({
                **block, "rows": [block["rows"][n] for n in kept],
                "inherited": [(kept.index(row), column) for row, column in block["inherited"] if row in kept],
            })
    return result


def facts(entry: dict) -> list[db.Fact]:
    return [
        (field["id"], value.strip(), field["page"])
        for field in entry["fields"] for value in (field["value"].splitlines() if field["multiple"] else [field["value"]])
    ]


def people_values(entry: dict) -> dict[int, list[str]]:
    values: dict[int, list[str]] = {}
    for number, value, _ in facts(entry):
        if value:
            values.setdefault(number, []).append(value)
    return values


def clinic_name(entry: dict, wanted: dict[int, Field]) -> str:
    return " ".join(
        value.strip() for field in entry["fields"] if field["id"] in wanted
        for value in field["value"].splitlines() if value.strip() and is_name(wanted[field["id"]], value)
    )


def patient_name(entry: dict) -> str:
    return ", ".join(" ".join(field["value"].split()) for field in entry["fields"] if field["identify"] and field["value"].strip())


def upload_id() -> str:
    return get_config()["configurable"]["thread_id"]


def replaced(state: State) -> dict | None:
    entries = [
        (owner, entry["kind"], facts(entry))
        for owner, key in (("clinic", "clinics"), ("patient", "patients"), ("document", "fields"), ("specimen", "specimens"))
        for found in state[key] for entry in found
    ]
    names = {group["id"]: group["name"] for group in state.get("group_list", [])}
    entries += [("group", names[entry["group"]], facts(entry)) for found in state.get("groups", []) for entry in found if entry["group"] in names]
    old, fresh = state.get("saved"), db.replaced(state["hash"], upload_id(), entries)
    return {**fresh, "replace": bool(old and old["replace"] and old["at"] == fresh["at"])} if fresh else None


def stored(state: State) -> list[list[dict]]:
    def approved(owner: str, index: int, place: dict[str, int]) -> list[db.Entry]:
        return [
            db.Entry(facts(entry), one["choice"], [option["id"] for option in one["options"]], place.get(entry["clinic"]))
            for entry, one in zip(state[f"{owner}s"][index], state[f"{owner}_choices"][index])
        ]

    documents = documents_of(state)
    saved = state.get("saved")
    seen = {"upload": upload_id(), "seen": saved["at"] if saved and saved["replace"] else None}
    db.keep_only(state["hash"], [(document["first"], document["last"]) for document in documents], **seen)
    result = []
    for index, document in enumerate(documents):
        place = {clinic["key"]: n for n, clinic in enumerate(state["clinics"][index])}
        people = {patient["key"]: n for n, patient in enumerate(state["patients"][index])}
        specimens = [db.Specimen(entry["kind"], facts(entry), people.get(entry["patient"]), entry["page"]) for entry in state["specimens"][index]]
        groups = [
            db.Grouped(entry["group"], facts(entry), people.get(entry["patient"]), entry["page"])
            for found in state.get("groups", [])[index : index + 1] for entry in found
        ]
        own = [fact for entry in state["fields"][index] for fact in facts(entry)]
        content = [pipeline.SheetText.model_validate(sheet).model_dump(mode="json") for sheet in document["sheets"]]
        result.append(db.save(
            state["hash"], state["name"], document["first"], document["last"], document["title"], content, own,
            approved("clinic", index, {}), approved("patient", index, place), specimens, groups, **seen,
        ))
    return result


NAMES = {"clinic": clinic_name, "patient": lambda entry, _: patient_name(entry)}
NOT_LINKED = {"clinic": "Вибраної клініки немає в документі.", "patient": "Вибраного пацієнта немає в документі."}
APPEARED = {
    "document": "Поки ви перевіряли, цей самий файл зберегли з іншого завантаження. Вирішіть, чи замінити збережені дані.",
    "clinic": "Поки ви перевіряли, у базі змінилися схожі клініки, наприклад через інший документ. Перевірте вибір і підтвердьте ще раз.",
    "patient": "Поки ви перевіряли, у базі змінилися схожі пацієнти, наприклад цього пацієнта вже зберегли з іншого документа. Перевірте вибір і підтвердьте ще раз.",
}
NOT_CHOSEN = {"clinic": "Виберіть клініку.", "patient": "Виберіть пацієнта."}


class DocumentStep(Step):
    failures = (ModelError, psycopg.Error, Refused)

    def may_start(self, state):
        people = [people_values(entry) for found in state["patients"] for entry in found]
        return turns.enter(upload_id(), state["hash"], self.name, people)

    def problem(self, error: Exception) -> str:
        return db.problem(error) if isinstance(error, psycopg.Error) else str(error)


class ReadStep(DocumentStep):
    accepts = frozenset({"sheets"})
    graph = pipeline.graph
    slow = True

    def run(self, state, write):
        text = {
            (page, part): joined(state.get("text", {}).get((page, part)), pipeline.sheet_blocks(layout, state.get("tables", {}), page, part))
            for (page, part), layout in state.get("layouts", {}).items()
        }
        if not state.get("documents"):
            raise Failed("Прочитано не всі сторінки. Прочитайте їх ще раз.", text=text)
        return {"text": text}

    def check(self, state, values):
        if "sheets" not in values:
            return {}
        text = {(sheet.page, sheet.part): sheet.model_dump()["blocks"] for sheet in Sheets.validate_python(values["sheets"])}
        if set(text) - set(state.get("text", {})):
            raise Refused("Таких сторінок у документі немає.")
        return {"text": text}

    def confirm(self, state):
        if not state.get("documents"):
            raise Refused("Цей крок завершився помилкою. Повторіть його.")

    def restart(self, state, update, redo=(), layouts=None, tables=None):
        text = {**state.get("text", {}), **update.get("text", {})}
        result = {**update, "documents": []}
        for key, known in (("layouts", layouts or {}), ("tables", tables or {}), ("text", text)):
            result[key] = {place: None if place[0] in redo else value for place, value in known.items()}
        if pipeline.SPLIT_FILES:
            result["sheets"] = {page: None for page in redo}
        return result


class ExtractStep(DocumentStep):
    slow = True

    def __init__(self, name: str, node: str, finds: dict[str, str], parent: str | None = None, may_be_empty: bool = False, in_turn: bool = False):
        super().__init__(name, node)
        self.finds, self.parent, self.may_be_empty, self.in_turn = finds, parent, may_be_empty, in_turn
        self.accepts = frozenset(finds.values())

    def linked(self, state: dict, index: int) -> list[dict]:
        return state[f"{self.parent}s"][index] if self.parent else []

    def run(self, state, write):
        results = {key: [] for key in self.finds.values()}
        link = self.parent or "clinic"
        wanted = db.wanted()
        known = {field.id: field for field in wanted}
        for index, document in enumerate(documents_of(state)):
            write({"type": "document", "index": index})
            linked = self.linked(state, index)
            names = [NAMES[link](entry, known) for entry in linked]
            answer = pipeline.extract_graph.invoke({
                "step": self.name, "title": document["title"], "fields": wanted, "clinics": [], "patients": [], f"{link}s": names,
                "sheets": [pipeline.SheetText.model_validate(sheet) for sheet in document["sheets"]],
            })
            for owner, key in self.finds.items():
                fresh = [
                    {
                        "key": uuid.uuid4().hex, "moved": False, "clinic": None, "patient": None, "kind": entry["kind"], "page": entry["page"],
                        link: None if entry[link] is None else linked[entry[link]]["key"],
                        "fields": [{**field, "edited": False} for field in entry["fields"]],
                    }
                    for entry in answer["found"][owner]
                ]
                old = state.get(key) or []
                results[key].append(keep_typed(old[index] if index < len(old) else [], fresh, link, {entry["key"] for entry in linked}))
        return results

    def check(self, state, values):
        update = {}
        for key, given in values.items():
            found = [[entry.model_dump() for entry in entries] for entries in Entries.validate_python(given)]
            if len(found) != len(state["documents"]) or not self.may_be_empty and not all(found):
                raise Refused("У кожному документі має бути хоча б один запис.")
            if self.parent and key == self.finds[self.name]:
                for index, entries in enumerate(found):
                    keys = {entry["key"] for entry in self.linked(state, index)}
                    if any(entry[self.parent] not in keys | {None} for entry in entries):
                        raise Refused(NOT_LINKED[self.parent])
            if self.name == "specimen" and any(entry["kind"] is None for entries in found for entry in entries):
                raise Refused("Виберіть вид спецімена.")
            update[key] = found
        return update

    def nothing_to_review(self, state):
        return not self.may_be_empty and not any(entry["fields"] for key in self.accepts for found in state[key] for entry in found)


class GroupStep(ExtractStep):
    @property
    def slow(self) -> bool:
        return any(field.owner == "group" for field in db.wanted())

    def run(self, state, write):
        wanted = [field for field in db.wanted() if field.owner == "group"]
        groups = db.wanted_groups(wanted)
        results = []
        for index, document in enumerate(documents_of(state) if groups else []):
            write({"type": "document", "index": index})
            linked = self.linked(state, index)
            answer = pipeline.extract_graph.invoke({
                "step": self.name, "title": document["title"], "fields": wanted, "groups": groups, "patients": [patient_name(entry) for entry in linked],
                "sheets": [pipeline.SheetText.model_validate(sheet) for sheet in document["sheets"]],
            })
            fresh = [
                {
                    **entry, "key": uuid.uuid4().hex, "moved": False, "patient": None if entry["patient"] is None else linked[entry["patient"]]["key"],
                    "fields": [{**field, "edited": False} for field in entry["fields"]],
                }
                for entry in answer["found"][self.name]
            ]
            old, known = (state.get("groups") or [])[index : index + 1], {entry["key"] for entry in linked}
            results.append([
                entry for group in groups
                for entry in keep_in_group(old[0] if old else [], [one for one in fresh if one["group"] == group["id"]], group, known)
            ])
        columns = ("id", "name", "type", "role", "multiple")
        listed = [{**group, "fields": [{key: getattr(field, key) for key in columns} for field in wanted if field.group_id == group["id"]]} for group in groups]
        return {"groups": results or [[] for _ in state["documents"]], "group_list": listed}

    def check(self, state, values):
        update, known = super().check(state, values), {group["id"] for group in state.get("group_list", [])}
        if any(entry["group"] not in known for found in update.get("groups", []) for entry in found):
            raise Refused("Такої групи в документі немає. Витягніть дані ще раз.")
        return update

    def nothing_to_review(self, state):
        return not state["group_list"]


class MatchStep(DocumentStep):
    in_turn = True
    accepts = frozenset({"choices"})

    def __init__(self, name: str, node: str, owner: str, optional: bool = False):
        super().__init__(name, node)
        self.owner, self.optional = owner, optional
        self.key = f"{owner}_choices"

    def run(self, state, write):
        return {self.key: self.proposed(state)}

    def proposed(self, state: dict) -> list[list[dict]]:
        choices = [
            db.propose(self.owner, state["hash"], document.first, document.last, [facts(entry) for entry in entries])
            for document, entries in zip(state["documents"], state[f"{self.owner}s"])
        ]
        if self.optional:
            choices = [[{**one, "choice": "none"} if one["status"] == "unidentified" else one for one in found] for found in choices]
        return choices

    def renewed(self, state: dict) -> list[list[dict]]:
        return [[self.kept(old, new) for old, new in zip(*found)] for found in zip(state[self.key], self.proposed(state))]

    def kept(self, old: dict, new: dict) -> dict:
        choice, seen = old["choice"], {option["id"] for option in old["options"]}
        if choice == "none" or choice == "new" and not {option["id"] for option in new["options"]} - seen:
            return {**new, "choice": choice}
        if isinstance(choice, int):
            try:
                return self.chosen(choice, new)
            except Refused:
                pass
        return new

    def check(self, state, values):
        if "choices" not in values:
            return {}
        given, proposed = Choices.validate_python(values["choices"]), state.get(self.key, [])
        if [len(found) for found in given] != [len(found) for found in proposed]:
            raise Refused("Вибір не відповідає знайденим записам.")
        return {self.key: [[self.chosen(choice, one) for choice, one in zip(choices, found)] for choices, found in zip(given, proposed)]}

    def chosen(self, choice: db.Choice | None, one: dict) -> dict:
        options = one["options"]
        if isinstance(choice, int) and choice not in [option["id"] for option in options]:
            try:
                options = [*options, db.option(self.owner, choice)]
            except db.NotFound as error:
                raise Refused("Вибраного запису вже немає в базі.") from error
        return {**one, "options": options, "choice": choice}

    def confirm(self, state):
        if any(one["choice"] is None for found in state.get(self.key, []) for one in found):
            raise Refused(NOT_CHOSEN[self.owner])

    def nothing_to_review(self, state):
        return self.optional and not any(entry["fields"] for found in state[f"{self.owner}s"] for entry in found)


class SavingMatchStep(MatchStep):
    accepts = frozenset({"choices", "replace"})
    commit_node = "save"

    def __init__(self, name: str, node: str, owner: str, earlier: tuple[MatchStep, ...] = ()):
        super().__init__(name, node, owner)
        self.matches = {step.owner: step for step in (*earlier, self)}

    def run(self, state, write):
        return {**super().run(state, write), "saved": replaced(state)}

    def check(self, state, values):
        update, saved = super().check(state, values), state.get("saved")
        if "replace" in values and saved:
            update["saved"] = {**saved, "replace": Answer.validate_python(values["replace"])}
        return update

    def confirm(self, state):
        super().confirm(state)
        if state.get("saved") and not state["saved"]["replace"]:
            raise Refused("Цей файл уже збережено в базі. Підтвердьте, що збережені дані треба замінити.")

    def commit(self, state):
        try:
            records = stored(state)
            turns.leave(upload_id())
            return {"records": records, "saved": None}
        except db.Outdated as error:
            if error.owner == "document":
                raise Outdated(self.name, APPEARED["document"], saved=replaced(state)) from error
            step = self.matches[error.owner]
            raise Outdated(step.name, APPEARED[error.owner], **{step.key: step.renewed(state)}) from error


CLINIC_MATCH = MatchStep("clinic_match", "match_clinic", "clinic", optional=True)
ALL = (
    ReadStep("read", "collect"),
    ExtractStep("clinic", "extract_clinic", {"clinic": "clinics"}),
    ExtractStep("patient", "extract_patient", {"patient": "patients", "document": "fields"}, parent="clinic"),
    ExtractStep("specimen", "extract_specimen", {"specimen": "specimens"}, parent="patient", may_be_empty=True, in_turn=True),
    GroupStep("group", "extract_group", {"group": "groups"}, parent="patient", may_be_empty=True, in_turn=True),
    CLINIC_MATCH,
    SavingMatchStep("patient_match", "match_patient", "patient", earlier=(CLINIC_MATCH,)),
)
