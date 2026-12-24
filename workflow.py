import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Annotated, Any

import psycopg
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import get_runtime
from langgraph.types import Command, interrupt
from pydantic import BaseModel, TypeAdapter, ValidationError

import db
import pipeline
from matching import Field, is_name

STEPS = ("read", "clinic", "patient", "clinic_match", "patient_match")
MATCHES = {"clinic_match": "clinic", "patient_match": "patient"}
NOTHING_FOUND = "Прочитано не всі сторінки. Прочитайте їх ще раз."


class Refused(Exception):
    pass


@dataclass
class Services(pipeline.Context):
    database: bool = True


class State(pipeline.State, total=False):
    name: str
    hash: str
    go: str
    passed: int
    errors: Annotated[dict[str, str], pipeline.merge]
    text: Annotated[dict[pipeline.Sheet, list[dict]], pipeline.merge]
    clinics: list[list[dict]]
    patients: list[list[dict]]
    fields: list[list[dict]]
    clinic_choices: list[list[dict]]
    patient_choices: list[list[dict]]
    records: list[list[dict]]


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
    moved: bool = False
    fields: list[FieldEntry]


Entries = TypeAdapter(list[list[Entry]])
Choices = TypeAdapter(list[list[db.Choice | None]])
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


def keep_typed(old: list[dict], fresh: list[dict], clinics: set[str]) -> list[dict]:
    left, single = list(old), len(old) == len(fresh) == 1

    def compare(known: dict, found: dict) -> bool:
        values = {field["id"]: field["value"] for field in found["fields"]}
        pairs = [(field["value"], values.get(field["id"], "")) for field in known["fields"] if field["identify"] and not field["edited"] and field["value"].strip()]
        return any(a == b for a, b in pairs) and not any(b.strip() and a != b for a, b in pairs)

    result = []
    for entry in fresh:
        before = next((one for one in left if single or compare(one, entry)), None)
        if before is None:
            result.append(entry)
            continue
        left.remove(before)
        typed = {field["id"]: field for field in before["fields"] if field["edited"] and field["value"].strip()}
        kept = before["moved"] and (before["clinic"] is None or before["clinic"] in clinics)
        result.append({
            **entry, "key": before["key"], **({"clinic": before["clinic"], "moved": True} if kept else {}),
            "fields": [typed.get(field["id"], field) for field in entry["fields"]],
        })
    typed = [entry for entry in left if any(field["edited"] and field["value"].strip() for field in entry["fields"])]
    return [entry for entry in result if not typed or filled(entry) or not entry["fields"]] + typed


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


def clinic_name(entry: dict, wanted: dict[int, Field]) -> str:
    return " ".join(
        value.strip() for field in entry["fields"] if field["id"] in wanted
        for value in field["value"].splitlines() if value.strip() and is_name(wanted[field["id"]], value)
    )


def failure(error: Exception) -> str:
    return db.problem(error) if isinstance(error, psycopg.Error) else str(error)


def collect(state: State) -> State:
    text = {
        (page, part): joined(state.get("text", {}).get((page, part)), pipeline.sheet_blocks(layout, state.get("tables", {}), page, part))
        for (page, part), layout in state.get("layouts", {}).items()
    }
    return {"text": text, "errors": {"read": None if state.get("documents") else NOTHING_FOUND}}


async def extracted(state: State, step: str, owners: dict[str, str]) -> State:
    write, results = get_stream_writer(), {key: [] for key in owners.values()}
    write({"type": "step", "step": step})
    try:
        wanted = await asyncio.to_thread(db.wanted)
        known = {field.id: field for field in wanted}
        for index, document in enumerate(documents_of(state)):
            write({"type": "document", "index": index})
            clinics = state["clinics"][index] if step == "patient" else []
            answer = await pipeline.extract_graph.ainvoke({
                "step": step, "title": document["title"], "fields": wanted, "clinics": [clinic_name(clinic, known) for clinic in clinics],
                "sheets": [pipeline.SheetText.model_validate(sheet) for sheet in document["sheets"]],
            })
            for owner, key in owners.items():
                fresh = [
                    {
                        "key": uuid.uuid4().hex, "moved": False, "clinic": None if entry["clinic"] is None else clinics[entry["clinic"]]["key"],
                        "fields": [{**field, "edited": False} for field in entry["fields"]],
                    }
                    for entry in answer["found"][owner]
                ]
                old = state.get(key) or []
                results[key].append(keep_typed(old[index] if index < len(old) else [], fresh, {clinic["key"] for clinic in clinics}))
    except (pipeline.ModelError, psycopg.Error) as error:
        return {"errors": {step: failure(error)}}
    return {**results, "errors": {step: None}}


async def extract_clinic(state: State) -> State:
    return await extracted(state, "clinic", {"clinic": "clinics"})


async def extract_patient(state: State) -> State:
    return await extracted(state, "patient", {"patient": "patients", "document": "fields"})


async def matched(state: State, step: str) -> State:
    owner = MATCHES[step]
    get_stream_writer()({"type": "step", "step": step})
    try:
        choices = [
            await asyncio.to_thread(db.propose, owner, state["hash"], document.first, document.last, [facts(entry) for entry in entries])
            for document, entries in zip(state["documents"], state[f"{owner}s"])
        ]
    except psycopg.Error as error:
        return {"errors": {step: failure(error)}}
    if owner == "clinic":
        choices = [[{**one, "choice": "none"} if one["status"] == "unidentified" else one for one in found] for found in choices]
    return {f"{owner}_choices": choices, "errors": {step: None}}


async def match_clinic(state: State) -> State:
    return await matched(state, "clinic_match")


async def match_patient(state: State) -> State:
    return await matched(state, "patient_match")


def stored(state: State) -> list[list[dict]]:
    def approved(owner: str, index: int, place: dict[str, int]) -> list[db.Entry]:
        return [
            db.Entry(facts(entry), one["choice"], [option["id"] for option in one["options"]], place.get(entry["clinic"]))
            for entry, one in zip(state[f"{owner}s"][index], state[f"{owner}_choices"][index])
        ]

    documents = documents_of(state)
    db.keep_only(state["hash"], [(document["first"], document["last"]) for document in documents])
    result = []
    for index, document in enumerate(documents):
        place = {clinic["key"]: n for n, clinic in enumerate(state["clinics"][index])}
        own = [fact for entry in state["fields"][index] for fact in facts(entry)]
        content = [pipeline.SheetText.model_validate(sheet).model_dump(mode="json") for sheet in document["sheets"]]
        result.append(db.save(
            state["hash"], state["name"], document["first"], document["last"], document["title"], content, own,
            approved("clinic", index, {}), approved("patient", index, place),
        ))
    return result


async def save(state: State) -> State:
    get_stream_writer()({"type": "step", "step": "patient_match"})
    try:
        records = await asyncio.to_thread(stored, state)
    except (psycopg.Error, db.Refused) as error:
        return {"errors": {"patient_match": failure(error)}, "go": "review_patient_match"}
    return {"records": records, "passed": len(STEPS), "errors": {"patient_match": None}, "go": END}


def nothing_to_review(state: State, step: str) -> bool:
    if state.get("errors", {}).get(step) or step in ("read", "patient_match"):
        return False
    keys = ("patients", "fields") if step == "patient" else ("clinics",)
    return not any(entry["fields"] for key in keys for found in state[key] for entry in found)


WORK = {"read": "read", "clinic": "extract_clinic", "patient": "extract_patient", "clinic_match": "match_clinic", "patient_match": "match_patient"}
AFTER = {step: WORK[following] for step, following in zip(STEPS, STEPS[1:])} | {"patient_match": "save"}


def review(step: str):
    def node(state: State) -> State:
        update = {} if nothing_to_review(state, step) else interrupt({"step": step, "error": state.get("errors", {}).get(step)})["update"]
        if step == "patient_match":
            return {**update, "go": AFTER[step]}
        stops = step == "read" and not get_runtime(Services).context.database
        return {**update, "passed": STEPS.index(step) + 1, "go": END if stops else AFTER[step]}

    return node


def route(state: State) -> State:
    return {}


def build() -> StateGraph:
    builder = StateGraph(State, context_schema=Services)
    builder.add_node("route", route)
    builder.add_node("read", pipeline.graph)
    builder.add_node(collect)
    builder.add_node(extract_clinic)
    builder.add_node(extract_patient)
    builder.add_node(match_clinic)
    builder.add_node(match_patient)
    builder.add_node(save)
    for step in STEPS:
        builder.add_node(f"review_{step}", review(step))
        builder.add_edge("collect" if step == "read" else WORK[step], f"review_{step}")
        builder.add_edge(f"review_{step}", "route")
    builder.add_edge(START, "route")
    builder.add_edge("read", "collect")
    builder.add_edge("save", "route")
    builder.add_conditional_edges("route", lambda state: state["go"], [*WORK.values(), *(f"review_{step}" for step in STEPS), "save", END])
    return builder


def serializer() -> JsonPlusSerializer:
    kept = (pipeline.PageLayout, pipeline.TextBlock, pipeline.TableBlock, pipeline.Grid, pipeline.DocumentRange)
    return JsonPlusSerializer(allowed_msgpack_modules=[(one.__module__, one.__name__) for one in kept])


class Workflow:
    def __init__(self, checkpointer):
        self.graph = build().compile(checkpointer=checkpointer)
        self.busy: set[str] = set()

    async def begin(self, thread: str, name: str, file_hash: str, pages: int, services: Services) -> AsyncIterator[dict]:
        with self.claimed(thread):
            if (await self.snapshot(thread)).values:
                raise Refused("Цей документ уже в роботі.")
            sheets = {} if pipeline.SPLIT_FILES else {page: [pipeline.WHOLE] for page in range(1, pages + 1)}
            state = {"name": name, "hash": file_hash, "pages": pages, "sheets": sheets, "passed": 0, "go": "read"}
            async for event in self.run(thread, state, services):
                yield event

    async def approve(self, thread: str, step: str, services: Services, **values) -> AsyncIterator[dict]:
        with self.claimed(thread):
            state = await self.reviewed(thread, step)
            if step != "read" and state.get("errors", {}).get(step) or not state.get("documents"):
                raise Refused("Цей крок завершився помилкою. Повторіть його.")
            update = await self.checked(state, step, values)
            choices = update.get(f"{MATCHES.get(step)}_choices", state.get(f"{MATCHES.get(step)}_choices", []))
            if any(one["choice"] is None for found in choices for one in found):
                raise Refused("Виберіть клініку." if step == "clinic_match" else "Виберіть пацієнта.")
            async for event in self.run(thread, Command(resume={"update": update}), services):
                yield event

    async def correct(self, thread: str, step: str, services: Services, **values) -> AsyncIterator[dict]:
        with self.claimed(thread):
            state = await self.reached(thread, step)
            update = await self.checked(state, step, values)
            async for event in self.move(thread, step, f"review_{step}", update, services):
                yield event

    async def again(self, thread: str, step: str, services: Services, redo: list[int] = [], **values) -> AsyncIterator[dict]:
        with self.claimed(thread):
            state = await self.reached(thread, step, ready=False)
            update = await self.checked(state, step, values)
            if step == "read":
                update["documents"] = []
                layouts, tables = await self.gathered(thread)
                for key, known in (("layouts", layouts), ("tables", tables), ("text", {**state.get("text", {}), **update.get("text", {})})):
                    update[key] = {place: None if place[0] in redo else value for place, value in known.items()}
                if pipeline.SPLIT_FILES:
                    update["sheets"] = {page: None for page in redo}
            async for event in self.move(thread, step, WORK[step], update, services):
                yield event

    async def proceed(self, thread: str, services: Services) -> AsyncIterator[dict]:
        with self.claimed(thread):
            snapshot = await self.known(thread)
            passed = snapshot.values["passed"]
            if snapshot.next or passed == len(STEPS):
                events = self.run(thread, None, services)
            else:
                events = self.move(thread, STEPS[passed], WORK[STEPS[passed]], {}, services)
            async for event in events:
                yield event

    async def view(self, thread: str) -> dict[str, Any]:
        snapshot = await self.known(thread)
        state = snapshot.values
        passed, errors = state["passed"], state.get("errors", {})
        current = STEPS[passed] if passed < len(STEPS) else None
        reviewing = snapshot.next == (f"review_{current}",)
        statuses = {step: "done" if n < passed else "pending" for n, step in enumerate(STEPS)}
        if current and (thread in self.busy or reviewing):
            statuses[current] = "work" if thread in self.busy else "error" if errors.get(current) else "review"
        text = state.get("text", {})
        if not text or not state.get("documents"):
            layouts, tables = await self.gathered(thread)
            text = {place: joined(text.get(place), pipeline.sheet_blocks(layout, tables, *place)) for place, layout in layouts.items()}
        return {
            "name": state["name"], "pages": state["pages"], "passed": passed, "statuses": statuses, "error": errors.get(current) if reviewing else None,
            "documents": [document.model_dump() for document in state.get("documents", [])],
            "sheets": [{"page": page, "part": part, "blocks": text.get((page, part))} for page in sorted(state["sheets"]) for part in range(len(state["sheets"][page]))],
            **{key: state.get(key, []) for key in ("clinics", "patients", "fields", "clinic_choices", "patient_choices", "records")},
        }

    async def gathered(self, thread: str) -> tuple[dict, dict]:
        snapshot = await self.graph.aget_state(self.config(thread), subgraphs=True)
        layouts, tables = dict(snapshot.values.get("layouts", {})), dict(snapshot.values.get("tables", {}))
        for task in snapshot.tasks:
            if task.name != "read" or not hasattr(task.state, "values"):
                continue
            for found in (task.state.values, *(one.result for one in task.state.tasks if one.result)):
                layouts.update(found.get("layouts", {}))
                tables.update(found.get("tables", {}))
        return layouts, tables

    async def boxes(self, thread: str) -> dict[int, list[pipeline.Box]]:
        return (await self.snapshot(thread)).values.get("sheets", {})

    async def tidy(self, thread: str) -> None:
        if thread not in self.busy:
            try:
                await self.graph.checkpointer.aprune([thread])
            except (NotImplementedError, psycopg.Error):
                pass

    async def forget(self, thread: str) -> None:
        await self.graph.checkpointer.adelete_thread(thread)

    @staticmethod
    def config(thread: str) -> dict:
        return {"configurable": {"thread_id": thread}, "max_concurrency": pipeline.PARALLEL}

    async def snapshot(self, thread: str):
        return await self.graph.aget_state(self.config(thread))

    async def known(self, thread: str):
        snapshot = await self.snapshot(thread)
        if not snapshot.values:
            raise db.NotFound
        return snapshot

    async def reviewed(self, thread: str, step: str) -> dict:
        snapshot = await self.known(thread)
        if snapshot.next != (f"review_{step}",):
            raise Refused("Цей крок зараз не чекає на перевірку.")
        return snapshot.values

    async def reached(self, thread: str, step: str, ready: bool = True) -> dict:
        snapshot = await self.known(thread)
        at, passed = STEPS.index(step), snapshot.values["passed"]
        if at > passed or (ready and at == passed and snapshot.next != (f"review_{step}",)):
            raise Refused("До цього кроку черга ще не дійшла.")
        return snapshot.values

    async def move(self, thread: str, step: str, target: str, update: dict, services: Services) -> AsyncIterator[dict]:
        update = {**update, "passed": STEPS.index(step), "go": target, "errors": {one: None for one in STEPS[STEPS.index(step):]}}
        await self.graph.aupdate_state(self.config(thread), update, as_node="route")
        async for event in self.run(thread, None, services):
            yield event

    async def run(self, thread: str, given, services: Services) -> AsyncIterator[dict]:
        async for _, event in self.graph.astream(given, self.config(thread), context=services, stream_mode="custom", subgraphs=True):
            yield event

    @contextmanager
    def claimed(self, thread: str):
        if thread in self.busy:
            raise Refused("Документ ще опрацьовується.")
        self.busy.add(thread)
        try:
            yield
        finally:
            self.busy.discard(thread)

    async def checked(self, state: dict, step: str, values: dict) -> dict:
        allowed = {"read": {"sheets"}, "clinic": {"clinics"}, "patient": {"patients", "fields"}, "clinic_match": {"choices"}, "patient_match": {"choices"}}[step]
        if set(values) - allowed:
            raise Refused("Ці дані належать до іншого кроку.")
        try:
            if step == "read":
                return self.checked_text(state, values)
            if step in MATCHES:
                return await self.checked_choices(state, MATCHES[step], values)
            return self.checked_entries(state, values)
        except ValidationError as error:
            raise Refused(f"Некоректні дані: {error.errors()[0]['msg']}") from error

    @staticmethod
    def checked_text(state: dict, values: dict) -> dict:
        if "sheets" not in values:
            return {}
        text = {(sheet.page, sheet.part): sheet.model_dump()["blocks"] for sheet in Sheets.validate_python(values["sheets"])}
        if set(text) - set(state.get("text", {})):
            raise Refused("Таких сторінок у документі немає.")
        return {"text": text}

    @staticmethod
    def checked_entries(state: dict, values: dict) -> dict:
        update = {}
        for key, given in values.items():
            found = [[entry.model_dump() for entry in entries] for entries in Entries.validate_python(given)]
            if len(found) != len(state["documents"]) or not all(found):
                raise Refused("У кожному документі має бути хоча б один запис.")
            if key == "patients":
                for entries, clinics in zip(found, state["clinics"]):
                    keys = {clinic["key"] for clinic in clinics}
                    if any(entry["clinic"] not in keys | {None} for entry in entries):
                        raise Refused("Вибраної клініки немає в документі.")
            update[key] = found
        return update

    @staticmethod
    async def checked_choices(state: dict, owner: str, values: dict) -> dict:
        if "choices" not in values:
            return {}
        given, proposed = Choices.validate_python(values["choices"]), state.get(f"{owner}_choices", [])
        if [len(found) for found in given] != [len(found) for found in proposed]:
            raise Refused("Вибір не відповідає знайденим записам.")
        result = []
        for choices, found in zip(given, proposed):
            result.append([])
            for choice, one in zip(choices, found):
                options = one["options"]
                if isinstance(choice, int) and choice not in [option["id"] for option in options]:
                    try:
                        options = [*options, await asyncio.to_thread(db.option, owner, choice)]
                    except db.NotFound as error:
                        raise Refused("Вибраного запису вже немає в базі.") from error
                result[-1].append({**one, "options": options, "choice": choice})
        return {f"{owner}_choices": result}
