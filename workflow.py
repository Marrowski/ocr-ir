from collections.abc import Iterator
from typing import Any

import psycopg
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END

import pipeline
import steps
import turns
from core import Flow, Refused

__all__ = ["ACCEPTED", "RESULTS", "STEPS", "Refused", "Workflow", "serializer"]

STEPS = tuple(step.name for step in steps.ALL)
ACCEPTED = tuple(sorted({key for step in steps.ALL for key in step.accepts}))
RESULTS = ("clinics", "patients", "fields", "specimens", "groups", "group_list", "clinic_choices", "patient_choices", "records", "saved")


def serializer() -> JsonPlusSerializer:
    kept = (pipeline.PageLayout, pipeline.TextBlock, pipeline.TableBlock, pipeline.Grid, pipeline.DocumentRange)
    return JsonPlusSerializer(allowed_msgpack_modules=[(one.__module__, one.__name__) for one in kept])


class Workflow(Flow):
    def __init__(self, checkpointer):
        super().__init__(steps.ALL, steps.State, pipeline.Context, checkpointer, pipeline.THREADS)

    def begin(self, thread: str, name: str, file_hash: str, pages: int, context: pipeline.Context) -> Iterator[dict]:
        sheets = {} if pipeline.SPLIT_FILES else {page: [pipeline.WHOLE] for page in range(1, pages + 1)}
        yield from self.start(thread, {"name": name, "hash": file_hash, "pages": pages, "sheets": sheets}, context)

    def again(self, thread: str, name: str, context: pipeline.Context, redo: list[int] = [], **values) -> Iterator[dict]:
        options = {}
        if name == "read":
            layouts, tables = self.gathered(thread)
            options = {"redo": redo, "layouts": layouts, "tables": tables}
        yield from super().again(thread, name, context, options, **values)

    def move(self, thread: str, step, target: str, update: dict, context) -> Iterator[dict]:
        if not step.in_turn:
            turns.leave(thread)
        yield from super().move(thread, step, target, update, context)

    def adapt(self, thread: str) -> None:
        snapshot, step = self.snapshot(thread), self.steps["group"]
        at, state = self.order.index(step.name), snapshot.values
        if not state or "group_list" in state or state["passed"] < at or {step.wait_node, step.node, step.review_node} & set(snapshot.next):
            return
        finished = state["passed"] == len(self.order) - 1 and not snapshot.next
        update = {"passed": len(self.order), "go": END, "groups": [[] for _ in state["documents"]], "group_list": []} if finished else {"passed": at, "go": step.node}
        self.graph.update_state(self.config(thread), update, as_node="route")

    def view(self, thread: str, working: bool = False) -> dict[str, Any]:
        snapshot = self.known(thread)
        state = snapshot.values
        text = state.get("text", {})
        if not text or not state.get("documents"):
            layouts, tables = self.gathered(thread)
            text = {place: steps.joined(text.get(place), pipeline.sheet_blocks(layout, tables, *place)) for place, layout in layouts.items()}
        return {
            "name": state["name"], "pages": state["pages"], **self.progress(snapshot, working),
            "documents": [document.model_dump() for document in state.get("documents", [])],
            "sheets": [{"page": page, "part": part, "blocks": text.get((page, part))} for page in sorted(state["sheets"]) for part in range(len(state["sheets"][page]))],
            **{key: state.get(key, []) for key in RESULTS},
        }

    def gathered(self, thread: str) -> tuple[dict, dict]:
        snapshot = self.graph.get_state(self.config(thread), subgraphs=True)
        layouts, tables = dict(snapshot.values.get("layouts", {})), dict(snapshot.values.get("tables", {}))
        for task in snapshot.tasks:
            if task.name != "read" or not hasattr(task.state, "values"):
                continue
            for found in (task.state.values, *(one.result for one in task.state.tasks if one.result)):
                layouts.update(found.get("layouts", {}))
                tables.update(found.get("tables", {}))
        return layouts, tables

    def boxes(self, thread: str) -> dict[int, list[pipeline.Box]]:
        return self.snapshot(thread).values.get("sheets", {})

    def tidy(self, thread: str) -> None:
        try:
            self.graph.checkpointer.prune([thread])
        except (NotImplementedError, psycopg.Error):
            pass
