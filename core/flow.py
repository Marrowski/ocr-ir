from collections.abc import Callable, Iterator, Sequence
from typing import Any

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import ValidationError

from core.errors import Failed, NotFound, Outdated, Refused
from core.step import Step


class Flow:
    def __init__(self, steps: Sequence[Step], state: type, context: type, checkpointer, concurrency: int | None = None):
        self.steps, self.concurrency = {step.name: step for step in steps}, concurrency
        self.order = list(self.steps)
        self.graph = self.build(state, context).compile(checkpointer=checkpointer)

    def build(self, state: type, context: type) -> StateGraph:
        builder = StateGraph(state, context_schema=context)
        builder.add_node("route", lambda state: {})
        targets = [END]
        for step in self.steps.values():
            if step.graph:
                builder.add_node(step.entry, step.graph)
                builder.add_edge(step.entry, step.node)
            builder.add_node(step.node, self.work(step))
            builder.add_node(step.review_node, self.review(step))
            builder.add_edge(step.node, step.review_node)
            builder.add_edge(step.review_node, "route")
            targets += [step.entry, step.review_node]
            if step.in_turn:
                builder.add_node(step.wait_node, self.turn(step))
                builder.add_edge(step.wait_node, "route")
                targets.append(step.wait_node)
            if step.commit_node:
                builder.add_node(step.commit_node, self.commit(step))
                builder.add_edge(step.commit_node, "route")
                targets.append(step.commit_node)
        builder.add_edge(START, "route")
        builder.add_conditional_edges("route", lambda state: state["go"], targets)
        return builder

    def work(self, step: Step) -> Callable[[dict], dict]:
        def node(state):
            write = get_stream_writer()
            if not step.graph:
                write({"type": "step", "step": step.name})
            return self.attempt(step, lambda: step.run(state, write))

        return node

    def turn(self, step: Step) -> Callable[[dict], dict]:
        def node(state):
            get_stream_writer()({"type": "turn"})
            if step.may_start(state):
                return {"go": step.entry}
            interrupt({"step": step.name, "waiting": True})
            return {"go": step.wait_node}

        return node

    def review(self, step: Step) -> Callable[[dict], dict]:
        def node(state):
            error = state.get("errors", {}).get(step.name)
            update = {}
            if error or not step.nothing_to_review(state):
                update = interrupt({"step": step.name, "error": error})["update"]
            return {**update, **({"go": step.commit_node} if step.commit_node else self.passed(step))}

        return node

    def commit(self, step: Step) -> Callable[[dict], dict]:
        def node(state):
            get_stream_writer()({"type": "step", "step": step.name})
            try:
                result = self.attempt(step, lambda: step.commit(state))
            except Outdated as error:
                earlier = self.steps[error.step]
                return {**error.kept, "passed": self.order.index(earlier.name), "go": earlier.review_node, "notes": {earlier.name: str(error)}}
            return {**result, **({"go": step.review_node} if result["errors"][step.name] else self.passed(step))}

        return node

    def passed(self, step: Step) -> dict:
        number = self.order.index(step.name) + 1
        return {"passed": number, "notes": {step.name: None}, "go": self.steps[self.order[number]].first_node if number < len(self.order) else END}

    @staticmethod
    def attempt(step: Step, action: Callable[[], dict]) -> dict:
        try:
            return {**action(), "errors": {step.name: None}}
        except Failed as error:
            return {**error.kept, "errors": {step.name: str(error)}}
        except step.failures as error:
            return {"errors": {step.name: step.problem(error)}}

    def start(self, thread: str, state: dict, context) -> Iterator[dict]:
        if self.snapshot(thread).values:
            raise Refused("Цей документ уже в роботі.")
        yield from self.stream(thread, {**state, "passed": 0, "go": self.steps[self.order[0]].first_node}, context)

    def approve(self, thread: str, name: str, context, **values) -> Iterator[dict]:
        step, snapshot = self.steps[name], self.known(thread)
        if snapshot.next != (step.review_node,):
            raise Refused("Цей крок зараз не чекає на перевірку.")
        state = snapshot.values
        if state.get("errors", {}).get(name):
            raise Refused("Цей крок завершився помилкою. Повторіть його.")
        update = self.checked(step, state, values)
        step.confirm({**state, **update})
        yield from self.stream(thread, Command(resume={"update": update}), context)

    def correct(self, thread: str, name: str, context, **values) -> Iterator[dict]:
        step = self.steps[name]
        update = self.checked(step, self.reached(thread, step), values)
        yield from self.move(thread, step, step.review_node, update, context)

    def again(self, thread: str, name: str, context, options: dict | None = None, **values) -> Iterator[dict]:
        step = self.steps[name]
        state = self.reached(thread, step, ready=False)
        update = step.restart(state, self.checked(step, state, values), **(options or {}))
        yield from self.move(thread, step, step.first_node, update, context)

    def proceed(self, thread: str, context) -> Iterator[dict]:
        snapshot = self.known(thread)
        passed = snapshot.values["passed"]
        if snapshot.next or passed == len(self.order):
            yield from self.stream(thread, None, context)
        else:
            step = self.steps[self.order[passed]]
            yield from self.move(thread, step, step.first_node, {}, context)

    def progress(self, snapshot, working: bool = False) -> dict[str, Any]:
        passed, errors = snapshot.values["passed"], snapshot.values.get("errors", {})
        current = self.steps[self.order[passed]] if passed < len(self.order) else None
        reviewing = bool(current) and snapshot.next == (current.review_node,)
        statuses = {name: "done" if n < passed else "pending" for n, name in enumerate(self.order)}
        if current and (working or reviewing):
            statuses[current.name] = "work" if working else "error" if errors.get(current.name) else "review"
        elif current and snapshot.next == (current.wait_node,):
            statuses[current.name] = "waiting"
        error, note = (found.get(current.name) if reviewing else None for found in (errors, snapshot.values.get("notes", {})))
        return {"passed": passed, "statuses": statuses, "error": error, "note": note}

    def next_step(self, name: str, approved: bool) -> Step | None:
        number = self.order.index(name) + approved
        return self.steps[self.order[number]] if number < len(self.order) else None

    @staticmethod
    def checked(step: Step, state: dict, values: dict) -> dict:
        if set(values) - step.accepts:
            raise Refused("Ці дані належать до іншого кроку.")
        try:
            return step.check(state, values)
        except ValidationError as error:
            raise Refused(f"Некоректні дані: {error.errors()[0]['msg']}") from error

    def reached(self, thread: str, step: Step, ready: bool = True) -> dict:
        snapshot = self.known(thread)
        at, passed = self.order.index(step.name), snapshot.values["passed"]
        if at > passed or (ready and at == passed and snapshot.next != (step.review_node,)):
            raise Refused("До цього кроку черга ще не дійшла.")
        return snapshot.values

    def move(self, thread: str, step: Step, target: str, update: dict, context) -> Iterator[dict]:
        at = self.order.index(step.name)
        update = {**update, "passed": at, "go": target, "errors": dict.fromkeys(self.order[at:]), "notes": dict.fromkeys(self.order[at:])}
        self.graph.update_state(self.config(thread), update, as_node="route")
        yield from self.stream(thread, None, context)

    def stream(self, thread: str, given, context) -> Iterator[dict]:
        for _, event in self.graph.stream(given, self.config(thread), context=context, stream_mode="custom", subgraphs=True):
            yield event

    def config(self, thread: str) -> dict:
        return {"configurable": {"thread_id": thread}, **({"max_concurrency": self.concurrency} if self.concurrency else {})}

    def snapshot(self, thread: str):
        return self.graph.get_state(self.config(thread))

    def known(self, thread: str):
        snapshot = self.snapshot(thread)
        if not snapshot.values:
            raise NotFound
        return snapshot

    def forget(self, thread: str) -> None:
        self.graph.checkpointer.delete_thread(thread)
