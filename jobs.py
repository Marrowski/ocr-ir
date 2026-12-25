import json
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import psycopg

import db
import engine
import pipeline
import storage
import turns
import workflow
from storage import Upload

ATTEMPTS = 3
KEEP_ENDED = 10 * 60
CORRECTING = 120
SILENT = 60
UNSENT = 10 * 60
LOCKS = 726574
LOST = "Обробка кілька разів переривалася. Спробуйте ще раз."

render_lock = threading.Lock()


def current(upload: str) -> dict:
    with engine.connection() as connection:
        return connection.execute("SELECT * FROM jobs WHERE upload = %s", (upload,)).fetchone() or {}


def note(upload: str, run: str, **values) -> None:
    with engine.connection() as connection:
        connection.execute(f"UPDATE jobs SET {', '.join(f'{name} = %s' for name in values)} WHERE upload = %s AND run = %s", (*values.values(), upload, run))


def claim(upload: str, run: str, **values) -> None:
    columns = {"upload": upload, "run": run, **values}
    with engine.connection() as connection:
        connection.execute("DELETE FROM jobs WHERE upload = %s AND state = 'correcting' AND sent < %s", (upload, time.time() - CORRECTING))
        made = connection.execute(
            f"INSERT INTO jobs ({', '.join(columns)}) VALUES ({', '.join(['%s'] * len(columns))}) ON CONFLICT (upload) DO NOTHING", list(columns.values())
        )
    if not made.rowcount:
        raise workflow.Refused("Документ ще опрацьовується.")


def release(upload: str, run: str) -> None:
    with engine.connection() as connection:
        connection.execute("DELETE FROM jobs WHERE upload = %s AND run = %s", (upload, run))


@contextmanager
def correcting(upload: str, run: str) -> Iterator[None]:
    claim(upload, run, state="correcting", sent=time.time())
    try:
        yield
    finally:
        release(upload, run)


@contextmanager
def held(upload: str, wait: float = 0) -> Iterator[bool]:
    until = time.monotonic() + wait
    with psycopg.connect(db.url(), autocommit=True, connect_timeout=5) as connection:
        while not (free := connection.execute("SELECT pg_try_advisory_lock(%s, hashtext(%s))", (LOCKS, upload)).fetchone()[0]):
            if time.monotonic() >= until:
                break
            time.sleep(0.2)
        yield free


def publish(upload: str, run: str, kind: str, **fields) -> None:
    line = json.dumps({"type": kind, **fields}, ensure_ascii=False) + "\n"
    with engine.connection() as connection, connection.transaction():
        if kind == "end":
            connection.execute("DELETE FROM jobs WHERE upload = %s AND run = %s", (upload, run))
        connection.execute("INSERT INTO events (upload, run, kind, line) VALUES (%s, %s, %s, %s)", (upload, run, kind, line))


def follow(upload: str, run: str) -> Iterator[str]:
    last = 0
    while True:
        over = current(upload).get("run") != run
        with engine.connection() as connection:
            found = connection.execute("SELECT id, kind, line FROM events WHERE run = %s AND id > %s ORDER BY id", (run, last)).fetchall()
        for event in found:
            last = event["id"]
            yield event["line"]
            if event["kind"] == "end":
                return
        if over:
            yield json.dumps({"type": "end", "message": None}) + "\n"
            return
        time.sleep(0.25)


def slow(body: dict) -> bool:
    step = engine.flow().next_step(body["step"], body["action"] == "approve")
    return bool(step and step.slow)


def enqueue(upload: Upload, run: str, body: dict, send) -> None:
    now = time.time()
    claim(
        upload.id, run, state="queued", step=body["step"], timed=body["action"] != "approve", started=now, sent=now,
        tokens=json.dumps(upload.info["tokens"]), times=json.dumps(upload.info["times"]), body=json.dumps(body, ensure_ascii=False),
    )
    try:
        publish(upload.id, run, "step", step=body["step"])
        publish(upload.id, run, "queued")
        send(upload.id, run, slow(body))
    except BaseException:
        release(upload.id, run)
        raise


def perform(upload: str, run: str, repeated: bool = False) -> None:
    with held(upload, 5 if repeated else 0) as free:
        if not free:
            return
        with engine.connection() as connection:
            job = connection.execute(
                "UPDATE jobs SET state = 'running', attempts = attempts + 1, started = %s WHERE upload = %s AND run = %s RETURNING attempts", (time.time(), upload, run)
            ).fetchone()
        if not job:
            return
        publish(upload, run, "started")
        finish(upload, run, LOST if job["attempts"] > ATTEMPTS else work(upload, run, job["attempts"]))


def work(upload: str, run: str, attempt: int) -> str | None:
    try:
        found = Upload(upload)
        job, flow = current(upload), engine.flow()
        body = job["body"]
        flow.adapt(upload)
        layouts, tables = flow.gathered(upload)
        progress = Progress(job, layouts, tables, set(body["redo"]) if body["action"] == "again" else set())
        for event in events_of(flow, found, body, attempt > 1 and job["moved"]):
            progress.take(event)
    except workflow.Refused as error:
        return str(error)
    except psycopg.Error as error:
        return db.problem(error)
    except (db.NotFound, storage.Missing):
        return "Цього документа вже немає."
    except Exception as error:
        return f"Помилка: {error}"
    return None


def events_of(flow: workflow.Workflow, upload: Upload, body: dict, begun: bool) -> Iterator[dict]:
    context, snapshot = context_of(upload), flow.snapshot(upload.id)
    if not snapshot.values:
        return flow.begin(upload.id, upload.info["name"], upload.info["hash"], upload.pages, context)
    if begun or body["action"] == "start":
        return flow.proceed(upload.id, context)
    if body["action"] == "approve":
        return flow.approve(upload.id, body["step"], context, **body["values"])
    return flow.again(upload.id, body["step"], context, body["redo"], **body["values"])


def context_of(upload: Upload) -> pipeline.Context:
    def picture(page: int, box: pipeline.Box) -> np.ndarray:
        with render_lock:
            return np.asarray(upload.render(page, box))[:, :, ::-1].copy()

    return pipeline.Context(picture)


def finish(upload: str, run: str, message: str | None) -> None:
    try:
        job, flow, found = current(upload), engine.flow(), Upload(upload)
        times = job["times"]
        if job["state"] == "running" and job["moved"] and job["timed"]:
            times[job["step"]] = round((time.time() - job["started"]) * 1000)
        try:
            finished = flow.view(upload)["passed"] == len(workflow.STEPS)
        except db.NotFound:
            finished = False
        found.update(tokens=job["tokens"], times=times, finished=finished)
        flow.tidy(upload)
    except psycopg.Error as error:
        message = message or db.problem(error)
    except (storage.Missing, OSError, workflow.Refused) as error:
        message = message or f"Помилка: {error}"
    finally:
        publish(upload, run, "end", message=message)


def stop(upload: str, kill) -> bool:
    job = current(upload)
    if job.get("state") not in ("queued", "running"):
        return True
    for turn in range(50):
        with held(upload) as free:
            if free:
                if current(upload).get("run") == job["run"]:
                    finish(upload, job["run"], None)
                return True
        if turn % 10 == 0:
            kill(job["run"])
        time.sleep(0.2)
    return False


def interrupted() -> Iterator[tuple[str, str, bool]]:
    now = time.time()
    with engine.connection() as connection:
        rows = connection.execute(
            "SELECT upload, run, step, body FROM jobs WHERE state = 'running' AND started < %s AND sent < %s OR state = 'queued' AND sent < %s ORDER BY sent",
            (now - SILENT, now - SILENT, now - UNSENT),
        ).fetchall()
    for row in rows:
        with held(row["upload"]) as free:
            if not free or current(row["upload"]).get("run") != row["run"]:
                continue
            note(row["upload"], row["run"], state="queued", sent=now)
        publish(row["upload"], row["run"], "queued")
        yield row["upload"], row["run"], slow({**row["body"], "step": row["step"]} if row["step"] == row["body"]["step"] else {"step": row["step"], "action": "start"})


def wake(send) -> None:
    for upload, step in turns.ready():
        try:
            enqueue(Upload(upload), uuid.uuid4().hex, {"action": "start", "step": step, "redo": [], "values": {}}, send)
        except workflow.Refused:
            continue
        except storage.Missing:
            turns.leave(upload)


def clean() -> None:
    with engine.connection() as connection:
        connection.execute(
            "DELETE FROM events WHERE run IN (SELECT run FROM events WHERE kind = 'end' AND at < now() - make_interval(secs => %s))", (KEEP_ENDED,)
        )
        connection.execute("DELETE FROM events e WHERE at < now() - interval '1 day' AND NOT EXISTS (SELECT FROM jobs j WHERE j.run = e.run)")
    for upload in storage.everything():
        if upload.expired and not current(upload.id):
            forget(upload)
    known = {upload.id for upload in storage.everything()}
    for upload in turns.ahead():
        if upload not in known:
            turns.leave(upload)


def adapt() -> None:
    for upload in storage.everything():
        if not current(upload.id):
            engine.flow().adapt(upload.id)


def forget(upload: Upload) -> None:
    engine.flow().forget(upload.id)
    turns.leave(upload.id)
    with engine.connection() as connection:
        connection.execute("DELETE FROM events WHERE upload = %s", (upload.id,))
    upload.remove()


class Progress:
    def __init__(self, job: dict, layouts: dict, tables: dict, redo: set[int]):
        self.upload, self.run, self.step, self.moved = job["upload"], job["run"], job["step"], job["moved"]
        self.timed, self.started, self.tokens, self.times = job["timed"], job["started"], job["tokens"], job["times"]
        self.layouts = {place: value for place, value in layouts.items() if place[0] not in redo}
        self.tables = {place: value for place, value in tables.items() if place[0] not in redo}

    def note(self, **values) -> None:
        note(self.upload, self.run, **values)

    def add(self, kind: str, **fields) -> None:
        publish(self.upload, self.run, kind, **fields)

    def take(self, event: dict) -> None:
        kind, page, part = event["type"], event.get("page"), event.get("part")
        if not self.moved:
            self.moved = True
            self.note(moved=True)
        if tokens := event.get("tokens"):
            self.tokens = [a + b for a, b in zip(self.tokens, tokens)]
            self.note(tokens=json.dumps(self.tokens))
            self.add("tokens", total=self.tokens)
        if kind == "sheets":
            self.add("sheets", page=page, count=len(event["value"]))
        elif kind == "layout":
            self.layouts[page, part] = event["value"]
            self.sheet(page, part)
        elif kind == "table":
            self.tables[page, part, event["index"]] = event["value"]
            self.sheet(page, part)
        elif kind == "documents":
            self.add("documents", documents=[document.model_dump() for document in event["value"]])
        elif kind == "step":
            if event["step"] != self.step:
                self.turn(event["step"])
            self.add("step", step=self.step)
        elif kind in ("reading", "sheet_error", "table_error", "split_error", "document", "finding"):
            self.add(kind, **{key: value for key, value in event.items() if key != "type"})

    def turn(self, step: str) -> None:
        now = time.time()
        if self.timed:
            self.times[self.step] = round((now - self.started) * 1000)
        self.step, self.timed, self.started = step, True, now
        self.note(step=step, timed=True, started=now, times=json.dumps(self.times))

    def sheet(self, page: int, part: int) -> None:
        if (page, part) in self.layouts:
            self.add("sheet", page=page, part=part, blocks=pipeline.sheet_blocks(self.layouts[page, part], self.tables, page, part))
