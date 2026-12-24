import json
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import psycopg
import redis

import db
import engine
import pipeline
import storage
import workflow
from storage import Upload

ALIVE = 30
ATTEMPTS = 3
KEEP_EVENTS = 24 * 60 * 60
KEEP_ENDED = 10 * 60
CORRECTING = 120
LOST = "Обробка кілька разів переривалася. Спробуйте ще раз."

CLAIM = """
if redis.call('EXISTS', KEYS[1]) == 1 then return 0 end
redis.call('HSET', KEYS[1], unpack(ARGV))
return 1
"""
RELEASE = """
if redis.call('HGET', KEYS[1], 'run') == ARGV[1] then return redis.call('DEL', KEYS[1]) end
return 0
"""

_store: redis.Redis | None = None
render_lock = threading.Lock()


def redis_url() -> str:
    return os.environ.get("REDIS_URL", "").strip() or "redis://127.0.0.1:6379/0"


def store() -> redis.Redis:
    global _store
    if _store is None:
        _store = redis.Redis.from_url(redis_url(), decode_responses=True, socket_connect_timeout=5, health_check_interval=30)
    return _store


def job_key(upload: str) -> str:
    return f"job:{upload}"


def alive_key(upload: str) -> str:
    return f"alive:{upload}"


def events_key(run: str) -> str:
    return f"events:{run}"


def current(upload: str) -> dict[str, str]:
    return store().hgetall(job_key(upload))


def claim(upload: str, run: str, **values) -> None:
    pairs = [part for pair in {"run": run, **values}.items() for part in pair]
    if not store().eval(CLAIM, 1, job_key(upload), *pairs):
        raise workflow.Refused("Документ ще опрацьовується.")


def release(upload: str, run: str) -> None:
    store().eval(RELEASE, 1, job_key(upload), run)


@contextmanager
def correcting(upload: str, run: str) -> Iterator[None]:
    claim(upload, run, state="correcting")
    try:
        store().expire(job_key(upload), CORRECTING)
        yield
    finally:
        release(upload, run)


def publish(run: str, kind: str, **fields) -> None:
    line = json.dumps({"type": kind, **fields}, ensure_ascii=False) + "\n"
    store().pipeline().xadd(events_key(run), {"line": line}).expire(events_key(run), KEEP_ENDED if kind == "end" else KEEP_EVENTS).execute()


def follow(upload: str, run: str) -> Iterator[str]:
    last, over = "0", False
    while True:
        found = store().xread({events_key(run): last}, count=200, block=None if over else 2000)
        for _, entries in found or []:
            for last, entry in entries:
                yield entry["line"]
                if json.loads(entry["line"])["type"] == "end":
                    return
        if not found:
            if over:
                yield json.dumps({"type": "end", "message": None}) + "\n"
                return
            over = store().hget(job_key(upload), "run") != run


def enqueue(upload: Upload, run: str, body: dict, send) -> None:
    claim(
        upload.id, run, state="queued", step=body["step"], timed=int(body["action"] != "approve"), moved=0, attempts=0, started=time.time(),
        tokens=json.dumps(upload.info["tokens"]), times=json.dumps(upload.info["times"]), body=json.dumps(body, ensure_ascii=False),
    )
    try:
        publish(run, "step", step=body["step"])
        publish(run, "queued")
        send(upload.id, run)
    except BaseException:
        release(upload.id, run)
        raise


@contextmanager
def heartbeat(upload: str) -> Iterator[None]:
    over = threading.Event()

    def beat() -> None:
        while not over.wait(ALIVE / 4):
            try:
                store().expire(alive_key(upload), ALIVE)
            except redis.RedisError:
                continue

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        over.set()
        thread.join()


def perform(upload: str, run: str) -> None:
    if not store().set(alive_key(upload), run, nx=True, ex=ALIVE):
        return
    job = current(upload)
    if job.get("run") != run:
        store().delete(alive_key(upload))
        return
    with heartbeat(upload):
        attempt = store().hincrby(job_key(upload), "attempts", 1)
        store().hset(job_key(upload), mapping={"state": "running", "started": time.time()})
        publish(run, "started")
        finish(upload, run, LOST if attempt > ATTEMPTS else work(upload, run, attempt))


def work(upload: str, run: str, attempt: int) -> str | None:
    try:
        found = Upload(upload)
        body, flow = json.loads(current(upload)["body"]), engine.flow()
        layouts, tables = flow.gathered(upload)
        progress = Progress(upload, run, layouts, tables, set(body["redo"]) if body["action"] == "again" else set())
        for event in events_of(flow, found, body, attempt):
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


def events_of(flow: workflow.Workflow, upload: Upload, body: dict, attempt: int) -> Iterator[dict]:
    context, started = context_of(upload), bool(flow.snapshot(upload.id).values)
    if not started:
        return flow.begin(upload.id, upload.info["name"], upload.info["hash"], upload.pages, context)
    if attempt > 1 or body["action"] == "start":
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
        times = json.loads(job["times"])
        if job["state"] == "running" and int(job["moved"]) and int(job["timed"]):
            times[job["step"]] = round((time.time() - float(job["started"])) * 1000)
        try:
            finished = flow.view(upload)["passed"] == len(workflow.STEPS)
        except db.NotFound:
            finished = False
        found.update(tokens=json.loads(job["tokens"]), times=times, finished=finished)
        flow.tidy(upload)
    except psycopg.Error as error:
        message = message or db.problem(error)
    except (storage.Missing, OSError, workflow.Refused) as error:
        message = message or f"Помилка: {error}"
    finally:
        release(upload, run)
        store().delete(alive_key(upload))
        publish(run, "end", message=message)


def stop(upload: str, kill) -> bool:
    job = current(upload)
    if job.get("state") not in ("queued", "running"):
        return True
    run = job["run"]
    if store().set(alive_key(upload), "stop", nx=True, ex=ALIVE):
        if current(upload).get("run") == run:
            finish(upload, run, None)
        else:
            store().delete(alive_key(upload))
        return True
    kill(run)
    for _ in range(50):
        if current(upload).get("run") != run:
            return True
        if store().get(f"killed:{run}"):
            time.sleep(0.2)
            finish(upload, run, None)
            return True
        time.sleep(0.2)
    return False


def killed(run: str) -> None:
    store().set(f"killed:{run}", 1, ex=60)


def interrupted() -> Iterator[tuple[str, str]]:
    for key in store().scan_iter("job:*"):
        upload = key.removeprefix("job:")
        job = current(upload)
        if job.get("state") == "running" and not store().exists(alive_key(upload)):
            store().hset(key, "state", "queued")
            publish(job["run"], "queued")
            yield upload, job["run"]


def clean() -> None:
    for upload in storage.everything():
        if upload.expired and not store().exists(job_key(upload.id)):
            engine.flow().forget(upload.id)
            upload.remove()


class Progress:
    def __init__(self, upload: str, run: str, layouts: dict, tables: dict, redo: set[int]):
        job = current(upload)
        self.upload, self.run, self.step = upload, run, job["step"]
        self.timed, self.started = bool(int(job["timed"])), float(job["started"])
        self.tokens, self.times = json.loads(job["tokens"]), json.loads(job["times"])
        self.layouts = {place: value for place, value in layouts.items() if place[0] not in redo}
        self.tables = {place: value for place, value in tables.items() if place[0] not in redo}

    def note(self, **values) -> None:
        store().hset(job_key(self.upload), mapping=values)

    def add(self, kind: str, **fields) -> None:
        publish(self.run, kind, **fields)

    def take(self, event: dict) -> None:
        kind, page, part = event["type"], event.get("page"), event.get("part")
        self.note(moved=1)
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
        self.note(step=step, timed=1, started=now, times=json.dumps(self.times))

    def sheet(self, page: int, part: int) -> None:
        if (page, part) in self.layouts:
            self.add("sheet", page=page, part=part, blocks=pipeline.sheet_blocks(self.layouts[page, part], self.tables, page, part))
