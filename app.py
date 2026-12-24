import asyncio
import io
import json
import os
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import psycopg
import pypdfium2 as pdfium
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from PIL import Image, UnidentifiedImageError
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, StringConstraints, model_validator
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

import db
import pipeline
import storage
import workflow
from storage import Upload

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

HOST, PORT = os.environ.get("HOST", "").strip() or "127.0.0.1", 8765
MAX_UPLOAD = 100 * 1024 * 1024
CLEANING = 10 * 60


class Engine:
    def __init__(self):
        self.pool: AsyncConnectionPool | None = None
        self.flow: workflow.Workflow | None = None
        self.starting = asyncio.Lock()

    async def start(self) -> workflow.Workflow:
        async with self.starting:
            if self.flow:
                return self.flow
            if not db.url():
                self.flow = workflow.Workflow(InMemorySaver(serde=workflow.serializer()))
                return self.flow
            await run_in_threadpool(db.prepare)
            if not self.pool:
                kwargs = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row, "options": "-c search_path=workflow", "connect_timeout": 5}
                self.pool = AsyncConnectionPool(db.url(), min_size=1, max_size=4, open=False, timeout=6, kwargs=kwargs, check=AsyncConnectionPool.check_connection)
                await self.pool.open()
            saver = AsyncPostgresSaver(self.pool, serde=workflow.serializer())
            await saver.setup()
            self.flow = workflow.Workflow(saver)
            return self.flow

    async def close(self) -> None:
        if self.pool:
            await self.pool.close()
        self.pool = self.flow = None


engine = Engine()
render_lock = asyncio.Lock()


async def clean() -> None:
    flow = await engine.start()
    for upload in await run_in_threadpool(storage.everything):
        if upload.expired and upload.id not in jobs and upload.id not in flow.busy:
            await flow.forget(upload.id)
            await run_in_threadpool(upload.remove)


async def keep_clean() -> None:
    while True:
        try:
            await clean()
        except (psycopg.Error, OSError) as error:
            print(f"Старі документи не прибрано: {error}")
        await asyncio.sleep(CLEANING)


@asynccontextmanager
async def lifespan(_):
    try:
        await engine.start()
    except psycopg.Error as error:
        print(f"База даних недоступна: {error}")
    cleaning = asyncio.create_task(keep_clean())
    yield
    cleaning.cancel()
    for job in list(jobs.values()):
        await job.stop()
    await engine.close()


app = FastAPI(title="OCR IR", version="1.1.0", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


async def render(upload: Upload, page: int, box: pipeline.Box = pipeline.WHOLE) -> Image.Image:
    async with render_lock:
        return await run_in_threadpool(upload.render, page, box)


def services(upload: Upload) -> workflow.Services:
    async def picture(page: int, box: pipeline.Box) -> np.ndarray:
        return np.asarray(await render(upload, page, box))[:, :, ::-1].copy()

    return workflow.Services(picture, bool(db.url()))


def line(kind: str, **fields) -> str:
    return json.dumps({"type": kind, **fields}, ensure_ascii=False) + "\n"


class Job:
    def __init__(self, upload: Upload, step: str, events: AsyncIterator[dict], layouts: dict, tables: dict, timed: bool):
        self.upload, self.step, self.events = upload, step, events
        self.layouts, self.tables = layouts, tables
        self.lines: list[str] = []
        self.ended = self.finishing = False
        self.timed = timed
        self.changed = asyncio.Event()
        self.started = time.monotonic()
        self.tokens, self.times = list(upload.info["tokens"]), dict(upload.info["times"])
        self.add(line("step", step=step))
        self.task = asyncio.create_task(self.work())

    def add(self, text: str) -> None:
        self.lines.append(text)
        self.changed.set()
        self.changed = asyncio.Event()

    def count_time(self) -> None:
        if self.timed:
            self.times[self.step] = round((time.monotonic() - self.started) * 1000)
        self.started, self.timed = time.monotonic(), True

    async def work(self) -> None:
        message = None
        try:
            async for event in self.events:
                self.take(event)
        except workflow.Refused as error:
            message = str(error)
        except psycopg.Error as error:
            message = db.problem(error)
        except db.NotFound:
            message = "Цього документа вже немає."
        except Exception as error:
            message = f"Помилка: {error}"
        finally:
            self.finishing = True
            if len(self.lines) > 1:
                self.count_time()
            await self.finish(message)

    async def finish(self, message: str | None) -> None:
        try:
            await self.events.aclose()
            flow = await engine.start()
            finished = (await flow.view(self.upload.id))["passed"] == len(workflow.STEPS)
            await run_in_threadpool(self.upload.update, tokens=self.tokens, times=self.times, finished=finished)
            await flow.tidy(self.upload.id)
        except (psycopg.Error, db.NotFound, OSError) as error:
            message = message or f"Помилка: {error}"
        finally:
            jobs.pop(self.upload.id, None)
            self.ended = True
            self.add(line("end", message=message))

    async def stop(self) -> None:
        if not self.finishing:
            self.task.cancel()
        await asyncio.wait([self.task])

    async def stream(self) -> AsyncIterator[str]:
        at = 0
        while True:
            changed = self.changed
            while at < len(self.lines):
                at += 1
                yield self.lines[at - 1]
            if self.ended:
                return
            await changed.wait()

    def take(self, event: dict) -> None:
        kind, page, part = event["type"], event.get("page"), event.get("part")
        if tokens := event.get("tokens"):
            self.tokens = [a + b for a, b in zip(self.tokens, tokens)]
            self.add(line("tokens", total=self.tokens))
        if kind == "sheets":
            self.add(line("sheets", page=page, count=len(event["value"])))
        elif kind == "layout":
            self.layouts[page, part] = event["value"]
            self.sheet(page, part)
        elif kind == "table":
            self.tables[page, part, event["index"]] = event["value"]
            self.sheet(page, part)
        elif kind == "documents":
            self.add(line("documents", documents=[document.model_dump() for document in event["value"]]))
        elif kind == "step":
            if event["step"] != self.step:
                self.count_time()
                self.step = event["step"]
            self.add(line("step", step=self.step))
        elif kind in ("reading", "sheet_error", "table_error", "split_error", "document", "finding"):
            self.add(line(kind, **{key: value for key, value in event.items() if key != "type"}))

    def sheet(self, page: int, part: int) -> None:
        if (page, part) in self.layouts:
            self.add(line("sheet", page=page, part=part, blocks=pipeline.sheet_blocks(self.layouts[page, part], self.tables, page, part)))


jobs: dict[str, Job] = {}


def streamed(job: Job) -> StreamingResponse:
    return StreamingResponse(job.stream(), media_type="application/x-ndjson")


@app.exception_handler(storage.Missing)
async def missing(*_):
    return Response(json.dumps({"detail": "Цього документа вже немає. Завантажте його ще раз."}), 404, media_type="application/json")


@app.exception_handler(psycopg.Error)
async def no_database(_, error: psycopg.Error):
    return Response(json.dumps({"detail": db.problem(error)}), 503, media_type="application/json")


@app.exception_handler(workflow.Refused)
async def refused(_, error: workflow.Refused):
    return Response(json.dumps({"detail": str(error)}), 409, media_type="application/json")


@app.get("/")
async def index():
    return FileResponse(ROOT / "static" / "index.html")


@app.post("/api/documents")
async def receive(request: Request, name: str = "document"):
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Файл завеликий: максимум 100 МБ.")
    async with render_lock:
        try:
            upload = await run_in_threadpool(Upload.create, name, bytes(data))
        except pdfium.PdfiumError as error:
            raise HTTPException(422, "PDF пошкоджений або захищений паролем.") from error
        except (UnidentifiedImageError, Image.DecompressionBombError) as error:
            raise HTTPException(415, "Непідтримуваний файл. Потрібен PDF або зображення.") from error
    return {"id": upload.id}


async def seen(upload: Upload) -> dict:
    flow = await engine.start()
    try:
        return {"started": True, **await flow.view(upload.id)}
    except db.NotFound:
        return {
            "started": False, "pages": upload.pages, "passed": 0, "statuses": dict.fromkeys(workflow.STEPS, "pending"), "error": None, "documents": [],
            "sheets": [{"page": page, "part": 0, "blocks": None} for page in range(1, upload.pages + 1)],
            **{key: [] for key in ("clinics", "patients", "fields", "clinic_choices", "patient_choices", "records")},
        }


@app.get("/api/documents")
async def list_documents():
    result = []
    for upload in await run_in_threadpool(storage.everything):
        state = await seen(upload)
        step = workflow.STEPS[state["passed"]] if state["passed"] < len(workflow.STEPS) else None
        result.append({"id": upload.id, "name": upload.info["name"], "pages": upload.pages, "touched": upload.touched, "step": step, "status": state["statuses"].get(step, "done")})
    return result


@app.get("/api/documents/{upload_id}")
async def one_document(upload_id: str):
    upload = Upload(upload_id)
    state = await seen(upload)
    if state["records"] and state["passed"] == len(workflow.STEPS):
        state["records"] = await run_in_threadpool(db.refreshed, state["records"])
    job = jobs.get(upload_id)
    return {
        **state, "id": upload.id, "name": upload.info["name"], "tokens": upload.info["tokens"], "times": upload.info["times"],
        "model": pipeline.model_name(), "database": bool(db.url()), "running": job.step if job else None,
    }


@app.get("/api/documents/{upload_id}/events")
async def events(upload_id: str):
    job = jobs.get(upload_id)
    return streamed(job) if job else Response(line("end", message=None), media_type="application/x-ndjson")


class Values(BaseModel):
    step: Literal["read", "clinic", "patient", "clinic_match", "patient_match"]
    sheets: list | None = None
    clinics: list | None = None
    patients: list | None = None
    fields: list | None = None
    choices: list | None = None

    def values(self) -> dict:
        return {key: value for key in ("sheets", "clinics", "patients", "fields", "choices") if (value := getattr(self, key)) is not None}


class Action(Values):
    action: Literal["start", "approve", "again"]
    redo: list[int] = []


@app.post("/api/documents/{upload_id}/run")
async def run(upload_id: str, body: Action):
    upload, flow = Upload(upload_id), await engine.start()
    if not pipeline.base_url():
        raise HTTPException(503, "Не вказано сервер LLM: впишіть LLM_BASE_URL у .env і перезапустіть застосунок.")
    layouts, tables = await flow.gathered(upload_id)
    started = bool((await flow.snapshot(upload_id)).values)
    work, step = services(upload), body.step
    if body.action == "approve":
        events = flow.approve(upload_id, step, work, **body.values())
    elif body.action == "again":
        layouts = {place: value for place, value in layouts.items() if place[0] not in body.redo}
        tables = {place: value for place, value in tables.items() if place[0] not in body.redo}
        events = flow.again(upload_id, step, work, body.redo, **body.values())
    elif started:
        events = flow.proceed(upload_id, work)
    else:
        events = flow.begin(upload_id, upload.info["name"], upload.info["hash"], upload.pages, work)
    if upload_id in jobs:
        raise workflow.Refused("Документ ще опрацьовується.")
    job = jobs[upload_id] = Job(upload, step, events, layouts, tables, body.action != "approve")
    return streamed(job)


@app.post("/api/documents/{upload_id}/correct")
async def correct(upload_id: str, body: Values):
    upload, flow = Upload(upload_id), await engine.start()
    async for _ in flow.correct(upload_id, body.step, services(upload), **body.values()):
        pass
    await flow.tidy(upload_id)
    await run_in_threadpool(upload.update, finished=False)
    return {}


@app.post("/api/documents/{upload_id}/stop")
async def stop(upload_id: str, _: dict):
    if job := jobs.get(upload_id):
        await job.stop()
    return {}


@app.post("/api/documents/{upload_id}/delete")
async def delete(upload_id: str, _: dict):
    upload, flow = Upload(upload_id), await engine.start()
    if job := jobs.get(upload_id):
        await job.stop()
    await flow.forget(upload_id)
    async with render_lock:
        await run_in_threadpool(upload.remove)
    return {}


@app.get("/api/documents/{upload_id}/pages/{page}.jpg")
async def preview(upload_id: str, page: int, part: int = 0):
    upload, flow = Upload(upload_id), await engine.start()
    boxes = (await flow.boxes(upload_id)).get(page, [pipeline.WHOLE])
    if not 1 <= page <= upload.pages or not 0 <= part < len(boxes):
        raise HTTPException(404, "Такої сторінки немає.")
    try:
        out = io.BytesIO()
        (await render(upload, page, boxes[part])).save(out, "JPEG", quality=88)
        return Response(out.getvalue(), media_type="image/jpeg")
    except Exception as error:
        raise HTTPException(422, f"Не вдалося відкрити сторінку: {error}") from error


@app.get("/api/documents/{upload_id}/sheets/{first}-{last}.pdf")
async def separate(upload_id: str, first: int, last: int):
    upload, flow = Upload(upload_id), await engine.start()
    boxes = await flow.boxes(upload_id)
    sheets = [(page, box) for page in range(1, upload.pages + 1) for box in boxes.get(page, [pipeline.WHOLE])]
    if not 1 <= first <= last <= len(sheets):
        raise HTTPException(404, "Таких сторінок немає.")
    async with render_lock:
        return Response(await run_in_threadpool(upload.pdf, sheets[first - 1 : last]), media_type="application/pdf")


@app.get("/api/queue")
async def queue():
    return {"requests": await pipeline.load()}


async def ask_database(function, *args):
    if not db.url():
        raise HTTPException(503, "Базу даних не підключено: впишіть DATABASE_URL у .env і перезапустіть застосунок.")
    try:
        return await run_in_threadpool(function, *args)
    except db.NotFound as error:
        raise HTTPException(404, "Такого запису вже немає. Оновіть сторінку.") from error
    except db.Refused as error:
        raise HTTPException(409, str(error)) from error
    except psycopg.Error as error:
        raise HTTPException(503, db.problem(error)) from error


@app.get("/patients")
async def patients_page():
    return FileResponse(ROOT / "static" / "patients.html")


@app.get("/api/patients")
async def list_patients(q: str = ""):
    return await ask_database(db.patients, q)


@app.get("/api/patients/{number}")
async def one_patient(number: int):
    return await ask_database(db.patient, number)


@app.get("/api/records/waiting")
async def waiting():
    return await ask_database(db.waiting)


@app.get("/api/records/{record}")
async def record_content(record: int):
    return await ask_database(db.content, record)


class Choice(BaseModel):
    patient: int | None


@app.post("/api/records/{record}/patient")
async def choose_patient(record: int, body: Choice):
    return await ask_database(db.choose, record, body.patient)


def administrator(given: Annotated[HTTPBasicCredentials | None, Depends(HTTPBasic(auto_error=False))]) -> None:
    password = os.environ.get("ADMIN_PASSWORD", "").strip()
    if password and not (given and secrets.compare_digest(given.password.encode(), password.encode())):
        raise HTTPException(401, "Потрібен пароль адміністратора.", {"WWW-Authenticate": 'Basic realm="OCR IR", charset="UTF-8"'})


class FieldData(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    hint: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] = ""
    owner: Literal["document", "clinic", "patient"]
    type: Literal["varchar", "integer", "decimal", "date", "phone", "email"] = "varchar"
    role: Literal["", "identify", "newest"] = ""
    multiple: bool = False
    active: bool = True

    @model_validator(mode="after")
    def drop_what_does_not_apply(self):
        fits = ("newest" if self.type == "date" else "") if self.owner == "document" else "identify"
        self.role = self.role if self.role == fits else ""
        self.multiple = self.multiple and self.owner != "document" and self.type != "date"
        return self


@app.get("/admin", dependencies=[Depends(administrator)])
async def admin_page():
    return FileResponse(ROOT / "static" / "admin.html")


@app.get("/api/fields")
async def list_fields():
    return await ask_database(db.fields)


@app.post("/api/fields", dependencies=[Depends(administrator)])
async def create_field(body: FieldData):
    await ask_database(lambda: db.save_field(None, **body.model_dump()))
    return await ask_database(db.fields)


@app.post("/api/fields/{number}", dependencies=[Depends(administrator)])
async def change_field(number: int, body: FieldData):
    await ask_database(lambda: db.save_field(number, **body.model_dump()))
    return await ask_database(db.fields)


@app.post("/api/fields/{number}/delete", dependencies=[Depends(administrator)])
async def delete_field(number: int, _: dict):
    await ask_database(db.delete_field, number)
    return await ask_database(db.fields)


if __name__ == "__main__":
    import uvicorn

    print(f"Відкрийте http://localhost:{PORT}")
    uvicorn.run(app, host=HOST, port=PORT, loop="asyncio:SelectorEventLoop", timeout_graceful_shutdown=3)
