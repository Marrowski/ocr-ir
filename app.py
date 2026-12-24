import io
import json
import os
import secrets
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import psycopg
import pypdfium2 as pdfium
import redis
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.staticfiles import StaticFiles
from kombu.exceptions import OperationalError
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, StringConstraints, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

import db
import engine
import jobs
import pipeline
import storage
import tasks
import workflow
from storage import Upload

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

HOST, PORT = os.environ.get("HOST", "").strip() or "127.0.0.1", 8765
MAX_UPLOAD = 100 * 1024 * 1024


@asynccontextmanager
async def lifespan(_):
    try:
        engine.flow()
    except (psycopg.Error, workflow.Refused) as error:
        print(f"База даних недоступна: {error}")
    yield
    engine.close()


app = FastAPI(title="OCR IR", version="1.2.0", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


def streamed(lines: Iterator[str]) -> StreamingResponse:
    return StreamingResponse(lines, media_type="application/x-ndjson")


@app.exception_handler(storage.Missing)
async def missing(*_):
    return Response(json.dumps({"detail": "Цього документа вже немає. Завантажте його ще раз."}), 404, media_type="application/json")


@app.exception_handler(psycopg.Error)
async def no_database(_, error: psycopg.Error):
    return Response(json.dumps({"detail": db.problem(error)}), 503, media_type="application/json")


@app.exception_handler(workflow.Refused)
async def refused(_, error: workflow.Refused):
    return Response(json.dumps({"detail": str(error)}), 409, media_type="application/json")


@app.exception_handler(redis.RedisError)
@app.exception_handler(OperationalError)
async def no_queue(*_):
    return Response(json.dumps({"detail": "Черга задач недоступна: Redis не відповідає."}), 503, media_type="application/json")


@app.get("/")
def index():
    return FileResponse(ROOT / "static" / "index.html")


async def uploaded(request: Request) -> bytes:
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Файл завеликий: максимум 100 МБ.")
    return bytes(data)


@app.post("/api/documents")
def receive(data: Annotated[bytes, Depends(uploaded)], name: str = "document"):
    with jobs.render_lock:
        try:
            upload = Upload.create(name, data)
        except pdfium.PdfiumError as error:
            raise HTTPException(422, "PDF пошкоджений або захищений паролем.") from error
        except (UnidentifiedImageError, Image.DecompressionBombError) as error:
            raise HTTPException(415, "Непідтримуваний файл. Потрібен PDF або зображення.") from error
    return {"id": upload.id}


def seen(upload: Upload, job: dict) -> dict:
    working = job.get("state") in ("queued", "running")
    try:
        return {"started": True, **engine.flow().view(upload.id, working)}
    except db.NotFound:
        return {
            "started": False, "pages": upload.pages, "passed": 0, "statuses": {**dict.fromkeys(workflow.STEPS, "pending"), "read": "work" if working else "pending"}, "error": None, "documents": [],
            "sheets": [{"page": page, "part": 0, "blocks": None} for page in range(1, upload.pages + 1)],
            **{key: [] for key in ("clinics", "patients", "fields", "clinic_choices", "patient_choices", "records")},
        }


@app.get("/api/documents")
def list_documents():
    result = []
    for upload in storage.everything():
        state = seen(upload, jobs.current(upload.id))
        step = workflow.STEPS[state["passed"]] if state["passed"] < len(workflow.STEPS) else None
        result.append({"id": upload.id, "name": upload.info["name"], "pages": upload.pages, "touched": upload.touched, "step": step, "status": state["statuses"].get(step, "done")})
    return result


@app.get("/api/documents/{upload_id}")
def one_document(upload_id: str):
    upload = Upload(upload_id)
    job = jobs.current(upload_id)
    state = seen(upload, job)
    if state["records"] and state["passed"] == len(workflow.STEPS):
        state["records"] = db.refreshed(state["records"])
    working = job.get("state") in ("queued", "running")
    return {
        **state, "id": upload.id, "name": upload.info["name"], "tokens": upload.info["tokens"], "times": upload.info["times"],
        "model": pipeline.model_name(), "running": job["step"] if working else None, "queued": job.get("state") == "queued",
    }


@app.get("/api/documents/{upload_id}/events")
def events(upload_id: str):
    return streamed(jobs.follow(upload_id, jobs.current(upload_id).get("run", "")))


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
def run(upload_id: str, body: Action):
    upload, number = Upload(upload_id), uuid.uuid4().hex
    if not pipeline.base_url():
        raise HTTPException(503, "Не вказано сервер LLM: впишіть LLM_BASE_URL у .env і перезапустіть застосунок.")
    engine.flow()
    jobs.enqueue(upload, number, {"action": body.action, "step": body.step, "redo": body.redo, "values": body.values()}, tasks.send)
    return streamed(jobs.follow(upload_id, number))


@app.post("/api/documents/{upload_id}/correct")
def correct(upload_id: str, body: Values):
    upload, flow = Upload(upload_id), engine.flow()
    with jobs.correcting(upload_id, uuid.uuid4().hex):
        for _ in flow.correct(upload_id, body.step, jobs.context_of(upload), **body.values()):
            pass
        flow.tidy(upload_id)
        upload.update(finished=False)
    return {}


def stopped(upload_id: str) -> None:
    if not jobs.stop(upload_id, tasks.kill):
        raise HTTPException(503, "Обробник не відповідає. Спробуйте ще раз за хвилину.")


@app.post("/api/documents/{upload_id}/stop")
def stop(upload_id: str, _: dict):
    stopped(upload_id)
    return {}


@app.post("/api/documents/{upload_id}/delete")
def delete(upload_id: str, _: dict):
    upload = Upload(upload_id)
    stopped(upload_id)
    with jobs.correcting(upload_id, uuid.uuid4().hex), jobs.render_lock:
        engine.flow().forget(upload_id)
        upload.remove()
    return {}


@app.get("/api/documents/{upload_id}/pages/{page}.jpg")
def preview(upload_id: str, page: int, part: int = 0):
    upload, flow = Upload(upload_id), engine.flow()
    boxes = flow.boxes(upload_id).get(page, [pipeline.WHOLE])
    if not 1 <= page <= upload.pages or not 0 <= part < len(boxes):
        raise HTTPException(404, "Такої сторінки немає.")
    try:
        out = io.BytesIO()
        with jobs.render_lock:
            image = upload.render(page, boxes[part])
        image.save(out, "JPEG", quality=88)
        return Response(out.getvalue(), media_type="image/jpeg")
    except Exception as error:
        raise HTTPException(422, f"Не вдалося відкрити сторінку: {error}") from error


@app.get("/api/documents/{upload_id}/sheets/{first}-{last}.pdf")
def separate(upload_id: str, first: int, last: int):
    upload, flow = Upload(upload_id), engine.flow()
    boxes = flow.boxes(upload_id)
    sheets = [(page, box) for page in range(1, upload.pages + 1) for box in boxes.get(page, [pipeline.WHOLE])]
    if not 1 <= first <= last <= len(sheets):
        raise HTTPException(404, "Таких сторінок немає.")
    with jobs.render_lock:
        return Response(upload.pdf(sheets[first - 1 : last]), media_type="application/pdf")


@app.get("/api/queue")
def queue():
    return {"requests": pipeline.load()}


def ask_database(function, *args):
    if not db.url():
        raise HTTPException(503, "Базу даних не підключено: впишіть DATABASE_URL у .env і перезапустіть застосунок.")
    try:
        return function(*args)
    except db.NotFound as error:
        raise HTTPException(404, "Такого запису вже немає. Оновіть сторінку.") from error
    except db.Refused as error:
        raise HTTPException(409, str(error)) from error
    except psycopg.Error as error:
        raise HTTPException(503, db.problem(error)) from error


@app.get("/patients")
def patients_page():
    return FileResponse(ROOT / "static" / "patients.html")


@app.get("/api/patients")
def list_patients(q: str = ""):
    return ask_database(db.patients, q)


@app.get("/api/patients/{number}")
def one_patient(number: int):
    return ask_database(db.patient, number)


@app.get("/api/records/waiting")
def waiting():
    return ask_database(db.waiting)


@app.get("/api/records/{record}")
def record_content(record: int):
    return ask_database(db.content, record)


class Choice(BaseModel):
    patient: int | None


@app.post("/api/records/{record}/patient")
def choose_patient(record: int, body: Choice):
    return ask_database(db.choose, record, body.patient)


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
def admin_page():
    return FileResponse(ROOT / "static" / "admin.html")


@app.get("/api/fields")
def list_fields():
    return ask_database(db.fields)


@app.post("/api/fields", dependencies=[Depends(administrator)])
def create_field(body: FieldData):
    ask_database(lambda: db.save_field(None, **body.model_dump()))
    return ask_database(db.fields)


@app.post("/api/fields/{number}", dependencies=[Depends(administrator)])
def change_field(number: int, body: FieldData):
    ask_database(lambda: db.save_field(number, **body.model_dump()))
    return ask_database(db.fields)


@app.post("/api/fields/{number}/delete", dependencies=[Depends(administrator)])
def delete_field(number: int, _: dict):
    ask_database(db.delete_field, number)
    return ask_database(db.fields)


if __name__ == "__main__":
    import uvicorn

    print(f"Відкрийте http://localhost:{PORT}")
    uvicorn.run(app, host=HOST, port=PORT, timeout_graceful_shutdown=3)
