import asyncio
import hashlib
import io
import json
import math
import os
import secrets
import uuid
from collections import OrderedDict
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
from PIL import Image, ImageOps, ImageSequence, UnidentifiedImageError
from pydantic import BaseModel, Field, StringConstraints, model_validator
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

import db
import pipeline
from matching import is_name

ROOT = Path(__file__).parent
load_dotenv(ROOT / ".env")

HOST, PORT = "127.0.0.1", 8765

MAX_EDGE = 2576
MAX_PIXELS = 4096 * 32 * 32
MAX_PDF_SCALE = 300 / 72

MAX_UPLOAD = 100 * 1024 * 1024
MAX_DOCUMENTS = 5


class Upload:
    def __init__(self, name: str, data: bytes):
        self.name = name
        self.data = data
        self.hash = hashlib.sha256(data).hexdigest()
        self.boxes: dict[int, list[pipeline.Box]] = {}
        self.layouts: dict[pipeline.Sheet, pipeline.PageLayout] = {}
        self.tables: dict[tuple[int, int, int], pipeline.Grid] = {}
        self.is_pdf = b"%PDF-" in data[:1024]
        if self.is_pdf:
            with pdfium.PdfDocument(data) as pdf:
                self.pages = len(pdf)
        else:
            with Image.open(io.BytesIO(data)) as image:
                self.pages = getattr(image, "n_frames", 1)

    def sheets(self) -> list[pipeline.Sheet]:
        return [(page, part) for page in range(1, self.pages + 1) for part in range(len(self.boxes.get(page, [None])))]

    def box(self, page: int, part: int) -> pipeline.Box:
        return self.boxes.get(page, [pipeline.WHOLE])[part]

    def render(self, page: int, box: pipeline.Box = pipeline.WHOLE) -> Image.Image:
        x1, y1, x2, y2 = (side / 1000 for side in box)
        if self.is_pdf:
            with pdfium.PdfDocument(self.data) as pdf:
                sheet = pdf[page - 1]
                width, height = sheet.get_size()
                scale = min(MAX_PDF_SCALE, fit_scale(width * (x2 - x1), height * (y2 - y1)))
                crop = (width * x1, height * (1 - y2), width * (1 - x2), height * y1)
                image = sheet.render(scale=scale, crop=crop).to_pil().convert("RGB")
        else:
            with Image.open(io.BytesIO(self.data)) as source:
                frame = ImageSequence.Iterator(source)[page - 1]
                image = flatten(ImageOps.exif_transpose(frame))
            width, height = image.size
            image = image.crop((int(width * x1), int(height * y1), math.ceil(width * x2), math.ceil(height * y2)))
            scale = min(1.0, fit_scale(*image.size))
            if scale < 1:
                size = [max(1, int(side * scale)) for side in image.size]
                image = image.resize(size, Image.Resampling.LANCZOS)
        return image

    def pdf(self, first: int, last: int) -> bytes:
        chosen = self.sheets()[first - 1 : last]
        out = io.BytesIO()
        if self.is_pdf and all(len(self.boxes.get(page, [None])) == 1 for page, _ in chosen):
            with pdfium.PdfDocument(self.data) as source, pdfium.PdfDocument.new() as target:
                target.import_pages(source, [page - 1 for page, _ in chosen])
                target.save(out)
        else:
            images = [self.render(page, self.box(page, part)) for page, part in chosen]
            images[0].save(out, "PDF", save_all=True, append_images=images[1:], resolution=200)
        return out.getvalue()

    def blocks(self, page: int, part: int) -> list[dict]:
        result = []
        for index, block in enumerate(self.layouts[page, part].blocks):
            if block.type == "text":
                result.append({"type": "text", "text": block.text.strip()})
            else:
                table = self.tables.get((page, part, index))
                result.append({"type": "table", "title": block.title.strip(), **(table.model_dump() if table else {})})
        return result

    def forget(self, page: int) -> None:
        self.boxes.pop(page, None)
        for found in (self.layouts, self.tables):
            for key in [key for key in found if key[0] == page]:
                del found[key]


def fit_scale(width: float, height: float) -> float:
    return min(MAX_EDGE / max(width, height), math.sqrt(MAX_PIXELS / (width * height)))


def flatten(image: Image.Image) -> Image.Image:
    if image.has_transparency_data:
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        return Image.alpha_composite(white, rgba).convert("RGB")
    return image.convert("RGB")


@asynccontextmanager
async def lifespan(_):
    if db.url():
        try:
            await run_in_threadpool(db.prepare)
        except psycopg.Error as error:
            print(f"База даних недоступна: {error}")
    yield


app = FastAPI(title="OCR IR", version="1.0.0", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

uploads: OrderedDict[str, Upload] = OrderedDict()
render_lock = asyncio.Lock()


def find(upload_id: str) -> Upload:
    if upload_id not in uploads:
        raise HTTPException(404, "Файл уже не в пам'яті. Завантажте його ще раз.")
    return uploads[upload_id]


async def render(upload: Upload, page: int, box: pipeline.Box = pipeline.WHOLE) -> Image.Image:
    async with render_lock:
        return await run_in_threadpool(upload.render, page, box)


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
            upload = await run_in_threadpool(Upload, name, bytes(data))
        except pdfium.PdfiumError as error:
            raise HTTPException(422, "PDF пошкоджений або захищений паролем.") from error
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
            raise HTTPException(415, "Непідтримуваний файл. Потрібен PDF або зображення.") from error
    upload_id = uuid.uuid4().hex
    uploads[upload_id] = upload
    while len(uploads) > MAX_DOCUMENTS:
        uploads.popitem(last=False)
    return {"id": upload_id, "name": name, "pages": upload.pages, "model": pipeline.model_name(), "database": bool(db.url())}


@app.get("/api/documents/{upload_id}/pages/{page}.jpg")
async def preview(upload_id: str, page: int, part: int = 0):
    upload = find(upload_id)
    if (page, part) not in upload.sheets():
        raise HTTPException(404, "Такої сторінки немає.")
    try:
        out = io.BytesIO()
        (await render(upload, page, upload.box(page, part))).save(out, "JPEG", quality=88)
        return Response(out.getvalue(), media_type="image/jpeg")
    except Exception as error:
        raise HTTPException(422, f"Не вдалося відкрити сторінку: {error}") from error


@app.get("/api/documents/{upload_id}/sheets/{first}-{last}.pdf")
async def separate(upload_id: str, first: int, last: int):
    upload = find(upload_id)
    if not 1 <= first <= last <= len(upload.sheets()):
        raise HTTPException(404, "Таких сторінок немає.")
    async with render_lock:
        return Response(await run_in_threadpool(upload.pdf, first, last), media_type="application/pdf")


class ReadRequest(BaseModel):
    redo: list[int] = []


@app.post("/api/documents/{upload_id}/read")
async def read(upload_id: str, body: ReadRequest, request: Request):
    upload = find(upload_id)
    if not pipeline.base_url():
        raise HTTPException(503, "Не вказано сервер LLM: впишіть LLM_BASE_URL у .env і перезапустіть застосунок.")
    await stop(running.get(upload_id))
    for page in body.redo:
        upload.forget(page)
    return answer_with(upload_id, reading(upload), request)


class CheckedField(BaseModel):
    id: int
    value: str = ""
    page: int | None = None


class ExtractRequest(BaseModel):
    step: Literal["clinic", "patient"]
    title: str = ""
    sheets: list[pipeline.SheetText]
    clinics: list[list[CheckedField]] = []


@app.post("/api/documents/{upload_id}/extract")
async def extract(upload_id: str, body: ExtractRequest, request: Request):
    find(upload_id)
    return answer_with(upload_id, extracting(body, await ask_database(db.wanted)), request)


class CheckedDocument(BaseModel):
    first: int
    last: int


class MatchDocument(CheckedDocument):
    entries: list[list[CheckedField]]


class ReadyClinic(BaseModel):
    fields: list[CheckedField]
    choice: db.Choice
    seen: list[int] = []


class ReadyPatient(ReadyClinic):
    clinic: int | None = None


class ReadyDocument(CheckedDocument):
    title: str = ""
    sheets: list[pipeline.SheetText]
    fields: list[CheckedField] = []
    clinics: list[ReadyClinic] = []
    patients: list[ReadyPatient] = Field(min_length=1)

    @model_validator(mode="after")
    def clinics_exist(self):
        if any(patient.clinic is not None and not 0 <= patient.clinic < len(self.clinics) for patient in self.patients):
            raise ValueError("a patient belongs to a clinic that is not in the document")
        return self


class MatchRequest(BaseModel):
    documents: list[MatchDocument] = Field(min_length=1)


class SaveRequest(BaseModel):
    documents: list[ReadyDocument] = Field(min_length=1)


def check_pages(upload: Upload, documents: list) -> None:
    if any(not 1 <= document.first <= document.last <= len(upload.sheets()) for document in documents):
        raise HTTPException(422, "Таких сторінок у файлі немає.")


@app.post("/api/documents/{upload_id}/match/{owner}")
async def match(upload_id: str, owner: Literal["clinic", "patient"], body: MatchRequest):
    upload = find(upload_id)
    check_pages(upload, body.documents)
    return await ask_database(propose, upload, owner, body.documents)


@app.post("/api/documents/{upload_id}/save")
async def save(upload_id: str, body: SaveRequest):
    upload = find(upload_id)
    check_pages(upload, body.documents)
    return await ask_database(store, upload, body.documents)


def facts(fields: list[CheckedField], several: set[int]) -> list[db.Fact]:
    return [(f.id, value.strip(), f.page) for f in fields for value in (f.value.splitlines() if f.id in several else [f.value])]


def several_values() -> set[int]:
    return {field["id"] for field in db.fields() if field["multiple"]}


def propose(upload: Upload, owner: str, documents: list[MatchDocument]) -> list[list[dict]]:
    several = several_values()
    return [db.propose(owner, upload.hash, document.first, document.last, [facts(fields, several) for fields in document.entries]) for document in documents]


def store(upload: Upload, documents: list[ReadyDocument]) -> list[list[dict]]:
    several = several_values()
    db.keep_only(upload.hash, [(document.first, document.last) for document in documents])
    return [
        db.save(
            upload.hash, upload.name, document.first, document.last, document.title, [sheet.model_dump() for sheet in document.sheets],
            facts(document.fields, several),
            [db.Entry(facts(one.fields, several), one.choice, one.seen) for one in document.clinics],
            [db.Entry(facts(one.fields, several), one.choice, one.seen, one.clinic) for one in document.patients],
        )
        for document in documents
    ]


@app.get("/api/queue")
async def queue():
    return {"requests": await pipeline.load()}


running: dict[str, asyncio.Task] = {}


async def stop(task: asyncio.Task | None) -> None:
    if task and not task.done():
        task.cancel()
        await asyncio.wait([task])


def answer_with(upload_id: str, lines: AsyncIterator[str], request: Request) -> StreamingResponse:
    return StreamingResponse(while_connected(upload_id, closed(lines), request), media_type="application/x-ndjson")


def line(kind: str, **fields) -> str:
    return json.dumps({"type": kind, **fields}, ensure_ascii=False) + "\n"


async def closed(lines: AsyncIterator[str]):
    try:
        async for one in lines:
            yield one
    except pipeline.ModelError as error:
        yield line("end", message=str(error))
    except psycopg.Error as error:
        yield line("end", message=database_problem(error))
    except Exception as error:
        yield line("end", message=f"Помилка: {error}")
    else:
        yield line("end")


async def while_connected(upload_id: str, lines: AsyncIterator[str], request: Request):
    queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def work():
        try:
            async for line in lines:
                queue.put_nowait(line)
        finally:
            queue.put_nowait(None)

    await stop(running.get(upload_id))
    task = running[upload_id] = asyncio.create_task(work())
    try:
        while True:
            try:
                line = await asyncio.wait_for(queue.get(), 1)
            except TimeoutError:
                if await request.is_disconnected():
                    return
                continue
            if line is None:
                return
            yield line
    finally:
        task.cancel()
        if running.get(upload_id) is task:
            del running[upload_id]


async def reading(upload: Upload):
    async def picture(page: int, box: pipeline.Box) -> np.ndarray:
        return np.asarray(await render(upload, page, box))[:, :, ::-1].copy()

    async for item in pipeline.run(picture, upload.pages, dict(upload.boxes), dict(upload.layouts), dict(upload.tables)):
        kind, page, part = item["type"], item.get("page"), item.get("part")
        if tokens := item.get("tokens"):
            yield line("tokens", input=tokens[0], output=tokens[1])
        if kind == "sheets":
            upload.boxes[page] = item["value"]
            yield line("sheets", page=page, count=len(item["value"]))
        elif kind == "layout":
            upload.layouts[page, part] = item["value"]
            yield line("sheet", page=page, part=part, blocks=upload.blocks(page, part))
        elif kind == "table":
            upload.tables[page, part, item["index"]] = item["value"]
            yield line("sheet", page=page, part=part, blocks=upload.blocks(page, part))
        elif kind == "documents":
            yield line("documents", documents=[document.model_dump() for document in item["value"]])
        elif kind != "tokens":
            yield line(**{"kind": kind, **{key: value for key, value in item.items() if key != "type"}})


async def extracting(body: ExtractRequest, wanted: list[db.Field]):
    known = {field.id: field for field in wanted}
    clinics = [
        " ".join(value.strip() for field in clinic if field.id in known for value in field.value.splitlines() if value.strip() and is_name(known[field.id], value))
        for clinic in body.clinics
    ]
    async for item in pipeline.extract(body.step, body.title, body.sheets, wanted, clinics):
        if item["type"] == "finding":
            yield line("finding", owner=item["owner"])
            continue
        yield line("tokens", input=item["tokens"][0], output=item["tokens"][1])
        yield line("fields", owner=item["owner"], entries=[
            {
                "clinic": entry.clinic,
                "fields": [
                    {
                        "id": field.id, "name": field.name, "type": field.type, "identify": field.role == "identify", "multiple": field.multiple, "page": found.page,
                        "value": "\n".join(" ".join(value.split()) for value in found.value) if field.multiple else "; ".join(found.value),
                    }
                    for field, found in zip(item["fields"], entry.values)
                ],
            }
            for entry in item["value"]
        ])


def database_problem(error: Exception) -> str:
    if isinstance(error, psycopg.OperationalError):
        return "Немає з'єднання з базою даних. Перевірте, чи запущено PostgreSQL і чи правильний DATABASE_URL у .env."
    return f"Помилка бази даних: {error}"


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
        raise HTTPException(503, database_problem(error)) from error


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
    uvicorn.run(app, host=HOST, port=PORT)
