import hashlib
import io
import json
import math
import os
import re
import shutil
import time
import uuid
from pathlib import Path

import pypdfium2 as pdfium
from PIL import Image, ImageOps, ImageSequence

import pipeline

ROOT = Path(__file__).parent
MAX_EDGE = 2576
MAX_PIXELS = 4096 * 32 * 32
MAX_PDF_SCALE = 300 / 72
KEEP_FINISHED = 60 * 60
KEEP_UNFINISHED = 7 * 24 * 60 * 60


class Missing(Exception):
    pass


def folder() -> Path:
    return Path(os.environ.get("WORK_DIR", "").strip() or ROOT / "work")


def write(path: Path, data: bytes) -> None:
    with path.open("wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


class Upload:
    def __init__(self, number: str):
        self.id = number
        self.place = folder() / number
        try:
            if not re.fullmatch(r"[0-9a-f]{32}", number):
                raise Missing
            self.info = json.loads((self.place / "info.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise Missing from error

    @classmethod
    def create(cls, name: str, data: bytes) -> "Upload":
        is_pdf = b"%PDF-" in data[:1024]
        if is_pdf:
            with pdfium.PdfDocument(data) as pdf:
                pages = len(pdf)
        else:
            with Image.open(io.BytesIO(data)) as image:
                pages = getattr(image, "n_frames", 1)
        number = uuid.uuid4().hex
        place = folder() / number
        place.mkdir(parents=True)
        write(place / "source", data)
        info = {"name": name, "hash": hashlib.sha256(data).hexdigest(), "pages": pages, "pdf": is_pdf, "tokens": [0, 0], "times": {}, "finished": False}
        write(place / "info.json", json.dumps(info, ensure_ascii=False).encode())
        return cls(number)

    @property
    def source(self) -> Path:
        return self.place / "source"

    @property
    def pages(self) -> int:
        return self.info["pages"]

    @property
    def touched(self) -> float:
        return (self.place / "info.json").stat().st_mtime

    @property
    def expired(self) -> bool:
        return time.time() - self.touched > (KEEP_FINISHED if self.info["finished"] else KEEP_UNFINISHED)

    def update(self, **changes) -> None:
        self.info.update(changes)
        fresh = self.place / "info.new"
        write(fresh, json.dumps(self.info, ensure_ascii=False).encode())
        fresh.replace(self.place / "info.json")

    def remove(self) -> None:
        shutil.rmtree(self.place)

    def render(self, page: int, box: pipeline.Box = pipeline.WHOLE) -> Image.Image:
        x1, y1, x2, y2 = (side / 1000 for side in box)
        if self.info["pdf"]:
            with pdfium.PdfDocument(self.source) as pdf:
                sheet = pdf[page - 1]
                width, height = sheet.get_size()
                scale = min(MAX_PDF_SCALE, fit_scale(width * (x2 - x1), height * (y2 - y1)))
                crop = (width * x1, height * (1 - y2), width * (1 - x2), height * y1)
                return sheet.render(scale=scale, crop=crop).to_pil().convert("RGB")
        with Image.open(self.source) as source:
            image = flatten(ImageOps.exif_transpose(ImageSequence.Iterator(source)[page - 1]))
        width, height = image.size
        image = image.crop((int(width * x1), int(height * y1), math.ceil(width * x2), math.ceil(height * y2)))
        scale = min(1.0, fit_scale(*image.size))
        if scale < 1:
            image = image.resize([max(1, int(side * scale)) for side in image.size], Image.Resampling.LANCZOS)
        return image

    def pdf(self, sheets: list[tuple[int, pipeline.Box]]) -> bytes:
        out = io.BytesIO()
        if self.info["pdf"] and all(tuple(box) == tuple(pipeline.WHOLE) for _, box in sheets):
            with pdfium.PdfDocument(self.source) as source, pdfium.PdfDocument.new() as target:
                target.import_pages(source, [page - 1 for page, _ in sheets])
                target.save(out)
        else:
            images = [self.render(page, box) for page, box in sheets]
            images[0].save(out, "PDF", save_all=True, append_images=images[1:], resolution=200)
        return out.getvalue()


def everything() -> list[Upload]:
    found = []
    for place in folder().iterdir() if folder().is_dir() else []:
        try:
            found.append(Upload(place.name))
        except Missing:
            continue
    return sorted(found, key=lambda upload: upload.touched, reverse=True)


def fit_scale(width: float, height: float) -> float:
    return min(MAX_EDGE / max(width, height), math.sqrt(MAX_PIXELS / (width * height)))


def flatten(image: Image.Image) -> Image.Image:
    if image.has_transparency_data:
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        return Image.alpha_composite(white, rgba).convert("RGB")
    return image.convert("RGB")
