from pathlib import Path

from celery import Celery
from celery.signals import task_revoked
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

import jobs

celery = Celery("ocr_ir", broker=jobs.redis_url())
celery.conf.update(
    task_ignore_result=True,
    worker_prefetch_multiplier=1,
    broker_connection_retry_on_startup=True,
    broker_transport_options={"visibility_timeout": 600, "socket_connect_timeout": 5},
    beat_schedule={
        "resume": {"task": "ocr.resume", "schedule": 15, "options": {"expires": 15}},
        "clean": {"task": "ocr.clean", "schedule": 600, "options": {"expires": 600}},
    },
)


@celery.task(name="ocr.process")
def process(upload: str, run: str) -> None:
    jobs.perform(upload, run)


@celery.task(name="ocr.resume")
def resume() -> None:
    for upload, run in jobs.interrupted():
        send(upload, run)


@celery.task(name="ocr.clean")
def clean() -> None:
    jobs.clean()


def send(upload: str, run: str) -> None:
    process.apply_async((upload, run), task_id=run, retry=False)


def kill(run: str) -> None:
    celery.control.revoke(run, terminate=True, signal="SIGKILL")


@task_revoked.connect
def revoked(request=None, terminated=False, **_) -> None:
    if terminated and request is not None:
        jobs.killed(request.id)
