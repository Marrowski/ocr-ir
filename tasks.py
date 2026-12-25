import os
from pathlib import Path

import psycopg
from celery import Celery
from dotenv import load_dotenv
from kombu import Queue
from kombu.exceptions import OperationalError

load_dotenv(Path(__file__).parent / ".env")

import jobs

BROKER = "amqp://guest:guest@127.0.0.1:5672//"

celery = Celery("ocr_ir", broker=os.environ.get("BROKER_URL", "").strip() or BROKER)
celery.conf.update(
    task_ignore_result=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_default_queue="documents",
    task_default_queue_type="quorum",
    task_queues=[Queue(name, routing_key=name, queue_arguments={"x-queue-type": "quorum"}) for name in ("documents", "quick")],
    task_default_delivery_mode="persistent",
    worker_prefetch_multiplier=1,
    broker_connection_retry_on_startup=True,
    broker_connection_timeout=5,
    broker_transport_options={"confirm_publish": True},
    beat_schedule={
        "resume": {"task": "ocr.resume", "schedule": 15, "options": {"expires": 15, "queue": "quick"}},
        "clean": {"task": "ocr.clean", "schedule": 600, "options": {"expires": 600, "queue": "quick"}},
    },
)


@celery.task(name="ocr.process", bind=True)
def process(self, upload: str, run: str) -> None:
    jobs.perform(upload, run, bool((self.request.delivery_info or {}).get("redelivered")))
    wake()


@celery.task(name="ocr.resume")
def resume() -> None:
    for upload, run, slow in jobs.interrupted():
        send(upload, run, slow)
    wake()


@celery.task(name="ocr.clean")
def clean() -> None:
    jobs.clean()


def wake() -> None:
    try:
        jobs.wake(send)
    except (OperationalError, psycopg.Error) as error:
        print(f"Чергу пацієнта перевіримо пізніше: {error}")


def send(upload: str, run: str, slow: bool = True) -> None:
    process.apply_async((upload, run), task_id=run, queue="documents" if slow else "quick", retry=True, retry_policy={"max_retries": 2, "interval_start": 0.2, "interval_step": 0.3})


def kill(run: str) -> None:
    celery.control.revoke(run, terminate=True, signal="SIGKILL")
