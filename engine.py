import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

import db
import workflow

LOCK = 726573

_starting = threading.Lock()
_ready: dict[int, tuple[workflow.Workflow, ConnectionPool]] = {}


@contextmanager
def alone() -> Iterator[None]:
    with psycopg.connect(db.url(), autocommit=True, connect_timeout=5) as connection:
        while not connection.execute("SELECT pg_try_advisory_lock(%s)", (LOCK,)).fetchone()[0]:
            time.sleep(0.2)
        yield


def flow() -> workflow.Workflow:
    with _starting:
        process = os.getpid()
        if process not in _ready:
            if not db.url():
                raise workflow.Refused("Базу даних не підключено: впишіть DATABASE_URL у .env і перезапустіть застосунок.")
            db.prepare()
            kwargs = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row, "options": "-c search_path=workflow", "connect_timeout": 5}
            pool = ConnectionPool(db.url(), min_size=1, max_size=10, open=False, timeout=6, kwargs=kwargs, check=ConnectionPool.check_connection)
            try:
                pool.open(wait=True, timeout=6)
                saver = PostgresSaver(pool, serde=workflow.serializer())
                with alone():
                    saver.setup()
            except BaseException:
                pool.close()
                raise
            _ready[process] = workflow.Workflow(saver), pool
        return _ready[process][0]


@contextmanager
def connection() -> Iterator[psycopg.Connection]:
    flow()
    with _ready[os.getpid()][1].connection() as found:
        yield found


def close() -> None:
    if ready := _ready.pop(os.getpid(), None):
        ready[1].close()
