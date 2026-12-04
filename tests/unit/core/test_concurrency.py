import threading

import pytest

from app.core.concurrency import ModelExecutor
from app.core.errors import ServiceNotReady


def test_submit_runs_on_a_named_worker_thread():
    executor = ModelExecutor(max_workers=2, name="unit")
    try:
        future = executor.submit(lambda: threading.current_thread().name)
        assert future.result(timeout=5).startswith("unit")
    finally:
        executor.shutdown()


def test_submit_after_shutdown_raises_service_not_ready():
    executor = ModelExecutor(max_workers=1)
    executor.shutdown()
    with pytest.raises(ServiceNotReady):
        executor.submit(print)


def test_shutdown_is_idempotent():
    executor = ModelExecutor(max_workers=1)
    executor.shutdown()
    executor.shutdown()


def test_max_workers_must_be_positive():
    with pytest.raises(ValueError):
        ModelExecutor(max_workers=0)
