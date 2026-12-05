import json
import logging

import pytest

from app.core.observability.logs import context as log_context
from app.core.observability.logs.setup import (
    ContextFilter,
    JsonFormatter,
    TextFormatter,
    configure_logging,
)


def _record(msg: str = "hello", **extra) -> logging.LogRecord:
    record = logging.LogRecord("app.services.search.service", logging.INFO, __file__, 1, msg, None, None)
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def test_json_formatter_writes_request_id_context_and_duration():
    record = _record(request_id="abc123", log_context={"search_mode": "hybrid"}, duration_ms=12.5)
    out = json.loads(JsonFormatter().format(record))
    assert out["msg"] == "hello"
    assert out["level"] == "INFO"
    assert out["request_id"] == "abc123"
    assert out["search_mode"] == "hybrid"
    assert out["duration_ms"] == 12.5


def test_json_formatter_omits_the_placeholder_request_id():
    out = json.loads(JsonFormatter().format(_record(request_id="-", log_context={})))
    assert "request_id" not in out


def test_text_formatter_uses_the_short_component_name():
    line = TextFormatter(color=False).format(_record(request_id="-", log_context={}))
    assert "search" in line and "hello" in line


def test_context_filter_adds_bound_fields():
    token = log_context.start_request()
    try:
        log_context.bind_request(search_mode="text", product_id=None)
        record = _record()
        ContextFilter().filter(record)
        assert record.log_context == {"search_mode": "text"}  # None values are dropped
    finally:
        log_context.end_request(token)


def test_scoped_restores_the_previous_fields():
    with log_context.scoped(stage="index"):
        with log_context.scoped(batch=3):
            assert log_context.current() == {"stage": "index", "batch": 3}
        assert log_context.current() == {"stage": "index"}
    assert log_context.current() == {}


def test_configure_logging_rejects_an_unknown_format():
    with pytest.raises(ValueError):
        configure_logging("xml")
