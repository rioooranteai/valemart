"""Logging configuration.

Formats:

- ``json``  One JSON object per line: ``ts, level, logger, msg``, ``request_id`` when
            inside a request, every bound context field (``search_mode``, ...), and
            ``duration_ms`` when passed through ``extra`` (see ``app.core.timing``).
            Exceptions go into the ``exc`` field. For Docker, files and log shippers.
- ``text``  For a terminal during development: aligned columns (local time, level, short
            component name, message), context fields at the end, uvicorn access lines as
            ``METHOD path status client request_id``, ANSI colours when the stream is a
            terminal (``NO_COLOR=1`` turns them off).
- ``auto``  ``text`` in a terminal, ``json`` otherwise.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import UTC, datetime
from typing import TextIO

from app.core.observability.logs import context as log_context
from app.core.observability.logs.request_id import get_request_id

# Structured fields callers may pass through ``extra=``.
_EXTRA_FIELDS = ("duration_ms",)

# Short component names for the text format, by logger-name prefix (first match wins).
_COMPONENTS = (
    ("uvicorn.access", "http"),
    ("uvicorn", "uvicorn"),
    ("app.tools.encoders", "encoder"),
    ("app.tools.vector_index", "pinecone"),
    ("app.tools.reranker", "rerank"),
    ("app.tools.image_store", "images"),
    ("app.services.search", "search"),
    ("app.services.recommendation", "recommend"),
    ("app.services.product", "product"),
    ("app.services.health", "health"),
    ("app.api", "api"),
    ("app.bootstrap", "startup"),
    ("app.core", "core"),
    ("devtools", "devtools"),
)
_COMPONENT_WIDTH = 10
_LEVELS = {"WARNING": "WARN", "CRITICAL": "CRIT"}

_RESET, _DIM, _BOLD = "\033[0m", "\033[2m", "\033[1m"
_LEVEL_COLORS = {
    "DEBUG": "\033[90m",
    "INFO": "\033[32m",
    "WARNING": "\033[33m",
    "ERROR": "\033[31m",
    "CRITICAL": "\033[1;31m",
}
_STATUS_COLORS = {"2": "\033[32m", "3": "\033[36m", "4": "\033[33m", "5": "\033[31m"}

# Third-party loggers that are chatty at INFO (model downloads, HTTP connection pools).
_QUIET_LOGGERS = ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock")


class ContextFilter(logging.Filter):
    """Attach the request ID and the bound context fields to every ``LogRecord``."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Enrich the record; never drops it.

        Args:
            record: The record being emitted.

        Returns:
            Always True.
        """
        record.request_id = get_request_id() or "-"
        record.log_context = log_context.current()
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line (see the module docstring for the fields)."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialise one record.

        Args:
            record: The record, already enriched by ``ContextFilter``.

        Returns:
            A single-line JSON string.
        """
        out: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        request_id = getattr(record, "request_id", "-")
        if request_id and request_id != "-":
            out["request_id"] = request_id
        out.update(getattr(record, "log_context", None) or {})
        for name in _EXTRA_FIELDS:
            value = getattr(record, name, None)
            if value is not None:
                out[name] = value
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        elif record.exc_text:
            out["exc"] = record.exc_text
        return json.dumps(out, ensure_ascii=False, default=str)


def _component(name: str) -> str:
    for prefix, short in _COMPONENTS:
        if name == prefix or name.startswith(prefix + "."):
            return short
    return name.rsplit(".", 1)[-1][:_COMPONENT_WIDTH]


class TextFormatter(logging.Formatter):
    """Aligned, optionally coloured lines for a terminal (see the module docstring).

    Args:
        color: Emit ANSI colour codes.
    """

    def __init__(self, color: bool = False) -> None:
        super().__init__()
        self._color = color

    def _paint(self, code: str, text: str) -> str:
        return f"{code}{text}{_RESET}" if self._color and code else text

    def format(self, record: logging.LogRecord) -> str:
        """Render one record as a terminal line.

        Args:
            record: The record, already enriched by ``ContextFilter``.

        Returns:
            The formatted line, followed by an indented traceback when present.
        """
        time = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        level = _LEVELS.get(record.levelname, record.levelname)
        level = self._paint(_LEVEL_COLORS.get(record.levelname, ""), f"{level:<5}")
        component = self._paint(_BOLD, f"{_component(record.name):<{_COMPONENT_WIDTH}}")
        request_id = getattr(record, "request_id", "-")

        message = self._access_line(record, request_id)
        extras: list[str] = []
        if message is None:
            message = record.getMessage()
            if request_id and request_id != "-":
                extras.append(f"req={request_id}")
        ctx = getattr(record, "log_context", None) or {}
        extras += [f"{key}={value}" for key, value in ctx.items()]
        for name in _EXTRA_FIELDS:
            value = getattr(record, name, None)
            if value is not None:
                extras.append(f"{name}={value}")

        line = f"{self._paint(_DIM, time)}  {level}  {component}  {message}"
        if extras:
            line += " " + self._paint(_DIM, " ".join(extras))
        exc = self.formatException(record.exc_info) if record.exc_info else record.exc_text
        if exc:
            line += "\n" + "\n".join(self._paint(_DIM, "    │ ") + row for row in exc.splitlines())
        return line

    def _access_line(self, record: logging.LogRecord, request_id: str) -> str | None:
        """Render a uvicorn access record as ``GET  /path  200  127.0.0.1  <request id>``."""
        if (
            record.name != "uvicorn.access"
            or not isinstance(record.args, tuple)
            or len(record.args) != 5
        ):
            return None
        client, method, path, _http_version, status = record.args
        status = str(status)
        line = (
            f"{method:<6} {path:<40} {self._paint(_STATUS_COLORS.get(status[:1], ''), status)}  "
            f"{self._paint(_DIM, str(client).rsplit(':', 1)[0])}"
        )
        if request_id and request_id != "-":
            line += "  " + self._paint(_DIM, request_id)
        return line


def _enable_windows_ansi(stream: TextIO) -> bool:
    """Turn on ANSI escape handling in a Windows console; False when not possible."""
    try:
        import ctypes
        import msvcrt

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = msvcrt.get_osfhandle(stream.fileno())
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))  # VIRTUAL_TERMINAL_PROCESSING
    except (ImportError, AttributeError, OSError, ValueError):
        return False


def _is_terminal(stream: TextIO) -> bool:
    try:
        return stream.isatty()
    except (AttributeError, ValueError):
        return False


def _use_color(stream: TextIO) -> bool:
    if os.environ.get("NO_COLOR") or not _is_terminal(stream):
        return False
    return os.name != "nt" or _enable_windows_ansi(stream)


def configure_logging(fmt: str = "auto", level: int = logging.INFO) -> None:
    """Replace the root handlers with one stderr handler in the chosen format.

    Uvicorn's own handlers are removed and its loggers propagate to the root, so access
    lines use the same format and carry the request ID.

    Args:
        fmt: ``"json"``, ``"text"`` or ``"auto"`` (text in a terminal, json otherwise).
        level: Root log level.

    Raises:
        ValueError: If ``fmt`` is not one of the three formats.
    """
    if fmt not in ("auto", "json", "text"):
        raise ValueError(f"Unknown log format: {fmt!r}")
    stream = sys.stderr
    if fmt == "auto":
        fmt = "text" if _is_terminal(stream) else "json"
    handler = logging.StreamHandler(stream)
    handler.addFilter(ContextFilter())
    handler.setFormatter(
        JsonFormatter() if fmt == "json" else TextFormatter(color=_use_color(stream))
    )

    root = logging.getLogger()
    for old in list(root.handlers):
        root.removeHandler(old)
    root.addHandler(handler)
    root.setLevel(level)

    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers.clear()
        uvicorn_logger.propagate = True
    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
