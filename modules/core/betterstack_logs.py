"""Ship application logs and analytics events to Better Stack Logs.

The handler is attached beside the existing console, file and dashboard handlers.
It never replaces them. Paths, file names, IPs and secrets are redacted before a
record leaves the process. The source token comes from ``LOGTAIL_SOURCE_TOKEN``.
Tests and CI set ``LOGTAIL_ENABLED=false``.
"""

from __future__ import annotations

import importlib
import logging
import math
import os
from typing import Any

from modules.monitoring import error_reporting

logger = logging.getLogger(__name__)

DEFAULT_INGESTING_HOST = "s3000337.eu-central-1a.betterstackdata.com"
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_HANDLER_MARK = "_betterstack_logs"
_RECORD_FIELDS = frozenset(logging.makeLogRecord({}).__dict__) | {"message", "asctime", "task_ctx"}


def enabled() -> bool:
    """True unless LOGTAIL_ENABLED is an explicit false value."""
    return os.environ.get("LOGTAIL_ENABLED", "true").strip().lower() not in _FALSE_VALUES


def _source_token() -> str:
    return os.environ.get("LOGTAIL_SOURCE_TOKEN", "").strip()


def _ingesting_host() -> str:
    host = os.environ.get("LOGTAIL_INGESTING_HOST", "").strip() or DEFAULT_INGESTING_HOST
    if host.startswith("http://"):
        raise ValueError("LOGTAIL_INGESTING_HOST must use HTTPS")
    return host if host.startswith("https://") else f"https://{host}"


def _attached_handler() -> logging.Handler | None:
    for handler in logging.root.handlers:
        if getattr(handler, _HANDLER_MARK, False):
            return handler
    return None


def _redact_task_ctx(record: logging.LogRecord) -> None:
    ctx = getattr(record, "task_ctx", "")
    if ctx and ctx != "System":
        record.task_ctx = "[task]"


def _redact_exception(record: logging.LogRecord) -> None:
    if record.exc_info:
        record.exc_text = error_reporting.redact(logging.Formatter().formatException(record.exc_info))
        record.exc_info = None
    elif record.exc_text:
        record.exc_text = error_reporting.redact(record.exc_text)
    if record.stack_info:
        record.stack_info = error_reporting.redact(record.stack_info)


_SECRET_KEY_PARTS = ("authorization", "api_key", "admin_api_key", "cookie", "token", "dsn", "password", "secret")


def _secret_key(key: str) -> str:
    """Treat ``api-key`` and ``x-api-key`` as the same secret name as ``api_key``."""
    return key.lower().replace("-", "_")


_TIMINGS = frozenset(
    {
        "audio_sec",
        "queue_sec",
        "inference_sec",
        "total_sec",
        "isolation_sec",
        "montage_sec",
        "real_time_factor",
        "end_to_end_real_time_factor",
    }
)


def _numeric_timing(key: str, value: Any) -> bool:
    return key in _TIMINGS and isinstance(value, float) and math.isfinite(value)


def _redact_extra_value(key: str, value: Any) -> str | float:
    # Keep only catalogued, finite durations numeric so percentile charts can use them directly.
    if _numeric_timing(key, value):
        return value
    if any(part in _secret_key(key) for part in _SECRET_KEY_PARTS):
        return "[scrubbed]"
    return error_reporting.redact(value)[:200]


def _redact_extras(record: logging.LogRecord) -> None:
    for key, value in record.__dict__.items():
        if key in _RECORD_FIELDS:
            continue
        record.__dict__[key] = _redact_extra_value(key, value)


def _redact_record(record: logging.LogRecord) -> bool:
    # Access records carry the request target, including query text. Errors already
    # ignores uvicorn.access; Logs must not become a second export path for it.
    if record.name == "uvicorn.access" or "[Security Audit]" in str(record.getMessage()):
        return False
    record.msg = error_reporting.redact(record.getMessage())
    record.args = ()
    _redact_task_ctx(record)
    _redact_exception(record)
    _redact_extras(record)
    return True


class _RedactingHandler(logging.Handler):
    """Redact a record at emit time, after other handlers have annotated it."""

    def __init__(self, inner: logging.Handler) -> None:
        super().__init__(level=inner.level)
        self._inner = inner

    def emit(self, record: logging.LogRecord) -> None:
        # Copy first: local handlers share this record and must keep the original text.
        outbound = logging.makeLogRecord(record.__dict__)
        if _redact_record(outbound):
            self._inner.emit(outbound)


def attach() -> bool:
    """Add the Better Stack handler to the root logger. Returns True when attached."""
    if not enabled():
        return False
    if _attached_handler() is not None:
        return True
    handler = _build_handler()
    if handler is None:
        return False
    wrapped = _RedactingHandler(handler)
    setattr(wrapped, _HANDLER_MARK, True)
    logging.root.addHandler(wrapped)
    error_reporting.register_analytics_sink(emit_analytics)
    logger.info("[Better Stack] Log shipping enabled (opt out with LOGTAIL_ENABLED=false)")
    return True


def _build_handler() -> logging.Handler | None:
    token = _source_token()
    if not token:
        logger.warning("[Better Stack] LOGTAIL_SOURCE_TOKEN is unset; log shipping disabled")
        return None
    try:
        logtail = importlib.import_module("modules.core.logtail_delivery")
    except ImportError:
        logger.warning("[Better Stack] logtail-python is not installed; log shipping disabled")
        return None
    try:
        return logtail.LogtailHandler(source_token=token, host=_ingesting_host(), level=logging.INFO, timeout=2, flush_timeout=2)
    except (TypeError, ValueError, OSError) as exc:
        logger.exception("[Better Stack] Log handler could not start: %s", exc)
        return None


def emit_analytics(name: str, level: str = "info", **properties: Any) -> None:
    """Write one catalogued analytics event as a structured Better Stack log line."""
    if not enabled() or _attached_handler() is None:
        return
    numeric = getattr(logging, str(level).upper(), logging.INFO)
    extra = {key: _redact_extra_value(key, value) for key, value in properties.items()}
    extra["event"] = name
    logging.getLogger(error_reporting.ANALYTICS_LOGGER).log(numeric, name, extra=extra)
