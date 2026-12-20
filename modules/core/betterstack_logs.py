"""Ship application logs and analytics events to Better Stack Logs.

The handler is attached beside the existing console, file and dashboard handlers.
It never replaces them. Paths, file names, IPs and secrets are redacted before a
record leaves the process. The source token comes from ``LOGTAIL_SOURCE_TOKEN``.
Tests and CI set ``LOGTAIL_ENABLED=false``.
"""

from __future__ import annotations

import importlib
import logging
import os
from typing import Any

from modules.monitoring import error_reporting

logger = logging.getLogger(__name__)

DEFAULT_INGESTING_HOST = "s3000337.eu-central-1a.betterstackdata.com"
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_HANDLER_MARK = "_betterstack_logs"


def enabled() -> bool:
    """True unless LOGTAIL_ENABLED is an explicit false value."""
    return os.environ.get("LOGTAIL_ENABLED", "true").strip().lower() not in _FALSE_VALUES


def _source_token() -> str:
    return os.environ.get("LOGTAIL_SOURCE_TOKEN", "").strip()


def _ingesting_host() -> str:
    host = os.environ.get("LOGTAIL_INGESTING_HOST", "").strip() or DEFAULT_INGESTING_HOST
    return host if host.startswith("http") else f"https://{host}"


def _attached_handler() -> logging.Handler | None:
    for handler in logging.root.handlers:
        if getattr(handler, _HANDLER_MARK, False):
            return handler
    return None


def _redact_record(record: logging.LogRecord) -> bool:
    if "[Security Audit]" in str(record.getMessage()):
        return False
    record.msg = error_reporting.redact(record.getMessage())
    record.args = ()
    return True


def attach() -> bool:
    """Add the Better Stack handler to the root logger. Returns True when attached."""
    if not enabled():
        return False
    if _attached_handler() is not None:
        return True
    handler = _build_handler()
    if handler is None:
        return False
    setattr(handler, _HANDLER_MARK, True)
    handler.addFilter(_redact_record)
    logging.root.addHandler(handler)
    error_reporting.register_analytics_sink(emit_analytics)
    logger.info("[Better Stack] Log shipping enabled (opt out with LOGTAIL_ENABLED=false)")
    return True


def _build_handler() -> logging.Handler | None:
    token = _source_token()
    if not token:
        logger.warning("[Better Stack] LOGTAIL_SOURCE_TOKEN is unset; log shipping disabled")
        return None
    try:
        logtail = importlib.import_module("logtail")
    except ImportError:
        logger.warning("[Better Stack] logtail-python is not installed; log shipping disabled")
        return None
    try:
        return logtail.LogtailHandler(source_token=token, host=_ingesting_host())
    except (TypeError, ValueError, OSError) as exc:
        logger.error("[Better Stack] Log handler could not start: %s", exc)
        return None


def emit_analytics(name: str, level: str = "info", **properties: Any) -> None:
    """Write one catalogued analytics event as a structured Better Stack log line."""
    if not enabled() or _attached_handler() is None:
        return
    numeric = getattr(logging, str(level).upper(), logging.INFO)
    extra = {key: error_reporting.redact(value)[:200] for key, value in properties.items()}
    extra["event"] = name
    logger.log(numeric, name, extra=extra)
