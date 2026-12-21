"""Better Stack Logs handler attachment, redaction and opt-out."""

from __future__ import annotations

import logging
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest
from logtail.frame import LogtailContext, create_frame

from modules.core import betterstack_logs
from modules.core.logtail_delivery import LogtailHandler
from modules.monitoring import error_reporting


class _FakeHandler(logging.Handler):
    """Collect emitted records for assertions."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture(autouse=True)
def _reset_handler() -> Any:
    """Detach any Better Stack handler left by a previous test."""
    handler = betterstack_logs._attached_handler()
    if handler is not None:
        logging.root.removeHandler(handler)
    error_reporting.register_analytics_sink(None)
    yield
    handler = betterstack_logs._attached_handler()
    if handler is not None:
        logging.root.removeHandler(handler)
    error_reporting.register_analytics_sink(None)


def test_attach_is_skipped_when_opted_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """LOGTAIL_ENABLED=false leaves the root logger unchanged."""
    monkeypatch.setenv("LOGTAIL_ENABLED", "false")
    assert betterstack_logs.attach() is False
    assert betterstack_logs._attached_handler() is None


def test_attach_requires_a_source_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without LOGTAIL_SOURCE_TOKEN the handler is not attached."""
    monkeypatch.setenv("LOGTAIL_ENABLED", "true")
    monkeypatch.delenv("LOGTAIL_SOURCE_TOKEN", raising=False)
    assert betterstack_logs.attach() is False


def test_attach_adds_handler_without_replacing_existing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Better Stack handler is added beside existing handlers."""
    monkeypatch.setenv("LOGTAIL_ENABLED", "true")
    monkeypatch.setenv("LOGTAIL_SOURCE_TOKEN", "token")
    existing = logging.StreamHandler()
    logging.root.addHandler(existing)
    monkeypatch.setattr(betterstack_logs, "_build_handler", _FakeHandler)
    try:
        assert betterstack_logs.attach() is True
        assert existing in logging.root.handlers
        assert betterstack_logs._attached_handler() in logging.root.handlers
        assert betterstack_logs.attach() is True
    finally:
        logging.root.removeHandler(existing)


def test_redact_record_scrubs_paths_and_drops_audit_lines() -> None:
    """Paths are redacted and security-audit lines stay local."""
    record = logging.LogRecord("whisper", logging.INFO, __file__, 1, "opened /media/Private Clip.mkv", (), None)
    assert betterstack_logs._redact_record(record) is True
    assert record.getMessage() == "opened [path]"
    audit = logging.LogRecord("whisper", logging.INFO, __file__, 1, "[Security Audit] login", (), None)
    assert betterstack_logs._redact_record(audit) is False
    access = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        "GET /asr?path=Private Clip.mkv",
        (),
        None,
    )
    assert betterstack_logs._redact_record(access) is False


def test_redact_record_scrubs_task_ctx_extras_and_exceptions() -> None:
    """Filenames on task_ctx, extras, and exception text never leave the process."""
    record = logging.LogRecord("whisper", logging.ERROR, __file__, 1, "failed", (), None)
    record.task_ctx = "[Private Clip.mkv] ASR"
    record.media_name = "Private Clip.mkv"
    try:
        raise RuntimeError("missing /media/Private Clip.mkv")
    except RuntimeError:
        record.exc_info = sys.exc_info()
    assert betterstack_logs._redact_record(record) is True
    assert record.task_ctx == "[task]"
    assert record.media_name == "[file]"
    assert record.exc_info is None
    assert "[path]" in (record.exc_text or "")
    assert "Private Clip.mkv" not in (record.exc_text or "")


def test_redacting_handler_leaves_the_original_record_intact() -> None:
    """Local handlers share the record, so Better Stack must redact a copy."""
    inner = _FakeHandler()
    handler = betterstack_logs._RedactingHandler(inner)
    record = logging.LogRecord("whisper", logging.INFO, __file__, 1, "opened /media/Private Clip.mkv", (), None)
    record.task_ctx = "[Private Clip.mkv] ASR"
    handler.emit(record)
    assert record.getMessage() == "opened /media/Private Clip.mkv"
    assert record.task_ctx == "[Private Clip.mkv] ASR"
    assert inner.records[0].getMessage() == "opened [path]"
    assert inner.records[0].task_ctx == "[task]"


def test_logtail_serialization_omits_filenames_secrets_and_exception_paths() -> None:
    """Serialized Logtail frames must not carry filenames, bare secrets, or exception paths."""
    inner = _FakeHandler()
    handler = betterstack_logs._RedactingHandler(inner)
    record = logging.LogRecord("whisper", logging.ERROR, __file__, 1, "failed", (), None)
    record.task_ctx = "[Private Clip.mkv] ASR"
    record._media_name = "Private Clip.mkv"
    record.api_key = "super-secret-value"
    record.exc_text = "RuntimeError: missing /media/Private Clip.mkv"
    handler.emit(record)
    outbound = inner.records[0]
    frame = create_frame(outbound, logging.Formatter().format(outbound), LogtailContext(), include_extra_attributes=True)
    serialized = str(frame)
    assert "Private Clip.mkv" not in serialized
    assert "super-secret-value" not in serialized
    assert "/media/" not in serialized
    assert record.exc_text == "RuntimeError: missing /media/Private Clip.mkv"
    assert record._media_name == "Private Clip.mkv"
    assert record.api_key == "super-secret-value"


def test_logtail_serialization_scrubs_hyphenated_api_key_extras() -> None:
    """Hyphenated secret names must be scrubbed the same way as api_key."""
    inner = _FakeHandler()
    handler = betterstack_logs._RedactingHandler(inner)
    record = logging.LogRecord("whisper", logging.INFO, __file__, 1, "auth", (), None)
    setattr(record, "api-key", "hyphen-secret-value")
    setattr(record, "x-api-key", "header-secret-value")
    record.unit_type = "CUDA"
    handler.emit(record)
    outbound = inner.records[0]
    frame = create_frame(outbound, logging.Formatter().format(outbound), LogtailContext(), include_extra_attributes=True)
    serialized = str(frame)
    assert "hyphen-secret-value" not in serialized
    assert "header-secret-value" not in serialized
    assert outbound.__dict__["api-key"] == "[scrubbed]"
    assert outbound.__dict__["x-api-key"] == "[scrubbed]"
    assert outbound.unit_type == "CUDA"
    assert getattr(record, "api-key") == "hyphen-secret-value"
    assert getattr(record, "x-api-key") == "header-secret-value"


def test_logtail_serialization_redacts_a_live_exception_and_keeps_the_original() -> None:
    """A live exc_info must be scrubbed in the shipped frame and kept on the original record."""
    inner = _FakeHandler()
    handler = betterstack_logs._RedactingHandler(inner)
    record = logging.LogRecord("whisper", logging.ERROR, __file__, 1, "failed", (), None)
    try:
        raise RuntimeError("missing /media/Private Clip.mkv")
    except RuntimeError:
        record.exc_info = sys.exc_info()
    handler.emit(record)
    outbound = inner.records[0]
    frame = create_frame(outbound, logging.Formatter().format(outbound), LogtailContext(), include_extra_attributes=True)
    serialized = str(frame)
    assert "Private Clip.mkv" not in serialized
    assert "/media/" not in serialized
    assert record.exc_info is not None
    assert "Private Clip.mkv" in str(record.exc_info[1])


def test_emit_analytics_logs_structured_event(monkeypatch: pytest.MonkeyPatch) -> None:
    """Analytics events become structured log lines once the handler is attached."""
    monkeypatch.setenv("LOGTAIL_ENABLED", "true")
    handler = _FakeHandler()
    setattr(handler, betterstack_logs._HANDLER_MARK, True)
    logging.root.addHandler(handler)
    module_logger = logging.getLogger("modules.core.betterstack_logs")
    module_logger.addHandler(handler)
    try:
        betterstack_logs.emit_analytics(
            "task.completed", level="info", unit_type="CUDA", isolation_sec=2.3, end_to_end_real_time_factor=0.72
        )
        assert handler.records[-1].getMessage() == "task.completed"
        assert handler.records[-1].event == "task.completed"
        assert handler.records[-1].unit_type == "CUDA"
        outbound = logging.makeLogRecord(handler.records[-1].__dict__)
        assert betterstack_logs._redact_record(outbound)
        assert outbound.isolation_sec == 2.3
        assert outbound.end_to_end_real_time_factor == 0.72
    finally:
        module_logger.removeHandler(handler)
        logging.root.removeHandler(handler)


def test_default_host_matches_the_configured_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """The ingesting host defaults to the project's Better Stack source."""
    monkeypatch.delenv("LOGTAIL_INGESTING_HOST", raising=False)
    assert betterstack_logs._ingesting_host() == f"https://{betterstack_logs.DEFAULT_INGESTING_HOST}"
    monkeypatch.setenv("LOGTAIL_INGESTING_HOST", "https://logs.example")
    assert betterstack_logs._ingesting_host() == "https://logs.example"
    monkeypatch.setenv("LOGTAIL_INGESTING_HOST", "http://logs.example")
    with pytest.raises(ValueError, match="HTTPS"):
        betterstack_logs._ingesting_host()


def test_build_handler_uses_logtail(monkeypatch: pytest.MonkeyPatch) -> None:
    """A configured token builds the real Logtail handler class."""
    monkeypatch.setenv("LOGTAIL_SOURCE_TOKEN", "token")
    built: dict[str, str] = {}

    def _make_handler(source_token: str, host: str, level: int, timeout: int, flush_timeout: int) -> _FakeHandler:
        assert timeout == flush_timeout == 2
        built["token"] = source_token
        built["host"] = host
        built["level"] = str(level)
        return _FakeHandler()

    monkeypatch.setattr(
        betterstack_logs.importlib,
        "import_module",
        lambda _name: SimpleNamespace(LogtailHandler=_make_handler),
    )
    handler = betterstack_logs._build_handler()
    assert isinstance(handler, _FakeHandler)
    assert built == {"token": "token", "host": f"https://{betterstack_logs.DEFAULT_INGESTING_HOST}", "level": str(logging.INFO)}


def test_logtail_reuses_one_worker_and_closes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A closed transport must not hold up repeated logging shutdown calls."""
    monkeypatch.setenv("LOGTAIL_SOURCE_TOKEN", "offline-test")
    handler = betterstack_logs._build_handler()
    assert isinstance(handler, LogtailHandler)
    monkeypatch.setattr(handler, "uploader", lambda _batch: SimpleNamespace(status_code=200))
    try:
        handler.handle(logging.makeLogRecord({"msg": "first"}))
        worker = handler.flush_thread
        assert worker is not None
        handler.handle(logging.makeLogRecord({"msg": "second"}))
        assert worker is handler.flush_thread
        assert worker.daemon
        handler.flush()
    finally:
        handler.close()
    handler.close()
    assert not worker.should_run
    assert handler.flush_thread is None


def test_logtail_outage_does_not_hold_interpreter_open() -> None:
    """Use a real interpreter shutdown and SDK retry loop without contacting an endpoint."""
    code = """
import logging
import os
import threading
from types import SimpleNamespace
from logtail.uploader import Uploader
from modules.core.betterstack_logs import _build_handler

attempted = threading.Event()
def unavailable(self, batch):
    attempted.set()
    return SimpleNamespace(status_code=500)

Uploader.__call__ = unavailable
os.environ["LOGTAIL_SOURCE_TOKEN"] = "offline-test"
handler = _build_handler()
handler.handle(logging.makeLogRecord({"msg": "offline", "levelno": logging.INFO}))
assert attempted.wait(3)
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=8)


def test_build_handler_handles_missing_or_broken_logtail(monkeypatch: pytest.MonkeyPatch) -> None:
    """Import and constructor failures disable shipping instead of crashing startup."""
    monkeypatch.setenv("LOGTAIL_SOURCE_TOKEN", "token")

    def _missing(_name: str) -> None:
        raise ImportError("missing")

    def _broken(**_kw: str) -> None:
        raise ValueError("bad host")

    monkeypatch.setattr(betterstack_logs.importlib, "import_module", _missing)
    assert betterstack_logs._build_handler() is None
    monkeypatch.setattr(
        betterstack_logs.importlib,
        "import_module",
        lambda _name: SimpleNamespace(LogtailHandler=_broken),
    )
    assert betterstack_logs._build_handler() is None


def test_emit_analytics_is_a_noop_without_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    """Analytics log lines are skipped when shipping is off or unattached."""
    monkeypatch.setenv("LOGTAIL_ENABLED", "false")
    betterstack_logs.emit_analytics("task.completed")
    monkeypatch.setenv("LOGTAIL_ENABLED", "true")
    betterstack_logs.emit_analytics("task.completed")
