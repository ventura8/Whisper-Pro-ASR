"""Opt-in Sentry reporting: disabled by default, scrubbed, catalogued events only."""

import sys
import types

import pytest

from modules.monitoring import error_reporting


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch):
    monkeypatch.setitem(error_reporting._STATE, "sdk", None)
    for name in ("SENTRY_DSN", "SENTRY_ENVIRONMENT", "SENTRY_TRACES_SAMPLE_RATE"):
        monkeypatch.delenv(name, raising=False)


class _Scope:
    def __init__(self):
        self.tags = {}

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def set_tag(self, key, value):
        self.tags[key] = value


def _fake_sdk(monkeypatch):
    sdk = types.SimpleNamespace(init_kwargs=None, messages=[], scope=_Scope())
    sdk.init = lambda **kw: setattr(sdk, "init_kwargs", kw)
    sdk.new_scope = lambda: sdk.scope
    sdk.capture_message = lambda msg, level: sdk.messages.append((msg, level))
    sdk.tags = {}
    sdk.set_tag = lambda key, value: sdk.tags.__setitem__(key, value)
    sdk.ignored = []
    monkeypatch.setitem(sys.modules, "sentry_sdk", sdk)
    monkeypatch.setitem(sys.modules, "sentry_sdk.integrations.logging", types.SimpleNamespace(ignore_logger=sdk.ignored.append))
    return sdk


def test_disabled_without_dsn():
    assert error_reporting.init("1.6.0") is False
    assert error_reporting.is_enabled() is False
    error_reporting.capture_event("task.completed")
    error_reporting.set_runtime_context(engine="x")


def test_missing_sdk_keeps_reporting_off(monkeypatch):
    monkeypatch.setenv("SENTRY_DSN", "https://k@example.invalid/1")
    monkeypatch.setitem(sys.modules, "sentry_sdk", None)
    assert error_reporting.init("1.6.0") is False


def test_init_and_capture(monkeypatch):
    sdk = _fake_sdk(monkeypatch)
    monkeypatch.setenv("SENTRY_DSN", "https://k@example.invalid/1")
    monkeypatch.setenv("SENTRY_TRACES_SAMPLE_RATE", "7")
    assert error_reporting.init("1.6.0") is True
    assert sdk.init_kwargs["send_default_pii"] is False
    assert sdk.init_kwargs["release"] == "whisper-pro-asr@1.6.0"
    assert sdk.init_kwargs["traces_sample_rate"] == 1.0
    assert sdk.init_kwargs["attach_stacktrace"] is True
    assert sdk.ignored == ["uvicorn.access"]
    error_reporting.set_runtime_context(engine="FASTER-WHISPER", device="cuda")
    assert sdk.tags == {"engine": "FASTER-WHISPER", "device": "cuda"}
    error_reporting.capture_event("task.failed", level="error", status_code=500)
    assert sdk.messages == [("task.failed", "error")]
    assert sdk.scope.tags == {"event": "task.failed", "status_code": "500"}


def test_bad_sample_rate_falls_back(monkeypatch):
    assert error_reporting._sample_rate("NOPE", "0.0") == 0.0
    monkeypatch.setenv("SENTRY_TRACES_SAMPLE_RATE", "abc")
    assert error_reporting._sample_rate("SENTRY_TRACES_SAMPLE_RATE", "0.25") == 0.25


def test_unknown_event_rejected():
    with pytest.raises(ValueError):
        error_reporting.capture_event("not.catalogued")


def test_capture_failure_is_swallowed(monkeypatch):
    sdk = _fake_sdk(monkeypatch)

    def boom(*_a, **_k):
        raise RuntimeError("network")

    sdk.capture_message = boom
    monkeypatch.setitem(error_reporting._STATE, "sdk", sdk)
    error_reporting.capture_event("app.started")


def test_before_send_scrubs_pii():
    event = {
        "request": {"data": "audio", "cookies": "c", "query_string": "q", "headers": {"Authorization": "x", "Accept": "a"}},
        "user": {"ip_address": "1.2.3.4"},
        "extra": {"api_key": "s"},
    }
    out = error_reporting.before_send(event, None)
    assert "data" not in out["request"] and "user" not in out
    assert out["request"]["headers"] == {"Authorization": "[scrubbed]", "Accept": "a"}
    assert out["extra"]["api_key"] == "[scrubbed]"
    assert error_reporting.before_send({"extra": None}, None) == {"extra": None}


def test_client_error_route(client, monkeypatch):
    seen = []
    monkeypatch.setattr(error_reporting, "is_enabled", lambda: True)
    monkeypatch.setattr(error_reporting, "capture_event", lambda name, **kw: seen.append((name, kw)))
    assert client.post("/system/client-error", json={"kind": "error", "message": "m", "page": "/d"}).status_code == 204
    assert client.post("/system/client-error", content=b"not json").status_code == 204
    assert client.post("/system/client-error", json=[1]).status_code == 204
    assert client.post("/system/client-error", content=b"x" * 5000).status_code == 204
    assert [name for name, _ in seen] == ["dashboard.js_error"]
    assert seen[0][1]["message"] == "m"
