"""Sentry is on by default; operators opt out by environment or from the dashboard."""

import json
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from modules.api.routes import system as system_routes
from modules.monitoring import error_reporting

# Same-origin anti-CSRF headers: admin routes need them when no ADMIN_API_KEY is configured.
_ADMIN = {"Origin": "http://localhost", "Host": "localhost"}


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(error_reporting._STATE, "sdk", None)
    monkeypatch.setitem(error_reporting._STATE, "tags", {})
    monkeypatch.setitem(error_reporting._STATE, "state_dir", str(tmp_path))
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    # Locked off until a test installs a fake SDK, so app start-up in the `client` fixture never reaches the real Sentry.
    monkeypatch.setenv("SENTRY_ENABLED", "false")


class _Client:
    def __init__(self) -> None:
        self.closed = False

    def close(self, timeout: float) -> None:
        self.closed = timeout > 0


def _fake_sdk(monkeypatch: pytest.MonkeyPatch) -> Any:
    sdk = types.SimpleNamespace(init_kwargs=None, client=_Client())
    sdk.init = lambda **kw: setattr(sdk, "init_kwargs", kw)
    sdk.get_client = lambda: sdk.client
    sdk.tags = {}
    sdk.set_tag = sdk.tags.__setitem__
    monkeypatch.setitem(sys.modules, "sentry_sdk", sdk)
    logging_mod = types.SimpleNamespace(
        ignore_logger=lambda _name: None,
        ignore_logger_for_events=lambda _name: None,
        LoggingIntegration=lambda **kw: ("logging", kw),
    )
    monkeypatch.setitem(sys.modules, "sentry_sdk.integrations.logging", logging_mod)
    monkeypatch.delenv("SENTRY_ENABLED")
    return sdk


def test_reporting_is_on_by_default_with_the_project_dsn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sdk = _fake_sdk(monkeypatch)
    assert error_reporting.init("1.6.1", str(tmp_path)) is True
    assert sdk.init_kwargs["dsn"] == error_reporting.DEFAULT_DSN
    assert error_reporting.settings() == {"enabled": True, "locked": False}


def test_sentry_dsn_overrides_the_project_dsn(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sdk = _fake_sdk(monkeypatch)
    monkeypatch.setenv("SENTRY_DSN", "https://own@o1.ingest.sentry.io/2")
    error_reporting.init("1.6.1", str(tmp_path))
    assert sdk.init_kwargs["dsn"] == "https://own@o1.ingest.sentry.io/2"


@pytest.mark.parametrize("value", ["false", "0", "no", "OFF"])
def test_environment_opt_out_locks_reporting_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, value: str) -> None:
    sdk = _fake_sdk(monkeypatch)
    monkeypatch.setenv("SENTRY_ENABLED", value)
    assert error_reporting.init("1.6.1", str(tmp_path)) is False
    assert sdk.init_kwargs is None
    assert error_reporting.settings() == {"enabled": False, "locked": True}
    with pytest.raises(error_reporting.ReportingSwitchError):
        error_reporting.set_enabled(True)


def test_dashboard_opt_out_persists_across_restarts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sdk = _fake_sdk(monkeypatch)
    error_reporting.init("1.6.1", str(tmp_path))
    error_reporting.set_enabled(False)
    assert sdk.client.closed is True
    assert error_reporting.is_enabled() is False
    seen: list[str] = []
    monkeypatch.setitem(error_reporting._STATE, "analytics_sink", lambda event, **_kw: seen.append(event))
    error_reporting.capture_event("task.completed")
    error_reporting.capture_event("task.failed", level="error")
    assert seen == []
    assert json.loads((tmp_path / "sentry_preference.json").read_text()) == {"enabled": False}

    sdk.init_kwargs = None
    assert error_reporting.init("1.6.1", str(tmp_path)) is False
    assert sdk.init_kwargs is None


def test_dashboard_opt_in_starts_reporting_again(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_sdk(monkeypatch)
    (tmp_path / "sentry_preference.json").write_text('{"enabled": false}')
    error_reporting.init("1.6.1", str(tmp_path))
    error_reporting.set_enabled(True)
    assert error_reporting.is_enabled() is True


def test_repeated_switch_values_are_no_ops(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_sdk(monkeypatch)
    error_reporting.init("1.6.1", str(tmp_path))
    error_reporting.set_enabled(True)
    error_reporting.set_enabled(False)
    error_reporting.set_enabled(False)
    assert error_reporting.is_enabled() is False


def test_a_failing_client_close_still_turns_reporting_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sdk = _fake_sdk(monkeypatch)
    error_reporting.init("1.6.1", str(tmp_path))

    def boom() -> Any:
        raise RuntimeError("closed already")

    sdk.get_client = boom
    error_reporting.set_enabled(False)
    assert error_reporting.is_enabled() is False


@pytest.mark.parametrize("content", ["not json", "[]"])
def test_a_choice_that_cannot_be_read_may_be_an_opt_out(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: str) -> None:
    monkeypatch.delenv("SENTRY_ENABLED")
    assert error_reporting.wanted() is True, "never saved"
    (tmp_path / "sentry_preference.json").write_text(content)
    assert error_reporting.wanted() is False


def test_a_failed_save_still_turns_reporting_off_and_keeps_the_old_choice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sdk = _fake_sdk(monkeypatch)
    saved = tmp_path / "sentry_preference.json"
    saved.write_text('{"enabled": false}')
    assert error_reporting.init("1.6.1", str(tmp_path)) is False
    assert error_reporting._start("https://k@o0.ingest.sentry.io/1") is True  # active while the opt-out is on disk
    monkeypatch.setattr(error_reporting.os, "replace", _raise_os_error)
    with pytest.raises(OSError):
        error_reporting.set_enabled(False)
    assert error_reporting.is_enabled() is False
    assert saved.read_text() == '{"enabled": false}'  # the old opt-out survived, untouched
    assert sorted(p.name for p in tmp_path.iterdir()) == ["installation_id", "sentry_preference.json"]  # no temp file left
    sdk.init_kwargs = None
    assert error_reporting.init("1.6.1", str(tmp_path)) is False  # restart: still opted out
    assert sdk.init_kwargs is None


def _raise_os_error(*_args: Any) -> None:
    raise OSError("read-only volume")


def test_concurrent_switch_changes_are_serialised(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A second change waits for the first to finish saving and applying, so the two never interleave."""
    _fake_sdk(monkeypatch)
    error_reporting.init("1.6.1", str(tmp_path))
    real_write = error_reporting._write_preference
    first_writing, release_first = threading.Event(), threading.Event()
    order: list[str] = []

    def slow_write(enabled: bool) -> None:
        order.append(f"write {enabled}")
        if not enabled:
            first_writing.set()
            assert release_first.wait(5)
        real_write(enabled)

    monkeypatch.setattr(error_reporting, "_write_preference", slow_write)
    first = threading.Thread(target=error_reporting.set_enabled, args=(False,))
    first.start()
    assert first_writing.wait(5)
    second = threading.Thread(target=error_reporting.set_enabled, args=(True,))
    second.start()
    second.join(0.2)
    assert second.is_alive()  # blocked behind the first transaction
    assert order == ["write False"]
    release_first.set()
    first.join(5)
    second.join(5)
    assert order == ["write False", "write True"]
    assert error_reporting.is_enabled() is True
    assert json.loads((tmp_path / "sentry_preference.json").read_text()) == {"enabled": True}


def test_no_state_dir_means_nothing_to_save(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(error_reporting._STATE, "state_dir", "")
    error_reporting._write_preference(False)
    assert error_reporting._preference_path() == ""


def test_a_failed_start_is_reported_to_the_caller(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sdk = _fake_sdk(monkeypatch)
    (tmp_path / "sentry_preference.json").write_text('{"enabled": false}')
    error_reporting.init("1.6.1", str(tmp_path))

    def reject(**_kw: Any) -> None:
        raise TypeError("bad option")

    sdk.init = reject
    with pytest.raises(error_reporting.ReportingSwitchError):
        error_reporting.set_enabled(True)
    assert error_reporting.is_enabled() is False


def test_runtime_tags_are_restored_after_a_dashboard_re_enable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sdk = _fake_sdk(monkeypatch)
    (tmp_path / "sentry_preference.json").write_text('{"enabled": false}')
    assert error_reporting.init("1.6.1", str(tmp_path)) is False
    error_reporting.set_runtime_context(engine="FASTER-WHISPER", cpu_count=8)
    assert not sdk.tags
    error_reporting.set_enabled(True)
    assert sdk.tags == {"engine": "FASTER-WHISPER", "cpu_count": "8"}


def test_settings_route_returns_an_error_when_the_switch_fails(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_enabled: bool) -> None:
        raise error_reporting.ReportingSwitchError("could not start")

    monkeypatch.setattr(error_reporting, "set_enabled", fail)
    response = client.post("/system/settings", json={"crash_reporting_enabled": False}, headers=_ADMIN)
    assert response.status_code == 500
    assert response.json()["error"].startswith("Service error (error id ")
    assert "could not start" not in response.json()["error"]


def test_settings_route_reports_and_changes_the_switch(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list = []
    monkeypatch.setattr(error_reporting, "set_enabled", calls.append)
    assert "CRASH_REPORTING" in client.get("/system/settings", headers=_ADMIN).json()
    response = client.post("/system/settings", json={"crash_reporting_enabled": False}, headers=_ADMIN)
    assert response.status_code == 200
    assert calls == [False]


@pytest.mark.parametrize("value", ["false", 0, None])
def test_settings_route_rejects_a_non_boolean_switch(client: TestClient, value: Any) -> None:
    assert client.post("/system/settings", json={"crash_reporting_enabled": value}, headers=_ADMIN).status_code == 400


def test_settings_route_refuses_to_enable_when_locked(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTRY_ENABLED", "false")
    assert client.post("/system/settings", json={"crash_reporting_enabled": True}, headers=_ADMIN).status_code == 409
    assert system_routes._validate_crash_reporting({"crash_reporting_enabled": False}) is None


def test_runtime_tags_go_to_the_global_scope(monkeypatch):
    """A re-enable inside a request must not leave the tags on that request's scope only."""
    global_tags = {}
    sdk = types.SimpleNamespace(
        set_tag=lambda key, value: pytest.fail("tags must not go to the request scope"),
        get_global_scope=lambda: types.SimpleNamespace(set_tag=global_tags.__setitem__),
    )
    monkeypatch.setitem(error_reporting._STATE, "sdk", sdk)
    error_reporting.set_runtime_context(engine="FASTER-WHISPER")
    assert global_tags == {"engine": "FASTER-WHISPER"}


def test_build_target_falls_back_to_the_image_edition(monkeypatch: pytest.MonkeyPatch) -> None:
    """Published images set WHISPER_IMAGE_EDITION, not BUILD_TARGET (a compose build arg)."""
    monkeypatch.delenv("BUILD_TARGET", raising=False)
    monkeypatch.setenv("WHISPER_IMAGE_EDITION", "cpu")
    assert error_reporting.build_target() == "cpu"
    monkeypatch.setenv("BUILD_TARGET", "nvidia")
    assert error_reporting.build_target() == "nvidia"
    monkeypatch.delenv("BUILD_TARGET")
    monkeypatch.delenv("WHISPER_IMAGE_EDITION")
    assert error_reporting.build_target() == ""
