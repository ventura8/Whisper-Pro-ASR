"""Sentry is on by default; operators opt out by environment or from the dashboard."""

import json
import sys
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
    assert error_reporting.set_enabled(True) is False


def test_dashboard_opt_out_persists_across_restarts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sdk = _fake_sdk(monkeypatch)
    error_reporting.init("1.6.1", str(tmp_path))
    assert error_reporting.set_enabled(False) is True
    assert sdk.client.closed is True
    assert error_reporting.is_enabled() is False
    assert json.loads((tmp_path / "sentry_preference.json").read_text()) == {"enabled": False}

    sdk.init_kwargs = None
    assert error_reporting.init("1.6.1", str(tmp_path)) is False
    assert sdk.init_kwargs is None


def test_dashboard_opt_in_starts_reporting_again(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_sdk(monkeypatch)
    (tmp_path / "sentry_preference.json").write_text('{"enabled": false}')
    error_reporting.init("1.6.1", str(tmp_path))
    assert error_reporting.set_enabled(True) is True
    assert error_reporting.is_enabled() is True


def test_repeated_switch_values_are_no_ops(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_sdk(monkeypatch)
    error_reporting.init("1.6.1", str(tmp_path))
    assert error_reporting.set_enabled(True) is True
    assert error_reporting.set_enabled(False) is True
    assert error_reporting.set_enabled(False) is True
    assert error_reporting.is_enabled() is False


def test_a_failing_client_close_still_turns_reporting_off(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sdk = _fake_sdk(monkeypatch)
    error_reporting.init("1.6.1", str(tmp_path))

    def boom() -> Any:
        raise RuntimeError("closed already")

    sdk.get_client = boom
    error_reporting.set_enabled(False)
    assert error_reporting.is_enabled() is False


@pytest.mark.parametrize("content", ["not json", "[]", '{"enabled": "yes"}'])
def test_unreadable_preference_keeps_the_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: str) -> None:
    monkeypatch.delenv("SENTRY_ENABLED")
    (tmp_path / "sentry_preference.json").write_text(content)
    assert error_reporting.wanted() is True


def test_unwritable_preference_is_logged_not_raised(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(error_reporting._STATE, "state_dir", str(tmp_path / "missing"))
    error_reporting._write_preference(False)
    monkeypatch.setitem(error_reporting._STATE, "state_dir", "")
    error_reporting._write_preference(False)
    assert not (tmp_path / "missing").exists()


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
