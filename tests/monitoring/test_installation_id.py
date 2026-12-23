"""The anonymous installation id behind per-installation counts."""

import uuid

from modules.monitoring import error_reporting, installation_id


def test_the_id_is_random_and_survives_a_restart(tmp_path):
    """One installation keeps its id; another gets its own."""
    first = installation_id.load(str(tmp_path))
    assert uuid.UUID(first).version == 4
    assert installation_id.load(str(tmp_path)) == first
    assert [item.name for item in tmp_path.iterdir()] == [installation_id.FILE_NAME]
    other = tmp_path / "other"
    other.mkdir()
    assert installation_id.load(str(other)) != first


def test_a_damaged_id_is_replaced(tmp_path):
    """Whatever is in the file, only a UUID is ever sent."""
    (tmp_path / installation_id.FILE_NAME).write_text("someone@example.com", encoding="utf-8")
    assert uuid.UUID(installation_id.load(str(tmp_path)))


def test_an_id_that_cannot_be_kept_is_not_used(tmp_path):
    """A new id on every start would count one installation many times."""
    assert installation_id.load("") == ""
    assert installation_id.load(str(tmp_path / "missing")) == ""


def test_reports_carry_only_the_id_as_the_user(monkeypatch):
    """Whatever user data the SDK attached is dropped first."""
    monkeypatch.setitem(error_reporting._STATE, "installation_id", "5b0c0e3e-7a52-4a55-9d0c-3f1f2f4f8a11")
    event = {"user": {"ip_address": "203.0.113.9", "email": "a@example.com"}}
    assert error_reporting.before_send(event, None) == {"user": {"id": "5b0c0e3e-7a52-4a55-9d0c-3f1f2f4f8a11"}}
    monkeypatch.setitem(error_reporting._STATE, "installation_id", "")
    assert error_reporting.before_send({"user": {"id": "x"}}, None) == {}


def test_opting_out_creates_no_id(monkeypatch, tmp_path):
    """Nothing is generated for an installation that does not report."""
    monkeypatch.setenv("SENTRY_ENABLED", "false")
    assert not error_reporting.init("1.0.0", str(tmp_path))
    assert not list(tmp_path.iterdir())
