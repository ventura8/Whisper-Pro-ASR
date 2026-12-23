"""Sentry reporting: scrubbed, catalogued events only. Opt-out behaviour: test_error_reporting_opt_out.py."""

import logging
import sys
import types
from typing import Any

import pytest
from fastapi.testclient import TestClient

from modules.api.routes import system as system_routes
from modules.core import betterstack_logs
from modules.monitoring import error_reporting, handled


@pytest.fixture(autouse=True)
def _reset_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(error_reporting._STATE, "sdk", None)
    monkeypatch.setitem(error_reporting._STATE, "tags", {})
    monkeypatch.setitem(error_reporting._STATE, "state_dir", "")
    for name in ("SENTRY_DSN", "SENTRY_ENVIRONMENT", "SENTRY_TRACES_SAMPLE_RATE", "SENTRY_PROFILES_SAMPLE_RATE"):
        monkeypatch.delenv(name, raising=False)
    # Reporting is on by default; only tests that install a fake SDK lift the opt-out.
    monkeypatch.setenv("SENTRY_ENABLED", "false")


class _Scope:
    def __init__(self):
        self.tags = {}

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def set_tag(self, key, value):
        self.tags[key] = value


def _fake_sdk(monkeypatch: pytest.MonkeyPatch) -> Any:
    sdk = types.SimpleNamespace(init_kwargs=None, messages=[], scope=_Scope())
    sdk.init = lambda **kw: setattr(sdk, "init_kwargs", kw)
    sdk.new_scope = lambda: sdk.scope
    sdk.capture_message = lambda msg, level: sdk.messages.append((msg, level))
    sdk.tags = {}
    sdk.set_tag = lambda key, value: sdk.tags.__setitem__(key, value)
    sdk.ignored = []
    monkeypatch.setitem(sys.modules, "sentry_sdk", sdk)
    sdk.ignored_events = []
    logging_mod = types.SimpleNamespace(
        ignore_logger=sdk.ignored.append,
        ignore_logger_for_events=sdk.ignored_events.append,
        LoggingIntegration=lambda **kw: ("logging", kw),
    )
    monkeypatch.setitem(sys.modules, "sentry_sdk.integrations.logging", logging_mod)
    return sdk


DSN = "https://k@o0.ingest.sentry.io/1"


def _enabled_fake(monkeypatch: pytest.MonkeyPatch) -> Any:
    sdk = _fake_sdk(monkeypatch)
    monkeypatch.delenv("SENTRY_ENABLED")
    monkeypatch.setenv("SENTRY_DSN", DSN)
    assert error_reporting.init("1.6.0") is True
    return sdk


def _capturing_route(monkeypatch: pytest.MonkeyPatch) -> list:
    seen: list = []
    monkeypatch.setattr(error_reporting, "is_enabled", lambda: True)
    monkeypatch.setattr(error_reporting, "capture_event", lambda name, **kw: seen.append((name, kw)))
    monkeypatch.setattr(system_routes, "_client_error_window", {"start": 0.0, "count": 0})
    return seen


def test_disabled_when_opted_out() -> None:
    assert error_reporting.init("1.6.0") is False
    assert error_reporting.is_enabled() is False
    error_reporting.capture_event("task.completed")
    error_reporting.set_runtime_context(engine="x")


def test_missing_sdk_keeps_reporting_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SENTRY_ENABLED")
    monkeypatch.setitem(sys.modules, "sentry_sdk", None)
    assert error_reporting.init("1.6.0") is False


def test_init_privacy_options(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = _enabled_fake(monkeypatch)
    assert sdk.init_kwargs["data_collection"]["user_info"] is False
    assert sdk.init_kwargs["before_breadcrumb"] is error_reporting.before_breadcrumb
    assert sdk.init_kwargs["release"] == "whisper-pro-asr@1.6.0"
    assert sdk.init_kwargs["attach_stacktrace"] is True


def test_init_logging_keeps_the_logs_channel_off(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = _enabled_fake(monkeypatch)
    expected = {"level": None, "breadcrumb_level": logging.INFO, "event_level": logging.ERROR}
    assert sdk.init_kwargs["integrations"] == [("logging", expected)]
    assert sdk.ignored == ["uvicorn.access"]
    assert set(sdk.ignored_events) == {"uvicorn.access", "modules.core.betterstack_logs.analytics"}


def test_init_clamps_the_traces_sample_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SENTRY_TRACES_SAMPLE_RATE", "7")
    assert _enabled_fake(monkeypatch).init_kwargs["traces_sample_rate"] == 1.0


def test_runtime_context_and_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = _enabled_fake(monkeypatch)
    error_reporting.set_runtime_context(engine="FASTER-WHISPER", device="cuda")
    assert sdk.tags == {"engine": "FASTER-WHISPER", "device": "cuda"}
    error_reporting.capture_event("task.failed", level="error", status_code=500)
    assert sdk.messages == [("task.failed", "error")]
    assert sdk.scope.tags == {"event": "task.failed", "status_code": "500"}


def test_bad_sample_rate_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    assert error_reporting._sample_rate("NOPE", "0.0") == 0.0
    monkeypatch.setenv("SENTRY_TRACES_SAMPLE_RATE", "abc")
    assert error_reporting._sample_rate("SENTRY_TRACES_SAMPLE_RATE", "0.25") == 0.25


def test_unknown_event_rejected() -> None:
    with pytest.raises(ValueError):
        error_reporting.capture_event("not.catalogued")


@pytest.mark.parametrize("name", ["app.started", "task.completed", "task.preempted"])
def test_info_events_reach_logs_without_opening_issues(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    sdk = _enabled_fake(monkeypatch)
    seen = []
    monkeypatch.setitem(error_reporting._STATE, "analytics_sink", lambda event, **kw: seen.append((event, kw)))
    error_reporting.capture_event(name, unit_type="CUDA")
    assert seen == [(name, {"level": "info", "unit_type": "CUDA", "release": "whisper-pro-asr@1.6.0"})]
    assert sdk.messages == []


@pytest.mark.parametrize(("name", "level"), [("engine.device_unavailable", "warning"), ("task.failed", "error")])
def test_actionable_events_reach_both_destinations_once(monkeypatch: pytest.MonkeyPatch, name: str, level: str) -> None:
    sdk = _enabled_fake(monkeypatch)
    seen = []
    monkeypatch.setitem(error_reporting._STATE, "analytics_sink", lambda event, **kw: seen.append((event, kw)))
    error_reporting.capture_event(name, level=level)
    assert seen == [(name, {"level": level, "release": "whisper-pro-asr@1.6.0"})]
    assert sdk.messages == [(name, level)]


def test_log_context_preserves_actual_execution_and_limits_runtime_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    _enabled_fake(monkeypatch)
    error_reporting.set_runtime_context(engine="FASTER-WHISPER", device="CUDA", cpu_count=8)
    seen = []
    monkeypatch.setitem(error_reporting._STATE, "analytics_sink", lambda _event, **kw: seen.append(kw))
    error_reporting.capture_event("task.completed", engine="INTEL-WHISPER", device="GPU")
    assert seen == [
        {
            "level": "info",
            "release": "whisper-pro-asr@1.6.0",
            "configured_engine": "FASTER-WHISPER",
            "configured_device": "CUDA",
            "engine": "INTEL-WHISPER",
            "device": "GPU",
        }
    ]


def test_logs_omit_empty_context_and_keep_event_specific_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    _enabled_fake(monkeypatch)
    monkeypatch.setitem(error_reporting._STATE, "version", "")
    error_reporting.set_runtime_context(engine="AUTO", device="")
    seen = []
    monkeypatch.setitem(error_reporting._STATE, "analytics_sink", lambda _event, **kw: seen.append(kw))
    error_reporting.capture_event("task.completed", configured_engine="CANARY")
    assert seen == [{"level": "info", "configured_engine": "CANARY"}]


def test_sdk_failure_still_delivers_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = _enabled_fake(monkeypatch)
    seen: list[str] = []

    def fail() -> None:
        raise RuntimeError("SDK unavailable")

    monkeypatch.setattr(sdk, "new_scope", fail)
    monkeypatch.setitem(error_reporting._STATE, "analytics_sink", lambda name, **_kw: seen.append(name))
    error_reporting.capture_event("task.failed", level="error")
    assert seen == ["task.failed"]


def test_capture_event_skips_logs_when_reporting_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Analytics stay off when crash reporting is disabled."""
    seen: list[str] = []
    monkeypatch.setitem(error_reporting._STATE, "sdk", None)
    error_reporting.register_analytics_sink(lambda name, **_kw: seen.append(name))
    try:
        error_reporting.capture_event("app.started")
    finally:
        error_reporting.register_analytics_sink(None)
    assert seen == []


def test_capture_failure_is_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = _fake_sdk(monkeypatch)

    def boom(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("network")

    sdk.capture_message = boom
    monkeypatch.setitem(error_reporting._STATE, "sdk", sdk)
    error_reporting.capture_event("task.failed", level="error")


def test_init_failure_keeps_the_service_up(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = _fake_sdk(monkeypatch)

    def reject(**_kw: Any) -> None:
        raise TypeError("Unknown option")

    sdk.init = reject
    monkeypatch.delenv("SENTRY_ENABLED")
    monkeypatch.setenv("SENTRY_DSN", DSN)
    assert error_reporting.init("1.6.0") is False
    assert not error_reporting.is_enabled()


def test_before_send_scrubs_request_and_user() -> None:
    event = {
        "request": {"data": "audio", "cookies": "c", "query_string": "q", "headers": {"Authorization": "x", "Accept": "a"}},
        "user": {"ip_address": "1.2.3.4"},
    }
    out = error_reporting.before_send(event, None)
    assert "data" not in out["request"]
    assert "user" not in out
    assert out["request"]["headers"] == {"Accept": "a"}


def test_before_send_drops_the_query_from_the_request_url() -> None:
    """The SDK also puts the query in request.url, where local_path would carry a media path."""
    event = {
        "request": {"url": "http://host/asr?local_path=/media/films/x.mkv&output=srt", "query_string": "local_path=/media/films/x.mkv"}
    }
    assert error_reporting.before_send(event, None)["request"]["url"] == "http://[host]/asr"


def test_before_send_redacts_every_tag() -> None:
    """Tags set outside this module's helpers are redacted on the way out too."""
    event = {"tags": {"source": "/media/films/x.mkv", "note": "api_key=SECRET /a/b.wav", "unit": "GPU"}}
    assert error_reporting.before_send(event, None)["tags"] == {"source": "[path]", "note": "api_key=[scrubbed] [path]", "unit": "GPU"}


def test_before_send_scrubs_extra() -> None:
    assert error_reporting.before_send({"extra": {"api_key": "s"}}, None)["extra"]["api_key"] == "[scrubbed]"
    assert error_reporting.before_send({"extra": {"api-key": "s"}}, None)["extra"]["api-key"] == "[scrubbed]"
    assert error_reporting.before_send({"extra": {"admin-api-key": "s"}}, None)["extra"]["admin-api-key"] == "[scrubbed]"
    assert error_reporting.before_send({"extra": None}, None) == {"extra": None}


def test_before_send_redacts_breadcrumbs() -> None:
    event = {"breadcrumbs": {"values": [{"message": "failed for /media/x.mkv", "data": {"p": 1}}, "junk"]}}
    crumb = error_reporting.before_send(event, None)["breadcrumbs"]["values"][0]
    assert crumb == {"message": "failed for [path]"}


def test_before_send_redacts_exceptions() -> None:
    event = {"exception": {"values": [{"value": "No such file: /media/x.mkv"}, {"value": ""}, "junk"]}}
    assert error_reporting.before_send(event, None)["exception"]["values"][0]["value"] == "No such file: [path]"


def test_before_send_redacts_log_messages() -> None:
    event = {"logentry": {"message": "token=abc", "formatted": "open /tmp/y", "params": ["/tmp/y"]}, "message": "/srv/z.wav"}
    out = error_reporting.before_send(event, None)
    assert out["logentry"] == {"message": "token=[scrubbed]", "formatted": "open [path]"}
    assert out["message"] == "[path]"


def test_before_breadcrumb_passes_messageless_crumbs() -> None:
    assert error_reporting.before_breadcrumb({"category": "x"}, None) == {"category": "x"}


def test_admin_audit_breadcrumbs_are_dropped() -> None:
    crumb = {"message": "[Security Audit] Admin action: 'x' | ClientPeer: 192.0.2.1 | X-Forwarded-For: unknown"}
    assert error_reporting.before_breadcrumb(crumb, None) is None


def test_redact_removes_paths_and_secrets() -> None:
    text = error_reporting.redact("convert /data/media/movie.mkv failed: api_key=SECRET at C:\\in\\a.wav")
    assert "/data" not in text
    assert "SECRET" not in text
    assert "a.wav" not in text
    assert "[path]" in text
    assert "api_key=[scrubbed]" in text


def test_redact_removes_whole_paths_with_spaces() -> None:
    assert error_reporting.redact("opening /media/My Secret Movie.mkv failed") == "opening [path] failed"


@pytest.mark.parametrize("path", ["../private/Jane.raw", "./Jane.raw", r"..\private\Jane.raw", "../../Jane.raw"])
def test_relative_paths_are_private(path: str) -> None:
    assert error_reporting.redact(f"failed: {path}") == "failed: [path]"


@pytest.mark.parametrize("path", ["/tmp/a.b/private/upload.wav", r"C:\cache.v2\private\upload.tmp", "/tmp/v1.2.3/private"])
def test_dotted_directories_do_not_end_path_redaction(path: str) -> None:
    assert error_reporting.redact(f"failed: {path}") == "failed: [path]"


@pytest.mark.parametrize("scheme", ["Bearer", "basic", "Token"])
def test_scrub_complete_authorization_header(scheme: str) -> None:
    assert error_reporting.redact(f"Authorization: {scheme} abc/def== failed") == "Authorization=[scrubbed] failed"


def test_redact_dotted_directory_run_without_repeated_suffix_scans() -> None:
    paths = "/a.b/ " * 8000
    expected = "[path] " * 8000
    message = f"open /a.b/My Movie.mkv then {paths}\nnext '/c.d/Private Folder' and /e.f/Other Clip.wav"
    assert error_reporting.redact(message) == f"open [path] then {expected}\nnext '[path]' and [path]"


def test_redact_long_word_run() -> None:
    words = "word " * 10000
    assert error_reporting.redact(words) == words
    assert error_reporting.redact(words + "Movie.wav") == "[file]"


def test_redact_removes_bare_file_names() -> None:
    assert error_reporting.redact("Stream analysis: private-interview.WAV (3m)") == "Stream analysis: [file] (3m)"


def test_redact_removes_compressed_ipv6() -> None:
    assert error_reporting.redact("[Source: 2001:db8::1] and ::1 done") == "[Source: [ip]] and [ip] done"
    assert error_reporting.redact("peer 2001:db8:abcd:1234::5678 end") == "peer [ip] end"


def test_redact_keeps_a_route_from_swallowing_a_client_ip() -> None:
    """A request-start line must not treat /asr plus a dotted IPv4 as one filesystem path."""
    assert error_reporting.redact(">>> POST /asr [Source: 203.0.113.44]") == ">>> POST [path] [Source: [ip]]"
    assert "203.0" not in error_reporting.redact(">>> POST /asr 203.0.113.44")


def test_redact_removes_ip_addresses_but_not_times() -> None:
    text = error_reporting.redact("peer 192.0.2.1 and 2001:db8:0:0:1 at 12:30:45")
    assert text == "peer [ip] and [ip] at 12:30:45"


def test_tag_values_are_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    sdk = _enabled_fake(monkeypatch)
    error_reporting.capture_event("task.failed", level="error", reason="api_key=SECRET /a/b.wav")
    assert sdk.scope.tags["reason"] == "api_key=[scrubbed] [path]"


def test_client_error_route_forwards_only_allowlisted_fields(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _capturing_route(monkeypatch)
    assert client.post("/system/client-error", json={"kind": "error", "message": "m", "page": "/d"}).status_code == 204
    assert seen == [("dashboard.js_error", {"level": "error", "kind": "error", "page": "other"})]


@pytest.mark.parametrize(
    "body",
    [b"not json", b"[1]", b"x" * 5000, b"[" * 2000 + b"]" * 2000, b""],
    ids=["not-json", "not-object", "oversized", "too-deep", "empty"],
)
def test_client_error_route_rejects_bad_bodies(client: TestClient, monkeypatch: pytest.MonkeyPatch, body: bytes) -> None:
    seen = _capturing_route(monkeypatch)
    assert client.post("/system/client-error", content=body).status_code == 204
    assert not seen


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"kind": "unhandledrejection", "page": "/analytics"}, ("unhandledrejection", "analytics")),
        ({"kind": "error", "page": "/system/analytics"}, ("error", "analytics")),
        ({"kind": "error", "page": "/"}, ("error", "dashboard")),
        ({"kind": "sensitive-text", "page": "/secret/path"}, ("other", "other")),
        ({"kind": ["x"], "page": 7}, ("other", "other")),
    ],
)
def test_client_error_route_allowlists_kind_and_page(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, payload: dict, expected: tuple
) -> None:
    seen = _capturing_route(monkeypatch)
    client.post("/system/client-error", json=payload)
    assert seen[0][1]["kind"] == expected[0]
    assert seen[0][1]["page"] == expected[1]


def test_client_error_route_is_rate_limited(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _capturing_route(monkeypatch)
    for _ in range(system_routes._CLIENT_ERROR_PER_MINUTE + 5):
        assert client.post("/system/client-error", json={"kind": "error"}).status_code == 204
    assert len(seen) == system_routes._CLIENT_ERROR_PER_MINUTE


class _MemoryTransport:
    """Collects envelopes in memory instead of sending them."""

    def __init__(self) -> None:
        self.envelopes: list = []

    def items(self) -> list:
        return [item for envelope in self.envelopes for item in envelope.items]

    def item_types(self) -> list:
        return [item.type for item in self.items()]

    def events(self) -> list:
        return [item.payload.json for item in self.items() if item.type == "event"]


def _real_sdk_with_memory_transport() -> tuple[Any, _MemoryTransport]:
    sentry_sdk = pytest.importorskip("sentry_sdk")
    sentry_logging = pytest.importorskip("sentry_sdk.integrations.logging")
    transport_mod = pytest.importorskip("sentry_sdk.transport")
    memory = _MemoryTransport()

    class Transport(transport_mod.Transport):
        def capture_envelope(self, envelope: Any) -> None:
            memory.envelopes.append(envelope)

    options = error_reporting._init_options(DSN, "1.6.0", sentry_logging)
    sentry_sdk.init(**options, transport=Transport)
    return sentry_sdk, memory


def test_real_sdk_does_not_duplicate_structured_logs(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Run the actual logging integration with local capture at both destinations."""
    sdk, memory = _real_sdk_with_memory_transport()
    monkeypatch.setenv("LOGTAIL_ENABLED", "true")
    monkeypatch.setattr(betterstack_logs, "_attached_handler", lambda: caplog.handler)
    monkeypatch.setitem(error_reporting._STATE, "analytics_sink", betterstack_logs.emit_analytics)
    caplog.set_level(logging.INFO, logger=error_reporting.ANALYTICS_LOGGER)
    try:
        with monkeypatch.context() as startup:
            # Keep the in-memory transport while installing production logger exclusions.
            startup.setattr(sdk, "init", lambda **_kwargs: None)
            assert error_reporting._start(DSN)
        error_reporting.capture_event("app.started")
        error_reporting.capture_event("task.failed", level="error")
        sdk.flush()
    finally:
        sdk.init(dsn=None)
    assert [r.event for r in caplog.records if r.name == error_reporting.ANALYTICS_LOGGER] == ["app.started", "task.failed"]
    assert [event["message"] for event in memory.events()] == ["task.failed"]


def test_real_sdk_reports_only_safe_fallback_details(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inspect an actual SDK envelope without transmitting any data."""
    sdk, memory = _real_sdk_with_memory_transport()
    monkeypatch.setitem(error_reporting._STATE, "sdk", sdk)
    monkeypatch.setattr(handled, "_LAST", {})
    try:
        sdk.add_breadcrumb(message="private content")
        handled.record("gap.decode", RuntimeError("private content"))
        handled.record("gap.decode", RuntimeError("another request"))
        sdk.flush()
    finally:
        sdk.init(dsn=None)
    events = memory.events()
    assert len(events) == 1
    assert events[0]["exception"]["values"][0]["type"] == "RuntimeError"
    assert events[0]["tags"]["fallback_stage"] == "gap.decode"
    assert "private content" not in str(events)


def test_init_options_are_accepted_by_the_real_sdk() -> None:
    """The pinned sentry-sdk itself validates every keyword (a fake would accept anything)."""
    sentry_sdk, _ = _real_sdk_with_memory_transport()
    sentry_sdk.init(dsn=None)


def test_real_sdk_sends_no_logs_and_redacts_error_events() -> None:
    sentry_sdk, memory = _real_sdk_with_memory_transport()
    try:
        probe = logging.getLogger("wpa.sentry.probe")
        # Built at runtime, so the stack frame's source context line holds no file name.
        hidden = "".join(["Hid", "den"])
        probe.info("Stream analysis: %s-name.wav", hidden)
        probe.error("conversion failed for /media/My %s.mkv", hidden)
        sentry_sdk.flush()
    finally:
        sentry_sdk.init(dsn=None)
    assert "log" not in memory.item_types()
    events = memory.events()
    assert len(events) == 1
    assert "Hidden" not in str(events[0])


def test_real_sdk_scrubs_upload_paths_and_authorization_across_events() -> None:
    sdk, memory = _real_sdk_with_memory_transport()
    try:
        probe = logging.getLogger("wpa.sentry.probe")
        hidden = "".join(["Private", "Sentinel"])
        probe.warning("Authorization: Bearer %s", hidden)
        for path in (f"/tmp/a.b/{hidden}/upload.tmp", f"/tmp/Very {hidden}"):
            try:
                raise PermissionError(13, "Permission denied", path)
            except PermissionError as exc:
                probe.exception("Upload failed: %s", exc)
        sdk.flush()
    finally:
        sdk.init(dsn=None)
    _assert_private_events(memory.events(), hidden)


def _assert_private_events(events: list, hidden: str) -> None:
    assert len(events) == 2
    assert hidden not in str(events)
    frames = events[0]["exception"]["values"][-1]["stacktrace"]["frames"]
    assert frames[-1]["lineno"] > 0
    assert all({"abs_path", "filename"}.isdisjoint(frame) for frame in frames)


def test_before_send_strips_top_level_and_thread_frame_paths() -> None:
    def stack() -> dict:
        return {"frames": [{"abs_path": "/private/app.py", "filename": "folder/app.py", "package": "/private", "function": "run"}]}

    event = {"stacktrace": stack(), "threads": {"values": [{"raw_stacktrace": stack(), "stacktrace": stack()}]}}
    error_reporting.before_send(event, None)
    assert event["stacktrace"]["frames"] == [{"function": "run"}]
    assert event["threads"]["values"][0]["raw_stacktrace"] == event["stacktrace"]
    assert event["threads"]["values"][0]["stacktrace"] == event["stacktrace"]


def test_real_sdk_drops_client_ip_headers_from_request_context() -> None:
    """The FastAPI integration attaches request headers itself; X-Forwarded-For/X-Real-IP must not survive."""
    sentry_sdk, memory = _real_sdk_with_memory_transport()
    try:
        with sentry_sdk.new_scope() as scope:
            scope.set_context("probe", {})
            scope.add_event_processor(_request_event_processor)
            sentry_sdk.capture_message("dashboard.js_error")
        sentry_sdk.flush()
    finally:
        sentry_sdk.init(dsn=None)
    events = memory.events()
    assert len(events) == 1
    headers = events[0]["request"]["headers"]
    assert headers == {"Accept": "*/*"}
    assert "203.0.113.7" not in str(events[0])
    assert "198.51.100.9" not in str(events[0])


def _request_event_processor(event: dict, _hint: Any) -> dict:
    """Attach request data the way the FastAPI integration does."""
    event["request"] = {
        "url": "http://host/system/client-error",
        "method": "POST",
        "headers": {"Accept": "*/*", "X-Forwarded-For": "203.0.113.7", "X-Real-IP": "198.51.100.9", "User-Agent": "ua"},
        "env": {"REMOTE_ADDR": "203.0.113.7"},
    }
    return event


def test_redact_leaves_huggingface_repo_ids_readable() -> None:
    text = "Faster-Whisper Model (Systran/faster-whisper-large-v3)"
    assert error_reporting.redact(text) == text


def test_before_send_keeps_info_analytics() -> None:
    event = {"message": "task.completed", "level": "info", "tags": {"event": "task.completed", "unit_type": "CUDA"}}
    kept = error_reporting.before_send(event, None)
    assert kept is not None
    assert kept["message"] == "task.completed"
    assert kept["tags"]["event"] == "task.completed"


def test_before_send_keeps_error_analytics() -> None:
    event = {"message": "task.failed", "level": "error", "tags": {"event": "task.failed", "status_code": "500"}}
    kept = error_reporting.before_send(event, None)
    assert kept is not None
    assert kept["message"] == "task.failed"


def test_before_send_redacts_task_ctx_filenames() -> None:
    event = {"extra": {"task_ctx": "[Top Gear Episode.mkv]", "note": "opened /media/x.mkv"}}
    extra = error_reporting.before_send(event, None)["extra"]
    assert extra["task_ctx"] == "[task]"
    assert extra["note"] == "opened [path]"


def test_before_send_leaves_the_v1_6_1_task_and_hardware_tags_readable() -> None:
    """Every tag is redacted, but 1.6.1's coarse task and hardware tags carry nothing to remove."""
    tags = {
        "hardware_units": "Intel(R) Arc(TM) A380 Graphics (dGPU)",
        "unit_types": "GPU",
        "unit_name": "Intel(R) Arc(TM) A380 Graphics (dGPU)",
        "build_target": "intel",
        "endpoint": "asr",
        "language": "en",
        "cpu_count": "8",
        "speed": "0.09",
    }
    assert error_reporting.before_send({"tags": dict(tags)}, None)["tags"] == tags
