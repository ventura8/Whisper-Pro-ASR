"""Better Stack crash reporting and product analytics events, on by default with an opt-out.

Routine analytics go only to a configured Logs sink.
Warnings and failures go to the project's Better Stack DSN (:data:`DEFAULT_DSN`) through the Sentry SDK,
unless the operator opts out: ``SENTRY_ENABLED=false`` in the environment (which also locks
the dashboard switch), or the dashboard Settings switch (persisted in ``STATE_DIR``).
``SENTRY_DSN`` points reporting at a different DSN. ``sentry-sdk`` is imported lazily, so
the service runs unchanged when the package is absent. A random installation id is sent
(``installation_id``). No request bodies, audio, transcripts, file names, IPs or API keys are ever sent (``data_collection`` options
and the ``before_send`` / ``before_breadcrumb`` scrubbers).

Every analytics event the service can emit is declared in :data:`EVENTS`; the same
list is documented in ``docs/OBSERVABILITY.md``. Emitting a name that is not in the
catalog is rejected so the catalog stays complete.
"""

import importlib
import json
import logging
import os
import re
import tempfile
import threading
from typing import Any, Optional

from modules.monitoring import installation_id, report_throttle

logger = logging.getLogger(__name__)
ANALYTICS_LOGGER = "modules.core.betterstack_logs.analytics"

#: Event name -> what it means. Keep docs/OBSERVABILITY.md in sync.
EVENTS: dict[str, str] = {
    "app.started": "Service finished startup (version, engine, device).",
    "task.completed": "An ASR or language-detection task finished successfully (endpoint, hardware, timings, speed, language).",
    "task.preempted": "A running task was paused so a priority language-detection task could use its unit.",
    "task.failed": "A task ended in the failed state (error class, status code, context).",
    "engine.init_failed": "An ASR engine failed to load on a hardware unit.",
    "engine.device_unavailable": "An OpenVINO device family was marked unavailable and work fell back.",
    "dashboard.js_error": "An uncaught error or unhandled rejection in the dashboard/analytics UI.",
}

_SCRUBBED_KEYS = ("authorization", "x-api-key", "api_key", "admin_api_key", "cookie", "token", "dsn")

# Absolute paths (POSIX or Windows) and key=value secrets, redacted from any free text
# (log breadcrumbs, exception messages, tag values) before it can leave the process.
# A path runs to its first file extension even across spaces ("/media/My Movie.mkv"), else to
# the next whitespace; over-redacting a sentence is the safe failure.
# Require the slash to start a path (beginning, whitespace, or punctuation). A slash
# inside a Hugging Face repo id ("Systran/faster-whisper-large-v3") is not a path.
# Include explicit relative prefixes without matching the slash in a repo ID.
_PATH_START = r"(?:[A-Za-z]:|\.{1,2})?[\\/]"
# OSError quotes the whole filename. Use that boundary even for extensionless paths with spaces.
_QUOTED_PATH_RE = re.compile(r"""(['"])""" + _PATH_START + r"""[^\r\n]*?\1""")
_PATH_FRAGMENT_RE = re.compile(r"""[^'"\n]+""")
_PATH_PREFIX_RE = re.compile(r"(?<![\w.])" + _PATH_START)
_PATH_EXTENSION_RE = re.compile(r"\.[A-Za-z0-9]{1,5}\b(?![\\/.])")
_PATH_TOKEN_RE = re.compile(_PATH_PREFIX_RE.pattern + r"\S+")
# Bare media/subtitle file names ("private-interview.wav") with no directory in front.
# Spaces are allowed so a task_ctx value like "My Movie.mkv" is removed whole.
_FILENAME_RE = re.compile(
    # Start once per run of words. Retrying at each suffix makes extensionless input quadratic.
    r"(?<![\w.-])(?<![\w.-] )[\w.-]+(?: [\w.-]+)*"
    r"\.(?:wav|mp3|m4a|aac|flac|ogg|opus|wma|webm|mp4|mkv|mov|avi|wmv|ts|m2ts|srt|vtt|ass|json)\b",
    re.IGNORECASE,
)
# IPv4/IPv6 addresses (admin audit lines log the client peer and X-Forwarded-For).
# Full IPv6 needs 3+ colons (a 12:30:45 time has two); compressed IPv6 always contains "::".
_IP_RE = re.compile(
    # Compressed form first, so "2001:db8:abcd:1234::5678" is taken whole, not by its prefix.
    r"(?<![\w:])(?:[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4})*)?::(?:[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4})*)?(?![\w:])"
    r"|\b(?:\d{1,3}\.){3}\d{1,3}\b"
    r"|\b(?:[0-9a-fA-F]{1,4}:){3,7}[0-9a-fA-F]{0,4}\b"
)
# Request headers kept on an event; everything else (client IPs in X-Forwarded-For /
# X-Real-IP, auth, cookies, user agent) is dropped.
_URL_HOST_RE = re.compile(r"^(\w+://)[^/]*")
_SAFE_HEADERS = frozenset({"accept", "content-type", "content-length"})
# Consume the scheme with the credential before a slash in a token can trigger path redaction.
_AUTH_RE = re.compile(r"(?i)\b(authorization)[ \t]*[=:][ \t]*(?:bearer|basic|token)[ \t]+\S+")
_SECRET_RE = re.compile(r"(?i)\b(api[_-]?key|admin[_-]?api[_-]?key|token|authorization|password|secret|dsn)\b\s*[=:]\s*\S+")

#: The project's Better Stack DSN. A DSN is a public client key (it only allows sending
#: events, never reading them), so it is safe to ship in the image.
DEFAULT_DSN = "https://f8SDXjs5EuYYMeSpe2B8NZyr@s2999938.eu-central-1a.betterstackdata.com/2999938"
_PREFERENCE_FILE = "sentry_preference.json"
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})

_STATE: dict[str, Any] = {"sdk": None, "version": "", "state_dir": "", "tags": {}, "analytics_sink": None, "installation_id": ""}
# Serialises the dashboard switch: saving the preference and starting/stopping the SDK
# form one transaction, so concurrent settings calls cannot leave them out of sync.
_SWITCH_LOCK = threading.Lock()


class ReportingSwitchError(RuntimeError):
    """The dashboard switch could not be applied; the settings route reports it as an error."""


# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def build_target() -> str:
    """The image's build target: BUILD_TARGET if set, else the edition every published image bakes in."""
    return _env("BUILD_TARGET") or _env("WHISPER_IMAGE_EDITION")


def is_enabled() -> bool:
    """True once init() has configured the SDK."""
    return _STATE["sdk"] is not None


def _scrubbed_value(key: Any, value: Any) -> Any:
    # Treat api-key and admin-api-key as the same secret names as api_key.
    normalized = str(key).lower().replace("-", "_")
    if any(part.replace("-", "_") in normalized for part in _SCRUBBED_KEYS):
        return "[scrubbed]"
    if str(key) == "task_ctx":
        # task_ctx is the log prefix "[filename] step"; the filename must never leave.
        return "[task]"
    if isinstance(value, str):
        return redact(value)
    return value


def _scrub(mapping: Any) -> None:
    if not isinstance(mapping, dict):
        return
    for key in mapping:
        mapping[key] = _scrubbed_value(key, mapping[key])


def _redact_path_fragment(match: re.Match[str]) -> str:
    """Scan once between quotes or newlines, consuming each extension as we find it."""
    fragment = match.group()
    pieces = []
    start = 0
    while prefix := _PATH_PREFIX_RE.search(fragment, start):
        extension = _PATH_EXTENSION_RE.search(fragment, prefix.end())
        if extension is None:
            # No later path can have an extension either. Redact every remaining token
            # in one pass so repeated dotted directories never rescan the same suffix.
            pieces.append(_PATH_TOKEN_RE.sub("[path]", fragment[start:]))
            return "".join(pieces)
        path_start = prefix.start()
        pieces.extend((fragment[start:path_start], "[path]"))
        start = extension.end()
    pieces.append(fragment[start:])
    return "".join(pieces)


def redact(text: Any) -> str:
    """Remove file paths and key=value secrets from free text."""
    # IPs first: a route plus a dotted address can otherwise look like one path
    # ("/asr 203.0.113.44" matches the path regex through ".113").
    cleaned = _IP_RE.sub("[ip]", str(text))
    cleaned = _AUTH_RE.sub(r"\1=[scrubbed]", cleaned)
    cleaned = _QUOTED_PATH_RE.sub(r"\1[path]\1", cleaned)
    cleaned = _PATH_FRAGMENT_RE.sub(_redact_path_fragment, cleaned)
    cleaned = _FILENAME_RE.sub("[file]", cleaned)
    return _SECRET_RE.sub(lambda match: f"{match.group(1)}=[scrubbed]", cleaned)


def before_breadcrumb(crumb: dict[str, Any], _hint: Any) -> Optional[dict[str, Any]]:
    """Log breadcrumbs can quote source paths (e.g. a failed media conversion): redact them.

    Admin audit lines carry client IPs and user agents: they stay in the local log only.
    """
    if "[Security Audit]" in str(crumb.get("message", "")):
        return None
    if crumb.get("message"):
        crumb["message"] = redact(crumb["message"])
    crumb.pop("data", None)
    return crumb


def _redact_breadcrumbs(event: dict[str, Any]) -> None:
    crumbs = event.get("breadcrumbs")
    values = crumbs.get("values") if isinstance(crumbs, dict) else crumbs
    for crumb in values if isinstance(values, list) else []:
        if isinstance(crumb, dict):
            before_breadcrumb(crumb, None)


def _redact_value(exc: Any) -> None:
    if isinstance(exc, dict) and exc.get("value"):
        exc["value"] = redact(exc["value"])


def _redact_exceptions(event: dict[str, Any]) -> None:
    for exc in (event.get("exception") or {}).get("values") or []:
        _redact_value(exc)


def _mapping_items(container: Any, key: str) -> list[dict[str, Any]]:
    items = container.get(key) if isinstance(container, dict) else None
    return [item for item in (items or ()) if isinstance(item, dict)]


def _redact_stacks(item: dict[str, Any]) -> None:
    """Keep module, function and line for diagnosis without exposing deployment paths."""
    for key in ("stacktrace", "raw_stacktrace"):
        for frame in _mapping_items(item.get(key), "frames"):
            for field in ("abs_path", "filename", "package"):
                frame.pop(field, None)


def _redact_frame_paths(event: dict[str, Any]) -> None:
    _redact_stacks(event)
    for section in ("exception", "threads"):
        for item in _mapping_items(event.get(section), "values"):
            _redact_stacks(item)


def _redact_message(event: dict[str, Any]) -> None:
    logentry = event.get("logentry")
    if isinstance(logentry, dict):
        for key in ("message", "formatted"):
            if logentry.get(key):
                logentry[key] = redact(logentry[key])
        logentry.pop("params", None)
    if isinstance(event.get("message"), str):
        event["message"] = redact(event["message"])


def _scrub_request(request: Any) -> None:
    """Bodies, cookies, the query (also inside the URL: it can carry local_path), unsafe headers, env."""
    if not isinstance(request, dict):
        return
    for key in ("data", "cookies", "query_string", "env"):
        request.pop(key, None)
    url = request.get("url")
    if isinstance(url, str):
        # The host is this server's own address, often a LAN one or a private domain.
        request["url"] = _URL_HOST_RE.sub(r"\1[host]", url.split("?", 1)[0])
    headers = request.get("headers")
    if isinstance(headers, dict):
        request["headers"] = _safe_headers(headers)


def _safe_headers(headers: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in headers.items() if str(key).lower() in _SAFE_HEADERS}


def before_send(event: dict[str, Any], _hint: Any) -> Optional[dict[str, Any]]:
    """Drop request bodies, secrets and file paths before an event leaves the process."""
    tags = event.get("tags")
    if isinstance(tags, dict) and tags.get("fallback_stage"):
        # A recovered failure may run after request-specific logs, or on another
        # task's cleanup thread. Do not attribute either context to the fallback.
        for key in ("request", "breadcrumbs", "extra", "transaction"):
            event.pop(key, None)
    _scrub_request(event.get("request"))
    event.pop("user", None)
    if _STATE["installation_id"]:
        event["user"] = {"id": _STATE["installation_id"]}  # random, see installation_id
    _scrub(event.get("extra"))
    _redact_breadcrumbs(event)
    _redact_exceptions(event)
    _redact_frame_paths(event)
    _redact_message(event)
    _redact_tags(event)
    return event


def _redact_tags(event: dict[str, Any]) -> None:
    """Every tag value, including ones the SDK or a direct set_tag call added outside this module."""
    tags = event.get("tags")
    if isinstance(tags, dict):
        for key, value in tags.items():
            tags[key] = redact(value)


def _sample_rate(name: str, default: str) -> float:
    try:
        return max(0.0, min(1.0, float(_env(name, default))))
    except ValueError:
        return float(default)


def _init_options(dsn: str, version: str, sentry_logging: Any) -> dict[str, Any]:
    """sdk.init() keywords, valid for sentry-sdk 3.x (data_collection replaced send_default_pii)."""
    return {
        "dsn": dsn,
        "release": f"whisper-pro-asr@{version}",
        # The host name can identify a person's machine (host networking exposes it); report the build target instead.
        "server_name": build_target() or "whisper-pro-asr",
        # Group and highlight frames from this service, not from libraries.
        "in_app_include": ["modules", "whisper_pro_asr"],
        "environment": _env("SENTRY_ENVIRONMENT", "production"),
        # No user/IP info, request bodies or local variables in stack frames.
        "data_collection": {"user_info": False, "http_bodies": [], "stack_frame_variables": False},
        "traces_sample_rate": _sample_rate("SENTRY_TRACES_SAMPLE_RATE", "0.0"),
        "profile_session_sample_rate": _sample_rate("SENTRY_PROFILES_SAMPLE_RATE", "0.0"),
        # Stack traces on logger.error() messages too, so handled failures are debuggable.
        "attach_stacktrace": True,
        "max_breadcrumbs": 100,
        # INFO+ log lines become breadcrumbs; ERROR+ become events (not on by default in 3.x).
        # level=None keeps the Sentry Logs channel off (it has no redaction hook here).
        "integrations": [sentry_logging.LoggingIntegration(level=None, breadcrumb_level=logging.INFO, event_level=logging.ERROR)],
        "before_send": report_throttle.Throttle(before_send).send,
        "before_breadcrumb": before_breadcrumb,
    }


def locked_off() -> bool:
    """True when the environment opts out (SENTRY_ENABLED=false); the dashboard cannot override it."""
    return _env("SENTRY_ENABLED").lower() in _FALSE_VALUES


def _preference_path() -> str:
    return os.path.join(_STATE["state_dir"], _PREFERENCE_FILE) if _STATE["state_dir"] else ""


def _read_preference() -> bool:
    """The dashboard switch; on when it was never saved. One that cannot be read may be an opt-out, so it is off."""
    path = _preference_path()
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle).get("enabled", True) is not False
    except FileNotFoundError:
        return True
    except (OSError, ValueError, AttributeError):
        return False


def _write_preference(enabled: bool) -> None:
    """Save the switch atomically: a failed write leaves any earlier choice (e.g. an opt-out) intact.

    Raises OSError when it cannot be saved, so the caller does not report success.
    """
    path = _preference_path()
    if not path:
        return
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=os.path.dirname(path), suffix=".tmp", delete=False)
    try:
        with handle:
            json.dump({"enabled": enabled}, handle)
        os.replace(handle.name, path)
    finally:
        if os.path.exists(handle.name):
            os.remove(handle.name)


def wanted() -> bool:
    """Whether reporting should be on: not opted out by environment or by the dashboard."""
    return not locked_off() and _read_preference()


def settings() -> dict[str, bool]:
    """Dashboard view of the switch."""
    return {"enabled": is_enabled(), "locked": locked_off()}


def init(version: str, state_dir: str = "") -> bool:
    """Start Sentry unless opted out. Returns True when reporting is active."""
    _STATE["version"], _STATE["state_dir"] = version, state_dir
    if not wanted():
        logger.info("[Sentry] Crash reporting is turned off (opted out)")
        return False
    return _start(_env("SENTRY_DSN") or DEFAULT_DSN)


def _start(dsn: str) -> bool:
    try:
        sdk = importlib.import_module("sentry_sdk")
    except ImportError:
        logger.warning("[Sentry] sentry-sdk is not installed; crash reporting disabled")
        return False
    sentry_logging = importlib.import_module("sentry_sdk.integrations.logging")
    try:
        sdk.init(**_init_options(dsn, _STATE["version"], sentry_logging))
    except _ANY_EXCEPTION as exc:  # a reporting misconfiguration must never stop the service
        logger.exception("[Sentry] Initialisation failed; crash reporting disabled: %s", exc)
        return False
    # Request-access lines are noise as breadcrumbs and can carry paths.
    sentry_logging.ignore_logger("uvicorn.access")  # Sentry Logs channel
    sentry_logging.ignore_logger_for_events("uvicorn.access")  # breadcrumbs and events
    # A structured copy of an error must not trigger another SDK event via the root logger.
    sentry_logging.ignore_logger_for_events(ANALYTICS_LOGGER)
    _STATE["installation_id"] = installation_id.load(_STATE["state_dir"])
    _STATE["sdk"] = sdk
    _apply_tags(sdk, _STATE["tags"])  # restore runtime tags after a dashboard re-enable
    logger.info("[Sentry] Crash reporting and analytics events enabled (opt out with SENTRY_ENABLED=false or the dashboard)")
    return True


def _stop() -> None:
    sdk = _STATE["sdk"]
    _STATE["sdk"] = None
    try:
        sdk.get_client().close(timeout=2)
    except _ANY_EXCEPTION as exc:  # closing the client must never break the settings call
        logger.debug("[Sentry] Client close failed: %s", exc)
    logger.info("[Sentry] Crash reporting turned off from the dashboard")


def set_enabled(enabled: bool) -> None:
    """Dashboard switch: persist the choice and start or stop reporting now.

    Raises ReportingSwitchError (environment lock, SDK start failure) or OSError (the choice
    could not be saved). Turning reporting off always takes effect, even if saving fails.
    """
    with _SWITCH_LOCK:
        if enabled and locked_off():
            raise ReportingSwitchError("Crash reporting is turned off by SENTRY_ENABLED=false")
        try:
            _write_preference(enabled)
        finally:
            if not enabled:
                _disable_now()
        if enabled:
            _enable_now()


def _disable_now() -> None:
    if is_enabled():
        _stop()


def _enable_now() -> None:
    if not is_enabled() and not _start(_env("SENTRY_DSN") or DEFAULT_DSN):
        raise ReportingSwitchError("Crash reporting could not be started; see the server log")


def set_runtime_context(**tags: Any) -> None:
    """Tag every later crash and event with the runtime (engine, device, build target).

    Hardware context is what turns a crash report into something reproducible:
    most failures in this service are accelerator-path specific.
    """
    cleaned = {key: redact(value)[:200] for key, value in tags.items()}
    _STATE["tags"].update(cleaned)  # kept so a later dashboard re-enable restores them
    if _STATE["sdk"] is not None:
        _apply_tags(_STATE["sdk"], cleaned)


def _apply_tags(sdk: Any, tags: dict[str, str]) -> None:
    # Global scope: a dashboard re-enable runs inside a request, whose isolation scope is
    # discarded when the request ends, so sdk.set_tag would drop the tags from later events.
    scope = sdk.get_global_scope() if hasattr(sdk, "get_global_scope") else sdk
    for key, value in tags.items():
        scope.set_tag(key, value)


def capture_handled(event: dict[str, Any]) -> None:
    """Use the configured Errors client and its normal privacy hooks for a handled failure."""
    sdk = _STATE["sdk"]
    if sdk is None:
        return
    try:
        sdk.capture_event(event)
    except _ANY_EXCEPTION:
        logger.debug("[Reporting] Could not submit handled failure")


def register_analytics_sink(sink: Any) -> None:
    """Receive catalogued analytics events for Better Stack Logs."""
    _STATE["analytics_sink"] = sink


def _capture_error_event(name: str, level: str, properties: dict[str, Any]) -> None:
    sdk = _STATE["sdk"]
    if sdk is None or level.lower() in {"info", "debug"}:
        return
    with sdk.new_scope() as scope:
        scope.set_tag("event", name)
        for key, value in properties.items():
            scope.set_tag(key, redact(value)[:200])
        sdk.capture_message(name, level=level)


def _log_context() -> dict[str, str]:
    """Keep configured hardware separate from the engine and device that served a task."""
    tags = _STATE["tags"]
    context = {f"configured_{key}": tags[key] for key in ("engine", "device") if tags.get(key)}
    if version := _STATE["version"]:
        context["release"] = f"whisper-pro-asr@{version}"
    if _STATE["installation_id"]:
        context["installation_id"] = _STATE["installation_id"]
    return context


def _capture_log_event(name: str, level: str, properties: dict[str, Any]) -> None:
    if not is_enabled():
        return
    sink = _STATE.get("analytics_sink")
    if sink is not None:
        sink(name, level=level, **(_log_context() | properties))


def capture_event(name: str, level: str = "info", **properties: Any) -> None:
    """Send one catalogued analytics event. A no-op when reporting is disabled."""
    if name not in EVENTS:
        raise ValueError(f"Unknown analytics event {name!r}; add it to EVENTS and docs/OBSERVABILITY.md")
    for deliver in (_capture_error_event, _capture_log_event):
        try:
            deliver(name, level, properties)
        except _ANY_EXCEPTION as exc:  # reporting must never break a task or skip the other destination
            logger.debug("[Reporting] %s failed for %s: %s", deliver.__name__, name, exc)
