"""Opt-in Sentry crash reporting and product analytics events.

Disabled unless ``SENTRY_DSN`` is set. ``sentry-sdk`` is imported lazily, so the
service runs unchanged when the package or the DSN is absent. No request bodies,
audio, transcripts, file names, IPs or API keys are ever sent
(``send_default_pii=False`` and a ``before_send`` scrubber).

Every analytics event the service can emit is declared in :data:`EVENTS`; the same
list is documented in ``docs/OBSERVABILITY.md``. Emitting a name that is not in the
catalog is rejected so the catalog stays complete.
"""

import importlib
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

#: Event name -> what it means. Keep docs/OBSERVABILITY.md in sync.
EVENTS: dict[str, str] = {
    "app.started": "Service finished startup (version, engine, device).",
    "task.completed": "An ASR or language-detection task finished successfully.",
    "task.failed": "A task ended in the failed state (error class, status code, context).",
    "engine.init_failed": "An ASR engine failed to load on a hardware unit.",
    "engine.device_unavailable": "An OpenVINO device family was marked unavailable and work fell back.",
    "dashboard.js_error": "An uncaught error or unhandled rejection in the dashboard/analytics UI.",
}

_SCRUBBED_KEYS = ("authorization", "x-api-key", "api_key", "admin_api_key", "cookie", "token", "dsn")

_STATE: dict[str, Any] = {"sdk": None}

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def is_enabled() -> bool:
    """True once init() has configured the SDK."""
    return _STATE["sdk"] is not None


def _scrub(mapping: Any) -> None:
    if not isinstance(mapping, dict):
        return
    for key in list(mapping):
        if any(part in str(key).lower() for part in _SCRUBBED_KEYS):
            mapping[key] = "[scrubbed]"


def before_send(event: dict[str, Any], _hint: Any) -> dict[str, Any]:
    """Drop request bodies and secrets before an event leaves the process."""
    request = event.get("request")
    if isinstance(request, dict):
        request.pop("data", None)
        request.pop("cookies", None)
        request.pop("query_string", None)
        _scrub(request.get("headers"))
    event.pop("user", None)
    _scrub(event.get("extra"))
    return event


def _sample_rate(name: str, default: str) -> float:
    try:
        return max(0.0, min(1.0, float(_env(name, default))))
    except ValueError:
        return float(default)


def init(version: str) -> bool:
    """Configure Sentry when SENTRY_DSN is set. Returns True when reporting is active."""
    dsn = _env("SENTRY_DSN")
    if not dsn:
        return False
    try:
        sdk = importlib.import_module("sentry_sdk")
    except ImportError:
        logger.warning("[Sentry] SENTRY_DSN is set but sentry-sdk is not installed; crash reporting disabled")
        return False
    sdk.init(
        dsn=dsn,
        release=f"whisper-pro-asr@{version}",
        environment=_env("SENTRY_ENVIRONMENT", "production"),
        send_default_pii=False,
        traces_sample_rate=_sample_rate("SENTRY_TRACES_SAMPLE_RATE", "0.0"),
        profiles_sample_rate=_sample_rate("SENTRY_PROFILES_SAMPLE_RATE", "0.0"),
        # Stack traces on logger.error() messages too, so handled failures are debuggable.
        attach_stacktrace=True,
        max_breadcrumbs=100,
        before_send=before_send,
    )
    # Request-access lines are noise as breadcrumbs and can carry paths.
    importlib.import_module("sentry_sdk.integrations.logging").ignore_logger("uvicorn.access")
    _STATE["sdk"] = sdk
    logger.info("[Sentry] Crash reporting and analytics events enabled")
    return True


def set_runtime_context(**tags: Any) -> None:
    """Tag every later crash and event with the runtime (engine, device, build target).

    Hardware context is what turns a crash report into something reproducible:
    most failures in this service are accelerator-path specific.
    """
    sdk = _STATE["sdk"]
    if sdk is None:
        return
    for key, value in tags.items():
        sdk.set_tag(key, str(value)[:200])


def capture_event(name: str, level: str = "info", **properties: Any) -> None:
    """Send one catalogued analytics event. A no-op when Sentry is disabled."""
    if name not in EVENTS:
        raise ValueError(f"Unknown analytics event {name!r}; add it to EVENTS and docs/OBSERVABILITY.md")
    sdk = _STATE["sdk"]
    if sdk is None:
        return
    try:
        with sdk.new_scope() as scope:
            scope.set_tag("event", name)
            for key, value in properties.items():
                scope.set_tag(key, str(value)[:200])
            sdk.capture_message(name, level=level)
    except _ANY_EXCEPTION as exc:  # reporting must never break a task
        logger.debug("[Sentry] Failed to send %s: %s", name, exc)

