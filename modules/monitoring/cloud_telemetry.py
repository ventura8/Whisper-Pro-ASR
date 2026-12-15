"""Hardware Resource Pool cards for cloud ASR providers (the cloud half of telemetry).

When a unit runs a cloud ASR engine, its configured providers are listed as display-only
cards ahead of the local units, in cascade order. A task occupying a cloud unit's scheduler
slot is attributed to the provider serving it; the local card only shows Inference busy when
the request actually fell back to it.

Live state comes from the shared ``cloud_provider_state`` registry through the engine's
``cloud_state()`` -- which both an in-process CloudWhisperEngine and an IsolatedEngine proxy
answer (the latter from snapshots the worker publishes), so the dashboard reports the real
provider, per-provider cooldowns and local fallback even with ``ASR_ISOLATE_ENGINES=true``.
Cooldowns are read from the registry for every view, including the env-derived probe, so a
provider benched by the priority detector shows "cooling down" here too.
"""

import functools
import logging
import os
from typing import Any

from modules.core import config, engine_registry
from modules.inference.engines import cloud_provider_state, engine_factory
from modules.inference.runtime import model_manager

logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: inline lint disables are banned, and
# the dashboard must never break because a probe or an engine raised something unexpected.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)

#: Activity key the cloud-only priority detector records its provider calls under.
DETECTION_ACTIVITY_KEY = "cloud-detection"

#: Human labels for CloudWhisperEngine provider ids.
CLOUD_PROVIDER_LABELS = {
    "groq": "Groq",
    "nvidia-nim": "NVIDIA NIM",
    "groq-turbo": "Groq Turbo",
    "cloudflare": "Cloudflare Workers AI",
    "hf-inference": "HF Inference",
}

#: Environment that shapes a CloudWhisperEngine's provider list/models; the probe cache key.
CLOUD_PROBE_ENV = (
    "CLOUD_WHISPER_ORDER",
    "GROQ_API_KEY",
    "GROQ_WHISPER_MODEL",
    "GROQ_TURBO_WHISPER_MODEL",
    "NVIDIA_API_KEY",
    "NVIDIA_NIM_URI",
    "NVIDIA_NIM_FUNCTION_ID",
    "CLOUDFLARE_API_KEY",
    "CLOUDFLARE_ACCOUNT_ID",
    "CLOUDFLARE_WHISPER_MODEL",
    "HF_TOKEN",
    "HF_WHISPER_MODEL",
)


def unit_engine_type(unit: dict[str, Any], engine: Any) -> str:
    """The ASR engine serving ``unit``: the loaded one (IsolatedEngine carries its type), else config."""
    loaded = getattr(engine, "engine_type", None)
    if loaded:
        return str(loaded).upper()
    try:
        return str(config.engine_for_unit(unit) or "").upper()
    except (AttributeError, KeyError, TypeError):
        return str(getattr(config, "ASR_ENGINE", "") or "").upper()


def _is_in_process_cloud_engine(engine: Any) -> bool:
    """Duck-typed CloudWhisperEngine check (an IsolatedEngine proxy has no provider list)."""
    return isinstance(getattr(engine, "order", None), list) and callable(getattr(engine, "is_configured", None))


@functools.lru_cache(maxsize=16)
def cached_cloud_probe(engine_type: str, _env_key: tuple) -> Any:
    """A probe engine for ``engine_type``, cached per environment snapshot (``_env_key``); None if unbuildable."""
    try:
        # Construction only reads environment variables: no network, no model load.
        return engine_factory.create_cloud_engine(engine_type, "", {"id": "CPU", "name": "probe"})
    except _ANY_EXCEPTION as exc:  # optional deps missing, etc.
        logger.debug("Cloud provider probe unavailable for %s: %s", engine_type, exc)
        return None


def _cloud_probe_engine(engine_type: str) -> Any:
    """An env-derived CloudWhisperEngine for ``engine_type``, used when none is loaded in-process."""
    return cached_cloud_probe(engine_type, tuple(os.environ.get(k, "") for k in CLOUD_PROBE_ENV))


def _live_state(engine: Any) -> dict[str, Any] | None:
    """``engine.cloud_state()`` when the engine (in-process or isolated proxy) can report it."""
    reporter = getattr(type(engine), "cloud_state", None)
    if not callable(reporter):
        return None
    try:
        state = engine.cloud_state()
    except (RuntimeError, OSError, AttributeError, TypeError, ValueError) as exc:
        logger.debug("Cloud state unavailable for %s: %s", type(engine).__name__, exc)
        return None
    return state if isinstance(state, dict) else None


def cloud_slot_for_unit(unit: dict[str, Any], is_active: bool) -> dict[str, Any] | None:
    """Cloud dispatch state for ``unit`` or None when it runs a local engine."""
    engine = model_manager.MODEL_POOL.get(unit["id"])
    engine_type = unit_engine_type(unit, engine)
    if not engine_registry.is_cloud_engine(engine_type):
        return None
    view = engine if _is_in_process_cloud_engine(engine) else _cloud_probe_engine(engine_type)
    if view is None:
        return None
    return _build_slot(unit, engine_type, engine, view, is_active)


def _build_slot(unit: dict[str, Any], engine_type: str, engine: Any, view: Any, is_active: bool) -> dict[str, Any]:
    live = _live_state(engine)
    configured = [p for p in view.order if _safe_call(view.is_configured, p)]
    busy_provider, fell_back = _attribute_cloud_task(live, view, configured) if is_active else (None, False)
    return {
        "unit_id": unit["id"],
        "engine_type": engine_type,
        "live": live,
        "view": view,
        "configured": configured,
        "busy_provider": busy_provider,
        "local_fallback": fell_back,
        "fallback_loaded": bool((live or {}).get("fallback_loaded")),
    }


def _safe_call(func: Any, *args: Any) -> bool:
    try:
        return bool(func(*args))
    except _ANY_EXCEPTION:
        return False


def _first_ready(view: Any, configured: list[str]) -> tuple[str | None, bool]:
    for provider in configured:
        if _safe_call(view.is_ready, provider):
            return provider, False
    return None, True


def _attribute_cloud_task(live: dict[str, Any] | None, view: Any, configured: list[str]) -> tuple[str | None, bool]:
    """(provider serving the active ASR task, whether it fell back to local hardware).

    Live state reports exactly; without it (or between chunks) the first ready provider in
    the cascade -- the one it would try first -- is taken.
    """
    live = live or {}
    if live.get("local_fallback"):
        return None, True
    active = live.get("active_providers") or []
    return (active[0], False) if active else _first_ready(view, configured)


def apply_cloud_offload_status(unit_copy: dict[str, Any], slot: dict[str, Any]) -> None:
    """The local card of a cloud unit is the fallback: busy only when ASR actually ran on it."""
    unit_copy["cloud_offloaded"] = True
    unit_copy["asr_engine"] = slot["engine_type"]
    unit_copy["cloud_local_fallback"] = bool(slot["local_fallback"])
    if slot["local_fallback"]:
        unit_copy["whisper_status"] = "busy"
        return
    if unit_copy.get("whisper_status") in ("busy", "loaded"):
        unit_copy["whisper_status"] = "loaded" if slot["fallback_loaded"] else "ready"


def _provider_status(provider: str, busy: set[str], remaining: float) -> str:
    if provider in busy:
        return "busy"
    return "cooling down" if remaining > 0 else "ready"


def _provider_card(provider: str, view: Any, status: str, remaining: float, measured: bool) -> dict[str, Any]:
    label = CLOUD_PROVIDER_LABELS.get(provider, provider)
    model = str(view.provider_model(provider) or "") if hasattr(view, "provider_model") else ""
    return {
        "id": f"cloud:{provider}",
        "type": "CLOUD",
        "name": f"{label} · {model}" if model else label,
        "is_cloud": True,
        "provider": provider,
        "provider_label": label,
        "model": model,
        "cloud_status": status,
        "cooldown_remaining_sec": round(remaining, 1),
        "whisper_status": status,
        "uvr_status": "n/a",
        # Shape matches execution_status so the existing chip renders it.
        "asr_execution": {"device": label, "measured": measured, "fallback": False},
        "uvr_execution": None,
    }


def _cascade_order(slots: list[dict[str, Any]]) -> list[str]:
    order: list[str] = []
    for slot in slots:
        order.extend(p for p in slot["configured"] if p not in order)
    return order


def build_cloud_provider_statuses(slots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Resource cards for configured cloud ASR providers (API key present), in cascade order."""
    order = _cascade_order(slots)
    busy = {slot["busy_provider"] for slot in slots if slot["busy_provider"]}
    # Cloud-first priority detection runs without a unit; its provider calls are busy too.
    busy.update(cloud_provider_state.active_providers(DETECTION_ACTIVITY_KEY))
    measured = any(slot["live"] is not None for slot in slots)
    view = slots[0]["view"]
    cards = []
    for provider in order:
        remaining = cloud_provider_state.cooldown_remaining(provider)
        status = _provider_status(provider, busy, remaining)
        cards.append(_provider_card(provider, view, status, remaining, measured))
    return cards


def order_with_cloud_cards(units: list[dict[str, Any]], slots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cloud provider cards first (tried first), local units after (the fallback), ranked."""
    if not slots:
        return units
    # Cloud providers are display-only cards; config.HARDWARE_UNITS (and so scheduling) is
    # untouched. They go first because they are tried first; local hardware is the fallback.
    ordered = build_cloud_provider_statuses(slots) + units
    for rank, card in enumerate(ordered, start=1):
        card["cascade_rank"] = rank
    return ordered
