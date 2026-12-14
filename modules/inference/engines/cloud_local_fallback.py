"""The local engine a cloud ASR engine degrades to once every provider is exhausted.

The fallback must run on the silicon the unit actually owns, with weights that engine can
read. The first version sent everything that was not an Intel GPU/NPU to Faster-Whisper on
the CPU in int8 -- so an NVIDIA or AMD unit whose cloud providers were all benched decoded
on the host CPU while its card sat idle -- and it handed IntelWhisperEngine whatever model id
the cloud engine was configured with, which outside HYBRID_ENGINES is the CTranslate2 id, so
the OpenVINO pipeline failed deep inside its loader on the first fallback.

Routing now, per unit type:

* ``CUDA`` -> Faster-Whisper on the GPU (CTranslate2 CUDA) through ``engine_factory``;
* ``AMD``  -> openai-whisper through ``engine_factory`` (torch reports ROCm as ``cuda``; an
  image without ROCm torch honestly lands on the CPU);
* ``GPU``/``NPU`` (Intel) -> IntelWhisperEngine, but only when an OpenVINO IR directory is
  actually present -- resolved and validated *before* construction. Without one the unit
  falls back to Faster-Whisper on the CPU, logged as a warning, instead of failing later;
* anything else -> Faster-Whisper on the CPU.
"""

import importlib
import logging
import os
from typing import Any, Optional

from modules.inference.engines.base import BaseASREngine

log = logging.getLogger(__name__)

#: File every exported OpenVINO Whisper IR directory contains.
_OV_IR_MARKER = "openvino_encoder_model.xml"
_INTEL_TYPES = ("GPU", "NPU")


def _config() -> Any:
    return importlib.import_module("modules.core.config")


def _registry() -> Any:
    return importlib.import_module("modules.core.engine_registry")


def resolve_unit(device: Any) -> dict:
    """The hardware unit dict for ``device`` (a unit id), inferred from the id when unknown."""
    device_id = str(device or "CPU")
    for unit in list(getattr(_config(), "HARDWARE_UNITS", None) or []):
        if str(unit.get("id")) == device_id:
            return dict(unit)
    return {"id": device_id, "type": _infer_unit_type(device_id), "name": device_id}


def _infer_unit_type(device_id: str) -> str:
    upper = device_id.upper()
    for prefix, unit_type in (("CUDA", "CUDA"), ("AMD", "AMD"), ("GPU", "GPU"), ("NPU", "NPU")):
        if upper.startswith(prefix):
            return unit_type
    return "CPU"


def _is_ov_ir_dir(path: Any) -> bool:
    return bool(path) and os.path.isfile(os.path.join(str(path), _OV_IR_MARKER))


def resolve_openvino_model(model_id: str) -> Optional[str]:
    """First OpenVINO IR directory among the configured candidates, or None."""
    cfg = _config()
    by_engine = getattr(cfg, "MODEL_ID_BY_ENGINE", None) or {}
    candidates = (
        model_id,
        by_engine.get(_registry().ENGINE_INTEL_WHISPER),
        getattr(cfg, "OV_MODEL_PATH", None),
        getattr(cfg, "OV_CACHE_MODEL_DIR", None),
    )
    return next((str(c) for c in candidates if _is_ov_ir_dir(c)), None)


def _weights_for(engine_type: str, model_id: str) -> str:
    """The weights ``engine_type`` reads: its per-engine default when one exists, else ``model_id``."""
    by_engine = getattr(_config(), "MODEL_ID_BY_ENGINE", None) or {}
    return str(by_engine.get(engine_type) or model_id)


def _create(engine_type: str, model_id: str, unit: dict) -> BaseASREngine:
    factory = importlib.import_module("modules.inference.engines.engine_factory")
    return factory.create_engine(engine_type, model_id, unit)


def _cpu_fallback(model_id: str, reason: str) -> BaseASREngine:
    registry = _registry()
    log.info("[CloudWhisper] Cloud providers unavailable; loading FasterWhisperEngine on CPU (%s).", reason)
    cpu_unit = {"id": "CPU", "type": "CPU", "name": "Host CPU"}
    return _create(registry.ENGINE_FASTER_WHISPER, _weights_for(registry.ENGINE_FASTER_WHISPER, model_id), cpu_unit)


def _intel_fallback(model_id: str, unit: dict) -> BaseASREngine:
    ov_model = resolve_openvino_model(model_id)
    if ov_model is None:
        log.warning(
            "[CloudWhisper] No OpenVINO IR model found for the %s fallback (HYBRID_ENGINES off?); using the CPU instead.",
            unit["id"],
        )
        return _cpu_fallback(model_id, "no OpenVINO IR")
    log.info("[CloudWhisper] Cloud providers unavailable; loading IntelWhisperEngine on %s.", unit["id"])
    return _create(_registry().ENGINE_INTEL_WHISPER, ov_model, unit)


def build_local_fallback(model_id: str, device: Any) -> BaseASREngine:
    """Build the local engine for the unit ``device`` names (see module docstring for routing)."""
    unit = resolve_unit(device)
    unit_type = str(unit.get("type", "CPU")).upper()
    registry = _registry()
    if unit_type in _INTEL_TYPES:
        return _intel_fallback(model_id, unit)
    if unit_type == "CUDA":
        log.info("[CloudWhisper] Cloud providers unavailable; loading FasterWhisperEngine on %s.", unit["id"])
        return _create(registry.ENGINE_FASTER_WHISPER, _weights_for(registry.ENGINE_FASTER_WHISPER, model_id), unit)
    if unit_type == "AMD":
        log.info("[CloudWhisper] Cloud providers unavailable; loading OpenaiWhisperEngine on %s.", unit["id"])
        return _create(registry.ENGINE_OPENAI_WHISPER, _weights_for(registry.ENGINE_OPENAI_WHISPER, model_id), unit)
    return _cpu_fallback(model_id, "CPU unit")
