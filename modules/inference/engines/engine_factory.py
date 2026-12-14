"""Factory and compatibility exports for ASR engine wrappers."""

import importlib
import logging

from modules.core import config, engine_registry
from modules.core import utils as core_utils
from modules.inference.engines.base import BaseASREngine
from modules.inference.engines.faster_whisper_engine import FasterWhisperEngine
from modules.inference.engines.openai_whisper_engine import OpenaiWhisperEngine
from modules.inference.engines.whisperx_engine import WhisperXEngine

logger = logging.getLogger(__name__)

# Backward-compatible module alias used by existing call sites and tests.
utils = core_utils


def create_engine(engine_type: str, model_id: str, unit: dict) -> BaseASREngine:
    """Factory method to instantiate the correct ASR engine wrapper."""
    engine_type = engine_registry.normalize_and_validate_engine(engine_type)

    if engine_registry.is_nemo_engine(engine_type):
        return _create_nemo_engine(engine_type, model_id, unit)

    _CLOUD_PROVIDER_MAP = {
        engine_registry.ENGINE_CLOUD_WHISPER: None,
        engine_registry.ENGINE_GROQ: "groq",
        engine_registry.ENGINE_CLOUDFLARE: "cloudflare",
        engine_registry.ENGINE_HF_INFERENCE: "hf-inference",
    }
    if engine_type in _CLOUD_PROVIDER_MAP:
        provider = _CLOUD_PROVIDER_MAP[engine_type]
        logger.info("[EngineFactory] Loading CloudWhisperEngine (provider=%s, fallback=%s)", provider or "cascade", unit["name"])
        cloud_engine = importlib.import_module("modules.inference.engines.cloud_whisper_engine")
        return cloud_engine.CloudWhisperEngine(model_id, device=unit["id"], provider=provider)

    if engine_type == engine_registry.ENGINE_NVIDIA_NIM:
        logger.info("[EngineFactory] Loading NvidiaNimWhisperEngine (fallback=%s)", unit["name"])
        nim_engine = importlib.import_module("modules.inference.engines.nvidia_nim_engine")
        return nim_engine.NvidiaNimWhisperEngine(model_id, device=unit["id"])

    if engine_type == engine_registry.ENGINE_INTEL_WHISPER:
        engine_type = _resolve_intel_whisper_engine(engine_type, unit)

    _CLOUD_PROVIDER_MAP = {
        engine_registry.ENGINE_CLOUD_WHISPER: None,
        engine_registry.ENGINE_GROQ: "groq",
        engine_registry.ENGINE_CLOUDFLARE: "cloudflare",
        engine_registry.ENGINE_HF_INFERENCE: "hf-inference",
    }
    if engine_type in _CLOUD_PROVIDER_MAP:
        provider = _CLOUD_PROVIDER_MAP[engine_type]
        logger.info("[EngineFactory] Loading CloudWhisperEngine (provider=%s, fallback=%s)", provider or "cascade", unit["name"])
        cloud_engine = importlib.import_module("modules.inference.engines.cloud_whisper_engine")
        return cloud_engine.CloudWhisperEngine(model_id, device=unit["id"], provider=provider)

    if engine_type == engine_registry.ENGINE_NVIDIA_NIM:
        logger.info("[EngineFactory] Loading NvidiaNimWhisperEngine (fallback=%s)", unit["name"])
        nim_engine = importlib.import_module("modules.inference.engines.nvidia_nim_engine")
        return nim_engine.NvidiaNimWhisperEngine(model_id, device=unit["id"])

    if engine_type == engine_registry.ENGINE_INTEL_WHISPER:
        logger.info("[EngineFactory] Loading IntelWhisperEngine on %s", unit["name"])
        intel_engine = importlib.import_module("modules.inference.engines.intel_engine")
        return intel_engine.IntelWhisperEngine(model_id, device=unit["id"])

    return _create_non_intel_engine(engine_type, model_id, unit)


def _create_non_intel_engine(engine_type: str, model_id: str, unit: dict) -> BaseASREngine:
    if engine_type == engine_registry.ENGINE_OPENAI_WHISPER:
        device = _resolve_torch_device(unit)
        logger.info("[EngineFactory] Loading OpenaiWhisperEngine on %s (device=%s)", unit["name"], device)
        return OpenaiWhisperEngine(model_id, device=device)

    if engine_type == engine_registry.ENGINE_WHISPERX:
        return _create_whisperx_engine(model_id, unit)

    if engine_type != engine_registry.ENGINE_FASTER_WHISPER:
        supported = ", ".join(engine_registry.supported_engines())
        raise ValueError(f"Unsupported ASR engine '{engine_type}'. Supported values: {supported}")

    return _create_faster_whisper_engine(model_id, unit)


def _resolve_intel_whisper_engine(engine_type: str, unit: dict) -> str:
    if unit["type"] in ["GPU", "NPU"]:
        return engine_type
    logger.info(
        "[EngineFactory] INTEL-WHISPER requested on %s. Falling back to FasterWhisperEngine.",
        unit["name"],
    )
    return engine_registry.ENGINE_FASTER_WHISPER


def _resolve_device_str(unit: dict) -> str:
    """Device string for CTranslate2 engines, which support only CPU and CUDA."""
    if unit["type"] == "CUDA":
        return "cuda"
    return "cpu"


def _resolve_torch_device(unit: dict) -> str:
    """Device string for torch-based engines, probed from the torch build present.

    Wider than :func:`_resolve_device_str` because torch reaches hardware CTranslate2
    cannot. Which build is installed is per-image, so this asks torch rather than
    assuming: the intel target ships an XPU build, the opt-in amd-rocm-torch target a
    ROCm one, and everything else CUDA or CPU.

    ROCm torch deliberately reports ``cuda`` as its device string (and sets
    ``torch.version.hip``), so an AMD unit maps to "cuda" rather than anything ROCm-named.
    """
    try:
        torch = importlib.import_module("torch")
    except (ImportError, OSError, RuntimeError):
        # Not just ImportError: importing torch loads its native libraries, which raise
        # OSError when a CUDA/ROCm .so is missing or ABI-mismatched and RuntimeError when
        # the runtime initialises but is unusable. Either way there is no torch to ask, and
        # the answer is the same CPU string -- unguarded they aborted engine construction.
        return "cpu"

    probe = _TORCH_DEVICE_PROBES.get(unit.get("type"))
    if probe is None:
        return "cpu"
    return probe(torch)


def _torch_cuda_device(torch) -> str:
    """CUDA when this torch was built with it, CPU otherwise."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _torch_rocm_device(torch) -> str:
    """ROCm torch reports itself as CUDA; a CUDA or CPU torch must not claim an AMD GPU."""
    if getattr(torch.version, "hip", None) and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _torch_xpu_device(torch) -> str:
    """XPU only when this build has torch.xpu at all and it reports a device.

    `getattr(torch, "xpu", None)` rather than hasattr-and-call: the CUDA and CPU builds have
    no ``torch.xpu`` attribute whatsoever, which is the common case in every non-Intel image.
    """
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available():
        return "xpu"
    return "cpu"


#: Unit type -> how to ask torch for its device string. A table rather than an if-chain so
#: adding a vendor does not add a branch to the dispatcher (Radon rank A is enforced).
#: NPU is deliberately absent, so _resolve_torch_device returns "cpu" for it. torch has no
#: NPU backend at all, and mapping it to the XPU probe put an NPU-assigned unit on the Intel
#: iGPU -- which is the unit the GPU-typed entry already serves, so both units' ASR
#: serialised on one device instead of proceeding in parallel. The same reasoning config.py
#: applies when the NPU cannot execute the Whisper IR: fall back to the CPU, and leave the
#: NPU free for the vocal-isolation preprocessing it is actually good at.
_TORCH_DEVICE_PROBES = {
    "CUDA": _torch_cuda_device,
    "AMD": _torch_rocm_device,
    "GPU": _torch_xpu_device,
}


def _coerce_cpu_compute_type(target_device: str, compute_type: str) -> str:
    """Coerce a half-precision compute_type to int8 when running CTranslate2/WhisperX on CPU.

    Covers the mixed types too (``int8_float16``, ``bfloat16``, ``int8_bfloat16``): they are
    GPU types, and a CPU-placed NeMo companion inherits ASR_COMPUTE_TYPE chosen for the card.
    """
    if target_device == "cpu" and "float16" in compute_type:
        return "int8"
    return compute_type


def _create_faster_whisper_engine(model_id: str, unit: dict) -> FasterWhisperEngine:
    logger.info("[EngineFactory] Loading FasterWhisperEngine (CTranslate2) on %s", unit["name"])
    target_device = _resolve_device_str(unit)
    if target_device == "cpu" and unit["type"] in ["NPU", "GPU"]:
        logger.info("[EngineFactory] Intel accelerator detected. Faster-Whisper will fall back to CPU for Whisper slot.")

    compute_type = _coerce_cpu_compute_type(target_device, config.COMPUTE_TYPE)

    return FasterWhisperEngine(
        model_id,
        device=target_device,
        device_index=unit.get("index", 0),
        compute_type=compute_type,
        cpu_threads=config.ASR_THREADS,
        download_root=config.OV_CACHE_DIR,
    )


def _resolve_whisperx_device(unit: dict) -> str:
    """Pick WhisperX's device from what its worker can actually do.

    WhisperX runs in a segregated stack whose torch comes from the image, so the parent
    cannot infer GPU support: handing a CPU-only torch device="cuda" fails at model load
    with "Torch not compiled with CUDA enabled", which surfaces only as an empty engine
    pool. Ask the worker instead, and degrade to CPU rather than failing.
    """
    # AMD is deliberately exempt from the CPU short-circuit. _resolve_device_str answers for
    # CTranslate2, which has no ROCm backend and so reports "cpu" for an AMD unit -- but
    # WhisperX is torch-based, and a ROCm torch reports itself as CUDA-capable. Gating on
    # that answer meant an AMD host with the ROCm stack never even asked the worker and
    # always ran WhisperX on the CPU. Intel GPU/NPU keep the short-circuit: WhisperX has no
    # XPU path, so probing them is pure latency.
    if unit.get("type") != "AMD" and _resolve_device_str(unit) == "cpu":
        return "cpu"
    try:
        worker = importlib.import_module("modules.inference.engines.whisperx_worker_client")
        if worker.call("capabilities").get("cuda"):
            return "cuda"
        logger.info("[EngineFactory] WhisperX worker reports no CUDA torch; running on CPU for %s.", unit["name"])
    except (ImportError, RuntimeError, OSError) as exc:
        logger.info("[EngineFactory] Could not query WhisperX worker capabilities (%s); running on CPU.", exc)
    return "cpu"


def _create_whisperx_engine(model_id: str, unit: dict) -> WhisperXEngine:
    """Build the WhisperX engine on whichever device its worker supports."""
    target_device = _resolve_whisperx_device(unit)
    logger.info("[EngineFactory] Loading WhisperXEngine on %s (device=%s)", unit["name"], target_device)
    compute_type = _coerce_cpu_compute_type(target_device, config.COMPUTE_TYPE)
    return WhisperXEngine(model_id, device=target_device, compute_type=compute_type)


#: Where a Whisper companion runs when NEMO_COMPANION_DEVICE=CPU, whatever the unit.
_CPU_UNIT = {"type": "CPU", "id": "CPU", "name": "Host CPU"}

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)


def _create_nemo_engine(engine_type: str, model_id: str, unit: dict) -> BaseASREngine:
    """Build a PARAKEET or CANARY engine: its Whisper companion first, then the NeMo model.

    ``model_id`` is the resolved Whisper weights (ASR_MODEL), which for these engines are the
    companion's -- config_model_paths resolves the default to the CTranslate2 cache exactly as
    it does for FASTER-WHISPER, and provisioning already downloads it. The companion is built
    first and released if the NeMo model then fails to load, so a failed load does not leave
    a large-v3 resident in a worker that has no engine to show for it.
    """
    config_nemo = importlib.import_module("modules.core.config_nemo")
    companion_unit = _CPU_UNIT if config_nemo.NEMO_COMPANION_DEVICE == "CPU" else unit
    logger.info("[EngineFactory] Loading %s on %s (Whisper companion on %s)", engine_type, unit["name"], companion_unit["name"])
    companion = _create_faster_whisper_engine(model_id, companion_unit)
    try:
        nemo_engine = importlib.import_module("modules.inference.engines.nemo_onnx_engine")
        return nemo_engine.NemoOnnxEngine(engine_type, unit, companion=companion, cache_root=config.OV_CACHE_DIR)
    except _ANY_EXCEPTION:
        companion.unload()
        raise
