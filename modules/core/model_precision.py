"""The precision of the Whisper weights the service actually runs, for ``/status``.

``config.COMPUTE_TYPE`` is a CTranslate2 setting: ``float16`` on CUDA, ``int8`` everywhere
else. ``/status`` reported it for every engine, so an Intel GPU host running the fp16
OpenVINO export showed ``"compute_type": "int8"``. The A380 comparison against subgen was
planned on that label, as an int8-versus-fp16 contest, before the IR on the box turned out
to hold 935 ``f16`` constants and no ``i8`` or ``u8``. For the engines whose weights carry
their own precision, this module reads it from the weights; for CTranslate2 it reports the
compute type the engine really runs, after the CPU fallback to ``int8``.
"""

from __future__ import annotations

import importlib
import logging
import os
import re

from modules.core import config, config_nemo, engine_registry, model_provisioning, openvino_models

logger = logging.getLogger(__name__)

#: The decoder IR: the larger half of the model, and the one a weight-compressed export
#: always quantizes.
_DECODER_IR = "openvino_decoder_model.xml"
#: The element type of a constant (weight) layer. Parameters and other nodes are left out:
#: a byte-typed input or mask says nothing about how the weights are stored.
_CONST_TYPE = re.compile(rb'type="Const"[^>]*>\s*<data\b[^>]*?element_type="([a-z0-9]+)"')
#: Checked in order. Any integer weight type means the export was compressed, whatever
#: float types its scales keep; i32/i64 constants are shapes and indices, not weights.
_QUANTIZED_TYPES = ((b"u4", "int4"), (b"i4", "int4"), (b"nf4", "int4"), (b"u8", "int8"), (b"i8", "int8"))
_FLOAT_TYPES = ((b"f16", "fp16"), (b"bf16", "bf16"), (b"f32", "fp32"))
_NAME_HINTS = ("int4", "int8", "fp16", "fp32")
#: Imported lazily: modules.core sits below the runtime, which the status process has loaded.
_MODEL_MANAGER = "modules.inference.runtime.model_manager"
#: Parsed IRs by path: ``(mtime_ns, size, precision)``. Only successful parses are kept, so
#: an IR that could not be read is read again on the next poll.
_IR_CACHE: dict[str, tuple[int, int, str]] = {}


def whisper_compute_type() -> str:
    """The precision of the primary Whisper engine's weights, as ``/status`` reports it."""
    return engine_precision(str(config.ASR_ENGINE or ""))


def precision_by_engine() -> dict[str, str]:
    """The precision for every engine this deployment loads (two on a hybrid host)."""
    return {engine: engine_precision(engine) for engine in config.engines_in_use()}


def engine_precision(engine: str) -> str:
    """The precision ``engine`` runs at in this deployment."""
    engine = engine.strip().upper()
    rule = _PRECISION_RULES.get(engine)
    return rule(engine) if rule else config.COMPUTE_TYPE


def _intel_precision(engine: str) -> str:
    return _openvino_precision(str(config.model_id_for_engine(engine)))


def _nemo_precision(engine: str) -> str:
    """The onnx-asr export each unit running ``engine`` loads, e.g. ``int8/fp32`` for NPU + CUDA.

    The export is chosen per unit (``NEMO_QUANTIZATION=AUTO``: int8 on CPU-EP units, fp32
    elsewhere), so a pool with both kinds of unit runs both, and both are listed.
    """
    quantizations = config_nemo.quantizations_for(_units_running(engine))
    return "/".join(quantization or "fp32" for quantization in quantizations)


def _units_running(engine: str) -> list[dict]:
    """The pool's units that run ``engine``; before the pool exists, the configured device."""
    units = [unit for unit in config.HARDWARE_UNITS if config.engine_for_unit(unit) == engine]
    return units or [{"type": config.DEVICE}]


def _openai_whisper_precision(_engine: str) -> str:
    """fp16 on the device torch gave the engine, fp32 where that is the CPU.

    Once loaded, each engine reports its own device (the isolated worker's proxy asks the
    worker), so an Intel GPU whose image has no XPU torch reads ``fp32``. Before that, only
    the devices whose answer is fixed are predicted: torch is never imported here, and on an
    Intel or AMD GPU the answer depends on the image's torch build.
    """
    devices = _loaded_devices("OPENAI-WHISPER")
    if devices:
        return "/".join(sorted({"fp32" if device.startswith("cpu") else "fp16" for device in devices}))
    return _OPENAI_WHISPER_BEFORE_LOAD.get(str(config.DEVICE).upper(), "unverified")


#: Before load: the CPU and the NPU (torch has no NPU backend) decode at fp32, a CUDA unit at
#: fp16 with the CUDA image's torch. An Intel or AMD GPU is known only once the engine loads.
_OPENAI_WHISPER_BEFORE_LOAD = {"CPU": "fp32", "NPU": "fp32", "CUDA": "fp16"}


def _unit_runs_engine(unit_id: str, engine: str) -> bool:
    for unit in config.HARDWARE_UNITS:
        if str(unit.get("id", "")) == str(unit_id):
            return str(config.engine_for_unit(unit)).upper() == engine.upper()
    return True


def _device_of(loaded: object) -> str:
    return str(getattr(loaded, "device", "") or "").strip().lower()


def _engine_matches(unit_id: str, engine: str) -> bool:
    return not engine or _unit_runs_engine(unit_id, engine)


def _loaded_devices(engine: str = "") -> list[str]:
    """The device each loaded engine reports (``/status`` already holds the pool)."""
    pool = getattr(importlib.import_module(_MODEL_MANAGER), "MODEL_POOL", {})
    # Snapshot first: load and unload mutate the pool while /status is reading it.
    items = list(pool.items())
    chosen = [loaded for unit_id, loaded in items if _engine_matches(str(unit_id), engine)]
    return [device for device in map(_device_of, chosen) if device]


def _unit_compute_type(device: str, compute: str) -> str:
    if device == "cpu" and "float16" in compute:
        return "int8"
    return compute


def _ctranslate2_unit_device(device: str) -> str:
    """CTranslate2 runs CUDA as CUDA; every other unit, including Intel GPU/NPU, decodes on CPU."""
    return "cuda" if device.startswith("cuda") else "cpu"


def _configured_ctranslate2_devices(engine: str) -> list[str]:
    return [_ctranslate2_unit_device(str(unit.get("type", "")).strip().lower()) for unit in _units_running(engine)]


def _ctranslate2_devices(engine: str, loaded: list[str]) -> list[str]:
    if loaded:
        return [_ctranslate2_unit_device(device) for device in loaded]
    return _configured_ctranslate2_devices(engine)


def _reported_compute_types(devices: list[str]) -> list[str]:
    compute = str(config.COMPUTE_TYPE)
    return [_unit_compute_type("cpu" if device.startswith("cpu") else device, compute) for device in devices]


def _ctranslate2_compute_type(engine: str = "") -> str:
    """``COMPUTE_TYPE`` as CTranslate2 runs it: half precision falls back to int8 on CPU."""
    name = engine or "FASTER-WHISPER"
    # One snapshot: a worker unload between the WhisperX check and the precision
    # conversion must not fall back to the configured CUDA unit and invent float16.
    loaded = _loaded_devices(name)
    # WhisperX asks its worker which device it can use. Until that engine is loaded,
    # a CUDA unit type is not evidence that the worker will run float16.
    if name == "WHISPERX" and not loaded:
        return "unverified"
    devices = _ctranslate2_devices(name, loaded)
    return "/".join(dict.fromkeys(_reported_compute_types(devices))) or str(config.COMPUTE_TYPE)


def _openvino_precision(model_dir: str) -> str:
    ir_path = os.path.join(model_dir, _DECODER_IR)
    try:
        stat = os.stat(ir_path)
    except OSError:
        return _precision_from_name(model_dir)
    return _ir_precision(ir_path, stat.st_mtime_ns, stat.st_size) or _precision_from_name(model_dir)


def _ir_precision(ir_path: str, mtime_ns: int, size: int) -> str | None:
    """The IR's weight precision, parsed once per file version (``/status`` is polled)."""
    cached = _IR_CACHE.get(ir_path)
    if cached and cached[:2] == (mtime_ns, size):
        return cached[2]
    precision = _parse_ir(ir_path)
    if precision:
        _IR_CACHE[ir_path] = (mtime_ns, size, precision)
    return precision


def _parse_ir(ir_path: str) -> str | None:
    try:
        with open(ir_path, "rb") as handle:
            found = set(_CONST_TYPE.findall(handle.read()))
    except OSError as e:
        logger.debug("[Status] Could not read %s for its precision: %s", ir_path, e)
        return None
    return next((label for element_type, label in _QUANTIZED_TYPES + _FLOAT_TYPES if element_type in found), None)


def _precision_from_name(model_dir: str) -> str:
    """Before the IR is on disk: the precision the model's own name states, or ``"unverified"``.

    Only the directory's own name counts, not its parents. The default cache directory has
    no precision in its name, but provisioning fills it from one fixed export, so that
    export's name answers for it.
    """
    names = os.path.basename(os.path.normpath(model_dir))
    if is_default_ov_dir(model_dir):
        names = f"{names} {model_provisioning.OV_MODEL_ID}"
    return next((hint for hint in _NAME_HINTS if hint in names.lower()), "unverified")


def is_default_ov_dir(model_dir: str) -> bool:
    """Whether this service provisions the directory, as opposed to a model the operator supplied."""
    defaults = (config.OV_CACHE_MODEL_DIR, config.OV_MODEL_PATH, config.OV_MODEL_BAKED, config.OV_MODEL_LEGACY)
    return os.path.normpath(model_dir) in {os.path.normpath(str(path)) for path in defaults}


def is_custom_ov_dir(model_dir: str) -> bool:
    """Whether the directory is the cache this service filled for a custom ``ASR_MODEL``."""
    model = str(config.ASR_ENV)
    if openvino_models.is_local(model) or is_default_ov_dir(model_dir):
        return False
    return os.path.normpath(model_dir) == os.path.normpath(openvino_models.model_dir(config.OV_CACHE_MODEL_DIR, model))


def _own_repo(model_path: str) -> str | None:
    """The export this service downloaded into ``model_path``, or None for the operator's own directory."""
    if is_default_ov_dir(model_path):
        return model_provisioning.OV_MODEL_ID
    return openvino_models.repo_for(config.ASR_ENV) if is_custom_ov_dir(model_path) else None


def repo_to_restore(model_path: str) -> str | None:
    """The export to fetch again: ours, and damaged or missing. None when the directory is to be left alone.

    Missing counts: a worker that died between removing it and downloading it again leaves nothing
    behind, and only a restart of the whole service would have fetched it.
    """
    repo = _own_repo(model_path)
    if repo is None:
        return None
    return None if model_provisioning.ov_validator(repo)(model_path) else repo


_PRECISION_RULES = {
    engine_registry.ENGINE_INTEL_WHISPER: _intel_precision,
    engine_registry.ENGINE_PARAKEET: _nemo_precision,
    engine_registry.ENGINE_CANARY: _nemo_precision,
    engine_registry.ENGINE_FASTER_WHISPER: _ctranslate2_compute_type,
    engine_registry.ENGINE_WHISPERX: _ctranslate2_compute_type,
    engine_registry.ENGINE_OPENAI_WHISPER: _openai_whisper_precision,
}
