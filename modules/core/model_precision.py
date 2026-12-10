"""The precision of the Whisper weights the service actually runs, for ``/status``.

``config.COMPUTE_TYPE`` is a CTranslate2 setting: ``float16`` on CUDA, ``int8`` everywhere
else. ``/status`` reported it for every engine, so an Intel GPU host running the fp16
OpenVINO export showed ``"compute_type": "int8"``. The A380 comparison against subgen was
planned on that label, as an int8-versus-fp16 contest, before the IR on the box turned out
to hold 935 ``f16`` constants and no ``i8`` or ``u8``. For the engines whose weights carry
their own precision, this module reads it from the weights.
"""

from __future__ import annotations

import functools
import logging
import os
import re

from modules.core import config, config_nemo, engine_registry, model_provisioning

logger = logging.getLogger(__name__)

#: The decoder IR: the larger half of the model, and the one a weight-compressed export
#: always quantizes.
_DECODER_IR = "openvino_decoder_model.xml"
_ELEMENT_TYPE = re.compile(rb'element_type="([a-z0-9]+)"')
#: Checked in order. Any integer weight type means the export was compressed, whatever
#: float types its scales and activations keep; i32/i64 are shapes and token ids, not weights.
_QUANTIZED_TYPES = ((b"u4", "int4"), (b"i4", "int4"), (b"nf4", "int4"), (b"u8", "int8"), (b"i8", "int8"))
_FLOAT_TYPES = ((b"f16", "fp16"), (b"bf16", "bf16"), (b"f32", "fp32"))
_NAME_HINTS = ("int4", "int8", "fp16", "fp32")


def whisper_compute_type() -> str:
    """The precision of the configured Whisper engine's weights, as ``/status`` reports it."""
    engine = str(config.ASR_ENGINE or "").strip().upper()
    if engine == engine_registry.ENGINE_INTEL_WHISPER:
        return _openvino_precision(str(config.MODEL_ID))
    if engine in engine_registry.NEMO_ENGINES:
        return config_nemo.quantization_for(config.DEVICE) or "fp32"
    return config.COMPUTE_TYPE


def _openvino_precision(model_dir: str) -> str:
    ir_path = os.path.join(model_dir, _DECODER_IR)
    try:
        stat = os.stat(ir_path)
    except OSError:
        return _precision_from_name(model_dir)
    return _ir_precision(ir_path, stat.st_mtime_ns, stat.st_size) or _precision_from_name(model_dir)


@functools.lru_cache(maxsize=4)
def _ir_precision(ir_path: str, _mtime_ns: int, _size: int) -> str | None:
    """Read the weight types from the IR once per file version (``/status`` is polled)."""
    found = set()
    try:
        with open(ir_path, "rb") as handle:
            for line in handle:
                found.update(_ELEMENT_TYPE.findall(line))
    except OSError as e:
        logger.debug("[Status] Could not read %s for its precision: %s", ir_path, e)
        return None
    for element_type, label in _QUANTIZED_TYPES + _FLOAT_TYPES:
        if element_type in found:
            return label
    return None


def _precision_from_name(model_dir: str) -> str:
    """Before the IR is on disk: the precision the model's name states, or ``"unverified"``.

    The default cache directory has no precision in its name, but provisioning fills it from
    one fixed export, so that export's name answers for it.
    """
    names = model_dir
    if _is_default_ov_dir(model_dir):
        names = f"{model_dir} {model_provisioning.OV_MODEL_ID}"
    return next((hint for hint in _NAME_HINTS if hint in names.lower()), "unverified")


def _is_default_ov_dir(model_dir: str) -> bool:
    defaults = (config.OV_CACHE_MODEL_DIR, config.OV_MODEL_PATH, config.OV_MODEL_BAKED, config.OV_MODEL_LEGACY)
    return os.path.normpath(model_dir) in {os.path.normpath(str(path)) for path in defaults}
