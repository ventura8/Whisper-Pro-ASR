"""Provider and OpenVINO resolution helpers for preprocessing."""

import glob
import logging
import os
import threading

from modules.core import config, config_helpers
from modules.inference.engines import worker_errors
from modules.inference.pipeline import openvino_provider_dispatch, openvino_resolver
from modules.monitoring import error_reporting

logger = logging.getLogger(__name__)

ProviderConfig = tuple[list[str], list[dict[str, object]]]
_CPU_ONLY_WARNED: set[str] = set()
_WARNING_LOCK = threading.Lock()


#: Device nodes each family needs inside the container; /dev/dxg is the GPU under WSL2.
_DEVICE_NODES = {"GPU": ("/dev/dri/renderD*", "/dev/dxg"), "NPU": ("/dev/accel/accel*",)}
_SYSFS_CLASS = {"GPU": "drm", "NPU": "accel"}
#: Why OpenVINO lists only the CPU -> what the operator can do about it.
_CPU_ONLY_HINTS = {
    "device_not_mapped": "No device node is visible: map the device into the container (docs/SETUP.md).",
    "device_not_permitted": "The device node is not accessible: add group {gid} to group_add (HOST_INTEL_RENDER_GID, docs/SETUP.md).",
    "driver_rejected": "The device node is accessible but the Intel driver rejected it: check the host driver and the device generation.",
}


def _device_nodes(family: str) -> list[str]:
    return [node for pattern in _DEVICE_NODES.get(family, ()) for node in glob.glob(pattern) if _may_be_intel(node)]


def _may_be_intel(node: str) -> bool:
    """False for another vendor's render node; a node without a readable vendor id stays."""
    vendor = config_helpers.read_vendor_id(f"/sys/class/drm/{os.path.basename(node)}/device/vendor")
    return vendor in (None, "0x8086")


def _cpu_only_cause(family: str) -> str:
    """The first thing that keeps ``family`` from OpenVINO, read from its device nodes."""
    nodes = _device_nodes(family)
    if not nodes:
        return "device_not_mapped"
    if not any(os.access(node, os.R_OK | os.W_OK) for node in nodes):
        return "device_not_permitted"
    return "driver_rejected"


def _cpu_only_hint(family: str, cause: str) -> str:
    """The advice with the group id that opens the node: it differs per host, and only the node knows it."""
    owners = sorted({str(gid) for gid in map(_group_of, _device_nodes(family)) if gid is not None})
    return _CPU_ONLY_HINTS[cause].format(gid=" or ".join(owners) or "<the group owning the device node>")


def _group_of(node: str) -> int | None:
    try:
        return os.stat(node).st_gid
    except OSError:
        return None


def _chip_ids(family: str) -> str:
    """The PCI model ids behind ``family``, which name the generation a driver refused."""
    paths = [f"/sys/class/{_SYSFS_CLASS.get(family, 'drm')}/{os.path.basename(node)}/device/device" for node in _device_nodes(family)]
    return ",".join(sorted({chip for chip in map(config_helpers.read_vendor_id, paths) if chip})) or "not_readable"


def _warn_cpu_only(device_id: str) -> None:
    """Report each requested family once per process without opening its circuit breaker."""
    family = openvino_resolver.openvino_device_family(device_id) or "GPU"
    with _WARNING_LOCK:
        if family in _CPU_ONLY_WARNED:
            return
        _CPU_ONLY_WARNED.add(family)
    cause = _cpu_only_cause(family)
    logger.warning("[UVR] %s requested but OpenVINO sees only CPU. %s", family, _cpu_only_hint(family, cause))
    try:
        error_reporting.capture_event(
            "engine.device_unavailable", level="warning", family=family, reason="uvr_cpu_only", cause=cause, chip=_chip_ids(family)
        )
    except (RuntimeError, ValueError, OSError):
        logger.debug("[UVR] Unable to report CPU fallback", exc_info=True)


def _check_visible_devices(result: ProviderConfig, device_id: str, devices: list[str]) -> ProviderConfig:
    """An empty probe is inconclusive. Only bypass a known CPU-only Intel runtime."""
    if "OpenVINOExecutionProvider" in result[0] and devices == ["CPU"]:
        _warn_cpu_only(device_id)
        return _cpu_provider_config()
    return result


def unit_label(unit, device_id: str, providers: list[str]) -> str:
    """CPU fallback must not claim that the assigned accelerator ran isolation."""
    if providers == ["CPUExecutionProvider"]:
        return "CPU"
    return unit["name"] if unit else device_id


#: What a separation failure arrives as, short of a broken device context.
_SEPARATION_ERRORS = (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError)


def handles_failure(error: Exception, *, raise_device_faults: bool) -> bool:
    """Whether the manager answers ``error`` itself, or lets it reach its caller.

    A broken device context is told by its text: ONNX Runtime raises it as ``Fail``, which is
    not a RuntimeError, so it used to pass the handler by and no CPU retry ever ran. A manager
    inside a worker lets it through once, for a fresh worker is far faster than the CPU.
    """
    if worker_errors.is_device_fault(error):
        return not raise_device_faults
    return isinstance(error, _SEPARATION_ERRORS)


def cpu_may_help(device_type: str, error: Exception) -> bool:
    """Whether a failure on ``device_type`` is worth repeating on the CPU."""
    if device_type == "CPU":
        return False
    if openvino_resolver.is_openvino_target(device_type):
        return worker_errors.is_device_fault(error) or openvino_resolver.is_openvino_session_fallback_error(error)
    return True


def cpu_separator(separator) -> bool:
    """A CPU-only separator needs the CPU lock even on an accelerator unit."""
    return getattr(separator, "onnx_execution_provider", None) == ["CPUExecutionProvider"]


def separation_options(separator, device_type, resolve, runtime):
    """Keep CPU separation serialized and clear any stale OpenVINO context."""
    if device_type == "CPU" or cpu_separator(separator):
        return True, [{}]
    return False, resolve(runtime.get_available_providers())[1]


def cpu_selected(device_type: str, providers: list[str]) -> bool:
    """Distinguish a preselected CPU from a later runtime load failure."""
    return device_type.upper() in {"OPENVINO", "GPU", "NPU"} and providers == ["CPUExecutionProvider"]


def reusable(selected_cpu: bool, resolve, runtime) -> bool:
    """Keep the CPU model warm until an explicit Intel target can accelerate again."""
    if not selected_cpu:
        return True
    return resolve(runtime.get_available_providers())[0] == ["CPUExecutionProvider"]


def _cpu_provider_config() -> ProviderConfig:
    """Return deterministic CPU fallback provider config."""
    return ["CPUExecutionProvider"], [{}]


def _has_intel_accelerator(available_openvino_devices: list[str]) -> bool:
    """Return whether OpenVINO reports an Intel NPU/GPU accelerator device."""
    return openvino_resolver.has_openvino_accelerator_device(available_openvino_devices)


def _first_visible_intel_accelerator(available_openvino_devices: list[str]) -> str:
    """Return the first Intel accelerator token in runtime discovery order."""
    for device in available_openvino_devices:
        family = openvino_resolver.openvino_device_family(device)
        if family in {"GPU", "NPU"}:
            return device
    return "GPU"


def build_openvino_retry_candidates(requested: str, available_devices: list[str]) -> list[str]:
    """Build retry candidates using runtime devices or heuristic fallback."""
    return openvino_resolver.get_openvino_retry_candidates(requested, available_devices)


def resolve_openvino_device_type_for_preprocessing(device_id: str, available_devices: list[str]) -> str:
    """Resolve OpenVINO device type for preprocessing.

    GPU requests should resolve to a concrete OpenVINO GPU device when one is visible,
    while NPU keeps the generic family token because ORT rejects dotted NPU device_type values.
    """
    requested = (device_id or "GPU").upper()
    family = openvino_resolver.openvino_device_family(requested)
    if family == "NPU" and _is_generic_family_request(requested, family):
        return family
    return _resolve_openvino_device_type_with_available_devices(requested, family, available_devices)


def _is_generic_family_request(requested: str, family: str | None) -> bool:
    return bool(family and requested == family)


def _resolve_openvino_device_type_with_available_devices(
    requested: str,
    family: str | None,
    available_devices: list[str],
) -> str:
    if available_devices:
        return openvino_resolver.find_matching_openvino_device(requested, available_devices)
    if family and "." not in requested:
        return family
    return requested


def openvino_provider_config_for_preprocessing(
    device_id: str,
    _ov_cache_dir: str,
    available_devices: list[str],
    _preprocess_threads: int,
) -> ProviderConfig:
    """Return OpenVINO provider config with runtime-resolved device type.

    ``_ov_cache_dir`` is accepted (not just for interface uniformity with sibling
    provider-config functions sharing this call shape) but deliberately unused:
    this function omits ``cache_dir`` for the accelerator families (GPU/NPU):
    a second same-process OpenVINO GPU session that reloads a previously
    compiled on-disk kernel cache has been observed to SIGSEGV on Intel iGPU
    hardware (reproduced identically on openvino 2026.2.1 and 2026.3.0, and
    regardless of whether a CUDA context is also active in the process — a
    driver-level issue, not something a Python-side fix can patch around).
    Skipping the on-disk cache means every session recompiles its kernels
    in-memory instead of risking a reload of a stale/incompatible cache
    blob, trading a few seconds of extra latency per session for not
    crashing the whole process.
    """
    resolved = resolve_openvino_device_type_for_preprocessing(device_id, available_devices)
    provider_options = openvino_resolver.normalize_openvino_provider_options(
        {
            "device_type": resolved,
            "num_streams": "1",
        }
    )

    return ["OpenVINOExecutionProvider", "CPUExecutionProvider"], [provider_options]


def _resolve_auto_amd(target_prep: str, available_providers: list[str]) -> ProviderConfig | None:
    if not openvino_provider_dispatch.has_amd_provider(available_providers):
        return None
    if target_prep == "AMD":
        return openvino_provider_dispatch.amd_provider_config("0", available_providers)
    if target_prep == "AUTO" and "CUDAExecutionProvider" not in available_providers:
        return openvino_provider_dispatch.amd_provider_config("0", available_providers)
    return None


def _resolve_auto_accelerator(
    available_providers: list[str],
    available_openvino_devices: list[str],
    ov_cache_dir: str,
    preprocess_threads: int,
) -> ProviderConfig | None:
    if "CUDAExecutionProvider" in available_providers:
        return openvino_provider_dispatch.cuda_or_cpu_provider_config("0", available_providers)

    if "OpenVINOExecutionProvider" in available_providers and _has_intel_accelerator(available_openvino_devices):
        return openvino_provider_config_for_preprocessing(
            _first_visible_intel_accelerator(available_openvino_devices),
            ov_cache_dir,
            available_openvino_devices,
            preprocess_threads,
        )
    return None


def auto_provider_config_for_preprocessing(
    available_providers: list[str],
    available_openvino_devices: list[str],
    ov_cache_dir: str,
    preprocess_threads: int,
    target_prep: str = "AUTO",
) -> ProviderConfig:
    """Resolve AUTO provider strategy for preprocessing."""
    target = (target_prep or "AUTO").upper()
    amd_cfg = _resolve_auto_amd(target, available_providers)
    if amd_cfg:
        return amd_cfg

    accel_cfg = _resolve_auto_accelerator(available_providers, available_openvino_devices, ov_cache_dir, preprocess_threads)
    return accel_cfg or _cpu_provider_config()


def _resolve_openvino_or_cpu(
    device_id: str,
    available_providers: list[str],
    available_openvino_devices: list[str],
    ov_cache_dir: str,
    preprocess_threads: int,
) -> ProviderConfig:
    """Resolve OpenVINO provider for Intel targets, otherwise return CPU fallback."""
    if "OpenVINOExecutionProvider" not in available_providers:
        return _cpu_provider_config()
    if openvino_resolver.is_openvino_family_disabled(device_id):
        return _cpu_provider_config()
    return openvino_provider_config_for_preprocessing(device_id, ov_cache_dir, available_openvino_devices, preprocess_threads)


def _resolve_auto(
    target_prep: str,
    available_providers: list[str],
    available_openvino_devices: list[str],
    ov_cache_dir: str,
    preprocess_threads: int,
) -> ProviderConfig:
    """Resolve AUTO provider selection strategy."""
    return auto_provider_config_for_preprocessing(
        available_providers,
        available_openvino_devices,
        ov_cache_dir,
        preprocess_threads,
        target_prep=target_prep,
    )


def _resolve_non_cuda_amd_preprocessing(
    normalized_type: str,
    device_id: str,
    available_providers: list[str],
    *,
    available_openvino_devices: list[str],
    ov_cache_dir: str,
    preprocess_threads: int,
) -> ProviderConfig:
    if normalized_type == "CPU":
        return _cpu_provider_config()
    if normalized_type in {"OPENVINO", "GPU", "NPU"}:
        return _resolve_openvino_or_cpu(device_id, available_providers, available_openvino_devices, ov_cache_dir, preprocess_threads)
    return _resolve_auto(
        normalized_type,
        available_providers,
        available_openvino_devices,
        ov_cache_dir,
        preprocess_threads,
    )


def resolve_provider_config_for_preprocessing(
    device_type: str,
    device_id: str,
    available_providers: list[str],
    available_openvino_devices: list[str],
    ov_cache_dir: str,
    *,
    preprocess_threads: int,
) -> ProviderConfig:
    """Resolve preprocessing providers using CUDA/AMD/OpenVINO/CPU dispatch rules."""
    normalized_type = (device_type or "AUTO").upper()

    if normalized_type == "CUDA":
        return openvino_provider_dispatch.cuda_or_cpu_provider_config(device_id, available_providers)

    if normalized_type == "AMD":
        result = openvino_provider_dispatch.amd_provider_config(device_id, available_providers)
    else:
        result = _resolve_non_cuda_amd_preprocessing(
            normalized_type,
            device_id,
            available_providers,
            available_openvino_devices=available_openvino_devices,
            ov_cache_dir=ov_cache_dir,
            preprocess_threads=preprocess_threads,
        )

    safe = _block_openvino_alongside_cuda(result, device_id, available_providers)
    return _check_visible_devices(safe, device_id, available_openvino_devices)


def _block_openvino_alongside_cuda(result: ProviderConfig, device_id: str, available_providers: list[str]) -> ProviderConfig:
    """Redirect to CUDA whenever ASR runs on CUDA and this resolution picked OpenVINO.

    Initializing an OpenVINO GPU/NPU (Level-Zero/OpenCL) context in the same
    process as an already-active CUDA context has been observed to crash/hang
    natively on Intel iGPU hardware. This is a last-resort safety net that
    catches every path that can select OpenVINOExecutionProvider (explicit
    GPU/NPU targeting, AUTO resolution, per-unit preprocessor pooling in
    modules/inference/runtime/model_manager.py) regardless of which one
    triggered it — do not rely on upstream device-selection alone to prevent
    this combination, it has been proven to reach here anyway. Substituting
    CUDA (same vendor as ASR) rather than CPU keeps preprocessing GPU-accelerated;
    cuda_or_cpu_provider_config already falls back to CPU on its own if CUDA
    isn't actually usable in onnxruntime.
    """
    providers, _options = result
    if config.DEVICE != "CUDA" or "OpenVINOExecutionProvider" not in providers:
        return result
    if not _cuda_is_reachable_from_this_process():
        return result
    substituted = openvino_provider_dispatch.cuda_or_cpu_provider_config(device_id, available_providers)
    _warn_if_substitution_lost_acceleration(substituted[0], available_providers)
    return substituted


def _cuda_is_reachable_from_this_process() -> bool:
    """Whether a CUDA context can exist here at all -- the only thing the block above guards.

    The hazard is two contexts in ONE interpreter, so the question is about this process, not
    about what the operator requested. ``ASR_ISOLATE_PREPROCESSING`` is deliberately not
    consulted: it is a *request*, and isolation_policy refuses it on pre-Arc Intel graphics,
    so on such a host it is granted in name only while UVR still runs in this interpreter
    beside the live CUDA context.

    ``CUDA_VISIBLE_DEVICES=""`` is ground truth instead. isolated.py sets it (with
    HIP_VISIBLE_DEVICES) from worker_runtime.ISOLATION_ENV for every GPU and NPU preprocessing
    worker, and preprocessing_worker._load applies it before importing this package at all --
    so in that process CUDA cannot be initialised by anything, and an OpenVINO session has
    nothing to collide with. Anywhere else the variable is unset or non-empty and the block
    still applies, which keeps the failure closed: an unreadable or unexpected value reads as
    "CUDA might be here".
    """
    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        if os.environ.get(name, None) == "":
            return False
    return True


def _warn_if_substitution_lost_acceleration(providers: list[str], available_providers: list[str]) -> None:
    """Say so when the CUDA substitution degraded to the CPU instead.

    The block above substitutes CUDA on the assumption that it keeps preprocessing
    accelerated. That holds only while the *loaded* ONNX Runtime carries a CUDA provider --
    and an explicit ASR_PREPROCESS_DEVICE=GPU makes bootstrap load the Intel build, which
    does not. The substitution then silently lands on CPUExecutionProvider: neither
    accelerator, at roughly a fifth of CUDA's throughput, while every log line still names
    a GPU. Measured on an RTX 3080 + UHD Graphics laptop.
    """
    if "CUDAExecutionProvider" in providers:
        return
    logger.warning(
        "[UVR] OpenVINO is blocked next to a CUDA ASR context and the loaded ONNX Runtime has no "
        "CUDA provider (available: %s), so vocal isolation runs on the CPU. Set "
        "ASR_ISOLATE_PREPROCESSING=1 to run UVR in its own process and keep OpenVINO, or leave "
        "ASR_PREPROCESS_DEVICE unset so the CUDA runtime is loaded.",
        available_providers,
    )
