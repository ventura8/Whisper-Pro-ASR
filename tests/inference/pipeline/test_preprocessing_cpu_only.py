"""Explicit Intel UVR requests on a CPU-only OpenVINO installation."""

from unittest import mock

import pytest

from modules.inference.pipeline import openvino_resolver, preprocessing
from modules.inference.pipeline.preprocessing import provider

_OV = ["OpenVINOExecutionProvider", "CPUExecutionProvider"]
_CPU = ["CPUExecutionProvider"]


@pytest.fixture(autouse=True)
def isolated_discovery(monkeypatch):
    """Keep process-wide warnings and circuit breakers local to one test."""
    monkeypatch.setattr(provider, "_CPU_ONLY_WARNED", set())
    monkeypatch.setattr(openvino_resolver, "_OPENVINO_DISABLED_FAMILIES", set())
    monkeypatch.setattr(provider.config, "DEVICE", "CPU")
    monkeypatch.setattr(provider.glob, "glob", lambda _pattern: [])
    yield
    openvino_resolver.clear_requested_openvino_options()


def _resolve(target, devices, available=None):
    """Route through the actual provider selector, including the hybrid guard."""
    return provider.resolve_provider_config_for_preprocessing(target, target, available or _OV, devices, "/tmp", preprocess_threads=1)


def test_cpu_only_warnings_bounded_and_nonfatal():
    """Telemetry failure cannot force a retry or accidentally disable the GPU."""
    with mock.patch.object(provider.error_reporting, "capture_event", side_effect=RuntimeError("offline")) as capture:
        for target in ("GPU", "GPU", "NPU", "NPU"):
            assert _resolve(target, ["CPU"]) == (_CPU, [{}])
            assert not openvino_resolver.is_openvino_family_disabled(target)
    assert capture.call_args_list == [
        mock.call(
            "engine.device_unavailable",
            level="warning",
            family=family,
            reason="uvr_cpu_only",
            cause="device_not_mapped",
            chip="not_readable",
        )
        for family in ("GPU", "NPU")
    ]


@pytest.mark.parametrize(
    ("nodes", "accessible", "cause"),
    [([], True, "device_not_mapped"), (["/dev/dri/renderD128"], False, "device_not_permitted"), (["/dev/dxg"], True, "driver_rejected")],
)
def test_cpu_only_warning_names_the_cause(monkeypatch, caplog, nodes, accessible, cause):
    """The operator is told which of the three things to fix."""
    monkeypatch.setattr(provider.glob, "glob", lambda pattern: [node for node in nodes if node.startswith(pattern.rstrip("*"))])
    monkeypatch.setattr(provider.os, "access", lambda _node, _mode: accessible)
    monkeypatch.setattr(provider.config_helpers, "read_vendor_id", lambda _path: None)
    with mock.patch.object(provider.error_reporting, "capture_event") as capture:
        _resolve("GPU", ["CPU"])
    assert capture.call_args.kwargs["cause"] == cause
    assert getattr(provider, "_CPU_ONLY_HINTS")[cause].split("{gid}", maxsplit=1)[0] in caplog.text


@pytest.mark.parametrize(("owner", "advice"), [(mock.Mock(st_gid=109), "add group 109 to group_add"), (OSError(), "the group owning")])
def test_a_closed_render_node_is_reported_with_the_group_that_opens_it(monkeypatch, caplog, owner, advice):
    """The id differs per host, so "add the render group" left the operator to guess it."""
    monkeypatch.setattr(provider.glob, "glob", lambda pattern: ["/dev/dri/renderD128"] if "dri" in pattern else [])
    monkeypatch.setattr(provider.os, "access", lambda _node, _mode: False)
    monkeypatch.setattr(provider.config_helpers, "read_vendor_id", lambda _path: None)
    with mock.patch.object(provider.error_reporting, "capture_event"), mock.patch.object(provider.os, "stat", side_effect=[owner]):
        _resolve("GPU", ["CPU"])
    assert advice in caplog.text


def test_the_report_names_the_chip_a_driver_refused(monkeypatch):
    """The id tells the generation, which the operator's report otherwise never shows."""
    ids = {"/sys/class/drm/renderD128/device/vendor": "0x8086", "/sys/class/drm/renderD128/device/device": "0x56a6"}
    monkeypatch.setattr(provider.glob, "glob", lambda pattern: ["/dev/dri/renderD128"] if "dri" in pattern else [])
    monkeypatch.setattr(provider.os, "access", lambda _node, _mode: True)
    monkeypatch.setattr(provider.config_helpers, "read_vendor_id", ids.get)
    with mock.patch.object(provider.error_reporting, "capture_event") as capture:
        _resolve("GPU", ["CPU"])
    assert capture.call_args.kwargs["chip"] == "0x56a6"


def test_another_vendors_render_node_does_not_count(monkeypatch):
    """An accessible AMD node says nothing about the Intel one that is not."""
    vendors = {"renderD128": "0x8086", "renderD129": "0x1002"}
    monkeypatch.setattr(provider.glob, "glob", lambda pattern: [f"/dev/dri/{node}" for node in vendors] if "dri" in pattern else [])
    monkeypatch.setattr(provider.config_helpers, "read_vendor_id", lambda path: vendors[path.split("/")[4]])
    monkeypatch.setattr(provider.os, "access", lambda node, _mode: node.endswith("129"))
    with mock.patch.object(provider.error_reporting, "capture_event") as capture:
        _resolve("GPU", ["CPU"])
    assert capture.call_args.kwargs["cause"] == "device_not_permitted"


def test_inconclusive_and_alternate_paths():
    """CPU discovery must not take precedence over a viable accelerator."""
    with mock.patch.object(provider.error_reporting, "capture_event") as capture:
        assert _resolve("GPU", [])[0] == _OV
        assert _resolve("GPU", ["CPU", "NPU"])[1][0]["device_type"] == "NPU"
        assert _resolve("AUTO", ["CPU"])[0] == _CPU
        assert _resolve("GPU", ["CPU"], _CPU)[0] == _CPU
    capture.assert_not_called()


def test_cpu_isolation_label_reflects_selected_provider():
    """A GPU-assigned task must identify CPU isolation accurately."""
    unit = {"name": "Intel GPU"}
    assert provider.unit_label(unit, "GPU", _CPU) == "CPU"
    assert provider.unit_label(unit, "GPU", _OV) == "Intel GPU"
    assert provider.unit_label(None, "NPU", _OV) == "NPU"


def test_hybrid_path(monkeypatch):
    """Keep the existing CUDA substitution when CUDA is active in the worker."""
    with mock.patch.object(provider.error_reporting, "capture_event") as capture:
        monkeypatch.setattr(provider.config, "DEVICE", "CUDA")
        monkeypatch.setattr(provider, "_cuda_is_reachable_from_this_process", lambda: True)
        assert _resolve("GPU", ["CPU"], ["CUDAExecutionProvider", *_OV])[0][0] == "CUDAExecutionProvider"
    capture.assert_not_called()


def _assert_cpu_context(manager, cpu):
    """Verify both the initial context and the subsequent separation call."""
    preprocessing.utils.THREAD_CONTEXT.ov_options = {"device_type": "GPU"}
    contexts = []
    cpu.load_model.side_effect = lambda _: contexts.append(preprocessing.utils.THREAD_CONTEXT.ov_options)
    assert manager._init_separator() is cpu
    assert manager._init_separator() is cpu
    assert contexts == [None]
    assert cpu.onnx_execution_provider == _CPU


def _assert_cpu_lock(manager, cpu):
    """Separation on the transient fallback uses the shared CPU lock."""
    with (
        mock.patch.object(preprocessing.utils, "get_audio_duration", return_value=1),
        mock.patch.object(manager, "_separate_audio", return_value=([], cpu)) as separate,
    ):
        manager._run_isolation_pipeline(cpu, "audio.wav")
    assert separate.call_args.kwargs["use_cpu_lock"] is True
    assert separate.call_args.kwargs["target_options"] == [{}]


@pytest.mark.parametrize("family", ["GPU", "NPU"])
def test_warm_cpu_separator_recovers_accelerator(monkeypatch, family):
    """Do not inject an Intel target into CPU load or separation. Recover on visibility."""
    runtime = mock.Mock()
    runtime.__version__ = "test"
    runtime.get_available_providers.return_value = _OV
    devices = ["CPU"]
    monkeypatch.setattr(preprocessing, "ort", runtime)
    monkeypatch.setattr(preprocessing, "_ensure_openvino_onnxruntime", mock.Mock())
    monkeypatch.setattr(preprocessing, "apply_onnx_optimizations", mock.Mock())
    monkeypatch.setattr(openvino_resolver, "get_available_openvino_devices", lambda: devices)
    monkeypatch.setattr(provider.error_reporting, "capture_event", mock.Mock())
    cpu, gpu = mock.Mock(), mock.Mock()
    factory = mock.Mock(side_effect=[cpu, gpu])
    monkeypatch.setattr(preprocessing, "_lazy_import_separator", lambda: factory)
    manager = preprocessing.PreprocessingManager({"id": f"{family}.0", "type": family, "name": "Intel"})
    _assert_cpu_context(manager, cpu)
    _assert_cpu_lock(manager, cpu)
    devices.append(f"{family}.0")
    assert manager._init_separator() is gpu
    assert gpu.onnx_execution_provider == _OV
    assert factory.call_count == 2
