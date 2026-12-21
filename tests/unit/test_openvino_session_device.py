"""The OpenVINO device a new ONNX session gets, and the log that reports it.

An OpenVINO EP given no device_type runs on CPU. The UVR worker on an Arc A380 built its
session outside the request's context, so isolation ran entirely on the CPU with no warning.
"""

import logging
import sys
import threading
import types
from unittest import mock

import pytest

from modules.core import utils
from modules.inference.pipeline import onnx_session_watch, openvino_resolver
from modules.inference.pipeline.preprocessing import helpers

OV = ["OpenVINOExecutionProvider", "CPUExecutionProvider"]


@pytest.fixture(autouse=True)
def _clean_state():
    """Each test starts and ends with no remembered request, context options or disabled families."""
    openvino_resolver.clear_requested_openvino_options()
    openvino_resolver.clear_openvino_disabled_families()
    utils.THREAD_CONTEXT.ov_options = None
    yield
    openvino_resolver.clear_requested_openvino_options()
    openvino_resolver.clear_openvino_disabled_families()
    utils.THREAD_CONTEXT.ov_options = None


def _session(active):
    session = mock.MagicMock()
    session.get_providers.return_value = active
    return session


def test_context_options_win():
    """Options set for this context are used as they are."""
    ctx = {"device_type": "GPU.0"}
    assert openvino_resolver.session_openvino_options(OV, None, ctx) is ctx


def test_remembered_request_fills_a_session_built_outside_the_context(caplog, monkeypatch):
    """A session asking for OpenVINO with no device gets the device requested earlier, with a warning."""
    openvino_resolver.set_openvino_context_options([{"device_type": "GPU.0", "num_streams": "1"}])
    monkeypatch.setattr(utils.THREAD_CONTEXT, "ov_options", None)  # the context the session is built in has nothing
    with caplog.at_level(logging.WARNING):
        options = openvino_resolver.session_openvino_options(OV, None, None)
    assert options["device_type"] == "GPU.0"
    assert "requested earlier in this process: GPU.0" in caplog.text


def test_no_fallback_for_cpu_only_or_explicit_device_sessions():
    """CPU-only sessions stay CPU-only, and a device already passed is left alone."""
    openvino_resolver.set_openvino_context_options([{"device_type": "GPU"}])
    assert openvino_resolver.session_openvino_options(["CPUExecutionProvider"], None, None) is None
    assert openvino_resolver.session_openvino_options(None, None, None) is None
    assert openvino_resolver.session_openvino_options(OV, [{"device_type": "NPU"}, {}], None) is None


def test_no_fallback_without_an_earlier_request():
    """With nothing requested in this process the session is left to ONNX Runtime."""
    assert openvino_resolver.session_openvino_options(OV, None, None) is None


def test_device_passed():
    """The device handed to the EP is read from the OpenVINO entry only."""
    assert openvino_resolver.openvino_device_passed(OV, [{"device_type": "GPU"}, {}]) == "GPU"
    assert openvino_resolver.openvino_device_passed(OV, [{}, {}]) == ""
    assert openvino_resolver.openvino_device_passed(OV, None) == ""
    assert openvino_resolver.openvino_device_passed(OV, ["not a dict"]) == ""
    assert openvino_resolver.openvino_device_passed(["CPUExecutionProvider"], [{"device_type": "GPU"}]) == ""


def test_report_gpu_session(caplog):
    """A session on the requested GPU is logged at INFO with no warning."""
    with caplog.at_level(logging.INFO):
        openvino_resolver.report_session_device(_session(OV), OV, [{"device_type": "GPU"}, {}], {"device_type": "GPU"})
    assert "ONNX session runs on OpenVINO GPU" in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_report_warns_when_openvino_lands_on_cpu(caplog):
    """OpenVINO with no device runs on CPU: warn when the A380 was requested."""
    with caplog.at_level(logging.INFO):
        openvino_resolver.report_session_device(_session(OV), OV, None, {"device_type": "GPU"})
    assert "runs on OpenVINO CPU" in caplog.text
    assert "GPU was requested but the ONNX session runs on OpenVINO CPU" in caplog.text


def test_report_warns_on_cpu_provider_fallback(caplog):
    """The CPU EP taking over from a requested NPU is warned too."""
    with caplog.at_level(logging.INFO):
        openvino_resolver.report_session_device(_session(["CPUExecutionProvider"]), OV, None, {"device_type": "NPU"})
    assert "NPU was requested but the ONNX session runs on CPUExecutionProvider" in caplog.text


def test_report_no_warning_for_cpu_requests(caplog):
    """A plain CPU session with no accelerator request is only logged."""
    with caplog.at_level(logging.INFO):
        openvino_resolver.report_session_device(_session(["CPUExecutionProvider"]), ["CPUExecutionProvider"], None, None)
    assert "runs on CPUExecutionProvider" in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_report_tolerates_a_broken_session(caplog):
    """A session that cannot report its providers is skipped quietly."""
    session = mock.MagicMock()
    session.get_providers.side_effect = RuntimeError("gone")
    with caplog.at_level(logging.INFO):
        openvino_resolver.report_session_device(session, OV, None, {"device_type": "GPU"})
    assert "ONNX session runs on" not in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_report_reads_an_explicit_request_from_the_provider_entry(caplog):
    """With no context, a device named in the OpenVINO entry still counts as the request."""
    with caplog.at_level(logging.INFO):
        openvino_resolver.report_session_device(_session(["CPUExecutionProvider"]), OV, [{"device_type": "GPU.0"}, {}], None)
    assert "GPU.0 was requested but the ONNX session runs on CPUExecutionProvider" in caplog.text


def test_remembered_fallback_does_not_disable_the_family(monkeypatch):
    """A CPU fallback of a session filled from the remembered request does not mark GPU unavailable."""

    class FailingSession:
        """Stands in for onnxruntime.InferenceSession, ending up on the CPU EP."""

        def __init__(self, model_path, sess_options=None, providers=None, provider_options=None, **_kwargs):
            self.args = (model_path, sess_options, providers, provider_options)

        def get_providers(self):
            """The CPU EP took over."""
            return ["CPUExecutionProvider"]

    fake_ort = mock.MagicMock()
    fake_ort.InferenceSession = FailingSession
    helpers.apply_onnx_optimizations(mock.MagicMock(ort=fake_ort))
    openvino_resolver.set_openvino_context_options([{"device_type": "GPU"}])
    monkeypatch.setattr(utils.THREAD_CONTEXT, "ov_options", None)
    session = FailingSession("model.onnx", providers=OV)
    assert session.args[3][0]["device_type"] == "GPU"
    assert openvino_resolver.is_openvino_family_disabled("GPU") is False


def test_one_warning_when_the_context_request_falls_back(caplog):
    """A context GPU request that lands on the CPU EP is warned once, by the fallback check."""
    with caplog.at_level(logging.WARNING):
        session = _session(["CPUExecutionProvider"])
        reported = openvino_resolver.log_openvino_cpu_fallback(session, {"device_type": "GPU"})
        gpu = {"device_type": "GPU"}
        openvino_resolver.report_session_device(session, OV, [gpu, {}], gpu, fallback_reported=reported)
    assert reported is True
    assert len([r for r in caplog.records if r.levelno >= logging.WARNING]) == 1


def test_patched_session_gets_the_remembered_device(caplog, monkeypatch):
    """End to end through the patched InferenceSession: the device reaches the EP and is logged."""
    seen = {}

    class FakeSession:
        """Stands in for onnxruntime.InferenceSession."""

        def __init__(self, model_path, sess_options=None, providers=None, provider_options=None, **_kwargs):
            seen.update(model=model_path, providers=providers, provider_options=provider_options, options=sess_options)

        def get_providers(self):
            """The providers the fake activated."""
            return list(seen["providers"])

    fake_ort = mock.MagicMock()
    fake_ort.InferenceSession = FakeSession
    helpers.apply_onnx_optimizations(mock.MagicMock(ort=fake_ort))
    openvino_resolver.set_openvino_context_options([{"device_type": "GPU", "num_streams": "1"}])
    monkeypatch.setattr(utils.THREAD_CONTEXT, "ov_options", None)
    with caplog.at_level(logging.INFO):
        FakeSession("model.onnx", providers=OV)
    assert seen["provider_options"][0]["device_type"] == "GPU"
    assert "ONNX session runs on OpenVINO GPU" in caplog.text


def _fake_ort_module(seen):
    """A stand-in onnxruntime module whose InferenceSession records each build."""

    class Session:
        """Stands in for onnxruntime.InferenceSession."""

        def __init__(self, model_path, sess_options=None, providers=None, provider_options=None, **_kwargs):
            seen.append(provider_options)
            self.providers = providers

        def get_providers(self):
            """The providers the fake activated."""
            return list(self.providers)

    module = types.ModuleType("onnxruntime")
    module.InferenceSession = Session
    return module


def test_hook_sees_sessions_after_onnxruntime_is_imported_again(monkeypatch, caplog):
    """The UVR worker's case: the package bound one onnxruntime, bootstrap imported another.

    audio-separator builds its session from the onnxruntime loaded now, so that is the one
    the hook has to patch; patching only the evicted module left the session unseen.
    """
    stale_seen, live_seen = [], []
    stale, live = _fake_ort_module(stale_seen), _fake_ort_module(live_seen)
    owner = types.SimpleNamespace(ort=stale)
    monkeypatch.setitem(sys.modules, "onnxruntime", live)
    helpers.apply_onnx_optimizations(owner)
    openvino_resolver.set_openvino_context_options([{"device_type": "GPU", "num_streams": "1"}])
    seen_before = onnx_session_watch.sessions_seen()
    with caplog.at_level(logging.INFO):
        sys.modules["onnxruntime"].InferenceSession("model.onnx", providers=OV)
    assert owner.ort is live
    assert onnx_session_watch.sessions_seen() == seen_before + 1
    assert live_seen[0][0]["device_type"] == "GPU"
    assert "ONNX session runs on OpenVINO GPU" in caplog.text


def test_warns_when_a_model_loads_a_session_the_hook_never_saw(caplog):
    """An ONNX Runtime model loaded with no session through the hook is warned about."""
    model = types.SimpleNamespace(uses_pytorch_inference=False)
    with caplog.at_level(logging.WARNING):
        assert onnx_session_watch.warn_if_session_unseen(model, onnx_session_watch.sessions_seen()) is True
    assert "outside the patched InferenceSession" in caplog.text


def test_no_unseen_warning_when_the_hook_saw_the_session_or_torch_runs_it():
    """A session the hook counted, a torch-converted model or no model at all is fine."""
    before = onnx_session_watch.sessions_seen()
    onnx_session_watch.note_session_seen()
    assert onnx_session_watch.warn_if_session_unseen(types.SimpleNamespace(uses_pytorch_inference=False), before) is False
    after = onnx_session_watch.sessions_seen()
    assert onnx_session_watch.warn_if_session_unseen(types.SimpleNamespace(uses_pytorch_inference=True), after) is False
    assert onnx_session_watch.warn_if_session_unseen(None, after) is False


def test_a_session_on_another_thread_does_not_count_for_this_load():
    """Another preprocessor's session, built meanwhile on its own thread, can't hide this one."""
    before = onnx_session_watch.sessions_seen()
    other = threading.Thread(target=onnx_session_watch.note_session_seen)
    other.start()
    other.join()
    assert onnx_session_watch.sessions_seen() == before
    assert onnx_session_watch.warn_if_session_unseen(types.SimpleNamespace(uses_pytorch_inference=False), before) is True
