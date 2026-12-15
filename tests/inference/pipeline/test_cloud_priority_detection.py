"""Priority /detect-language with a cloud ASR engine (CLOUD-WHISPER).

Pins the contract that a priority detection follows CLOUD_WHISPER_ORDER first and only
reaches local hardware -- scheduler preemption, UVR vocal isolation, the local fallback
engine -- once every cloud provider is unavailable.
"""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from modules.api.routes import detect
from modules.core import utils
from modules.inference import scheduler
from modules.inference.engines import cloud_provider_state
from modules.inference.engines import cloud_whisper_engine as cwe
from modules.inference.pipeline import cloud_detection, language_detection

SR = 16000


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for key in (
        "CLOUD_WHISPER_ORDER",
        "GROQ_API_KEY",
        "NVIDIA_API_KEY",
        "CLOUDFLARE_API_KEY",
        "CLOUDFLARE_ACCOUNT_ID",
        "HF_TOKEN",
        "PRIVACY_MODE",
    ):
        monkeypatch.delenv(key, raising=False)
    cloud_detection.reset_engines()
    cloud_provider_state.reset()
    yield
    cloud_detection.reset_engines()
    cloud_provider_state.reset()


@pytest.fixture
def decoded():
    with mock.patch.object(cwe.nemo_chunking, "decode", return_value=np.full(2 * SR, 0.1, dtype=np.float32)):
        yield


def _engine(monkeypatch, order="groq,nvidia-nim"):
    monkeypatch.setenv("CLOUD_WHISPER_ORDER", order)
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("NVIDIA_API_KEY", "n")
    return cwe.CloudWhisperEngine("m", device="GPU.0")


# --------------------------------------------------------------------------- engine


def test_cloud_only_detection_follows_order_and_never_builds_local(monkeypatch, decoded):
    engine = _engine(monkeypatch)
    calls = []

    def fake_call(provider, *_a, **_k):
        calls.append(provider)
        if provider == "groq":
            raise RuntimeError("429")
        return [], "fr"

    with mock.patch.object(engine, "_call", side_effect=fake_call), mock.patch.object(cwe, "build_local_fallback") as local:
        assert engine.detect_language_cloud_only("x.wav") == ("fr", 1.0, [("fr", 1.0)])
    assert calls == ["groq", "nvidia-nim"]
    local.assert_not_called()
    assert engine.cooldown_remaining("groq") > 0


def test_cloud_only_detection_raises_instead_of_local_fallback(monkeypatch, decoded):
    engine = _engine(monkeypatch)
    with mock.patch.object(engine, "_call", side_effect=RuntimeError("down")), mock.patch.object(cwe, "build_local_fallback") as local:
        with pytest.raises(cwe.CloudProvidersUnavailable):
            engine.detect_language_cloud_only("x.wav")
    local.assert_not_called()
    assert not engine.has_ready_provider()


def test_unavailable_error_escapes_runtime_error_handlers():
    assert not issubclass(cwe.CloudProvidersUnavailable, (RuntimeError, OSError, ValueError))


def test_plain_detect_language_still_falls_back_locally(monkeypatch):
    engine = cwe.CloudWhisperEngine("m", device="GPU.0")  # nothing configured
    fallback = mock.Mock()
    fallback.detect_language.return_value = ("de", 0.9, [("de", 0.9)])
    with mock.patch.object(cwe, "build_local_fallback", return_value=fallback):
        assert engine.detect_language("x.wav")[0] == "de"


# --------------------------------------------------------------------------- engine resolution


def _units(monkeypatch, engine_type):
    monkeypatch.setattr(cloud_detection.config, "HARDWARE_UNITS", [{"id": "GPU.0", "type": "GPU", "name": "Arc A310"}])
    monkeypatch.setattr(cloud_detection.config, "engine_for_unit", lambda _u: engine_type)
    monkeypatch.setattr(cloud_detection.config, "model_id_for_engine", lambda _e: "m")


def test_cloud_detection_engine_none_for_local_engine(monkeypatch):
    _units(monkeypatch, "INTEL-WHISPER")
    assert cloud_detection.cloud_detection_engine() is None


def test_cloud_detection_engine_none_without_ready_provider(monkeypatch):
    _units(monkeypatch, "CLOUD-WHISPER")
    assert cloud_detection.cloud_detection_engine() is None


def test_cloud_detection_engine_cached_when_provider_ready(monkeypatch):
    _units(monkeypatch, "CLOUD-WHISPER")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    first = cloud_detection.cloud_detection_engine()
    assert first is not None and first.order[0] == "groq"
    assert cloud_detection.cloud_detection_engine() is first


def test_cloud_only_detector_transcribe_never_runs_locally():
    with pytest.raises(cwe.CloudProvidersUnavailable):
        cloud_detection.CloudOnlyDetector(mock.Mock()).transcribe("x.wav", beam_size=1)


# --------------------------------------------------------------------------- scheduler


def test_wait_for_priority_without_preempt_defers_then_preempts_once():
    utils.THREAD_CONTEXT.reset()
    with mock.patch.object(scheduler, "_preempt_for_priority") as preempt:
        scheduler.wait_for_priority(preempt=False)
        preempt.assert_not_called()
        scheduler.request_priority_preemption()
        scheduler.request_priority_preemption()
        assert preempt.call_count == 1
        scheduler.release_priority()
    assert scheduler.STATE.priority_requests == 0


def test_request_priority_preemption_noop_when_not_deferred():
    utils.THREAD_CONTEXT.reset()
    with mock.patch.object(scheduler, "_preempt_for_priority") as preempt:
        scheduler.wait_for_priority()
        assert preempt.call_count == 1
        scheduler.request_priority_preemption()
        assert preempt.call_count == 1
        scheduler.release_priority()


# --------------------------------------------------------------------------- voting pipeline


def _model_manager():
    mm = mock.Mock()
    mm.run_batch_language_detection_direct.return_value = [
        {"detected_language": "fr", "confidence": 1.0, "all_probabilities": {"fr": 1.0}}
    ] * 3
    return mm


def _patch_pipeline(engine):
    return [
        mock.patch.object(language_detection.cloud_detection, "cloud_detection_engine", return_value=engine),
        mock.patch.object(language_detection, "_prepare_montage", return_value=None),
        mock.patch.object(language_detection, "_generate_sampling_tasks", return_value=[0.0, 30.0, 60.0]),
        mock.patch.object(language_detection.utils, "get_audio_duration", return_value=90.0),
        mock.patch.object(language_detection.scheduler, "update_task_metadata"),
        mock.patch.object(language_detection.scheduler, "update_task_progress"),
    ]


def test_priority_detection_uses_cloud_without_unit_uvr_or_preemption():
    engine = SimpleNamespace(order=["groq", "nvidia-nim"])
    mm = _model_manager()
    patches = _patch_pipeline(engine)
    for p in patches:
        p.start()
    try:
        with (
            mock.patch.object(language_detection.scheduler, "request_priority_preemption") as preempt,
            mock.patch.object(language_detection, "_execute_batch_scan") as local_scan,
        ):
            res = language_detection.run_voting_detection("/media/movie.mkv", mm)
    finally:
        for p in patches:
            p.stop()
    assert res["detected_language"] == "fr"
    preempt.assert_not_called()
    local_scan.assert_not_called()
    mm.model_lock_ctx.assert_not_called()
    mm.run_vocal_isolation_direct.assert_not_called()
    detector = mm.run_batch_language_detection_direct.call_args[0][0]
    assert isinstance(detector, cloud_detection.CloudOnlyDetector) and detector.engine is engine


def test_priority_detection_falls_back_to_local_only_when_cloud_unavailable():
    engine = SimpleNamespace(order=["groq"])
    mm = _model_manager()
    mm.run_batch_language_detection_direct.side_effect = cwe.CloudProvidersUnavailable("all down")
    patches = _patch_pipeline(engine)
    for p in patches:
        p.start()
    try:
        with (
            mock.patch.object(language_detection.scheduler, "request_priority_preemption") as preempt,
            mock.patch.object(language_detection, "_execute_batch_scan", return_value={"detected_language": "de"}) as local_scan,
        ):
            res = language_detection.run_voting_detection("/media/movie.mkv", mm)
    finally:
        for p in patches:
            p.stop()
    assert res == {"detected_language": "de"}
    preempt.assert_called_once()
    local_scan.assert_called_once()


def test_inconclusive_cloud_votes_retry_on_cloud_not_local():
    engine = SimpleNamespace(order=["groq"])
    mm = _model_manager()
    mm.run_batch_language_detection_direct.return_value = []
    mm.run_language_detection_core.return_value = {"detected_language": "en", "confidence": 1.0}
    patches = _patch_pipeline(engine)
    for p in patches:
        p.start()
    try:
        with mock.patch.object(language_detection, "_execute_batch_scan") as local_scan:
            res = language_detection.run_voting_detection("/media/movie.mkv", mm)
    finally:
        for p in patches:
            p.stop()
    assert res["detected_language"] == "en" and res["segments_processed"] == 1
    local_scan.assert_not_called()
    assert isinstance(mm.run_language_detection_core.call_args[0][0], cloud_detection.CloudOnlyDetector)


# --------------------------------------------------------------------------- route


@pytest.mark.parametrize("engine, expected_preempt", [(object(), False), (None, True)])
def test_detect_route_defers_preemption_only_when_cloud_ready(engine, expected_preempt):
    utils.THREAD_CONTEXT.reset()
    with (
        mock.patch.object(detect.cloud_detection, "cloud_detection_engine", return_value=engine),
        mock.patch.object(detect.routes_utils, "initialize_task_context", return_value=(None, None, ("stop", 400))) as init,
        mock.patch.object(detect.model_manager, "record_task_failure"),
        mock.patch.object(detect.routes_utils, "apply_worker_context_from_dict"),
        mock.patch.object(detect.routes_utils, "log_audio_source_mode"),
    ):
        detect._perform_detect_language_task("/media/a.mkv", None, "a.mkv", 0.0, worker_context={})
    assert init.call_args.kwargs["preempt"] is expected_preempt
