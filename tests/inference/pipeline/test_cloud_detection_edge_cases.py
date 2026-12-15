"""Cloud-first language detection edge cases across pipeline, scheduler, routes and telemetry.

Covers: standard /asr auto-LD never relabelled as a priority wait, partial cloud votes kept
when a later segment loses every provider, empty detections handled as no-speech, a single
readiness check per priority request, deferred priority tokens not stalling standard work,
per-request ``local_only`` / PRIVACY_MODE, idle purge of detection engines, and the
dashboard's view of detection activity and isolated-worker fallback.
"""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

import modules.inference.engines.cloud_whisper_engine as cwe
from modules.api.routes import asr, detect
from modules.api.support import request_utils
from modules.core import utils
from modules.inference import scheduler
from modules.inference.engines import cloud_provider_state, isolated_engine
from modules.inference.pipeline import cloud_detection, language_detection, language_detection_core
from modules.inference.runtime import model_lifecycle
from modules.monitoring import cloud_telemetry, telemetry


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for key in (
        "CLOUD_WHISPER_ORDER",
        "GROQ_API_KEY",
        "NVIDIA_API_KEY",
        "CLOUDFLARE_API_KEY",
        "CLOUDFLARE_ACCOUNT_ID",
        "HF_TOKEN",
        "PRIVACY_MODE",
        cloud_provider_state.STATE_DIR_ENV,
    ):
        monkeypatch.delenv(key, raising=False)
    utils.THREAD_CONTEXT.reset()
    cloud_detection.reset_engines()
    cloud_provider_state.reset()
    cloud_telemetry.cached_cloud_probe.cache_clear()
    yield
    utils.THREAD_CONTEXT.reset()
    cloud_detection.reset_engines()
    cloud_provider_state.reset()
    cloud_telemetry.cached_cloud_probe.cache_clear()


def _pipeline_patches(engine):
    return [
        mock.patch.object(language_detection.cloud_detection, "cloud_detection_engine", return_value=engine),
        mock.patch.object(language_detection, "_prepare_montage", return_value=None),
        mock.patch.object(language_detection, "_generate_sampling_tasks", return_value=[0.0, 30.0, 60.0]),
        mock.patch.object(language_detection.utils, "get_audio_duration", return_value=90.0),
        mock.patch.object(language_detection.scheduler, "update_task_progress"),
    ]


def _run_failing_cloud_scan(is_priority):
    utils.THREAD_CONTEXT.is_priority = is_priority
    mm = mock.Mock()
    mm.run_batch_language_detection_direct.side_effect = cwe.CloudProvidersUnavailable("down")
    patches = _pipeline_patches(SimpleNamespace(order=["groq"]))
    for p in patches:
        p.start()
    try:
        with (
            mock.patch.object(language_detection.scheduler, "update_task_metadata") as meta,
            mock.patch.object(language_detection.scheduler, "request_priority_preemption"),
            mock.patch.object(language_detection, "_execute_batch_scan", return_value={"detected_language": "de"}),
        ):
            language_detection.run_voting_detection("/m.mkv", mm)
        progress = language_detection.scheduler.update_task_progress
        stages = [c.args[1] for c in progress.call_args_list if len(c.args) > 1]
    finally:
        for p in patches:
            p.stop()
    return [c.kwargs.get("status") for c in meta.call_args_list], stages


# --------------------------------------------------------------------------- 1. status


def test_standard_asr_cloud_fallback_is_never_labelled_priority_wait():
    statuses, stages = _run_failing_cloud_scan(is_priority=False)
    assert "queued" not in statuses
    assert "Waiting for Priority Slot" not in stages


def test_priority_cloud_fallback_waits_for_priority_slot():
    statuses, stages = _run_failing_cloud_scan(is_priority=True)
    assert statuses[-1] == "queued"
    assert "Waiting for Priority Slot" in stages


# --------------------------------------------------------------------------- 1. partial votes / empty


class _Detector:
    """CloudOnlyDetector stand-in: answers the first N windows, then every provider is gone."""

    def __init__(self, answers):
        self.answers = list(answers)

    def detect_language(self, _audio):
        if not self.answers:
            raise cwe.CloudProvidersUnavailable("exhausted")
        lang = self.answers.pop(0)
        return (lang, 1.0, [(lang, 1.0)]) if lang else ("", 0.0, [])

    def transcribe(self, *_a, **_k):
        raise cwe.CloudProvidersUnavailable("no transcription fallback")


def _model_manager():
    return SimpleNamespace(
        run_language_detection_core=lambda model, chunk, skip_vad=False: language_detection_core.run_language_detection_core(
            model, chunk, skip_vad=True
        )
    )


def test_votes_collected_before_cloud_exhaustion_are_kept():
    audio = np.zeros(16000 * 90, dtype=np.float32)
    results = language_detection_core._detect_segments(_Detector(["fr", "fr"]), _model_manager(), audio, 3)
    assert [r["detected_language"] for r in results] == ["fr", "fr"]


def test_cloud_exhaustion_before_any_vote_still_propagates():
    audio = np.zeros(16000 * 60, dtype=np.float32)
    with pytest.raises(cwe.CloudProvidersUnavailable):
        language_detection_core._detect_segments(_Detector([]), _model_manager(), audio, 2)


def test_other_segment_errors_still_propagate():
    mm = SimpleNamespace(run_language_detection_core=mock.Mock(side_effect=[{"x": 1}, KeyError("boom")]))
    with pytest.raises(KeyError):
        language_detection_core._detect_segments(object(), mm, np.zeros(16000 * 60, dtype=np.float32), 2)


def test_empty_detection_is_no_speech_not_a_vote():
    res = language_detection_core._detect_language_primary(_Detector([""]), "a.wav", 12.0)
    assert res["confidence"] == 0.0 and res["speech_duration"] == 12.0
    assert language_detection._extract_segment_vote_or_none(res) is None


def test_partial_cloud_votes_win_without_local_uvr_fallback():
    engine = SimpleNamespace(order=["groq"])
    mm = mock.Mock()
    mm.run_batch_language_detection_direct.side_effect = lambda model, path, scans: language_detection_core._detect_segments(
        model, _model_manager(), np.zeros(16000 * 90, dtype=np.float32), scans
    )
    patches = _pipeline_patches(engine)
    for p in patches:
        p.start()
    try:
        with (
            mock.patch.object(language_detection.cloud_detection, "CloudOnlyDetector", return_value=_Detector(["it"])),
            mock.patch.object(language_detection.scheduler, "update_task_metadata"),
            mock.patch.object(language_detection, "_execute_batch_scan") as local_scan,
        ):
            res = language_detection.run_voting_detection("/m.mkv", mm)
    finally:
        for p in patches:
            p.stop()
    assert res["detected_language"] == "it"
    local_scan.assert_not_called()


# --------------------------------------------------------------------------- 7. single readiness check


def test_explicit_cloud_engine_skips_a_second_readiness_check():
    mm = mock.Mock()
    with (
        mock.patch.object(language_detection.cloud_detection, "cloud_detection_engine") as probe,
        mock.patch.object(language_detection, "_generate_sampling_tasks", return_value=[0.0]),
        mock.patch.object(language_detection.utils, "get_audio_duration", return_value=30.0),
        mock.patch.object(language_detection.scheduler, "request_priority_preemption") as preempt,
        mock.patch.object(language_detection, "_execute_batch_scan", return_value={"detected_language": "en"}),
    ):
        language_detection.run_voting_detection("/m.mkv", mm, cloud_engine=None)
    probe.assert_not_called()
    preempt.assert_called_once()


def test_detect_route_hands_its_readiness_decision_to_the_pipeline():
    engine = object()
    with (
        mock.patch.object(detect.cloud_detection, "cloud_detection_engine", return_value=engine) as probe,
        mock.patch.object(detect.routes_utils, "initialize_task_context", return_value=("/m.wav", None, None)),
        mock.patch.object(detect.routes_utils, "apply_worker_context_from_dict"),
        mock.patch.object(detect.routes_utils, "log_audio_source_mode"),
        mock.patch.object(detect.model_manager, "update_task_progress"),
        mock.patch.object(detect.model_manager, "update_task_metadata"),
        mock.patch.object(detect.language_detection, "run_voting_detection", return_value={"detected_language": "en"}) as run,
    ):
        detect._perform_detect_language_task("/m.mkv", None, "m.mkv", 0.0, worker_context={})
    assert probe.call_count == 1
    assert run.call_args.kwargs["cloud_engine"] is engine


# --------------------------------------------------------------------------- 6. scheduler


def test_deferred_priority_does_not_count_until_preemption_requested():
    scheduler.STATE.priority_requests = 0
    with mock.patch.object(scheduler, "_preempt_for_priority"):
        scheduler.wait_for_priority(preempt=False)
        assert scheduler.STATE.priority_requests == 0  # standard tasks keep their units
        scheduler.request_priority_preemption()
        assert scheduler.STATE.priority_requests == 1
        scheduler.release_priority()
    assert scheduler.STATE.priority_requests == 0


def test_uncounted_deferred_release_leaves_other_priority_tokens_alone():
    scheduler.STATE.priority_requests = 1  # another, real priority task
    try:
        with mock.patch.object(scheduler, "_preempt_for_priority"):
            scheduler.wait_for_priority(preempt=False)
            scheduler.release_priority()
        assert scheduler.STATE.priority_requests == 1
    finally:
        scheduler.STATE.priority_requests = 0


def test_normal_priority_counts_immediately():
    scheduler.STATE.priority_requests = 0
    with mock.patch.object(scheduler, "_preempt_for_priority"):
        scheduler.wait_for_priority()
        assert scheduler.STATE.priority_requests == 1
        scheduler.release_priority()
    assert scheduler.STATE.priority_requests == 0


# --------------------------------------------------------------------------- 10. local_only routes


def test_local_only_makes_cloud_detection_unavailable(monkeypatch):
    monkeypatch.setattr(cloud_detection.config, "HARDWARE_UNITS", [{"id": "GPU", "type": "GPU", "name": "Arc"}])
    monkeypatch.setattr(cloud_detection.config, "engine_for_unit", lambda _u: "CLOUD-WHISPER")
    monkeypatch.setattr(cloud_detection.config, "model_id_for_engine", lambda _e: "m")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert cloud_detection.cloud_detection_engine() is not None
    utils.THREAD_CONTEXT.local_only = True
    assert cloud_detection.cloud_detection_engine() is None
    utils.THREAD_CONTEXT.local_only = False
    monkeypatch.setenv("PRIVACY_MODE", "1")
    assert cloud_detection.cloud_detection_engine() is None


def test_detection_engine_activity_is_not_a_units_transcription(monkeypatch):
    monkeypatch.setattr(cloud_detection.config, "HARDWARE_UNITS", [{"id": "GPU", "type": "GPU", "name": "Arc"}])
    monkeypatch.setattr(cloud_detection.config, "engine_for_unit", lambda _u: "CLOUD-WHISPER")
    monkeypatch.setattr(cloud_detection.config, "model_id_for_engine", lambda _e: "m")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert cloud_detection.cloud_detection_engine().activity_key == cloud_telemetry.DETECTION_ACTIVITY_KEY


@pytest.mark.parametrize("raw, expected", [("true", True), ("1", True), ("no", False), (None, False)])
def test_parse_local_only(raw, expected):
    query = {} if raw is None else {"local_only": raw}
    assert request_utils.parse_local_only(query, {}) is expected
    assert request_utils.parse_local_only({}, query) is expected


def test_worker_context_carries_local_only_onto_the_thread():
    request_utils.apply_worker_context_from_dict(
        {"request_json": {}, "endpoint": "/detect-language", "caller_info": {}, "local_only": True}
    )
    assert utils.THREAD_CONTEXT.local_only is True


def test_local_only_detect_requests_never_share_a_cloud_result(monkeypatch):
    monkeypatch.setattr(detect.config, "ENABLE_LD_REQUEST_COALESCING", True)
    with mock.patch.object(detect.detect_coalescing, "build_dedupe_key", return_value="k"):
        assert detect._dedupe_key("/a", None, {"local_only": False}) == "k"
        assert detect._dedupe_key("/a", None, {"local_only": True}) == "k|local_only"


def test_asr_parses_and_applies_local_only():
    params = {}
    asr._apply_prompt_and_format_flags(params, {"local_only": "true"}, {})
    assert params["local_only"] is True
    request = SimpleNamespace(client=None, headers={}, url=SimpleNamespace(path="/asr"))
    context = asr._build_worker_context(request, params, None)
    assert context["local_only"] is True
    asr._apply_worker_context({**context, "clean_audio": None})
    assert utils.THREAD_CONTEXT.local_only is True


# --------------------------------------------------------------------------- 8. idle purge


def test_idle_purge_also_unloads_cloud_detection_engines():
    with mock.patch.object(cloud_detection, "reset_engines") as reset:
        model_lifecycle._clear_whisper_models({})
    reset.assert_called_once()


# --------------------------------------------------------------------------- 2/9. telemetry


GPU = {"id": "GPU", "type": "GPU", "name": "Arc"}


def _cards(engine_type, pool, tasks):
    with (
        mock.patch.object(telemetry.config, "HARDWARE_UNITS", [GPU]),
        mock.patch.object(telemetry.config, "engine_for_unit", lambda unit: engine_type, create=True),
        mock.patch.dict(telemetry.model_manager.MODEL_POOL, pool, clear=True),
        mock.patch.dict(telemetry.model_manager.PREPROCESSOR_POOL, {}, clear=True),
    ):
        return {c["id"]: c for c in telemetry._build_hardware_unit_statuses(tasks)}


def test_probe_env_includes_nim_endpoint_settings():
    assert {"NVIDIA_NIM_URI", "NVIDIA_NIM_FUNCTION_ID"} <= set(cloud_telemetry.CLOUD_PROBE_ENV)


def test_isolated_worker_fallback_shows_local_gpu_busy(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    proxy = object.__new__(isolated_engine.IsolatedEngine)
    proxy.engine_type, proxy.unit, proxy.is_cloud = "CLOUD-WHISPER", GPU, True
    task = [{"task_id": "t", "status": "active", "unit_id": "GPU", "stage": "Transcribing"}]
    with cloud_provider_state.local_fallback("GPU"):
        cards = _cards("CLOUD-WHISPER", {"GPU": proxy}, task)
    assert cards["GPU"]["whisper_status"] == "busy" and cards["GPU"]["cloud_local_fallback"] is True
    assert all(c["whisper_status"] != "busy" for c in cards.values() if c.get("is_cloud"))
    with cloud_provider_state.serving("GPU", "groq-turbo"):
        cards = _cards("CLOUD-WHISPER", {"GPU": proxy}, task)
    assert cards["cloud:groq-turbo"]["whisper_status"] == "busy"
    assert cards["cloud:groq"]["whisper_status"] == "ready"
    assert cards["cloud:groq"]["asr_execution"]["measured"] is True


def test_cloud_detection_activity_and_shared_cooldown_show_on_cards(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("NVIDIA_API_KEY", "n")
    cloud_provider_state.set_cooldown("groq", 100)  # benched by the detector
    with cloud_provider_state.serving(cloud_telemetry.DETECTION_ACTIVITY_KEY, "nvidia-nim"):
        cards = _cards("CLOUD-WHISPER", {}, [])
    assert cards["cloud:groq"]["whisper_status"] == "cooling down"
    assert cards["cloud:groq"]["cooldown_remaining_sec"] > 90
    assert cards["cloud:nvidia-nim"]["whisper_status"] == "busy"
