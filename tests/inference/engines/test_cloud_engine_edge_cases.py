"""Cloud ASR engine edge cases: strict language normalisation, the shared provider-state
registry (cooldowns, refcounted activity, cross-process snapshots, bounded detection),
thread-safe sessions, local-only policy, and local-fallback routing/idle release."""

import json
import os
import threading
import time
from unittest import mock

import numpy as np
import pytest

import modules.inference.engines.cloud_whisper_engine as cwe
from modules.core import utils
from modules.inference.engines import (
    cloud_local_fallback,
    cloud_provider_state,
    cloud_request_policy,
    inference_worker,
    isolated_engine,
)
from modules.inference.engines.base import InferenceInfo, SegmentWrapper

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
        "CLOUD_DETECT_MAX_CONCURRENCY",
        "CLOUD_FALLBACK_IDLE_SEC",
        cloud_provider_state.STATE_DIR_ENV,
    ):
        monkeypatch.delenv(key, raising=False)
    utils.THREAD_CONTEXT.reset()
    cloud_provider_state.reset()
    yield
    cloud_provider_state.reset()
    utils.THREAD_CONTEXT.reset()


@pytest.fixture
def chunking():
    audio = np.full(2 * SR, 0.1, dtype=np.float32)
    with (
        mock.patch.object(cwe.nemo_chunking, "decode", return_value=audio),
        mock.patch.object(cwe.nemo_chunking, "plan", return_value=[(0.0, 2.0)]),
    ):
        yield


class _Fallback:
    def __init__(self):
        self.unloaded = False

    def transcribe(self, path, **kw):
        return iter([SegmentWrapper(0, 1, "local")]), InferenceInfo("en", 1.0, 1.0)

    def detect_language(self, audio):
        return "de", 0.9, [("de", 0.9)]

    def unload(self):
        self.unloaded = True


# --------------------------------------------------------------------------- 5. normalize_language


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("['en']", "en"),
        ('["de"]', "de"),
        (["fr"], "fr"),
        (("es",), "es"),
        ("en-US", "en"),
        ("pt_BR", "pt"),
        ("English", "en"),
        (" 'ja' ", "ja"),
        ("en, de", "en"),
        (None, None),
        ("", None),
        ([], None),
        ("123", None),
        ("not a language", None),
        ("<unk>", None),
    ],
)
def test_normalize_language_is_strict(raw, expected):
    assert cwe.normalize_language(raw) == expected


def test_nim_never_receives_a_malformed_language(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    eng = cwe.CloudWhisperEngine("m", device="GPU", provider="nvidia-nim")
    client = mock.Mock()
    client.recognize.return_value = ("hi", "")
    with mock.patch.object(eng, "_nim_client", return_value=client):
        segs, lang = eng._call("nvidia-nim", b"x", language="['bogus!!']", task="transcribe", offset=0.0, chunk_dur=1.0)
    assert client.recognize.call_args.kwargs["language"] is None
    assert lang is None and segs[0].text == "hi"


def test_malformed_provider_language_does_not_become_a_detection(monkeypatch, chunking):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    eng = cwe.CloudWhisperEngine("m", device="CPU", provider="groq")
    with mock.patch.object(eng, "_transcribe_groq", return_value=([], "??garbage??")):
        assert eng.detect_language_cloud_only("a.wav") == ("", 0.0, [])


# --------------------------------------------------------------------------- 3. shared cooldowns


def test_cooldown_set_by_one_engine_benches_provider_for_all(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    pooled = cwe.CloudWhisperEngine("m", device="GPU", provider="groq")
    detector = cwe.CloudWhisperEngine("m", device="GPU", provider="groq")
    err = RuntimeError("429")
    err.response = mock.Mock(headers={"Retry-After": "90"})
    detector._cool_down("groq", err, "language detection")
    assert not pooled.has_ready_provider()
    assert pooled.cooldown_remaining("groq") > 80


def test_set_cooldown_never_shortens_a_longer_one():
    cloud_provider_state.set_cooldown("groq", 100)
    cloud_provider_state.set_cooldown("groq", 1)
    assert cloud_provider_state.cooldown_remaining("groq") > 90
    cloud_provider_state.clear_cooldown("groq")
    assert not cloud_provider_state.is_cooling("groq")


# --------------------------------------------------------------------------- 4. concurrency


def test_active_provider_is_refcounted_across_overlapping_requests():
    eng = cwe.CloudWhisperEngine("m", device="GPU")
    first = cloud_provider_state.serving("GPU", "groq")
    second = cloud_provider_state.serving("GPU", "groq")
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    assert eng.active_provider == "groq"  # the other request is still in flight
    second.__exit__(None, None, None)
    assert eng.active_provider is None


def test_activity_is_scoped_per_unit():
    with cloud_provider_state.serving("cuda:0", "groq"), cloud_provider_state.local_fallback("cuda:1"):
        assert cloud_provider_state.active_providers("cuda:0") == ["groq"]
        assert cloud_provider_state.active_providers("cuda:1") == []
        assert cloud_provider_state.fallback_active("cuda:1") and not cloud_provider_state.fallback_active("cuda:0")
        assert cloud_provider_state.active_providers() == ["groq"]
    assert not cloud_provider_state.fallback_active()


def test_each_thread_gets_its_own_http_session_and_unload_closes_all():
    eng = cwe.CloudWhisperEngine("m", device="CPU")
    sessions = []
    with mock.patch.object(cwe.requests, "Session", side_effect=lambda: mock.Mock()):
        threads = [threading.Thread(target=lambda: sessions.append(eng._http())) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        same_thread = eng._http()
        assert same_thread is eng._http()
    assert len({id(s) for s in sessions}) == 3
    eng.unload()
    for session in sessions + [same_thread]:
        session.close.assert_called_once()
    assert eng._sessions == []


def test_cloud_detections_are_bounded_by_the_semaphore(monkeypatch):
    monkeypatch.setenv("CLOUD_DETECT_MAX_CONCURRENCY", "1")
    monkeypatch.setenv("GROQ_API_KEY", "g")
    eng = cwe.CloudWhisperEngine("m", device="CPU", provider="groq")
    state = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def slow_call(*_a, **_k):
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.05)
        with lock:
            state["now"] -= 1
        return [], "en"

    with mock.patch.object(eng, "_call", side_effect=slow_call):
        threads = [threading.Thread(target=eng._detect_with, args=("groq", b"x", 1.0)) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert state["peak"] == 1


def test_invalid_concurrency_setting_uses_default(monkeypatch):
    monkeypatch.setenv("CLOUD_DETECT_MAX_CONCURRENCY", "lots")
    assert cloud_provider_state._max_concurrent_detections() == cloud_provider_state.DEFAULT_MAX_CONCURRENT_DETECTIONS


# --------------------------------------------------------------------------- 2. cross-process state


def _write_peer(directory, **fields):
    payload = {"pid": os.getpid(), "cooldowns": {}, "active": {}, "fallback": {}, "fallback_loaded": []}
    payload.update(fields)
    with open(os.path.join(directory, "999999.json"), "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


def test_peer_snapshot_shares_cooldowns_and_activity(monkeypatch, tmp_path):
    monkeypatch.setenv(cloud_provider_state.STATE_DIR_ENV, str(tmp_path))
    cloud_provider_state.set_cooldown("hf-inference", 30)
    assert (tmp_path / f"{os.getpid()}.json").exists()  # this process publishes too
    _write_peer(
        str(tmp_path),
        cooldowns={"groq": time.time() + 60},
        active={"GPU": {"nvidia-nim": 1}},
        fallback={"NPU": 1},
        fallback_loaded=["NPU"],
    )
    assert cloud_provider_state.cooldown_remaining("groq") > 50
    assert cloud_provider_state.active_providers("GPU") == ["nvidia-nim"]
    assert cloud_provider_state.fallback_active("NPU") and cloud_provider_state.fallback_loaded("NPU")


def test_corrupt_or_foreign_files_are_ignored(monkeypatch, tmp_path):
    monkeypatch.setenv(cloud_provider_state.STATE_DIR_ENV, str(tmp_path))
    (tmp_path / "1.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    assert cloud_provider_state.active_providers() == []
    assert cloud_provider_state.cooldown_remaining("groq") == 0.0


def test_dead_peer_process_is_ignored(monkeypatch, tmp_path):
    monkeypatch.setenv(cloud_provider_state.STATE_DIR_ENV, str(tmp_path))
    _write_peer(str(tmp_path), active={"GPU": {"groq": 1}})
    with mock.patch.object(cloud_provider_state, "_pid_alive", return_value=False):
        assert cloud_provider_state.active_providers("GPU") == []


def test_enable_sharing_creates_a_private_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(cloud_provider_state.tempfile, "gettempdir", lambda: str(tmp_path))
    path = cloud_provider_state.enable_sharing()
    assert os.path.isdir(path) and str(os.getpid()) in path
    assert os.environ[cloud_provider_state.STATE_DIR_ENV] == path
    assert cloud_provider_state.enable_sharing() == path


def _isolated(engine_type="CLOUD-WHISPER", unit_id="GPU"):
    proxy = object.__new__(isolated_engine.IsolatedEngine)
    proxy.engine_type = engine_type
    proxy.unit = {"id": unit_id, "type": "GPU"}
    proxy.is_cloud = engine_type in ("CLOUD-WHISPER", "GROQ", "NVIDIA-NIM")
    return proxy


def test_isolated_engine_reports_worker_cloud_state(monkeypatch, tmp_path):
    monkeypatch.setenv(cloud_provider_state.STATE_DIR_ENV, str(tmp_path))
    _write_peer(str(tmp_path), fallback={"GPU": 1}, fallback_loaded=["GPU"])
    state = _isolated().cloud_state()
    assert state["local_fallback"] is True and state["fallback_loaded"] is True
    assert _isolated("FASTER-WHISPER").cloud_state() is None


def test_isolated_engine_forwards_local_only_to_cloud_workers_only():
    assert _isolated()._policy_args() == {}
    utils.THREAD_CONTEXT.local_only = True
    assert _isolated()._policy_args() == {"local_only": True}
    assert _isolated("FASTER-WHISPER")._policy_args() == {}


def test_isolated_worker_env_enables_state_sharing(monkeypatch, tmp_path):
    monkeypatch.setenv(cloud_provider_state.STATE_DIR_ENV, str(tmp_path))
    env = _isolated()._worker_env()
    assert env[cloud_provider_state.STATE_DIR_ENV] == str(tmp_path)


# --------------------------------------------------------------------------- 10. local-only policy


def test_privacy_mode_skips_every_provider(monkeypatch, chunking):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("PRIVACY_MODE", "true")
    eng = cwe.CloudWhisperEngine("m", device="CPU", provider="groq")
    eng._fallback_engine = _Fallback()
    with mock.patch.object(eng, "_call") as call:
        segs, _ = eng.transcribe("a.wav")
    call.assert_not_called()
    assert [s.text for s in segs] == ["local"]
    with pytest.raises(cwe.CloudProvidersUnavailable):
        eng.detect_language_cloud_only("a.wav")


def test_request_local_only_flag_forces_local(monkeypatch, chunking):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    eng = cwe.CloudWhisperEngine("m", device="CPU", provider="groq")
    assert eng.has_ready_provider()
    utils.THREAD_CONTEXT.local_only = True
    assert not eng.has_ready_provider()
    utils.THREAD_CONTEXT.local_only = False
    with cloud_request_policy.scope(True):
        assert not eng.has_ready_provider()
    assert eng.has_ready_provider()


def test_worker_wrappers_apply_policy_for_the_whole_call():
    seen = []
    plain = inference_worker._with_cloud_policy(lambda **_k: seen.append(cloud_request_policy.is_local_only()))
    plain(local_only=True)

    def gen(**_k):
        seen.append(cloud_request_policy.is_local_only())
        yield {"event": "x"}
        seen.append(cloud_request_policy.is_local_only())

    list(inference_worker._stream_with_cloud_policy(gen)(local_only=True))
    plain()
    assert seen == [True, True, True, False]


# --------------------------------------------------------------------------- 8. local fallback


@pytest.mark.parametrize(
    "unit, engine",
    [
        ({"id": "cuda:0", "type": "CUDA", "name": "RTX"}, "FASTER-WHISPER"),
        ({"id": "amd:0", "type": "AMD", "name": "RX"}, "OPENAI-WHISPER"),
        ({"id": "CPU", "type": "CPU", "name": "CPU"}, "FASTER-WHISPER"),
    ],
)
def test_fallback_runs_on_the_units_own_gpu(monkeypatch, unit, engine):
    monkeypatch.setattr(cloud_local_fallback._config(), "HARDWARE_UNITS", [unit])
    with mock.patch.object(cloud_local_fallback, "_create", return_value="engine") as create:
        assert cwe.build_local_fallback("m", unit["id"]) == "engine"
    assert create.call_args[0][0] == engine
    assert create.call_args[0][2]["id"] == unit["id"]


def test_unknown_unit_type_is_inferred_from_its_id(monkeypatch):
    monkeypatch.setattr(cloud_local_fallback._config(), "HARDWARE_UNITS", [])
    assert cloud_local_fallback.resolve_unit("cuda:1")["type"] == "CUDA"
    assert cloud_local_fallback.resolve_unit("GPU.0")["type"] == "GPU"
    assert cloud_local_fallback.resolve_unit("weird")["type"] == "CPU"


def test_intel_fallback_needs_an_openvino_ir_else_uses_cpu(monkeypatch, tmp_path):
    cfg = cloud_local_fallback._config()
    monkeypatch.setattr(cfg, "HARDWARE_UNITS", [{"id": "GPU", "type": "GPU", "name": "Arc"}])
    monkeypatch.setattr(cfg, "MODEL_ID_BY_ENGINE", {})
    monkeypatch.setattr(cfg, "OV_MODEL_PATH", str(tmp_path / "missing"))
    monkeypatch.setattr(cfg, "OV_CACHE_MODEL_DIR", str(tmp_path / "missing2"))
    with mock.patch.object(cloud_local_fallback, "_create", return_value="e") as create:
        cwe.build_local_fallback("Systran/faster-whisper-large-v3", "GPU")
    assert create.call_args[0][0] == "FASTER-WHISPER" and create.call_args[0][2]["type"] == "CPU"

    (tmp_path / cloud_local_fallback._OV_IR_MARKER).write_text("<xml/>", encoding="utf-8")
    monkeypatch.setattr(cfg, "OV_MODEL_PATH", str(tmp_path))
    with mock.patch.object(cloud_local_fallback, "_create", return_value="e") as create:
        cwe.build_local_fallback("Systran/faster-whisper-large-v3", "GPU")
    assert create.call_args[0][:2] == ("INTEL-WHISPER", str(tmp_path))


def test_idle_local_fallback_is_released_once_cloud_serves_again(monkeypatch, chunking):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("CLOUD_FALLBACK_IDLE_SEC", "0")
    eng = cwe.CloudWhisperEngine("m", device="CPU", provider="groq")
    fallback = _Fallback()
    with mock.patch.object(cwe, "build_local_fallback", return_value=fallback):
        cloud_provider_state.set_cooldown("groq", 100)
        eng.transcribe("a.wav")  # served locally: fallback loaded
    assert cloud_provider_state.fallback_loaded("CPU") and eng.cloud_state()["fallback_loaded"]
    cloud_provider_state.clear_cooldown("groq")
    with mock.patch.object(eng, "_call", return_value=([SegmentWrapper(0, 1, "cloud")], "en")):
        segs, _ = eng.transcribe("a.wav")
    assert [s.text for s in segs] == ["cloud"]
    assert fallback.unloaded and eng._fallback_engine is None
    assert not cloud_provider_state.fallback_loaded("CPU")


def test_fallback_in_flight_is_never_released():
    eng = cwe.CloudWhisperEngine("m", device="CPU")
    eng.fallback_idle_sec = 0.0
    eng._fallback_engine = _Fallback()
    eng._fallback_inflight = 1
    assert eng.release_idle_fallback() is False
    eng._fallback_inflight = 0
    assert eng.release_idle_fallback() is True


def test_empty_cloud_answer_is_not_an_outage(monkeypatch, chunking):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    eng = cwe.CloudWhisperEngine("m", device="CPU", provider="groq")
    with mock.patch.object(eng, "_call", return_value=([], None)), mock.patch.object(cwe, "build_local_fallback") as local:
        assert eng.detect_language("a.wav") == ("", 0.0, [])
    local.assert_not_called()
    assert not cloud_provider_state.is_cooling("groq")
