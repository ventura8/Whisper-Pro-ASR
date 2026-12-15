"""CloudWhisperEngine / NvidiaNimWhisperEngine: shared NIM path, session reuse, cleanup, fallback."""

import io
import wave
from unittest import mock

import numpy as np
import pytest

import modules.inference.engines.cloud_whisper_engine as cwe
from modules.inference.engines import cloud_provider_state, engine_factory, nvidia_nim_engine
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
        "NVIDIA_NIM_COOLDOWN_SEC",
        "NVIDIA_NIM_MAX_CHUNK_SEC",
        "PRIVACY_MODE",
        cloud_provider_state.STATE_DIR_ENV,
    ):
        monkeypatch.delenv(key, raising=False)
    cloud_provider_state.reset()
    yield
    cloud_provider_state.reset()


def _audio(seconds=2.0):
    return np.full(int(seconds * SR), 0.1, dtype=np.float32)


@pytest.fixture
def chunking():
    with (
        mock.patch.object(cwe.nemo_chunking, "decode", return_value=_audio()),
        mock.patch.object(cwe.nemo_chunking, "plan", return_value=[(0.0, 2.0)]),
    ):
        yield


class _FakeFallback:
    def __init__(self):
        self.unloaded = False
        self.calls = []

    def transcribe(self, path, **kw):
        self.calls.append("transcribe")
        return iter([SegmentWrapper(0, 1, "local")]), InferenceInfo("en", 1.0, 1.0)

    def detect_language(self, audio):
        self.calls.append("detect")
        return "de", 0.9, [("de", 0.9)]

    def unload(self):
        self.unloaded = True


def test_encode_wav_handles_nan_and_clipping():
    data = cwe._encode_wav_bytes(np.array([np.nan, 2.0, -2.0, np.inf], dtype=np.float32))
    with wave.open(io.BytesIO(data)) as wf:
        frames = np.frombuffer(wf.readframes(4), dtype=np.int16)
    assert frames.tolist() == [0, 32767, -32767, 32767]


def test_nim_engine_is_single_provider_cloud_engine(monkeypatch):
    monkeypatch.setenv("NVIDIA_NIM_COOLDOWN_SEC", "bogus")  # previously crashed __init__
    monkeypatch.setenv("NVIDIA_NIM_MAX_CHUNK_SEC", "12")
    eng = nvidia_nim_engine.NvidiaNimWhisperEngine("m", device="GPU")
    assert isinstance(eng, cwe.CloudWhisperEngine)
    assert eng.order == ["nvidia-nim"]
    assert eng.cooldown_sec == nvidia_nim_engine.DEFAULT_NIM_COOLDOWN_SEC
    assert eng.max_chunk_sec == 12.0
    assert eng.provider_model("nvidia-nim") == cwe.NIM_MODEL_NAME


def test_factory_routes_all_cloud_engines():
    unit = {"id": "GPU", "name": "Arc"}
    assert type(engine_factory.create_engine("NVIDIA-NIM", "m", unit)).__name__ == "NvidiaNimWhisperEngine"
    assert engine_factory.create_engine("GROQ", "m", unit).order == ["groq"]
    assert engine_factory.create_engine("CLOUD-WHISPER", "m", unit).order == list(cwe.SUPPORTED_PROVIDERS)


def test_nim_engine_unconfigured_falls_back_locally(chunking):
    eng = nvidia_nim_engine.NvidiaNimWhisperEngine("m", device="GPU")
    fb = _FakeFallback()
    eng._fallback_engine = fb
    segs, info = eng.transcribe("a.wav")
    assert [s.text for s in segs] == ["local"] and fb.calls == ["transcribe"]
    assert eng.local_fallback_active is False


def test_nim_recognize_normalizes_bcp47_and_closes_channel(monkeypatch, chunking):
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    eng = nvidia_nim_engine.NvidiaNimWhisperEngine("m", device="GPU")
    seen = {}

    def fake_recognize(wav, *, language, task):
        seen["provider"] = eng.active_provider
        return "hallo welt", "de-DE"

    client = eng._nim_client()
    channel = mock.Mock()
    client._auth = mock.Mock(channel=channel)
    client._service = object()
    monkeypatch.setattr(client, "recognize", fake_recognize)
    segs, info = eng.transcribe("a.wav")
    segs = list(segs)
    assert info.language == "de" and segs[0].text == "hallo welt"
    assert seen["provider"] == "nvidia-nim" and eng.active_provider is None
    eng.unload()
    channel.close.assert_called_once()
    assert eng._nim is None


def test_cascade_reuses_one_http_session_and_cools_down(monkeypatch, chunking):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("HF_TOKEN", "h")
    eng = cwe.CloudWhisperEngine("m", device="CPU", provider="groq,hf-inference")
    session = mock.Mock()
    err = cwe.requests.HTTPError("429")
    err.response = mock.Mock(headers={"Retry-After": "120"})
    groq_resp = mock.Mock(raise_for_status=mock.Mock(side_effect=err))
    hf_resp = mock.Mock(raise_for_status=mock.Mock(), json=mock.Mock(return_value={"text": "hi"}))
    session.post.side_effect = [groq_resp, hf_resp]
    with mock.patch.object(cwe.requests, "Session", return_value=session) as ctor:
        segs, _ = eng.transcribe("a.wav")
        assert [s.text for s in segs] == ["hi"]
        assert ctor.call_count == 1 and session.post.call_count == 2
        assert eng.cooldown_remaining("groq") > 100  # Retry-After honoured
        eng.unload()
    session.close.assert_called_once()


def test_detect_language_falls_back_when_all_benched(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    eng = cwe.CloudWhisperEngine("m", device="CPU", provider="groq")
    cloud_provider_state.set_cooldown("groq", 10**6)
    fb = _FakeFallback()
    eng._fallback_engine = fb
    assert eng.detect_language("a.wav")[0] == "de"
    eng.unload()
    assert fb.unloaded


def test_segments_payload_tolerates_missing_times():
    segs = cwe.CloudWhisperEngine._segments_from_payload(
        {"segments": [{"text": " a ", "start": None, "end": None}, {"text": ""}]}, 5.0, 2.0
    )
    assert [(s.start, s.end, s.text) for s in segs] == [(5.0, 7.0, "a")]


def test_missing_local_engine_never_falls_back_to_cloud():
    from modules.core import config_resolution, engine_registry

    def installed(e):
        return engine_registry.is_cloud_engine(e)  # only cloud engines "installed"

    state = {"engine": "FASTER-WHISPER", "parts": []}
    with mock.patch.object(engine_registry, "engine_is_installed", side_effect=installed):
        config_resolution._fall_back_to_an_installed_engine(state, logger=mock.Mock())
    assert state["engine"] == "FASTER-WHISPER"
