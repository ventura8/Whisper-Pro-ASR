"""Hardware Resource Pool ordering and busy attribution when a cloud ASR engine is active."""

from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import engine_registry
from modules.inference.engines import cloud_provider_state, cloud_whisper_engine
from modules.monitoring import cloud_telemetry, telemetry

GPU_UNIT = {"id": "GPU", "type": "GPU", "name": "Intel Arc A310"}
CPU_UNIT = {"id": "CPU", "type": "CPU", "name": "CPU"}


@pytest.fixture(autouse=True)
def _cloud_env(monkeypatch):
    for key in cloud_telemetry.CLOUD_PROBE_ENV:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "g")
    monkeypatch.setenv("NVIDIA_API_KEY", "n")
    cloud_telemetry.cached_cloud_probe.cache_clear()
    cloud_provider_state.reset()
    yield
    cloud_telemetry.cached_cloud_probe.cache_clear()
    cloud_provider_state.reset()


def _active_task(unit_id="GPU", stage="Transcribing"):
    return [{"task_id": "t1", "status": "active", "unit_id": unit_id, "stage": stage}]


def _build(tasks, *, engine_type, pool=None, units=(GPU_UNIT,)):
    with (
        mock.patch.object(telemetry.config, "HARDWARE_UNITS", list(units)),
        mock.patch.object(telemetry.config, "engine_for_unit", lambda unit: engine_type, create=True),
        mock.patch.dict(telemetry.model_manager.MODEL_POOL, pool or {}, clear=True),
        mock.patch.dict(telemetry.model_manager.PREPROCESSOR_POOL, {}, clear=True),
    ):
        return telemetry._build_hardware_unit_statuses(tasks)


def _ids(cards):
    return [c["id"] for c in cards]


def test_cloud_cascade_listed_before_local_fallback_gpu():
    cards = _build([], engine_type="CLOUD-WHISPER")
    # Default order: groq, nvidia-nim, groq-turbo (groq key covers turbo); cloudflare/hf unconfigured.
    assert _ids(cards) == ["cloud:groq", "cloud:nvidia-nim", "cloud:groq-turbo", "GPU"]
    assert [c["cascade_rank"] for c in cards] == [1, 2, 3, 4]
    assert cards[-1]["cloud_offloaded"] is True


def test_local_engine_has_no_cloud_cards_even_with_keys():
    cards = _build(_active_task(), engine_type="INTEL-WHISPER")
    assert _ids(cards) == ["GPU"]
    assert cards[0]["whisper_status"] == "busy"
    assert "cloud_offloaded" not in cards[0]


def test_isolated_worker_attributes_busy_to_first_cloud_provider_not_gpu():
    isolated = SimpleNamespace(engine_type="CLOUD-WHISPER", device="GPU")  # proxy: no cascade state
    cards = _build(_active_task(), engine_type="CLOUD-WHISPER", pool={"GPU": isolated})
    by_id = {c["id"]: c for c in cards}
    assert by_id["cloud:groq"]["whisper_status"] == "busy"
    assert by_id["cloud:nvidia-nim"]["whisper_status"] == "ready"
    assert by_id["GPU"]["whisper_status"] == "ready"


def test_single_provider_engine_shows_only_its_provider():
    isolated = SimpleNamespace(engine_type="NVIDIA-NIM", device="GPU")
    cards = _build(_active_task(), engine_type="NVIDIA-NIM", pool={"GPU": isolated})
    assert _ids(cards) == ["cloud:nvidia-nim", "GPU"]
    assert cards[0]["whisper_status"] == "busy"
    assert cards[1]["whisper_status"] == "ready"


def test_in_process_engine_reports_exact_provider_and_cooldown():
    engine = cloud_whisper_engine.CloudWhisperEngine("m", device="GPU")
    cloud_provider_state.set_cooldown("groq", 10**6)  # benched
    with cloud_provider_state.serving("GPU", "nvidia-nim"):
        cards = _build(_active_task(), engine_type="CLOUD-WHISPER", pool={"GPU": engine})
    by_id = {c["id"]: c for c in cards}
    assert by_id["cloud:groq"]["whisper_status"] == "cooling down"
    assert by_id["cloud:nvidia-nim"]["whisper_status"] == "busy"
    assert by_id["GPU"]["whisper_status"] == "ready"


def test_gpu_busy_only_when_actually_fell_back():
    engine = cloud_whisper_engine.CloudWhisperEngine("m", device="GPU")
    engine._fallback_engine = object()
    with cloud_provider_state.local_fallback("GPU"):
        cards = _build(_active_task(), engine_type="CLOUD-WHISPER", pool={"GPU": engine})
    by_id = {c["id"]: c for c in cards}
    assert by_id["GPU"]["whisper_status"] == "busy"
    assert all(c["whisper_status"] != "busy" for c in cards if c.get("is_cloud"))


def test_all_providers_benched_attributes_to_local_gpu():
    engine = cloud_whisper_engine.CloudWhisperEngine("m", device="GPU")
    for provider in engine.order:
        cloud_provider_state.set_cooldown(provider, 10**6)
    cards = _build(_active_task(), engine_type="CLOUD-WHISPER", pool={"GPU": engine})
    assert {c["id"]: c["whisper_status"] for c in cards}["GPU"] == "busy"


def test_uvr_stage_keeps_uvr_busy_and_cloud_idle():
    isolated = SimpleNamespace(engine_type="GROQ", device="GPU")
    cards = _build(_active_task(stage="Vocal isolation"), engine_type="GROQ", pool={"GPU": isolated})
    by_id = {c["id"]: c for c in cards}
    assert by_id["GPU"]["uvr_status"] == "busy"
    assert by_id["GPU"]["whisper_status"] == "ready"
    assert by_id["cloud:groq"]["whisper_status"] == "ready"


def test_no_configured_provider_means_no_cloud_cards(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    monkeypatch.delenv("NVIDIA_API_KEY")
    cloud_telemetry.cached_cloud_probe.cache_clear()
    cards = _build(_active_task(), engine_type="CLOUD-WHISPER")
    assert _ids(cards) == ["GPU"]
    assert cards[0]["whisper_status"] == "busy"  # ran on the local fallback


def test_registry_cloud_helpers():
    assert engine_registry.is_cloud_engine("groq")
    assert engine_registry.is_cloud_engine("NVIDIA-NIM")
    assert not engine_registry.is_cloud_engine("INTEL-WHISPER")
    assert set(engine_registry.CLOUD_ENGINE_PROVIDERS) <= set(engine_registry.SUPPORTED_ASR_ENGINES)
