"""A custom ASR_MODEL on INTEL-WHISPER: the right export, in its own directory.

v1.6.5 handed the name itself to OpenVINO, which failed with ``Could not open
"small/openvino_encoder_model.xml"`` on every request, while provisioning fetched large-v3.
"""

import importlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

import modules.core.config as config_module
from modules.core import model_integrity, model_precision, model_provisioning, openvino_models
from modules.inference.engines import intel_engine

pytestmark = pytest.mark.usefixtures("restore_config_after_reload")


@pytest.mark.parametrize(
    ("model", "repo"),
    [
        ("small", "OpenVINO/whisper-small-fp16-ov"),
        ("tiny.en", "OpenVINO/whisper-tiny.en-fp16-ov"),
        ("large", openvino_models.DEFAULT_REPO),
        ("turbo", "OpenVINO/whisper-large-v3-turbo-fp16-ov"),
        ("Systran/faster-whisper-large-v3", openvino_models.DEFAULT_REPO),
        ("Systran/faster-whisper-medium", "OpenVINO/whisper-medium-fp16-ov"),
        ("openai/whisper-base", "OpenVINO/whisper-base-fp16-ov"),
        ("deepdml/faster-whisper-large-v3-turbo-ct2", "OpenVINO/whisper-large-v3-turbo-fp16-ov"),
        ("distil-large-v3", "OpenVINO/distil-whisper-large-v3-fp16-ov"),
        ("Systran/faster-distil-whisper-large-v3", "OpenVINO/distil-whisper-large-v3-fp16-ov"),
        ("OpenVINO/whisper-small-int8-ov", "OpenVINO/whisper-small-int8-ov"),
        ("someone/whisper-small", "someone/whisper-small"),
        ("Systran/faster-whisper-large-v1", "Systran/faster-whisper-large-v1"),
        ("distil-small", "distil-small"),
        ("___", "___"),
    ],
)
def test_the_export_for_a_model(model, repo):
    """A fine-tune is never swapped for the stock model of the same size."""
    assert openvino_models.repo_for(model) == repo


def test_every_export_has_its_own_directory():
    """Switching models must not purge or overwrite the default one."""
    assert openvino_models.model_dir("/cache/ov", "large-v3") == "/cache/ov"
    assert openvino_models.model_dir("/cache/ov", "small") == "/cache/ov-whisper-small-fp16-ov"
    custom = openvino_models.model_dir("/cache/ov", "someone/../whisper")
    assert custom.startswith("/cache/ov-repo-")
    assert ".." not in custom
    assert openvino_models.model_dir("/cache/ov", "/models/mine") == "/models/mine"


def _intel(model):
    env = {"ASR_ENGINE": "INTEL-WHISPER", "ASR_DEVICE": "GPU", "ASR_MODEL": model}
    core = mock.MagicMock(available_devices=["GPU.0", "CPU"])
    with mock.patch.dict(os.environ, env), mock.patch("openvino.Core", return_value=core):
        importlib.reload(config_module)
    assert config_module.ASR_ENGINE == "INTEL-WHISPER"
    return config_module


@pytest.mark.parametrize("model", ["small", "Systran/faster-whisper-small", "OpenVINO/whisper-small-fp16-ov"])
def test_what_is_provisioned_is_what_the_engine_opens(model):
    """The two used to be decided apart, and disagreed."""
    config = _intel(model)
    assert config.MODEL_ID == f"{config.OV_CACHE_MODEL_DIR}-whisper-small-fp16-ov"
    with mock.patch.object(model_provisioning, "ensure_openvino_whisper", return_value=True) as ensure:
        _label, provision = model_provisioning._whisper_asset_for_engine(config, "INTEL-WHISPER")
        assert provision() is True
    ensure.assert_called_once_with(config.MODEL_ID, "OpenVINO/whisper-small-fp16-ov")
    assert model_precision.is_custom_ov_dir(config.MODEL_ID)
    assert not model_precision.is_default_ov_dir(config.MODEL_ID)
    assert not model_precision.is_custom_ov_dir(config.OV_CACHE_MODEL_DIR)


def test_the_default_model_keeps_its_directory():
    """An upgrade downloads nothing again."""
    config = _intel("Systran/faster-whisper-large-v3")
    assert config.MODEL_ID == config.OV_CACHE_MODEL_DIR
    with mock.patch.object(model_provisioning, "ensure_openvino_whisper", return_value=True) as ensure:
        model_provisioning._whisper_asset_for_engine(config, "INTEL-WHISPER")[1]()
    ensure.assert_called_once_with(config.OV_MODEL_PATH)


def _export(path: Path, size: int) -> Path:
    path.mkdir()
    for name in ("encoder_model", "decoder_model", "tokenizer", "detokenizer"):
        (path / f"openvino_{name}.xml").write_text("<net/>")
        with (path / f"openvino_{name}.bin").open("wb") as handle:
            handle.truncate(size)
    (path / "generation_config.json").write_text("{}")
    return path


def test_a_local_directory_is_checked_and_never_replaced(tmp_path):
    """The operator's own files are not ours to download over."""
    own = _export(tmp_path / "mine", 2 * 1024 * 1024)
    config = SimpleNamespace(ASR_ENV=str(own), MODEL_ID=str(own), OV_MODEL_PATH="/unused")
    with mock.patch.object(model_provisioning, "ensure_openvino_whisper") as ensure:
        assert model_provisioning._ov_provisioner(config)() is True
        (own / "openvino_encoder_model.bin").unlink()
        assert model_provisioning._ov_provisioner(config)() is False
    ensure.assert_not_called()
    with mock.patch.object(model_precision.config, "ASR_ENV", str(own)):
        assert not model_precision.is_custom_ov_dir(str(own))


def test_a_small_export_is_not_called_truncated(tmp_path):
    """whisper-tiny's encoder is 16 MB; the default export's floor is 50 MB."""
    tiny = _export(tmp_path / "tiny", 16 * 1024 * 1024)
    assert model_provisioning.ov_validator("OpenVINO/whisper-tiny-fp16-ov")(tiny) is True
    assert model_provisioning.ov_validator(model_provisioning.OV_MODEL_ID)(tiny) is False
    assert model_integrity.verify_custom_openvino_dir(tmp_path / "missing") is False


def test_a_damaged_custom_export_is_fetched_again_from_its_own_repository(tmp_path, monkeypatch):
    """Restoring it with large-v3 would answer with another model."""
    monkeypatch.setattr(intel_engine.config, "ASR_ENV", "small")
    monkeypatch.setattr(intel_engine.config, "OV_CACHE_MODEL_DIR", str(tmp_path / "ov"))
    damaged = _export(tmp_path / "ov-whisper-small-fp16-ov", 10)
    with mock.patch.object(intel_engine.model_provisioning, "ensure_openvino_whisper", return_value=True) as ensure:
        assert intel_engine.IntelWhisperEngine._restore_corrupted_model(str(damaged)) is True
    assert not damaged.exists()
    ensure.assert_called_once_with(str(damaged), "OpenVINO/whisper-small-fp16-ov")


class _EnglishOnlyConfig:
    """OpenVINO GenAI's config of a ``.en`` model: ``generate()`` refuses a task or a language."""

    is_multilingual = False
    num_beams = 1


def test_an_english_only_model_is_given_no_task_or_language():
    """tiny.en failed every request with "Check '!task.has_value()' failed"."""
    engine = object.__new__(intel_engine.IntelWhisperEngine)
    engine.pipeline = mock.Mock(get_generation_config=_EnglishOnlyConfig)
    engine.device = "GPU"
    prepared = engine.prepare_gen_config("en", "transcribe")
    assert not {"task", "language"} & set(vars(prepared))


def test_a_folder_named_like_the_default_model_does_not_stop_its_download(tmp_path, monkeypatch):
    """A CTranslate2 checkout at ./Systran/faster-whisper-large-v3 was taken for the operator's OpenVINO export."""
    (tmp_path / model_provisioning.WHISPER_ID).mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    config = SimpleNamespace(ASR_ENV=model_provisioning.WHISPER_ID, MODEL_ID="/cache/ov", OV_MODEL_PATH="/cache/ov")
    with mock.patch.object(model_provisioning, "ensure_openvino_whisper", return_value=True) as ensure:
        assert model_provisioning._ov_provisioner(config)() is True
    ensure.assert_called_once_with("/cache/ov")


def test_a_restore_that_was_interrupted_is_finished_by_the_next_worker(tmp_path, monkeypatch):
    """The first one had removed the damaged export and died before downloading it."""
    monkeypatch.setattr(intel_engine.config, "ASR_ENV", "small")
    monkeypatch.setattr(intel_engine.config, "OV_CACHE_MODEL_DIR", str(tmp_path / "ov"))
    missing = str(tmp_path / "ov-whisper-small-fp16-ov")
    with mock.patch.object(intel_engine.model_provisioning, "ensure_openvino_whisper", return_value=True) as ensure:
        assert intel_engine.IntelWhisperEngine._restore_corrupted_model(missing) is True
        assert intel_engine.IntelWhisperEngine._restore_corrupted_model(str(tmp_path / "mine")) is False
    ensure.assert_called_once_with(missing, "OpenVINO/whisper-small-fp16-ov")
