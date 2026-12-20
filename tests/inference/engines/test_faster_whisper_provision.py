"""Faster-Whisper provisioning: default cache recovery, and no substitute for a missing custom path."""

import os
from unittest import mock

import pytest

from modules.inference.engines import engine_factory


def test_faster_whisper_provisions_a_missing_cache_directory(tmp_path):
    """A missing default CT2 cache directory is provisioned before load."""
    missing = tmp_path / "whisper"
    mock_fw = mock.MagicMock()
    mock_fw.WhisperModel.return_value = mock.MagicMock()

    def provision(target_dir, *_args, **_kwargs):
        target_dir = missing
        target_dir.mkdir()
        (target_dir / "model.bin").touch()
        os.truncate(target_dir / "model.bin", 11 * 1024 * 1024)
        for name in ("config.json", "preprocessor_config.json", "tokenizer.json"):
            (target_dir / name).write_text("{}")
        return True

    with (
        mock.patch("modules.inference.engines.faster_whisper_engine.config.CT2_CACHE_DIR", str(missing)),
        mock.patch("modules.inference.engines.faster_whisper_engine.model_provisioning.ensure_ct2_whisper", side_effect=provision),
        mock.patch("modules.inference.engines.faster_whisper_engine.importlib.import_module", return_value=mock_fw),
    ):
        engine = engine_factory.FasterWhisperEngine(model_id=str(missing), device="cpu")
    assert engine.model is mock_fw.WhisperModel.return_value


def test_faster_whisper_does_not_provision_a_missing_custom_path(tmp_path):
    """A missing custom path fails instead of downloading the default weights into it."""
    missing = tmp_path / "finetuned"
    with mock.patch("modules.inference.engines.faster_whisper_engine.model_provisioning.ensure_ct2_whisper") as provision:
        with pytest.raises(RuntimeError, match="weights are missing"):
            engine_factory.FasterWhisperEngine(model_id=str(missing), device="cpu")
    provision.assert_not_called()
