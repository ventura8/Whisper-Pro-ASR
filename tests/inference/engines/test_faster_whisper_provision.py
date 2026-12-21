"""Faster-Whisper provisioning: default cache recovery, and no substitute for a missing custom path."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from modules.inference.engines import engine_factory

_CT2_FILES = ("config.json", "preprocessor_config.json", "tokenizer.json")


def _write_ct2_dir(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    (target / "model.bin").touch()
    os.truncate(target / "model.bin", 11 * 1024 * 1024)
    for name in _CT2_FILES:
        (target / name).write_text("{}")


def test_faster_whisper_provisions_a_missing_cache_directory(tmp_path: Path) -> None:
    """A missing default CT2 cache directory is provisioned before load."""
    missing = tmp_path / "whisper"
    loaded = mock.MagicMock()
    mock_fw = mock.MagicMock()

    def provision(target_dir: str, *_args: Any, **_kwargs: Any) -> bool:
        _write_ct2_dir(Path(target_dir))
        return True

    def load_model(model_path: str, **_kwargs: Any) -> mock.MagicMock:
        model_dir = Path(model_path)
        assert (model_dir / "model.bin").is_file()
        assert all((model_dir / name).is_file() for name in _CT2_FILES)
        return loaded

    mock_fw.WhisperModel.side_effect = load_model

    with (
        mock.patch("modules.inference.engines.faster_whisper_engine.config.CT2_CACHE_DIR", str(missing)),
        mock.patch(
            "modules.inference.engines.faster_whisper_engine.model_provisioning.ensure_ct2_whisper",
            side_effect=provision,
        ) as provisioned,
        mock.patch("modules.inference.engines.faster_whisper_engine.importlib.import_module", return_value=mock_fw),
    ):
        engine = engine_factory.FasterWhisperEngine(model_id=str(missing), device="cpu")
    provisioned.assert_called_once()
    assert provisioned.call_args.args[0] == str(missing)
    mock_fw.WhisperModel.assert_called_once()
    assert mock_fw.WhisperModel.call_args.args[0] == str(missing)
    assert engine.model is loaded


def test_faster_whisper_does_not_provision_a_missing_custom_path(tmp_path: Path) -> None:
    """A missing custom path fails instead of downloading the default weights into it."""
    missing = tmp_path / "finetuned"
    with mock.patch("modules.inference.engines.faster_whisper_engine.model_provisioning.ensure_ct2_whisper") as provision:
        with pytest.raises(RuntimeError, match="weights are missing"):
            engine_factory.FasterWhisperEngine(model_id=str(missing), device="cpu")
    provision.assert_not_called()
