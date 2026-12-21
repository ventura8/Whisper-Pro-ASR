"""Cache selection must reject malformed CT2 metadata without touching unrelated models."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import model_integrity, model_provisioning
from modules.inference.engines import faster_whisper_engine

_METADATA = ("config.json", "tokenizer.json", "preprocessor_config.json")


def _write_bundle(target: Path) -> None:
    """Create sparse weights and complete metadata for both CT2 layouts."""
    target.mkdir(parents=True, exist_ok=True)
    with (target / "model.bin").open("wb") as weights:
        weights.truncate(model_integrity.MIN_CT2_BIN_BYTES)
    (target / "vocabulary.txt").write_text("token", encoding="utf-8")
    for name in _METADATA:
        (target / name).write_text('{"version":"1.0"}', encoding="utf-8")


@pytest.mark.parametrize("model_id", ["small", "custom/whisper"])
@pytest.mark.parametrize("name", _METADATA)
@pytest.mark.parametrize("invalid", [b'{"unfinished":', b"[]", b"null", b"\xff"])
def test_corrupt_metadata_bypasses_provisioned_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_id: str, name: str, invalid: bytes
) -> None:
    """An incomplete cache must leave the repository ID available for normal Hub loading."""
    root = str(tmp_path / "whisper")
    monkeypatch.setattr(faster_whisper_engine.config, "CT2_CACHE_DIR", root)
    cached = model_provisioning.custom_ct2_cache(root, model_id)
    assert cached is not None
    target = Path(cached)
    _write_bundle(target)
    assert faster_whisper_engine._ensure_ct2_weights(model_id) == cached
    (target / name).write_bytes(invalid)
    assert faster_whisper_engine._ensure_ct2_weights(model_id) == model_id
    assert (target / "model.bin").is_file()


def test_provisioning_repairs_invalid_config_and_reuses_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A truncated config triggers one fresh download, followed by a warm cache hit."""
    target = tmp_path / "ct2"
    _write_bundle(target)
    (target / "config.json").write_text("{", encoding="utf-8")
    download = mock.Mock(side_effect=lambda _repo, output_dir: _write_bundle(Path(output_dir)))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(download_model=download))
    assert model_provisioning.ensure_ct2_whisper(target, "custom/whisper")
    assert model_provisioning.ensure_ct2_whisper(target, "custom/whisper")
    download.assert_called_once_with("custom/whisper", output_dir=target)
