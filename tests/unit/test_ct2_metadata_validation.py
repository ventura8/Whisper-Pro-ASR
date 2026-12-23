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


@pytest.mark.parametrize(
    "error",
    [RuntimeError("invalid model version"), TypeError("invalid config"), KeyError("lang"), Exception("Model missing. at line 1 column 2")],
)
def test_rejected_export_tries_repository_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    """A valid JSON object can still be incompatible with the installed runtime."""
    root = str(tmp_path / "whisper")
    model_id = "custom/whisper"
    monkeypatch.setattr(faster_whisper_engine.config, "CT2_CACHE_DIR", root)
    cached = model_provisioning.custom_ct2_cache(root, model_id)
    assert cached is not None
    _write_bundle(Path(cached))
    model = object()
    load = mock.Mock(side_effect=[error, model])
    monkeypatch.setattr(faster_whisper_engine, "_init_whisper_model", load)
    with mock.patch.object(model_integrity, "purge_corrupted_path") as purge:
        engine = faster_whisper_engine.FasterWhisperEngine(model_id, device="cpu", download_root=str(tmp_path))
    purge.assert_not_called()
    assert engine.model is model
    options = faster_whisper_engine.LoadOptions(device="cpu", download_root=str(tmp_path))
    assert load.call_args_list == [mock.call(cached, options), mock.call(model_id, options)]


def test_repository_retry_failure_is_terminal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed fallback never purges the unrelated Hub directory or loops back to the export."""
    monkeypatch.setattr(faster_whisper_engine, "_ensure_ct2_weights", mock.Mock(return_value="local-export"))
    (tmp_path / "small").mkdir()
    load = mock.Mock(side_effect=[ValueError("incompatible config"), RuntimeError("offline")])
    monkeypatch.setattr(faster_whisper_engine, "_init_whisper_model", load)
    with mock.patch.object(model_integrity, "purge_corrupted_path") as purge, pytest.raises(RuntimeError, match="offline"):
        faster_whisper_engine.FasterWhisperEngine("small", device="cpu", download_root=str(tmp_path))
    purge.assert_not_called()
    assert load.call_count == 2


@pytest.mark.parametrize("resolved", ["small", "local-export"])
def test_unreadable_weights_never_purged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resolved: str) -> None:
    """No Hub cleanup or download is appropriate when the process lacks permission."""
    monkeypatch.setattr(faster_whisper_engine, "_ensure_ct2_weights", mock.Mock(return_value=resolved))
    (tmp_path / "small").mkdir()
    load = mock.Mock(side_effect=PermissionError("unreadable"))
    monkeypatch.setattr(faster_whisper_engine, "_init_whisper_model", load)
    with mock.patch.object(model_integrity, "purge_corrupted_path") as purge, pytest.raises(PermissionError):
        faster_whisper_engine.FasterWhisperEngine("small", device="cpu", download_root=str(tmp_path))
    purge.assert_not_called()
    load.assert_called_once()


def test_a_local_folder_is_checked_and_not_downloaded(tmp_path: Path) -> None:
    """It is no repository id, and a failed download would also stop the assets after it."""
    folder = tmp_path / "nemo-parakeet-companion"
    folder.mkdir()
    config = SimpleNamespace(MODEL_ID=str(folder), CT2_CACHE_DIR=str(tmp_path / "whisper"))
    with mock.patch.object(model_provisioning, "ensure_ct2_whisper") as download:
        assert model_provisioning._ct2_provisioner(config, "FASTER-WHISPER")() is False
        _write_bundle(folder)
        assert model_provisioning._ct2_provisioner(config, "FASTER-WHISPER")() is True
    download.assert_not_called()
