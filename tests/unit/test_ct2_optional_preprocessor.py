"""Verify repository-specific CT2 assets through the real provisioning and cache checks."""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest

from modules.core import model_integrity, model_provisioning
from modules.inference.engines import faster_whisper_engine


def _install_download(
    monkeypatch: pytest.MonkeyPatch, *, empty_preprocessor: bool = False, tokenizer: bool = True, vocabulary: str | None = "token"
) -> mock.Mock:
    """Keep the real validator and retry logic, replacing only the network download."""

    def populate(_model_id: str, *, output_dir: Path) -> None:
        """Create sparse weights and the selected bundle metadata."""
        target = Path(output_dir)
        target.mkdir(parents=True, exist_ok=True)
        with (target / "model.bin").open("wb") as weights:
            weights.truncate(model_integrity.MIN_CT2_BIN_BYTES)
        (target / "config.json").write_text('{"model_type":"whisper"}', encoding="utf-8")
        if tokenizer:
            (target / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
        if vocabulary is not None:
            (target / "vocabulary.txt").write_text(vocabulary, encoding="utf-8")
        if empty_preprocessor:
            (target / "preprocessor_config.json").touch()

    download = mock.Mock(side_effect=populate)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(download_model=download))
    return download


@pytest.mark.parametrize("model_id", ["Systran/faster-whisper-small", "Systran/faster-whisper-medium", "small", "medium"])
def test_optional_preprocessor_survives_warm_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_id: str) -> None:
    """Official legacy exports work offline after their first download."""
    target = tmp_path / "ct2"
    download = _install_download(monkeypatch)
    assert model_provisioning.ensure_ct2_whisper(target, model_id) is True
    assert model_provisioning.ensure_ct2_whisper(target, model_id) is True
    download.assert_called_once_with(model_id, output_dir=target)
    assert not (target / "preprocessor_config.json").exists()


@pytest.mark.parametrize("model_id", ["base", "large-v3"])
def test_read_denied_metadata_preserves_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_id: str) -> None:
    """Stat succeeds but opening a configuration file fails under the runtime UID."""
    target = tmp_path / "ct2"
    download = _install_download(monkeypatch)
    download(model_id, output_dir=target)
    download.reset_mock()
    (target / "preprocessor_config.json").write_text("{}", encoding="utf-8")
    config = target / "config.json"
    original = Path.open

    def deny_config(path: Path, *args: Any, **kwargs: Any) -> Any:
        """Only deny the metadata read, leaving file size checks intact."""
        if path == config:
            raise PermissionError("configuration access denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_config)
    assert not model_provisioning.ensure_ct2_whisper(target, model_id)
    download.assert_not_called()
    assert config.is_file()
    assert (target / "model.bin").stat().st_size == model_integrity.MIN_CT2_BIN_BYTES


def test_default_large_v3_requires_preprocessor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The default large-v3 export still needs explicit feature extraction settings."""
    download = _install_download(monkeypatch)
    target = tmp_path / "ct2"
    assert model_provisioning.ensure_ct2_whisper(target) is False
    download.assert_called_with("Systran/faster-whisper-large-v3", output_dir=target)


@pytest.mark.parametrize("model_id", ["Systran/faster-whisper-small", "Systran/faster-whisper-medium"])
@pytest.mark.parametrize("vocabulary", [None, ""], ids=["missing", "empty"])
def test_legacy_ct2_needs_vocabulary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_id: str, vocabulary: str | None) -> None:
    """Missing or empty vocabulary files must invalidate a legacy export."""
    download = _install_download(monkeypatch, vocabulary=vocabulary)
    target = tmp_path / "ct2"
    assert model_provisioning.ensure_ct2_whisper(target, model_id) is False
    download.assert_called_with(model_id, output_dir=target)


@pytest.mark.parametrize(
    ("model_id", "empty_preprocessor", "tokenizer"),
    [
        ("other/faster-whisper-small", False, True),
        ("Systran/faster-whisper-small", True, True),
        ("Systran/faster-whisper-medium", False, False),
    ],
    ids=["unknown-repository", "empty-preprocessor", "missing-tokenizer"],
)
def test_invalid_ct2_bundle_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_id: str, empty_preprocessor: bool, tokenizer: bool
) -> None:
    """Missing preprocessing metadata is allowed only on otherwise valid official exports."""
    download = _install_download(monkeypatch, empty_preprocessor=empty_preprocessor, tokenizer=tokenizer)
    target = tmp_path / "ct2"
    assert model_provisioning.ensure_ct2_whisper(target, model_id) is False
    download.assert_called_with(model_id, output_dir=target)


def test_custom_model_cannot_replace_default_weights(tmp_path: Path) -> None:
    """Only large-v3 aliases may share the default directory."""
    cache = str(tmp_path / "whisper")
    model_id = "other/faster-whisper-small"
    config = SimpleNamespace(MODEL_ID=model_id, CT2_CACHE_DIR=cache)
    with mock.patch.object(model_provisioning, "ensure_ct2_whisper") as ensure:
        model_provisioning._ct2_provisioner(config, "FASTER-WHISPER")()
    destination, repo = ensure.call_args.args
    assert repo == model_id
    assert destination.startswith(f"{cache}-repo-")
    assert destination != model_provisioning.custom_ct2_cache(cache, "another/faster-whisper-small")
    assert model_provisioning.custom_ct2_cache(cache, "large") is None


def test_legacy_cache_separates_model_sizes(tmp_path: Path) -> None:
    """Legacy aliases and official IDs share their own cache, separated from large-v3."""
    cache = str(tmp_path / "whisper")
    assert model_provisioning.legacy_ct2_cache(cache, model_provisioning.WHISPER_ID) is None
    assert model_provisioning.legacy_ct2_cache(cache, "other/faster-whisper-small") is None
    assert model_provisioning.legacy_ct2_cache(cache, "small") == f"{cache}-small"
    assert model_provisioning.legacy_ct2_cache(f"{cache}/", "Systran/faster-whisper-small") == f"{cache}-small"
    assert model_provisioning.legacy_ct2_cache(cache, "medium") == f"{cache}-medium"


def test_cuda_load_failure_preserves_legacy_cache_and_unrelated_alias(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A device error on whisper-small says nothing about a sibling directory named small."""
    monkeypatch.setattr(faster_whisper_engine.config, "CT2_CACHE_DIR", str(tmp_path / "whisper"))
    _install_download(monkeypatch)
    target = tmp_path / "whisper-small"
    assert model_provisioning.ensure_ct2_whisper(target, "Systran/faster-whisper-small")
    unrelated = tmp_path / "small" / "keep.txt"
    unrelated.parent.mkdir()
    unrelated.write_text("unrelated", encoding="utf-8")
    load = mock.Mock(side_effect=RuntimeError("CUDA unavailable"))
    monkeypatch.setattr(sys.modules["faster_whisper"], "WhisperModel", load, raising=False)

    with pytest.raises(RuntimeError, match="CUDA unavailable"):
        faster_whisper_engine.FasterWhisperEngine("small", device="cuda", download_root=str(tmp_path))

    assert unrelated.read_text(encoding="utf-8") == "unrelated"
    assert model_integrity.verify_legacy_ct2_dir(target)
    load.assert_called_once()
    assert load.call_args.args[0] == str(target)


@pytest.mark.parametrize("model_id", ["small", "Systran/faster-whisper-small"])
def test_engine_uses_only_validated_size_specific_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_id: str) -> None:
    """An absent or damaged cache leaves downloading to the original repository ID."""
    cache = tmp_path / "whisper"
    target = tmp_path / "whisper-small"
    monkeypatch.setattr(faster_whisper_engine.config, "CT2_CACHE_DIR", str(cache))
    _install_download(monkeypatch)
    assert faster_whisper_engine._ensure_ct2_weights(model_id) == model_id
    assert model_provisioning.ensure_ct2_whisper(target, model_id) is True
    assert faster_whisper_engine._ensure_ct2_weights(model_id) == str(target)
    assert faster_whisper_engine._ensure_ct2_weights("medium") == "medium"
    (target / "vocabulary.txt").unlink()
    assert faster_whisper_engine._ensure_ct2_weights(model_id) == model_id
