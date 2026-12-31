"""Separator loading and audio-separator ONNX patching tests.

This module hosts the subset of `test_preprocessing.py` that covers:
- separator default model loading
- audio-separator ONNX checks + safe_separate validation

Keeping these focused helps reduce per-file size.
"""

from __future__ import annotations

import types
from pathlib import Path
from unittest import mock

import pytest

from modules.inference.pipeline.preprocessing import PreprocessingManager
from modules.inference.pipeline.preprocessing import helpers as preprocessing_helpers


@pytest.fixture
def prep_manager():
    """Provide a clean PreprocessingManager instance for isolated unit tests."""
    unit = {"id": "CPU", "type": "CPU", "name": "CPU"}
    return PreprocessingManager(assigned_unit=unit)


class TestLoadSeparatorModelDefault:
    """Tests for PreprocessingManager._load_separator_model_default."""

    def test_accelerator_fallback_to_cpu_success(self, prep_manager):
        separator = mock.MagicMock()
        separator.onnx_execution_provider = [
            "ROCMExecutionProvider",
            "CPUExecutionProvider",
        ]
        call_count = 0

        def fake_load_model(model_name):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise RuntimeError("AMD driver failure")

        separator.load_model.side_effect = fake_load_model
        prep_manager._load_separator_model_default(separator)
        assert separator.onnx_execution_provider == ["CPUExecutionProvider"]
        assert call_count == 2

    def test_cpu_load_failure_raises(self, prep_manager):
        separator = mock.MagicMock()
        separator.onnx_execution_provider = ["CPUExecutionProvider"]
        separator.load_model.side_effect = RuntimeError("CPU load failure")
        with pytest.raises(RuntimeError, match="CPU load failure"):
            prep_manager._load_separator_model_default(separator)
        assert prep_manager.separator is None


class TestAudioSeparatorPatches:
    """Tests for _patch_audio_separator_onnx_check wrappers."""

    def test_safe_download_model_files_existing_and_delegation(self, tmp_path):
        fake_cls = type("FakeSeparator", (), {})
        model_file = tmp_path / "UVR-MDX-NET-Inst_HQ_3.onnx"
        model_file.write_bytes(b"mock_onnx_bytes")

        fake_cls.is_patched = False
        fake_cls.download_model_files = None
        with (
            mock.patch("importlib.import_module") as mock_import,
            mock.patch.object(preprocessing_helpers.model_integrity, "verify_onnx_model_file", return_value=True),
        ):
            mock_import.return_value = mock.MagicMock(Separator=fake_cls)
            preprocessing_helpers._patch_audio_separator_onnx_check()

            instance = fake_cls()
            instance.model_file_dir = str(tmp_path)

            # Test existing valid file branch
            res = instance.download_model_files("UVR-MDX-NET-Inst_HQ_3.onnx")
            assert res[0] == "UVR-MDX-NET-Inst_HQ_3.onnx"
            assert res[3] == str(model_file)

        # Test corrupt/invalid checksum file branch (purges, then delegates to the original
        # downloader so a replacement is actually fetched). With download_model_files left
        # None the wrapper had nothing to delegate to and raised FileNotFoundError, so the
        # assertion below passed whether or not the delegation existed -- the branch that
        # matters, re-downloading after a purge, was never exercised.
        fake_cls.is_patched = False
        original_download = mock.MagicMock(return_value=("replacement", "MDX", "UVR-MDX-NET-Inst_HQ_3", "/downloaded.onnx", None))
        fake_cls.download_model_files = original_download
        with (
            mock.patch("importlib.import_module") as mock_import,
            mock.patch.object(preprocessing_helpers.model_integrity, "verify_onnx_model_file", return_value=False),
        ):
            mock_import.return_value = mock.MagicMock(Separator=fake_cls)
            preprocessing_helpers._patch_audio_separator_onnx_check()

            instance2 = fake_cls()
            instance2.model_file_dir = str(tmp_path)
            assert instance2.download_model_files("UVR-MDX-NET-Inst_HQ_3.onnx")[0] == "replacement"
            assert not model_file.exists(), "the failing file must be purged before re-downloading"
            original_download.assert_called_once()

        # With no original downloader there is nothing to fall back to, and the wrapper must
        # say so rather than returning the purged path as if it were valid.
        fake_cls.is_patched = False
        fake_cls.download_model_files = None
        model_file.write_bytes(b"mock_onnx_bytes")
        with (
            mock.patch("importlib.import_module") as mock_import,
            mock.patch.object(preprocessing_helpers.model_integrity, "verify_onnx_model_file", return_value=False),
        ):
            mock_import.return_value = mock.MagicMock(Separator=fake_cls)
            preprocessing_helpers._patch_audio_separator_onnx_check()

            instance2b = fake_cls()
            instance2b.model_file_dir = str(tmp_path)
            with pytest.raises(FileNotFoundError, match=r"Model file UVR-MDX-NET-Inst_HQ_3\.onnx not found"):
                instance2b.download_model_files("UVR-MDX-NET-Inst_HQ_3.onnx")
            assert not model_file.exists()

        # Test absent file branch with no original download
        fake_cls.is_patched = False
        fake_cls.download_model_files = None
        with mock.patch("importlib.import_module") as mock_import:
            mock_import.return_value = mock.MagicMock(Separator=fake_cls)
            preprocessing_helpers._patch_audio_separator_onnx_check()
            instance3 = fake_cls()
            instance3.model_file_dir = str(tmp_path)
            with pytest.raises(FileNotFoundError, match=r"Model file absent\.onnx not found"):
                instance3.download_model_files("absent.onnx")

    def test_safe_separate_validation(self):
        fake_cls = type("FakeSeparator", (), {})
        fake_cls.separate = mock.MagicMock(return_value=["vocals.wav"])
        with mock.patch("importlib.import_module") as mock_import:
            mock_import.return_value = mock.MagicMock(Separator=fake_cls)

            preprocessing_helpers._patch_audio_separator_onnx_check()

        instance = fake_cls()
        assert instance.separate("/fake/path.wav") == ["vocals.wav"]

        # When orig_separate returns empty list, safe_separate raises RuntimeError
        fake_cls.is_patched = False
        fake_cls.download_model_files = mock.MagicMock()
        fake_cls.separate = mock.MagicMock(return_value=[])
        with mock.patch("importlib.import_module") as mock_import:
            mock_import.return_value = mock.MagicMock(Separator=fake_cls)
            preprocessing_helpers._patch_audio_separator_onnx_check()

        inst2 = fake_cls()
        with pytest.raises(RuntimeError, match="failed to process file"):
            inst2.separate("/fake/audio.wav")

    def test_hash_loader_delegates_and_defaults_only_for_hq3(self):
        """Hash metadata fallback applies only to the default UVR HQ_3 model."""
        from modules.inference.pipeline.preprocessing import helpers as preprocessing_helpers

        orig = mock.Mock(return_value={"mdx_dim_f_set": 99})
        assert preprocessing_helpers._safe_load_model_data_using_hash(orig, "other-model")["mdx_dim_f_set"] == 99

        assert preprocessing_helpers._safe_load_model_data_using_hash(orig, "UVR-MDX-NET-Inst_HQ_3")["compensate"] == 1.022
        assert orig.call_count == 1, "the default model's values are known and must not be downloaded"

        orig_fail = mock.Mock(side_effect=ValueError("offline"))
        defaulted = preprocessing_helpers._safe_load_model_data_using_hash(orig_fail, "UVR-MDX-NET-Inst_HQ_3")
        assert defaulted["mdx_n_fft_scale_set"] == 6144

        with pytest.raises(ValueError, match="offline"):
            preprocessing_helpers._safe_load_model_data_using_hash(orig_fail, "other-model.onnx")


class TestTheDefaultModelIsFetchedFromItsOwnAddress:
    """audio-separator reads an index from raw.githubusercontent.com first and waits 300 seconds for it."""

    MODEL = "UVR-MDX-NET-Inst_HQ_3.onnx"

    def _download(self, tmp_path, fetch, model=MODEL):
        original = mock.Mock(return_value=("from the library",))
        separator = types.SimpleNamespace(model_file_dir=str(tmp_path))
        with (
            mock.patch.object(preprocessing_helpers.model_provisioning, "fetch_uvr_model", side_effect=fetch) as fetched,
            mock.patch.object(preprocessing_helpers.model_integrity, "verify_onnx_model_file", return_value=True),
        ):
            result = preprocessing_helpers._make_safe_download_model_files(original)(separator, model)
        return result, original, fetched

    def test_a_missing_model_never_asks_the_library(self, tmp_path):
        """The first request for clean audio finds no model when separation is off by default."""
        result, original, fetched = self._download(tmp_path, lambda path: Path(path).write_bytes(b"model"))
        assert result[3] == str(tmp_path / self.MODEL)
        fetched.assert_called_once_with(str(tmp_path / self.MODEL))
        original.assert_not_called()

    def test_the_library_is_asked_when_the_address_fails(self, tmp_path):
        """Its mirror may still answer."""
        result, original, _fetched = self._download(tmp_path, OSError("unreachable"))
        assert result == ("from the library",)
        original.assert_called_once()

    def test_another_model_is_left_to_the_library(self, tmp_path):
        """Only the default model has a pinned address."""
        result, _original, fetched = self._download(tmp_path, None, model="other.onnx")
        assert result == ("from the library",)
        fetched.assert_not_called()
