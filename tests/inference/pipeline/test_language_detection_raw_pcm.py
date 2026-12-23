"""The whole-file detection fallback for headerless PCM (Bazarr with encode=false)."""

import os
import wave
from unittest import mock

import pytest

from modules.core import process_exec, utils
from modules.inference.pipeline import language_detection

_PCM = ["-f", "s16le", "-ar", "16000", "-ac", "1"]


@pytest.fixture(name="manager")
def _manager(monkeypatch):
    """A manager whose montage never reaches a vote, for a request that uploaded raw PCM."""
    monkeypatch.setattr(utils.THREAD_CONTEXT, "input_flags", _PCM, raising=False)
    manager = mock.MagicMock()
    manager.run_language_detection.return_value = {"detected_language": "en"}
    with mock.patch.object(language_detection, "_prepare_montage", side_effect=RuntimeError("no vote")):
        yield manager


def test_only_the_start_of_raw_pcm_becomes_a_wav(manager, tmp_path, monkeypatch):
    """The detector opens the file by itself, and a headerless one has no stream to find."""
    upload = tmp_path / "upload.pcm"
    upload.write_bytes(b"\x00\x01" * 16000 * 3)
    monkeypatch.setattr(language_detection, "FALLBACK_SEC", 2)
    heard = []

    def detect(path):
        with wave.open(path) as wav:
            heard.append((path, wav.getframerate(), wav.getnframes()))
        return {"detected_language": "en"}

    manager.run_language_detection.side_effect = detect
    assert language_detection.run_voting_detection(str(upload), manager)["detected_language"] == "en"
    path, rate, frames = heard[0]
    assert (rate, frames) == (16000, 32000)
    assert not os.path.exists(path)


def test_an_upload_without_a_sample_is_the_callers_error(manager, tmp_path):
    """Half a sample cannot be decoded; ValueError is what the routes answer with a 400."""
    upload = tmp_path / "upload.pcm"
    upload.write_bytes(b"a")
    with pytest.raises(ValueError, match="no complete sample"):
        language_detection.run_voting_detection(str(upload), manager)


def test_a_failed_conversion_is_the_services_error(manager):
    """A full disk is not the caller's fault, so it is no ValueError, which the routes answer with a 400."""
    failure = process_exec.CommandExecutionError(["ffmpeg"], 1, "No space left on device")
    with mock.patch.object(process_exec, "run_capture", side_effect=failure), pytest.raises(process_exec.CommandExecutionError):
        language_detection.run_voting_detection("upload.pcm", manager)
    manager.run_language_detection.assert_not_called()


@pytest.mark.parametrize(
    ("samples", "confidence", "code"),
    [
        ([], 0.91, "ro"),
        ([], 0.0, "und"),
        ([{"detected_language": "nn", "confidence": 0.2, "all_probabilities": {"nn": 0.2}}], 1.0, "und"),
    ],
)
def test_the_fallback_tells_bazarr_whether_it_found_a_language(samples, confidence, code):
    """Sampling that failed, silence, and samples that were heard but unclear (noise, music)."""
    manager = mock.MagicMock()
    manager.model_lock_ctx.return_value.__enter__.return_value = (mock.MagicMock(), "CPU")
    manager.run_batch_language_detection_direct.return_value = samples
    manager.run_language_detection.return_value = {"detected_language": "ro", "language": "ro", "confidence": confidence}
    with (
        mock.patch.object(language_detection, "_prepare_montage", return_value="montage.wav"),
        mock.patch.object(language_detection, "_step_isolate_vocals", return_value="montage.wav"),
        mock.patch.object(language_detection, "_cleanup_batch_assets"),
        mock.patch.object(utils.THREAD_CONTEXT, "input_flags", None, create=True),
    ):
        result = language_detection.run_voting_detection("film.wav", manager)
    assert result["language_code"] == code
    assert result["detected_language"] == "ro", "the other fields are unchanged"
