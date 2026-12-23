"""The whole-file detection fallback for headerless PCM (Bazarr with encode=false)."""

from unittest import mock

import pytest

from modules.core import utils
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


def test_raw_pcm_is_detected_from_a_wav(manager):
    """The detector opens the file by itself, and a headerless one has no stream to find."""
    with (
        mock.patch.object(utils, "convert_to_wav", return_value="converted.wav") as convert,
        mock.patch.object(utils, "secure_remove") as remove,
    ):
        result = language_detection.run_voting_detection("upload.pcm", manager)
    assert result["detected_language"] == "en"
    convert.assert_called_once_with("upload.pcm", input_flags=_PCM)
    manager.run_language_detection.assert_called_once_with("converted.wav")
    remove.assert_any_call("converted.wav")


def test_undecodable_pcm_is_the_callers_error(manager):
    """ValueError is what the routes answer with a 400."""
    with mock.patch.object(utils, "convert_to_wav", return_value=None), pytest.raises(ValueError, match="could not be decoded"):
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
