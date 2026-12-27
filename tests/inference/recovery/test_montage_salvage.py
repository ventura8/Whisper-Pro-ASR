"""One damaged spot in a film no longer costs its language detection every sample.

A crash report of v1.6.5: ffmpeg opened all samples in one command, one could not be read
("Invalid data found when processing input"), and the whole montage was lost. ffmpeg is real
here except where it refuses to read the damaged spot.
"""

import wave
from pathlib import Path
from unittest import mock

import pytest

from modules.core import process_exec
from modules.inference.pipeline import language_detection

DAMAGED_AT = 60
OFFSETS = [0, 30, DAMAGED_AT, 90]
_RUN = process_exec.run_capture


@pytest.fixture(name="film")
def _film(tmp_path):
    path = tmp_path / "film.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(b"\x10\x00" * 16000 * 120)
    return str(path)


def _damaged(film, *offsets):
    """ffmpeg failing whenever a command reads ``film`` at one of ``offsets``."""
    damaged = {str(offset) for offset in offsets}

    def run(command, **kwargs):
        starts = [command[i + 1] for i, part in enumerate(command) if part == "-ss"]
        if film in command and damaged & set(starts):
            return process_exec.CommandResult(183, "", "Invalid data found when processing input")
        return _RUN(command, **kwargs)

    return mock.patch.object(process_exec, "run_capture", side_effect=run)


def _seconds(path):
    with wave.open(path) as wav:
        return wav.getnframes() / wav.getframerate()


def test_the_readable_samples_still_vote(film, tmp_path, monkeypatch):
    """Three of four samples, and nothing left behind."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(language_detection.config, "get_temp_dir", lambda *_: str(scratch))
    with _damaged(film, DAMAGED_AT):
        montage = language_detection._prepare_montage(film, OFFSETS)
    assert _seconds(montage) == pytest.approx(90, abs=0.5)
    assert list(scratch.iterdir()) == [Path(montage)]


def test_a_sound_film_is_read_once(film):
    """The second look is only for a damaged one."""
    with _damaged(film) as run:
        assert _seconds(language_detection._prepare_montage(film, OFFSETS)) == pytest.approx(120, abs=0.5)
    assert run.call_count == 1


def test_a_film_with_no_readable_sample_is_an_error(film):
    """The caller then listens to the whole file."""
    with _damaged(film, *OFFSETS), pytest.raises(RuntimeError, match="code 183"):
        language_detection._prepare_montage(film, OFFSETS)


def test_only_the_samples_that_were_heard_are_counted(film, monkeypatch):
    """The answer, the history and the dashboard show this number."""
    monkeypatch.setattr(language_detection.config, "ENABLE_LD_PREPROCESSING", False)
    manager = mock.MagicMock()
    manager.model_lock_ctx.return_value.__enter__.return_value = (mock.Mock(), "CPU")
    vote = {"detected_language": "ro", "confidence": 0.9, "all_probabilities": {"ro": 0.9}}
    manager.run_batch_language_detection_direct.side_effect = lambda _model, path, _scans: [vote] * round(_seconds(path) / 30)
    with _damaged(film, DAMAGED_AT):
        result = language_detection._execute_batch_scan(film, OFFSETS, manager, len(OFFSETS))
    assert result["language_code"] == "ro"
    assert result["segments_processed"] == 3
