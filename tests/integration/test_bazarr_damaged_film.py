"""Bazarr asks for the language of a film with a damaged spot, and gets one."""

from unittest import mock

import pytest
import soundfile

from modules.core import process_exec
from modules.inference.pipeline import language_detection
from tests.integration.test_bazarr_client_contract import _pcm, _send


def test_bazarr_gets_its_language_from_the_samples_that_could_be_read(bazarr_client):
    """From the request to the answer, with only the model replaced."""
    heard = {}
    run_ffmpeg = process_exec.run_capture

    def detect(_model, path, scans):
        heard["seconds"] = soundfile.info(path).duration
        return [{"all_probabilities": {"ro": 0.95}, "confidence": 0.95, "speech_duration": 30.0}] * scans

    manager = mock.MagicMock()
    manager.model_lock_ctx.return_value.__enter__.return_value = (mock.MagicMock(), "CPU")
    manager.run_batch_language_detection_direct.side_effect = detect
    failed = []

    def run(command, **kwargs):
        if not failed and "-filter_complex" in command:
            failed.append(command)
            return process_exec.CommandResult(183, "", "Invalid data found when processing input")
        return run_ffmpeg(command, **kwargs)

    def vote(path, *_args):
        return language_detection._execute_batch_scan(path, [0, 1], manager, 2)

    with (
        mock.patch.object(language_detection.config, "ENABLE_LD_PREPROCESSING", False),
        mock.patch.object(language_detection, "run_voting_detection", side_effect=vote),
        mock.patch.object(process_exec, "run_capture", side_effect=run),
    ):
        body = _send(bazarr_client, "/detect-language", _pcm(), encode="false", video_file="/not/here/Film.avi").json()
    assert failed, "the first command is the one that fails"
    assert (body["language_code"], body["detected_language"]) == ("ro", "ro")
    assert heard["seconds"] == pytest.approx(60, abs=0.5)
