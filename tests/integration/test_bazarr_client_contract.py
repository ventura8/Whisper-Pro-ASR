"""What Bazarr's ``whisperai`` provider puts on the wire, and what it does with the answer.

Requests are encoded by ``requests``, the library Bazarr uses, with the arguments Bazarr passes:
the file is a bare byte string, so its part is named ``audio_file`` and has no content type, and
an unset ``video_file`` is left out. The audio is real speech and is really converted. Only the
model is replaced. ``scripts/bazarr_provider_check.py`` runs Bazarr's own code against a live
service.
"""

import wave
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import requests
import soundfile

from modules.inference.pipeline import language_detection
from tests.unit.test_subtitles_bazarr_contract import validate_srt_structure

SPEECH = Path(__file__).parents[1] / "e2e" / "fixtures" / "speech_known_text.wav"
RESULT = {"text": "Bună ziua.", "segments": [{"start": 0.0, "end": 2.5, "text": "Bună ziua."}], "language": "ro"}


def _pcm() -> bytes:
    """Headerless 16 kHz mono s16le, as Bazarr's ffmpeg writes it to a pipe."""
    samples, rate = soundfile.read(str(SPEECH), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    length = int(len(mono) * 16000 / rate)
    resampled = np.interp(np.arange(length) * rate / 16000, np.arange(len(mono)), mono)
    return (resampled * 32767).astype("<i2").tobytes()


def _send(client, endpoint: str, audio: bytes, **params):
    """Post exactly the bytes ``requests`` would send."""
    sent = requests.Request("POST", f"http://service{endpoint}", params=params, files={"audio_file": audio}).prepare()
    assert b'name="audio_file"; filename="audio_file"\r\n\r\n' in sent.body
    return client._client.post(sent.path_url, content=sent.body, headers={"Content-Type": sent.headers["Content-Type"]})


@pytest.mark.parametrize(("task", "language"), [("transcribe", "ro"), ("translate", "fr")])
def test_a_transcription_request_decodes_the_pcm_and_returns_srt(bazarr_client, task, language):
    """Bazarr saves the response body as the subtitle file, unread."""
    audio = _pcm()
    heard = {}

    def transcribe(path, *args, **kwargs):
        with wave.open(path) as wav:
            heard.update(rate=wav.getframerate(), channels=wav.getnchannels(), seconds=wav.getnframes() / wav.getframerate())
        heard["call"] = [*args, *kwargs.values()]
        return RESULT

    with mock.patch("modules.api.routes.asr.model_manager.run_transcription", side_effect=transcribe):
        response = _send(bazarr_client, "/asr", audio, task=task, language=language, output="srt", encode="false", video_file=None)
    assert response.status_code == 200
    assert (heard["rate"], heard["channels"]) == (16000, 1)
    assert heard["seconds"] == pytest.approx(len(audio) / 32000, abs=0.1)
    assert task in heard["call"]
    assert language in heard["call"]
    assert validate_srt_structure(response.content.decode("utf-8"))[0]["text"].startswith("Bună ziua.")


def test_a_detection_request_returns_the_two_fields_bazarr_reads(bazarr_client):
    """``language_code`` picks the language; ``detected_language`` is indexed, so it must be there."""
    seen = {}

    def detect(path, *_args):
        seen["bytes"] = Path(path).read_bytes()
        return language_detection._format_detection_result({"ro": 0.97}, 5)

    audio = _pcm()
    with mock.patch("modules.inference.pipeline.language_detection.run_voting_detection", side_effect=detect):
        response = _send(bazarr_client, "/detect-language", audio, encode="false", video_file="/not/mounted/Film (2024).mkv")
    body = response.json()
    assert seen["bytes"] == audio, "the whole upload arrives unchanged"
    assert (body["language_code"], body["detected_language"]) == ("ro", "ro")


@pytest.mark.parametrize("endpoint", ["/asr", "/detect-language"])
def test_an_empty_upload_is_answered_not_dropped(bazarr_client, endpoint):
    """Bazarr handles any JSON answer; a broken connection fails its whole search."""
    response = _send(bazarr_client, endpoint, b"", encode="false", output="srt")
    assert response.status_code == 400
    assert response.json()["error"]


def test_a_failed_detection_has_the_fields_bazarr_reads(bazarr_client):
    """It does not check the status first."""
    body = _send(bazarr_client, "/detect-language", b"", encode="false").json()
    assert (body["language_code"], body["detected_language"]) == ("und", "und")
