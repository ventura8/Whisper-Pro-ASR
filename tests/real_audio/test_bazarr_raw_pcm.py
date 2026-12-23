"""Bazarr's headerless uploads (``encode=false``) against a running service."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from tests.real_audio import matrix_support, service_client

pytestmark = [*matrix_support.REAL_ASR_MARKS, pytest.mark.smoke]

_SPEECH = Path(__file__).resolve().parents[1] / "e2e" / "fixtures" / "speech_known_text.wav"


@pytest.mark.usefixtures("service_ready")
@pytest.mark.parametrize(
    ("source", "code"),
    [(["-i", str(_SPEECH)], "en"), (["-f", "lavfi", "-t", "20", "-i", "anullsrc=r=16000:cl=mono"], "und")],
    ids=["speech", "silence"],
)
def test_raw_pcm_detection_answers_the_code_bazarr_reads(source, code, tmp_path):
    """Speech is named, and silence is "no language" with a 200 rather than a guess."""
    raw = tmp_path / "audio.raw"
    subprocess.run(["ffmpeg", "-loglevel", "error", *source, "-f", "s16le", "-ar", "16000", "-ac", "1", str(raw)], check=True)
    body = service_client.post_audio_json(raw, "/detect-language?encode=false&video_file=")
    assert body["language_code"] == code
    assert "detected_language" in body
