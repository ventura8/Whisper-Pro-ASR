"""Run Bazarr's own ``whisperai`` provider against a live service.

Run it inside Bazarr's image, which has the provider and everything it needs, never inside a
Bazarr that is in use:

    docker run --rm --network container:<service> -v "$PWD/scripts:/check:ro" \
        -v "$PWD/tests/e2e/fixtures:/media-src:ro" --entrypoint /lsiopy/bin/python3 \
        lscr.io/linuxserver/bazarr:latest /check/bazarr_provider_check.py http://localhost:9000

It walks the paths Bazarr takes: detection, transcription, translation, a file name sent along,
silence, and a file without audio. The exit status is the number of failures.
"""

from __future__ import annotations

import importlib
import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

BAZARR = Path("/app/bazarr/bin")
SPEECH = Path("/media-src/speech_known_text.wav")
EXPECTED = "quick brown fox"

logger = logging.getLogger("bazarr-check")


def _media(folder: Path, name: str, *source: str) -> str:
    """A video file, as Bazarr finds them in a library."""
    target = folder / name
    picture = ["-f", "lavfi", "-i", "color=black:s=64x64:r=5"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", *picture, *source, "-t", "9", "-shortest", str(target)], check=True)
    return str(target)


def _provider(endpoint: str, *, pass_video_name: bool) -> Any:
    module = importlib.import_module("subliminal_patch.providers.whisperai")
    provider = module.WhisperAIProvider(
        endpoint=endpoint,
        response=600,
        timeout=3600,
        ffmpeg_path="ffmpeg",
        ffprobe_path="ffprobe",
        pass_video_name=pass_video_name,
        loglevel="INFO",
    )
    provider.initialize()
    return provider


def _subtitle(provider: Any, path: str, audio_languages: list[str]) -> Any:
    """Search and download an English subtitle the way Bazarr does."""
    language = importlib.import_module("subzero.language").Language("eng")
    video = SimpleNamespace(original_path=path, name=path, audio_languages=audio_languages)
    found = provider.list_subtitles(video, {language})
    for subtitle in found:
        provider.download_subtitle(subtitle)
    return found[0] if found else None


def _has_speech(subtitle: Any, task: str) -> bool:
    """Bazarr's own validity check, the task it chose, and the words."""
    if subtitle is None:
        return False
    text = (subtitle.content or b"").decode("utf-8").lower()
    logger.info("task=%s valid=%s text=%r", subtitle.task, subtitle.is_valid(), text[:160])
    return subtitle.task == task and subtitle.is_valid() and EXPECTED in text


def _is_english(language: Any) -> bool:
    return language is not None and language.alpha3 == "eng"


def run(endpoint: str) -> dict[str, bool]:
    """Every check by name."""
    with tempfile.TemporaryDirectory() as folder:
        speech = _media(Path(folder), "Film (2024) ăîș.mkv", "-i", str(SPEECH))
        silent = _media(Path(folder), "silent.mkv", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo")
        mute = _media(Path(folder), "mute.mkv")
        plain = _provider(endpoint, pass_video_name=False)
        named = _provider(endpoint, pass_video_name=True)
        return {
            "detects the language": _is_english(plain.detect_language(speech)),
            "detects with the file name sent": _is_english(named.detect_language(speech)),
            "silence is no language, not an error": plain.detect_language(silent) is None,
            "a file without audio is no language": plain.detect_language(mute) is None,
            "transcribes after detection": _has_speech(_subtitle(plain, speech, []), "transcribe"),
            "transcribes a tagged track": _has_speech(_subtitle(plain, speech, ["eng"]), "transcribe"),
            "transcribes with the file name sent": _has_speech(_subtitle(named, speech, ["eng"]), "transcribe"),
            "translates another language": _has_speech(_subtitle(plain, speech, ["fra"]), "translate"),
        }


def main() -> int:
    """Log each result; the number that failed is the exit status."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.path[:0] = [str(BAZARR / "custom_libs"), str(BAZARR / "libs"), str(BAZARR)]
    results = run(sys.argv[1])
    for name, passed in results.items():
        logger.info("%s %s", "PASS" if passed else "FAIL", name)
    return sum(not passed for passed in results.values())


if __name__ == "__main__":
    sys.exit(main())
