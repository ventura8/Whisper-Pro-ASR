"""What INTEL_WORD_TIMESTAMPS costs on real hardware, measured on a real file.

Not a pass/fail suite. It asserts only that each request succeeded, and records, for one
media file the operator names:

* a plain request (no word timestamps), the way Bazarr transcribes;
* a word request (``word_timestamps=true``), when the server returns words at all;
* the service's own inference time and RTF for each, and sanity counts for the words.

``INTEL_WORD_TIMESTAMPS`` is a server setting, so run this twice against the same build:
once with the setting off and once with it on, restarting the service in between. The
operator states which side the server is on (``ASR_BENCH_SETTING``), because the server does
not report it and a probe clip without speech returns no words either way; the probe only
warms the model up, and fails the run when words come back from a server said to be off.
Each run writes
``intel-words-<on|off>-<time>.json`` and ``.md`` to ``ASR_BENCH_OUT``; the second run also
finds the first and writes ``intel-words-compare-<time>.md``, the table for the PR.

Environment:

* ``ASR_BENCH_MEDIA`` (required): the file to transcribe, any container ffmpeg reads.
* ``ASR_BENCH_SETTING`` (required): ``on`` or ``off``, how ``INTEL_WORD_TIMESTAMPS`` is set
  on the server under test.
* ``ASR_BENCH_LANGUAGE`` (default ``en``): fixed, so language detection is not timed.
* ``ASR_BENCH_AUDIO_TRACK`` (default ``0``): which audio stream, ffmpeg's ``0:a:N``.
* ``ASR_BENCH_MAX_SEC`` (default ``0``, the whole file): cap the audio for a shorter run.
* ``ASR_BENCH_REPEATS`` (default ``1``): requests per mode; the report takes the median.
* ``ASR_BENCH_TIMEOUT`` (default ``14400``): seconds one request may take.
* ``ASR_BENCH_OUT`` (default ``reports/intel_words``).
* ``ASR_BENCH_SAVE_RESPONSE`` (default unset): ``1`` also writes each word request's full JSON
  response to ``intel-words-response-<time>-rep<N>.json`` in ``ASR_BENCH_OUT``, so word
  attachment can be replayed offline. A feature film's response is a few megabytes.

The audio is extracted once to 16 kHz mono FLAC and cached in ``ASR_BENCH_OUT``, so the
second run uploads the identical bytes. The cache key covers the file's resolved path, size
and modification time, so a different file of the same name, or a replaced one, is
extracted afresh. Vocal separation is turned off per request, so only
decoding is timed. Gated behind RUN_ASR_BENCHMARK=1 and RUN_REAL_ASR=1. Run it without
pytest-xdist: the requests must not overlap.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tests.real_audio import matrix_support, service_client
from tests.real_audio import word_bench_metrics as wbm

MEDIA = os.environ.get("ASR_BENCH_MEDIA", "")
LANGUAGE = os.environ.get("ASR_BENCH_LANGUAGE", "en")
AUDIO_TRACK = int(os.environ.get("ASR_BENCH_AUDIO_TRACK", "0"))
MAX_SEC = int(os.environ.get("ASR_BENCH_MAX_SEC", "0"))
REPEATS = int(os.environ.get("ASR_BENCH_REPEATS", "1"))
TIMEOUT_SEC = float(os.environ.get("ASR_BENCH_TIMEOUT", "14400"))
OUT_DIR = Path(os.environ.get("ASR_BENCH_OUT", "reports/intel_words"))
SAVE_RESPONSE = os.environ.get("ASR_BENCH_SAVE_RESPONSE") == "1"
SETTING = os.environ.get("ASR_BENCH_SETTING", "").strip().lower()

#: Long enough to load and compile the model and to contain speech; short enough to be cheap.
PROBE_SEC = 90

pytestmark = [
    *matrix_support.REAL_ASR_MARKS,
    pytest.mark.benchmark,
    pytest.mark.skipif(os.environ.get("RUN_ASR_BENCHMARK") != "1", reason="Benchmark; set RUN_ASR_BENCHMARK=1 to run."),
    pytest.mark.skipif(not MEDIA, reason="Set ASR_BENCH_MEDIA to the file to transcribe."),
    pytest.mark.skipif(
        SETTING not in ("on", "off"),
        reason="Set ASR_BENCH_SETTING to on or off, as INTEL_WORD_TIMESTAMPS is set on the server.",
    ),
]

_RECORDS: list[dict] = []


def _extract(media: Path, out: Path, seconds: int) -> Path:
    """16 kHz mono FLAC of one audio stream, reused when it is already there.

    ffmpeg writes to a temporary file that only becomes ``out`` once it has finished, so an
    interrupted or failed extraction never leaves a partial file for the next run to reuse.
    """
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f"{out.stem}.partial{out.suffix}")
    limit = ["-t", str(seconds)] if seconds > 0 else []
    command = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(media), "-map", f"0:a:{AUDIO_TRACK}", "-ac", "1", "-ar", "16000"]
    try:
        subprocess.run([*command, *limit, "-c:a", "flac", str(partial)], check=True)
        os.replace(partial, out)
    finally:
        partial.unlink(missing_ok=True)
    return out


def _audio_key() -> str:
    """Identifies the audio, so a run is only ever compared with one of the same audio.

    The resolved path, size and modification time tell apart two files that share a name, and
    a file replaced in place; they stay the same while the file does.
    """
    source = Path(MEDIA).resolve()
    stat = source.stat()
    raw = f"{source}|{stat.st_size}|{stat.st_mtime_ns}|{AUDIO_TRACK}|{MAX_SEC}|{LANGUAGE}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


@pytest.fixture(name="bench_audio", scope="module")
def fixture_bench_audio(service_ready) -> Path:
    """The audio every measured request uploads."""
    return _extract(Path(MEDIA), OUT_DIR / "audio" / f"{_audio_key()}.flac", MAX_SEC)


@pytest.fixture(name="words_enabled", scope="module")
def fixture_words_enabled(service_ready) -> bool:
    """Warm the model up; the side of INTEL_WORD_TIMESTAMPS is what the operator says it is.

    The probe's words cannot decide it: a probe clip without speech returns no words with the
    setting on, which would label the run off and skip every word request. Words do prove the
    setting is on, so a server said to be off that returns them fails the run. A server said to
    be on that is not fails in test_word_request, which asserts the full file returns words.
    """
    probe = _extract(Path(MEDIA), OUT_DIR / "audio" / f"{_audio_key()}-probe.flac", PROBE_SEC)
    payload, _wall = _transcribe(probe, words=True)
    if SETTING == "off" and wbm.has_words(payload):
        pytest.fail("ASR_BENCH_SETTING=off, but the server returned word timings: INTEL_WORD_TIMESTAMPS is on.")
    return SETTING == "on"


@pytest.fixture(name="report", scope="module", autouse=True)
def fixture_report(words_enabled):
    """Write this run's report, and the comparison when the other side's run is on disk."""
    yield
    side = "on" if words_enabled else "off"
    stamp = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    meta = {
        "media": Path(MEDIA).name,
        "audio_key": _audio_key(),
        "words_enabled": words_enabled,
        "language": LANGUAGE,
        "captured": stamp,
        "engine": _engine(),
    }
    report = wbm.run_report(meta, _RECORDS)
    wbm.write_json(OUT_DIR / f"intel-words-{side}-{stamp}.json", report)
    print(f"\n[intel-words] setting {side}: {report['summary']}")
    other = wbm.find_counterpart(OUT_DIR, report)
    if other is None:
        print("[intel-words] no run with the setting the other way yet; flip it, restart, run again.")
        return
    off, on = (other, report) if words_enabled else (report, other)
    table = wbm.comparison_markdown(wbm.compare(off, on))
    (OUT_DIR / f"intel-words-compare-{stamp}.md").write_text(table, encoding="utf-8")
    print(f"[intel-words] comparison:\n{table}")


def _engine() -> str | None:
    try:
        return service_client.status().get("asr_engine")
    except (AssertionError, ValueError, service_client._httpx().HTTPError):
        return None


def _transcribe(path: Path, *, words: bool) -> tuple[dict, float]:
    """One timed /asr request, JSON out, vocal separation off, language fixed."""
    data = {"language": LANGUAGE, "word_timestamps": str(words).lower(), "clean_audio": "false"}
    started = time.monotonic()
    response = service_client.post_audio(path, "/asr?output=json", data=data, timeout=TIMEOUT_SEC)
    wall = time.monotonic() - started
    assert response.status_code == 200, f"{response.status_code}: {response.text[:500]}"
    return response.json(), wall


@pytest.mark.parametrize("rep", range(REPEATS))
def test_plain_request(rep, bench_audio, words_enabled):
    """A request that does not ask for words, on whichever pipeline the server built."""
    payload, wall = _transcribe(bench_audio, words=False)
    assert not wbm.has_words(payload), "a plain request should never carry word timings"
    _RECORDS.append(wbm.request_record(wbm.PLAIN, rep, payload, wall))


@pytest.mark.parametrize("rep", range(REPEATS))
def test_word_request(rep, bench_audio, words_enabled):
    """A request that asks for words. Only measured where the server can give them."""
    if not words_enabled:
        pytest.skip("this server returns no word timings (INTEL_WORD_TIMESTAMPS off)")
    payload, wall = _transcribe(bench_audio, words=True)
    assert wbm.has_words(payload)
    if SAVE_RESPONSE:
        wbm.write_json(OUT_DIR / f"intel-words-response-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-rep{rep}.json", payload)
    _RECORDS.append(wbm.request_record(wbm.WORDS, rep, payload, wall))
