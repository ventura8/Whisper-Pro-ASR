"""Measuring and checking INTEL-WHISPER word timestamps (test_intel_word_benchmark).

``INTEL_WORD_TIMESTAMPS`` is a server setting, so one run can only see one side of it. Each
run of the benchmark writes a report for the side it found, and the second run compares
itself with the first: how much slower a plain request is on a pipeline built for words,
what asking for words costs on top of that, whether the transcript changed, and whether
the words themselves are sane.

Pure functions only, so the arithmetic is covered by the mocked suite
(tests/unit/test_word_bench_metrics.py) and only the measuring needs a live service.
"""

from __future__ import annotations

import difflib
import json
import statistics
from pathlib import Path
from typing import Any, Optional

from tests.real_audio import matrix_support

#: How far a word may sit outside its own segment before it counts as misplaced. Segment and
#: word timings come from different mechanisms (timestamp tokens and DTW) and disagree a
#: little at the edges; half a second is a misplaced word, not rounding.
OUTSIDE_TOLERANCE_SEC = 0.5

#: How far a word may start before the previous word before it counts as time going
#: backwards, the signature of a 30-second window's words appearing twice.
BACKWARDS_TOLERANCE_SEC = 0.2

PLAIN = "plain"
WORDS = "words"


# --- one response -------------------------------------------------------------------------


def all_words(payload: dict) -> list[dict]:
    """Every word of every segment, in order."""
    return [word for seg in payload.get("segments") or [] for word in seg.get("words") or []]


def has_words(payload: dict) -> bool:
    """Whether the server returned any word timings at all."""
    return bool(all_words(payload))


def transcript_tokens(payload: dict) -> list[str]:
    """The normalized transcript, the same tokens the matrix scores."""
    return matrix_support.spoken_words(payload)


def _outside(word: dict, seg: dict) -> bool:
    return word["start"] < seg["start"] - OUTSIDE_TOLERANCE_SEC or word["end"] > seg["end"] + OUTSIDE_TOLERANCE_SEC


def _text_matches(seg: dict) -> bool:
    joined = "".join(str(word.get("word", "")) for word in seg["words"])
    return matrix_support.words(joined) == matrix_support.words(str(seg.get("text", "")))


def _backwards(words: list[dict]) -> int:
    return sum(1 for prev, cur in zip(words, words[1:]) if cur["start"] < prev["start"] - BACKWARDS_TOLERANCE_SEC)


def _timed_segments(payload: dict) -> list[dict]:
    return [seg for seg in payload.get("segments") or [] if seg.get("words")]


def _count_outside(timed: list[dict]) -> int:
    return sum(1 for seg in timed for word in seg["words"] if _outside(word, seg))


def _count_mismatch(timed: list[dict]) -> int:
    return sum(1 for seg in timed if not _text_matches(seg))


def word_checks(payload: dict) -> dict[str, Any]:
    """Sanity counts for a response that should carry word timings.

    ``text_mismatch`` counts segments whose words do not spell the segment's text, which is
    what a word put in the wrong segment, or repeated, looks like.
    """
    timed = _timed_segments(payload)
    return {
        "segments": len(payload.get("segments") or []),
        "segments_with_words": len(timed),
        "words": sum(len(seg["words"]) for seg in timed),
        "outside_segment": _count_outside(timed),
        "backwards": _backwards(all_words(payload)),
        "text_mismatch": _count_mismatch(timed),
    }


def _duration(payload: dict) -> float:
    return float(payload.get("video_duration_sec") or 0.0)


def _inference(payload: dict) -> float:
    return float((payload.get("performance") or {}).get("inference_sec") or 0.0)


def _rtf(inference: float, duration: float) -> Optional[float]:
    return round(inference / duration, 4) if duration > 0 else None


#: How many mismatched segments a word record keeps, enough to see a pattern.
MISMATCH_EXAMPLES = 10


def mismatch_examples(payload: dict) -> list[dict]:
    """The first few segments whose words do not spell their text, for a person to read."""
    mismatched = [seg for seg in _timed_segments(payload) if not _text_matches(seg)]
    return [_example(seg) for seg in mismatched[:MISMATCH_EXAMPLES]]


def _example(seg: dict) -> dict:
    words = [{"word": w.get("word"), "start": w["start"], "end": w["end"]} for w in seg["words"]]
    return {"start": seg["start"], "end": seg["end"], "text": seg.get("text"), "words": words}


def request_record(mode: str, rep: int, payload: dict, wall: float) -> dict[str, Any]:
    """One measured request: the service's own timings, and the transcript for comparison."""
    duration, inference = _duration(payload), _inference(payload)
    record = {
        "mode": mode,
        "rep": rep,
        "wall_sec": round(wall, 2),
        "inference_sec": inference,
        "duration_sec": round(duration, 2),
        "rtf": _rtf(inference, duration),
        "segments": len(payload.get("segments") or []),
        "transcript": " ".join(transcript_tokens(payload)),
    }
    if mode == WORDS:
        record["checks"] = word_checks(payload)
        record["mismatch_examples"] = mismatch_examples(payload)
    return record


# --- one run --------------------------------------------------------------------------------


def _median(values: list[float]) -> Optional[float]:
    return round(statistics.median(values), 4) if values else None


def _mode_summary(rows: list[dict]) -> dict[str, Any]:
    return {
        "runs": len(rows),
        "inference_sec": _median([r["inference_sec"] for r in rows]),
        "rtf": _median([r["rtf"] for r in rows if r["rtf"] is not None]),
    }


def summarize(records: list[dict]) -> dict[str, dict]:
    """Median inference time and RTF per mode."""
    by_mode = {mode: _rows(records, mode) for mode in (PLAIN, WORDS)}
    return {mode: _mode_summary(rows) for mode, rows in by_mode.items() if rows}


def _rows(records: list[dict], mode: str) -> list[dict]:
    return [r for r in records if r["mode"] == mode]


def token_drift(reference: list[str], hypothesis: list[str]) -> Optional[float]:
    """Share of the reference that differs in the hypothesis, as a word error rate would count it.

    difflib rather than bench_metrics.edit_distance: a feature-length transcript is tens of
    thousands of words, which a quadratic edit distance cannot finish in reasonable time,
    while two nearly identical transcripts are difflib's fast case.
    """
    if not reference:
        return None
    matcher = difflib.SequenceMatcher(None, reference, hypothesis, autojunk=False)
    changed = sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in matcher.get_opcodes() if tag != "equal")
    return round(changed / len(reference), 4)


def _first(records: list[dict], mode: str) -> Optional[dict]:
    return next((r for r in records if r["mode"] == mode), None)


def run_report(meta: dict, records: list[dict]) -> dict[str, Any]:
    """The whole run: what it measured, and how the two modes on this server compare."""
    plain, words = _first(records, PLAIN), _first(records, WORDS)
    within = None
    if plain and words:
        within = token_drift(plain["transcript"].split(), words["transcript"].split())
    return {"meta": meta, "summary": summarize(records), "plain_vs_words_drift": within, "records": records}


# --- two runs --------------------------------------------------------------------------------


def _pct(new: Optional[float], base: Optional[float]) -> Optional[float]:
    if not new or not base:
        return None
    return round((new - base) / base * 100.0, 1)


def _mode_time(report: dict, mode: str) -> Optional[float]:
    return (report["summary"].get(mode) or {}).get("inference_sec")


def compare(off: dict, on: dict) -> dict[str, Any]:
    """INTEL_WORD_TIMESTAMPS off against on, for the same audio.

    ``plain_slowdown_pct`` is the cost every request pays once the pipeline is built for
    words. ``word_request_overhead_pct`` is the extra a request asking for words pays on top.
    ``transcript_drift`` is how much of the plain transcript changed between the two builds;
    the decomposed attention should be numerically the same, so anything but a few words
    deserves a look.
    """
    off_plain, on_plain = _first(off["records"], PLAIN), _first(on["records"], PLAIN)
    drift = None
    if off_plain and on_plain:
        drift = token_drift(off_plain["transcript"].split(), on_plain["transcript"].split())
    words = _first(on["records"], WORDS)
    return {
        "media": on["meta"].get("media"),
        "duration_sec": (on_plain or {}).get("duration_sec"),
        "plain_off_sec": _mode_time(off, PLAIN),
        "plain_on_sec": _mode_time(on, PLAIN),
        "words_on_sec": _mode_time(on, WORDS),
        "plain_slowdown_pct": _pct(_mode_time(on, PLAIN), _mode_time(off, PLAIN)),
        "word_request_overhead_pct": _pct(_mode_time(on, WORDS), _mode_time(on, PLAIN)),
        "transcript_drift": drift,
        "word_checks": (words or {}).get("checks"),
    }


def find_counterpart(out_dir: Path, report: dict) -> Optional[dict]:
    """The latest earlier report for the same audio with the setting the other way."""
    wanted = (report["meta"].get("audio_key"), not report["meta"].get("words_enabled"))
    for path in sorted(out_dir.glob("intel-words-*.json"), reverse=True):
        other = json.loads(path.read_text(encoding="utf-8"))
        meta = other.get("meta") or {}
        if (meta.get("audio_key"), meta.get("words_enabled")) == wanted:
            return other
    return None


def _cell(value: Any) -> str:
    return "n/a" if value is None else str(value)


def comparison_markdown(result: dict) -> str:
    """The comparison as a small Markdown table, ready for a PR description."""
    rows = [
        ("Audio", result["media"]),
        ("Audio length (s)", result["duration_sec"]),
        ("Plain request, setting off (s)", result["plain_off_sec"]),
        ("Plain request, setting on (s)", result["plain_on_sec"]),
        ("Word request, setting on (s)", result["words_on_sec"]),
        ("Plain slowdown from the setting (%)", result["plain_slowdown_pct"]),
        ("Extra cost of asking for words (%)", result["word_request_overhead_pct"]),
        ("Plain transcript drift off vs on", result["transcript_drift"]),
    ]
    rows += [(f"Word check {key}", value) for key, value in (result["word_checks"] or {}).items()]
    lines = ["| Measure | Value |", "| :--- | ---: |", *(f"| {name} | {_cell(value)} |" for name, value in rows)]
    return "\n".join(lines) + "\n"


def write_json(path: Path, payload: dict) -> None:
    """Write ``payload`` as indented JSON, creating the directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
