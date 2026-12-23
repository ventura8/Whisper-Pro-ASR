"""A paused whole-file decode on an engine that does not decode by clip resumes on a slice.

Found on an Arc A380 (2026-12-03): INTEL-WHISPER ignored the clips the resume sent with
``vad_filter=False`` and decoded the whole file again from 0 s without VAD -- 571 segments
for 438, the first ten minutes twice. The invariants: the resume starts at the end of the
last kept segment, keeps the call's VAD setting and language, comes back on the file's
timeline, and nothing at the seam is decoded twice or skipped.
"""

import importlib
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from modules.core import engine_registry
from modules.inference.engines import intel_window_pad
from modules.inference.runtime import resumable_decode

SR = 16000


@pytest.fixture(autouse=True)
def _quiet_scheduler(monkeypatch):
    monkeypatch.setattr(resumable_decode.model_segment_processing, "_update_live_srt_metadata", lambda *a, **k: None)
    monkeypatch.setattr(resumable_decode.model_segment_processing, "_update_segment_progress", lambda *a, **k: None)
    monkeypatch.setattr(resumable_decode.model_segment_processing, "_maybe_log_segment_progress", lambda *a, **k: None)


@pytest.fixture(name="slices")
def fixture_slices(monkeypatch, tmp_path):
    """extract_slice_to_file writes a real (empty) file per call, so removal can be checked."""
    made = []

    def extract(path, start, duration):
        target = tmp_path / f"slice-{len(made)}.wav"
        target.write_bytes(b"")
        made.append({"source": path, "start": start, "duration": duration, "path": target})
        return str(target)

    monkeypatch.setattr(resumable_decode.resume_tail.vad, "extract_slice_to_file", extract)
    return made


def _segment(start, end, text, words=None):
    return SimpleNamespace(start=start, end=end, text=text, words=words)


class _Stream:
    def __init__(self, segments):
        self._segments = list(segments)
        self.closed = False

    def __iter__(self):
        return self

    def __next__(self):
        if not self._segments:
            raise StopIteration
        return self._segments.pop(0)

    def close(self):
        self.closed = True


class _ClipBlindModel:
    """Reproduce the original Intel failure by accepting and ignoring clips. Records calls."""

    def __init__(self, *streams, duration=60.0, language="en"):
        self.streams = [_Stream(s) for s in streams]
        self.calls = []
        self.info = SimpleNamespace(language=language, language_probability=0.9, duration=duration)

    def transcribe(self, path, **kwargs):
        self.calls.append((path, kwargs))
        return self.streams.pop(0), self.info


class _ClipRefusingModel(_ClipBlindModel):
    """Like WHISPERX: clips raise."""

    def transcribe(self, path, **kwargs):
        if kwargs.get("clip_timestamps"):
            raise ValueError("WhisperX cannot decode by region")
        return super().transcribe(path, **kwargs)


def _consume(pauses, preemption_check=None):
    pending = iter(pauses)
    return {
        "task": "transcribe",
        "diarize": False,
        "pause_pending": lambda: next(pending, False),
        "preemption_check": preemption_check or mock.Mock(),
    }


CALL = {"language": "en", "multilingual": False, "vad_filter": True, "beam_size": 5}


@pytest.fixture(name="intel")
def fixture_intel(monkeypatch):
    monkeypatch.setattr(resumable_decode.config, "ASR_ENGINE", engine_registry.ENGINE_INTEL_WHISPER)


@pytest.mark.usefixtures("intel")
class TestTheResumeOnAClipBlindEngine:
    """Whole-file Intel resumes retain the original VAD settings by slicing the tail."""

    def test_the_rest_is_decoded_once_from_the_last_kept_end(self, slices):
        model = _ClipBlindModel([_segment(0.0, 2.0, "a"), _segment(2.0, 4.0, "b"), _segment(4.0, 6.0, "never")], [_segment(0.5, 2.0, "c")])
        results, _ = resumable_decode.decode(model, "/f.wav", dict(CALL), None, consume=_consume([False, True]))
        assert [(seg["start"], seg["end"], seg["text"]) for seg in results] == [(0.0, 2.0, "a"), (2.0, 4.0, "b"), (4.5, 6.0, "c")]
        assert [(s["source"], s["start"], s["duration"]) for s in slices] == [("/f.wav", 4.0, None)]

    def test_the_resume_is_the_original_call_on_the_slice(self, slices):
        model = _ClipBlindModel([_segment(0.0, 2.0, "a")], [])
        resumable_decode.decode(model, "/f.wav", dict(CALL), None, consume=_consume([True]))
        path, kwargs = model.calls[1]
        assert path == str(slices[0]["path"])
        assert kwargs == CALL, "no clip_timestamps, and vad_filter as the request asked"

    def test_an_auto_detected_language_is_reused_not_detected_again(self, slices):
        model = _ClipBlindModel([_segment(0.0, 2.0, "a")], [], language="fr")
        call = {**CALL, "language": None, "multilingual": True}
        resumable_decode.decode(model, "/f.wav", call, None, consume=_consume([True]))
        assert model.calls[1][1]["language"] == "fr"
        assert len(slices) == 1

    def test_word_timings_come_back_on_the_files_timeline(self, slices):
        words = [{"start": 0.6, "end": 1.0, "word": " c", "probability": 0.9}]
        model = _ClipBlindModel([_segment(0.0, 2.0, "a")], [_segment(0.5, 1.2, "c", words)])
        results, _ = resumable_decode.decode(model, "/f.wav", dict(CALL), None, consume=_consume([True]))
        assert results[1]["words"] == [{"start": 2.6, "end": 3.0, "word": " c", "probability": 0.9}]
        assert len(slices) == 1

    def test_a_second_pause_resumes_from_its_own_point_on_the_files_timeline(self, slices):
        model = _ClipBlindModel(
            [_segment(0.0, 2.0, "a")],
            [_segment(0.0, 3.0, "b"), _segment(3.0, 5.0, "never")],
            [_segment(1.0, 2.0, "c")],
        )
        results, _ = resumable_decode.decode(model, "/f.wav", dict(CALL), None, consume=_consume([True, True, False]))
        assert [s["start"] for s in slices] == [2.0, 5.0]
        assert [(seg["start"], seg["text"]) for seg in results] == [(0.0, "a"), (2.0, "b"), (6.0, "c")]

    def test_the_stream_is_closed_and_the_slice_gone_before_the_blocking_wait(self, slices):
        model = _ClipBlindModel([_segment(0.0, 2.0, "a")], [_segment(0.0, 1.0, "b"), _segment(1.0, 2.0, "never")], [])
        tail_stream = model.streams[1]
        seen = []

        def wait():
            if slices:
                seen.append((tail_stream.closed, slices[0]["path"].exists()))

        resumable_decode.decode(model, "/f.wav", dict(CALL), None, consume=_consume([True, True], wait))
        assert seen == [(True, False)]

    def test_every_slice_is_removed(self, slices):
        model = _ClipBlindModel([_segment(0.0, 2.0, "a")], [_segment(0.0, 1.0, "b")])
        resumable_decode.decode(model, "/f.wav", dict(CALL), None, consume=_consume([True]))
        assert slices
        assert not any(s["path"].exists() for s in slices)

    def test_a_pause_after_the_last_segment_decodes_nothing_more(self, slices):
        model = _ClipBlindModel([_segment(0.0, 59.95, "a")], duration=60.0)
        results, _ = resumable_decode.decode(model, "/f.wav", dict(CALL), None, consume=_consume([True]))
        assert len(results) == 1
        assert len(model.calls) == 1
        assert not slices

    def test_the_vad_is_not_scanned_for_the_slice(self, slices, monkeypatch):
        """The engine runs its own VAD on the slice; a scan here would only cost time."""
        scan = mock.Mock()
        monkeypatch.setattr(resumable_decode.vad, "get_speech_timestamps_from_path", scan)
        model = _ClipBlindModel([_segment(0.0, 2.0, "a")], [])
        resumable_decode.decode(model, "/f.wav", dict(CALL), None, consume=_consume([True]))
        scan.assert_not_called()
        assert len(slices) == 1

    def test_a_whisperx_style_engine_resumes_instead_of_failing(self, slices, monkeypatch):
        monkeypatch.setattr(resumable_decode.config, "ASR_ENGINE", engine_registry.ENGINE_WHISPERX)
        model = _ClipRefusingModel([_segment(0.0, 2.0, "a")], [_segment(0.0, 1.0, "b")])
        results, _ = resumable_decode.decode(model, "/f.wav", dict(CALL), None, consume=_consume([True]))
        assert [seg["text"] for seg in results] == ["a", "b"]
        assert len(slices) == 1


def test_an_intel_unit_on_a_hybrid_host_takes_the_slice(monkeypatch, slices):
    """HYBRID_ENGINES with ASR_ENGINE=FASTER-WHISPER: the Intel unit's model is INTEL-WHISPER."""
    monkeypatch.setattr(resumable_decode.config, "ASR_ENGINE", engine_registry.ENGINE_FASTER_WHISPER)
    model = _ClipBlindModel([_segment(0.0, 2.0, "a")], [_segment(0.0, 1.0, "b")])
    model.engine_type = engine_registry.ENGINE_INTEL_WHISPER
    results, _ = resumable_decode.decode(model, "/f.wav", dict(CALL), None, consume=_consume([True]))
    assert "clip_timestamps" not in model.calls[1][1]
    assert [s["start"] for s in slices] == [2.0]
    assert [(seg["start"], seg["text"]) for seg in results] == [(0.0, "a"), (2.0, "b")]


def test_a_clip_engine_keeps_the_clip_resume(monkeypatch, slices):
    """FASTER-WHISPER decodes clips: its whole-file resume is unchanged and takes no slice."""
    monkeypatch.setattr(resumable_decode.config, "ASR_ENGINE", engine_registry.ENGINE_FASTER_WHISPER)
    scan = mock.Mock(return_value=[{"start": 3.0, "end": 5.0}])
    monkeypatch.setattr(resumable_decode.vad, "get_speech_timestamps_from_path", scan)
    model = _ClipBlindModel([_segment(0.0, 2.0, "a")], [])
    resumable_decode.decode(model, "/f.wav", dict(CALL), None, consume=_consume([True]))
    assert model.calls[1][1]["clip_timestamps"] == [3.0, 5.0]
    scan.assert_called_once()
    assert scan.call_args.args[0] == "/f.wav", "the file itself is scanned, not a slice"
    assert scan.call_args.kwargs["start_offset"] == 2.0
    assert not slices


class TestTheRealIntelEngine:
    """The A380 failure, on IntelWhisperEngine with OpenVINO mocked: each segment once, in order."""

    SPEECH = [(1.0, 2.0, " one"), (4.0, 5.5, " two"), (7.0, 9.25, " three")]

    @pytest.fixture(name="engine")
    def fixture_engine(self, monkeypatch, slices):
        monkeypatch.setitem(sys.modules, "openvino_genai", mock.MagicMock())
        module = importlib.reload(importlib.import_module("modules.inference.engines.intel_engine"))
        engine = module.IntelWhisperEngine("/path/to/model", "CPU")
        audio = np.zeros(SR * 10, dtype=np.float32)
        for start, end, _ in self.SPEECH:
            first, last = int(start * SR), int(end * SR)
            audio[first:last] = 1.0
        starts = {"/f.wav": 0.0}

        def decode_audio(path, *args, **kwargs):
            """The file, or the slice that starts where extract_slice_to_file was asked to cut."""
            if path not in starts:
                starts[path] = next(s["start"] for s in slices if str(s["path"]) == path)
            offset = int(starts[path] * SR)
            return audio[offset:]

        engine.pipeline.generate.side_effect = self._generate
        monkeypatch.setattr("modules.inference.pipeline.vad.decode_audio", decode_audio)
        monkeypatch.setattr("modules.inference.pipeline.vad.get_speech_timestamps", mock.Mock(side_effect=self._speech))
        monkeypatch.setattr(resumable_decode.config, "ASR_ENGINE", engine_registry.ENGINE_INTEL_WHISPER)
        # One decode per line: a pause is taken between decodes, never inside one.
        monkeypatch.setattr(module, "find_split_points", self._one_decode_per_line)
        return engine

    @staticmethod
    def _one_decode_per_line(total, speech, _target):
        return [0.0, *((a["end"] + b["start"]) / 2 for a, b in zip(speech, speech[1:])), total]

    @staticmethod
    def _runs(audio):
        """``(start, end)`` in seconds of each run of full-scale samples: the spoken lines."""
        edges = np.flatnonzero(np.diff(np.concatenate(([0], (audio == 1.0).astype(np.int8), [0]))))
        return [(edges[i] / SR, edges[i + 1] / SR) for i in range(0, len(edges), 2)]

    def _speech(self, audio, *args, **kwargs):
        return [{"start": start, "end": end} for start, end in self._runs(audio)]

    def _generate(self, audio, *args, **kwargs):
        """A decoder that hears what is in the audio it is handed, timed relative to it; each line
        has its own length, which is how it is recognised."""
        texts = {round(end - start, 3): text for start, end, text in self.SPEECH}
        runs = self._runs(audio)
        chunks = [SimpleNamespace(start_ts=start, end_ts=end, text=texts.get(round(end - start, 3), " ?")) for start, end in runs]
        return SimpleNamespace(chunks=chunks, language="en")

    def test_a_failing_vad_on_the_first_pass_decodes_without_a_mask(self, engine, monkeypatch):
        """The VAD's failure value must not reach the mask (it raised TypeError there)."""
        monkeypatch.setattr("modules.inference.pipeline.vad.get_speech_timestamps", mock.Mock(side_effect=RuntimeError("vad down")))
        mask = mock.Mock(wraps=engine._apply_vad_mask)
        monkeypatch.setattr(engine, "_apply_vad_mask", mask)
        results, _ = resumable_decode.decode(engine, "/f.wav", {"language": "en", "vad_filter": True}, None, consume=_consume([]))
        assert [seg["text"] for seg in results] == ["one", "two", "three"]
        mask.assert_not_called()

    def _decode_with_vad_failing_on_the_slice(self, engine, monkeypatch):
        """Run a paused decode whose VAD fails only on the resumed slice; return the doubles."""
        speech = [{"start": start, "end": end} for start, end, _ in self.SPEECH]
        detector = mock.Mock(side_effect=[speech, RuntimeError("vad down")])
        monkeypatch.setattr("modules.inference.pipeline.vad.get_speech_timestamps", detector)
        mask = mock.Mock(wraps=engine._apply_vad_mask)
        monkeypatch.setattr(engine, "_apply_vad_mask", mask)
        call = {"language": "en", "vad_filter": True}
        results, _ = resumable_decode.decode(engine, "/f.wav", call, None, consume=_consume([False, True]))
        return results, detector, mask

    def test_a_vad_failing_only_on_the_resumed_slice_still_finishes(self, engine, monkeypatch, slices):
        results, _, _ = self._decode_with_vad_failing_on_the_slice(engine, monkeypatch)
        assert [seg["text"] for seg in results] == ["one", "two", "three"]
        assert [s["start"] for s in slices] == [5.5]

    def test_a_vad_failing_on_the_slice_masks_the_first_pass_only(self, engine, monkeypatch, slices):
        _, detector, mask = self._decode_with_vad_failing_on_the_slice(engine, monkeypatch)
        assert slices
        assert mask.call_count == 1, "masked on the first pass only"
        assert detector.call_count == 2

    def test_a_pause_keeps_every_line_the_decode_already_produced(self, engine, monkeypatch, slices):
        """The A310 crawl (2026-12-22): one line kept per decode, the rest decoded again each time."""
        module = sys.modules["modules.inference.engines.intel_engine"]
        monkeypatch.setattr(module, "find_split_points", lambda total, *_: [0.0, total])
        call = {"language": "en", "vad_filter": True}
        results, _ = resumable_decode.decode(engine, "/f.wav", call, None, consume=_consume([True] * 9))
        assert [seg["text"] for seg in results] == ["one", "two", "three"]
        assert [s["start"] for s in slices] == [9.25], "one pause, after the last line"

    def test_a_paused_decode_returns_each_line_once_in_order(self, engine, slices):
        call = {"language": "en", "vad_filter": True}
        results, _ = resumable_decode.decode(engine, "/f.wav", call, None, consume=_consume([False, True]))
        expected = [(1.0, 2.0, "one"), (4.0, 5.5, "two"), (7.0, 9.25, "three")]
        assert [(seg["start"], seg["end"], seg["text"]) for seg in results] == expected
        assert [s["start"] for s in slices] == [5.5], "cut at the end of the last kept segment"
        resumed_audio = engine.pipeline.generate.call_args_list[-1][0][0]
        # INTEL chunks are zero-padded to whole 30 s windows before generate() (intel_window_pad),
        # so the resume hears the 4.5 s tail of the file followed by silence only.
        assert len(resumed_audio) == intel_window_pad.WINDOW_SAMPLES, "padded to one whole window"
        tail_end = int(4.5 * SR)
        assert not np.any(resumed_audio[tail_end:]), "the resume heard only the rest of the file"
