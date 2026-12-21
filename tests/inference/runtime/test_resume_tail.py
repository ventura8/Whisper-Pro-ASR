"""resume_tail's rules: which resumes take a slice, what is left, the call, and the time shift."""

from types import SimpleNamespace
from unittest import mock

import pytest

from modules.core import engine_registry
from modules.inference.runtime import resume_tail


@pytest.mark.parametrize(
    ("engine", "clips", "expected"),
    [
        (engine_registry.ENGINE_INTEL_WHISPER, None, True),
        (engine_registry.ENGINE_OPENAI_WHISPER, None, True),
        (engine_registry.ENGINE_WHISPERX, None, True),
        (engine_registry.ENGINE_FASTER_WHISPER, None, False),
        (engine_registry.ENGINE_PARAKEET, None, False),
        (engine_registry.ENGINE_INTEL_WHISPER, [{"start": 0.0, "end": 1.0}], False),
    ],
)
def test_only_a_whole_file_call_on_an_engine_without_clips_resumes_on_a_slice(monkeypatch, engine, clips, expected):
    """A model that does not say what it is falls back to the configured engine."""
    monkeypatch.setattr(resume_tail.config, "ASR_ENGINE", engine)
    assert resume_tail.applies(clips, SimpleNamespace()) is expected


@pytest.mark.parametrize(
    ("configured", "serving", "expected"),
    [
        (engine_registry.ENGINE_FASTER_WHISPER, engine_registry.ENGINE_INTEL_WHISPER, True),
        (engine_registry.ENGINE_INTEL_WHISPER, engine_registry.ENGINE_FASTER_WHISPER, False),
    ],
)
def test_the_engine_serving_the_unit_decides_not_the_configured_one(monkeypatch, configured, serving, expected):
    """HYBRID_ENGINES: an Intel unit runs INTEL-WHISPER whatever ASR_ENGINE says."""
    monkeypatch.setattr(resume_tail.config, "ASR_ENGINE", configured)
    assert resume_tail.applies(None, SimpleNamespace(engine_type=serving)) is expected


def test_an_isolated_proxy_is_known_by_the_engine_it_fronts(monkeypatch):
    monkeypatch.setattr(resume_tail.config, "ASR_ENGINE", engine_registry.ENGINE_FASTER_WHISPER)
    proxy = mock.Mock(spec=["engine_type", "transcribe"], engine_type=engine_registry.ENGINE_INTEL_WHISPER)
    assert resume_tail.model_engine(proxy) == engine_registry.ENGINE_INTEL_WHISPER


class TestRemaining:
    """The span left after the last kept segment."""

    def test_the_rest_of_the_file_from_the_last_kept_end(self):
        assert resume_tail.remaining(604.54, 2215.9) == [{"start": 604.54, "end": 2215.9}]

    def test_nothing_when_the_last_segment_reached_the_end(self):
        assert resume_tail.remaining(2215.9, 2215.9) == []

    def test_nothing_when_less_than_the_tolerance_is_left(self):
        assert resume_tail.remaining(2215.85, 2215.9) == []

    def test_an_unknown_duration_still_decodes_the_rest(self):
        """Duration 0 means the engine did not say; the slice then runs to the file's end."""
        assert resume_tail.remaining(12.0, 0.0) == [{"start": 12.0, "end": 0.0}]


class TestResumedCall:
    """The original call, with the language pinned."""

    def test_an_auto_detected_language_is_taken_from_the_first_call(self):
        call = {"language": None, "multilingual": True, "vad_filter": True, "beam_size": 5}
        resumed = resume_tail.resumed_call(call, SimpleNamespace(language="fr"))
        assert resumed == {"language": "fr", "multilingual": True, "vad_filter": True, "beam_size": 5}
        assert call["language"] is None, "the caller's dict is not modified"

    def test_a_resolved_auto_language_follows_what_the_decoder_used(self):
        """``language`` is resolved before the decode; the decoder's own lock wins when they differ."""
        resumed = resume_tail.resumed_call({"language": "en", "multilingual": True}, SimpleNamespace(language="de"))
        assert resumed["language"] == "de"

    def test_a_demanded_language_is_kept(self):
        resumed = resume_tail.resumed_call({"language": "en", "multilingual": False}, SimpleNamespace(language="de"))
        assert resumed["language"] == "en"

    def test_without_an_info_language_the_call_keeps_its_own(self):
        resumed = resume_tail.resumed_call({"language": "en", "multilingual": True}, SimpleNamespace())
        assert resumed["language"] == "en"

    def test_no_clips_and_the_requests_vad_setting(self):
        resumed = resume_tail.resumed_call({"language": "en", "vad_filter": False}, None)
        assert "clip_timestamps" not in resumed
        assert resumed["vad_filter"] is False


class TestShift:
    """Segments and words move onto the file's timeline."""

    def test_segment_and_object_words_are_shifted(self):
        word = SimpleNamespace(start=0.5, end=0.9, word=" Hi", probability=0.8)
        segment = resume_tail.shift_segment(SimpleNamespace(start=0.4, end=1.0, text=" Hi", words=[word]), 600.0)
        assert (segment.start, segment.end, segment.text) == (600.4, 601.0, " Hi")
        (moved,) = segment.words
        assert (moved.start, moved.end, moved.word, moved.probability) == (600.5, 600.9, " Hi", 0.8)
        assert word.start == 0.5, "the decoder's object is not modified"

    def test_dict_words_from_an_isolated_worker_are_shifted_and_keep_their_keys(self):
        word = {"start": 1.0, "end": 1.5, "word": " yes", "probability": 0.7}
        (moved,) = resume_tail.shift_segment(SimpleNamespace(start=1.0, end=2.0, text="x", words=[word]), 10.0).words
        assert moved == {"start": 11.0, "end": 11.5, "word": " yes", "probability": 0.7}

    def test_an_untimed_word_stays_untimed(self):
        (moved,) = resume_tail.shift_segment(SimpleNamespace(start=1.0, end=2.0, text="x", words=[{"word": " a"}]), 10.0).words
        assert moved["start"] is None
        assert moved["end"] is None

    def test_an_object_word_without_probability_gets_the_default(self):
        word = SimpleNamespace(start=None, end=1.0, word=" a")
        (moved,) = resume_tail.shift_segment(SimpleNamespace(start=0.0, end=1.0, text="x", words=[word]), 2.0).words
        assert (moved.start, moved.end, moved.probability) == (None, 3.0, 1.0)

    @pytest.mark.parametrize("words", [None, []])
    def test_a_segment_without_words_keeps_that(self, words):
        assert resume_tail.shift_segment(SimpleNamespace(start=0.0, end=1.0, text="x", words=words), 5.0).words == words

    def test_a_segment_without_a_words_attribute(self):
        assert resume_tail.shift_segment(SimpleNamespace(start=0.0, end=1.0, text="x"), 5.0).words is None


class TestShifted:
    """The stream wrapper: iteration shifts, close reaches the source once."""

    def test_close_reaches_the_source_once(self):
        source = mock.MagicMock()
        source.__iter__.return_value = iter([])
        stream = resume_tail.Shifted(source, 1.0)
        stream.close()
        stream.close()
        source.close.assert_called_once()

    def test_a_source_without_close_is_fine(self):
        stream = resume_tail.Shifted([SimpleNamespace(start=0.0, end=1.0, text="a", words=None)], 3.0)
        assert iter(stream) is stream
        assert [seg.start for seg in stream] == [3.0]
        stream.close()


class _Model:
    def __init__(self, segments=(), error=None):
        self.segments = list(segments)
        self.error = error
        self.calls = []
        self.info = SimpleNamespace(language="en", duration=50.0)

    def transcribe(self, path, **kwargs):
        self.calls.append((path, kwargs))
        if self.error:
            raise self.error
        return self.segments, self.info


class TestDecoding:
    """The slice: cut at the start, decoded with the call, removed on every exit."""

    @pytest.fixture(name="slice_file")
    def fixture_slice_file(self, tmp_path, monkeypatch):
        path = tmp_path / "slice.wav"
        path.write_bytes(b"RIFF")
        extract = mock.Mock(return_value=str(path))
        monkeypatch.setattr(resume_tail.vad, "extract_slice_to_file", extract)
        return path, extract

    def test_the_slice_runs_from_the_start_to_the_end_of_the_file(self, slice_file):
        path, extract = slice_file
        model = _Model([SimpleNamespace(start=0.2, end=1.0, text="a", words=None)])
        with resume_tail.decoding(model, "/in.wav", {"language": "en"}, start=604.54) as (segments, info):
            assert [(seg.start, seg.end) for seg in segments] == [(604.74, 605.54)]
            assert info is model.info
        extract.assert_called_once_with("/in.wav", 604.54, None)
        assert model.calls == [(str(path), {"language": "en"})]
        assert not path.exists()

    def test_the_slice_is_removed_when_the_engine_raises(self, slice_file):
        path, _ = slice_file
        with pytest.raises(RuntimeError), resume_tail.decoding(_Model(error=RuntimeError("worker died")), "/in.wav", {}, start=1.0):
            pass
        assert not path.exists()

    def test_the_stream_is_closed_before_the_slice_is_removed(self, slice_file):
        path, _ = slice_file
        source = mock.MagicMock()
        source.close.side_effect = lambda: closed.append(path.exists())
        closed = []
        model = _Model()
        model.segments = source
        with pytest.raises(ValueError), resume_tail.decoding(model, "/in.wav", {}, start=1.0):
            raise ValueError("consumer failed")
        assert closed == [True]
        assert not path.exists()

    def test_a_slice_already_gone_is_not_an_error(self, slice_file):
        path, _ = slice_file
        with resume_tail.decoding(_Model(), "/in.wav", {}, start=1.0):
            path.unlink()
