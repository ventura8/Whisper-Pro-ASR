"""One window without an alignment must not cost the transcription."""

from __future__ import annotations

import weakref
from unittest import mock

import numpy as np
import pytest

from modules.inference.engines import engine_factory
from modules.inference.engines.alignment_guard import tolerate_missing_alignment


class _Model:
    """The lines of faster-whisper 1.2.1's find_alignment that fail, fed with CTranslate2's answer."""

    def __init__(self, alignments):
        self.alignments = alignments

    def find_alignment(self, _tokenizer, text_tokens, _encoder_output, _num_frames, median_filter_width=7):
        assert median_filter_width == 7
        text_indices = np.array([pair[0] for pair in self.alignments])
        time_indices = np.array([pair[1] for pair in self.alignments])
        jumps = np.pad(np.diff(text_indices), (1, 0), constant_values=1).astype(bool)
        return [list(time_indices[jumps]) for _ in text_tokens]


def test_an_empty_alignment_gives_no_words():
    unguarded = _Model([])
    with pytest.raises(IndexError, match="boolean index did not match"):
        unguarded.find_alignment(None, [[1], [2]], None, 1)
    assert tolerate_missing_alignment(_Model([])).find_alignment(None, [[1], [2]], None, 1) == [[], []]


def test_an_alignment_passes_through_unchanged():
    model = tolerate_missing_alignment(_Model([(0, 3), (1, 5)]))
    assert model.find_alignment(None, [[1]], None, 10, median_filter_width=7) == [[3, 5]]


def test_other_failures_still_reach_the_caller():
    model = mock.MagicMock()
    model.find_alignment.side_effect = RuntimeError("CUDA failed with error out of memory")
    guarded = tolerate_missing_alignment(model)
    with pytest.raises(RuntimeError, match="out of memory"):
        guarded.find_alignment(None, [[1]], None, 10)


def test_the_loaded_engine_is_guarded_and_its_model_freed():
    """The guard makes the model refer to itself. It must still be gone before the next one loads."""
    faster_whisper = mock.MagicMock()
    faster_whisper.WhisperModel.side_effect = lambda *_args, **_kwargs: _Model([])
    with mock.patch("modules.inference.engines.faster_whisper_engine.importlib.import_module", return_value=faster_whisper):
        engine = engine_factory.FasterWhisperEngine(model_id="small", device="cpu")
    assert engine.model.find_alignment(None, [[1]], None, 1) == [[]]
    model = weakref.ref(engine.model)
    engine.unload()
    assert model() is None
