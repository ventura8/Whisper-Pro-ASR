"""Every Whisper engine says which engine it is, so code holding only the model can tell.

resume_tail reads it: with HYBRID_ENGINES the engine on a unit is not ASR_ENGINE, and only
the model knows whether it decodes clips.
"""

import importlib
import sys
from unittest import mock

import pytest

from modules.core import engine_registry


@pytest.mark.parametrize(
    ("module", "cls", "engine"),
    [
        ("faster_whisper_engine", "FasterWhisperEngine", engine_registry.ENGINE_FASTER_WHISPER),
        ("openai_whisper_engine", "OpenaiWhisperEngine", engine_registry.ENGINE_OPENAI_WHISPER),
        ("whisperx_engine", "WhisperXEngine", engine_registry.ENGINE_WHISPERX),
    ],
)
def test_each_engine_class_names_its_engine(module, cls, engine):
    loaded = importlib.import_module(f"modules.inference.engines.{module}")
    assert getattr(loaded, cls).engine_type == engine


def test_the_intel_engine_names_its_engine(monkeypatch):
    monkeypatch.setitem(sys.modules, "openvino_genai", mock.MagicMock())
    loaded = importlib.import_module("modules.inference.engines.intel_engine")
    assert loaded.IntelWhisperEngine.engine_type == engine_registry.ENGINE_INTEL_WHISPER
