"""Keep a transcription whose word timing failed in one window.

faster-whisper times words by aligning each window's text with its sound. CTranslate2 can answer
with no alignment at all, for example for text decoded from a sliver of sound at the end of a file,
and faster-whisper 1.2.1 then fails with ``IndexError: boolean index did not match indexed array``.
That cost the whole job, though the text and its segment times were fine. It already accepts an
empty word list for text it cannot split, so a failed window gets the same answer.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def tolerate_missing_alignment(model: Any) -> Any:
    """Make ``model.find_alignment`` answer "no words" where it would raise IndexError. Returns ``model``."""
    find_alignment = model.find_alignment

    def guarded(tokenizer: Any, text_tokens: list, *args: Any, **kwargs: Any) -> list:
        try:
            return find_alignment(tokenizer, text_tokens, *args, **kwargs)
        except IndexError as error:
            # Its text, not the exception: a kept log record would keep the model through the traceback.
            logger.warning("[FasterWhisper] No word times for one window (%s); keeping its text and segment times.", str(error))
            return [[] for _ in text_tokens]

    model.find_alignment = guarded
    return model
