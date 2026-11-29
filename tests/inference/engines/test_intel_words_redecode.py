"""Where a 30-second window's re-decode begins, which earlier words give way (intel_words).

OpenVINO GenAI re-decodes a segment a window abandoned, and the first attempt's words are
already in ``result.words``. drop_redecoded_tails drops them; these tests pin that it drops
only them, and keeps the word spoken just before the re-decode. They sit beside
test_intel_words.py, which holds the rest of the module's tests, to keep each file short.
"""

from modules.inference.engines import intel_words
from modules.inference.engines.intel_words import IntelWord


def _word(start, end, word):
    """A word as intel_words produces it."""
    return IntelWord(start=start, end=end, word=word)


class TestRedecodeBoundary:
    """The words just before the point where a re-decode starts."""

    def test_a_different_word_just_before_the_redecode_is_kept(self):
        """The review case: " I" starts 0.1 s before the re-decoded " run" and is not repeated."""
        spoken = _word(27.20, 27.30, " I")
        abandoned = _word(27.40, 27.70, " run")
        redecoded = _word(27.30, 27.60, " run")
        assert intel_words.drop_redecoded_tails([spoken, abandoned, redecoded]) == [spoken, redecoded]

    def test_the_same_word_just_before_the_redecode_gives_way(self):
        """A first attempt a few grid steps earlier than its re-decode is the same word, whatever its case or punctuation."""
        kept = _word(26.00, 26.40, " Go")
        first_attempt = _word(27.25, 27.55, " Run.")
        abandoned = _word(27.60, 27.90, " more")
        redecoded = _word(27.30, 27.60, " run")
        assert intel_words.drop_redecoded_tails([kept, first_attempt, abandoned, redecoded]) == [kept, redecoded]

    def test_a_word_at_or_after_the_redecode_point_always_gives_way(self):
        """Within one window starts never go backwards, so these can only be the abandoned tail."""
        spoken = _word(27.00, 27.20, " I")
        at_the_point = _word(27.30, 27.40, " will")
        abandoned = _word(27.50, 27.80, " go")
        redecoded = _word(27.30, 27.60, " run")
        assert intel_words.drop_redecoded_tails([spoken, at_the_point, abandoned, redecoded]) == [spoken, redecoded]
