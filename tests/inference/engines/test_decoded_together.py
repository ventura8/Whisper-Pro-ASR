"""Segments of one decode say whether another follows, all the way to the consumer."""

from types import SimpleNamespace

from modules.inference.engines import inference_worker, intel_timing, isolated_engine
from modules.inference.engines.base import SegmentWrapper, decoded_together
from modules.inference.runtime import resume_tail


def _segments(count):
    return [SegmentWrapper(float(index), index + 0.5, str(index)) for index in range(count)]


def test_only_the_last_segment_of_a_decode_is_a_place_to_stop():
    assert [segment.more_ready for segment in decoded_together(_segments(3))] == [True, True, False]
    assert not list(decoded_together([]))


def test_the_mark_survives_the_worker_pipe_and_the_resumed_slice():
    for segment in decoded_together(_segments(2)):
        received = isolated_engine._segment_from_dict(inference_worker._segment_to_dict(segment))
        assert received.more_ready is segment.more_ready
        assert resume_tail.shift_segment(received, 5.0).more_ready is segment.more_ready


def test_an_engine_that_does_not_say_sends_nothing_extra():
    assert "more_ready" not in inference_worker._segment_to_dict(_segments(1)[0])


def test_the_timing_correction_does_not_wait_for_another_decode():
    """A grid segment is held for the next one's start, but not across a decode."""

    def stream():
        for start in (0.0, 4.0):
            word = SimpleNamespace(start=start + 0.2, end=start + 2.4, word=" x", probability=1.0)
            yield from decoded_together([SegmentWrapper(start, start + 2.0, "x", [word])])
            decoded.append(start)

    decoded = []
    corrected = intel_timing.correct_segments(stream(), [{"start": 0.0, "end": 7.0}])
    first = next(corrected)
    assert (first.start, first.end) == (0.2, 2.4)
    assert not decoded, "delivered before the stream was asked for more"
    assert [segment.start for segment in corrected] == [4.2]
