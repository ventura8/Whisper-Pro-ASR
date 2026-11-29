"""Segment-timing settings for the INTEL-WHISPER engine (OpenVINO GenAI).

Kept out of config.py, which is at its module-length limit. The engine reads these from here
directly, the way config_segmentation and config_nemo are read.
"""

import os


def _flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in ("true", "1", "yes")


#: Correct INTEL segment times after decoding (``intel_timing``). On by default.
#:
#: The engine silences audio outside VAD speech before decoding, and Whisper puts many
#: segment starts inside that silence: on a full film, 187 of 426 starts after a pause were
#: more than 0.3 s early, some by many seconds. A start where the detector heard no speech
#: is moved to the detector's own speech start, less a lead. Segments the decoder laid on a
#: whole-second grid (a whole number of seconds long, at least 1 s) take their edges from
#: their words, when they carry word timings. The audio the model hears is unchanged, so the
#: transcript is identical with this on or off; only times move. Turn it off to get the
#: decoder's raw times.
INTEL_SEGMENT_TIMING = _flag("INTEL_SEGMENT_TIMING", "true")
