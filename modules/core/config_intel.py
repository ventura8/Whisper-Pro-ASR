"""Settings for the INTEL-WHISPER engine (OpenVINO GenAI).

Kept out of config.py, which is at its module-length limit. The engine reads these from here
directly, the way config_segmentation and config_nemo are read.
"""

import os

from modules.core import config_paths


def _flag(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() in ("true", "1", "yes")


#: Build the OpenVINO GenAI WhisperPipeline with word-level timestamps, so requests that ask
#: for ``word_timestamps=true`` get a ``words`` list on every segment, as faster-whisper,
#: WhisperX and PARAKEET already return.
#:
#: Off by default because it is not free. OpenVINO GenAI computes word timings from the
#: decoder's cross-attention (DTW over the model's alignment heads, the openai-whisper
#: method), and it can only read those scores from a pipeline *built* for it: the constructor
#: property decomposes the decoder's fused cross-attention, and that decomposed decoder runs
#: for every request, including the ones that never ask for words. The DTW pass itself only
#: runs for requests that ask. Turn this on when a client needs word timings (subtitle
#: alignment, karaoke highlighting); leave it off for plain transcription.
INTEL_WORD_TIMESTAMPS = _flag("INTEL_WORD_TIMESTAMPS", "false")

#: Seconds added to every INTEL word time, start and end. OpenVINO GenAI's DTW follows
#: openai-whisper's exactly and, like it, puts words early by a steady amount: 0.17 s at the
#: start and 0.19 s at the end against Parakeet on Cars (2006), Arc A380, inside phrases as
#: well as after pauses, while Parakeet sat within 0.03 s of the film's human subtitle. 0.17 s
#: cut the mean absolute start error from 0.20 s to 0.12 s (held out on a 37-minute episode:
#: 0.19 s to 0.13 s). Measured on two titles, so it is a setting: 0 turns it off, and values
#: outside 0-0.5 s fall back to the default.
INTEL_WORD_LEAD_SEC = config_paths.float_env("INTEL_WORD_LEAD_SEC", 0.17, minimum=0.0, maximum=0.5)
