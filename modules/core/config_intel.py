"""Settings for the INTEL-WHISPER engine (OpenVINO GenAI).

Kept out of config.py, which is at its module-length limit. The engine reads these from here
directly, the way config_segmentation and config_nemo are read.
"""

import os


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
