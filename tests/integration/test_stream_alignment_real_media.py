"""Real (non-mocked) end-to-end validation of Bazarr stream-selection/delay-correction
replication: real ffmpeg/ffprobe subprocesses against synthesized multi-track and
offset media, proving the feature actually selects the right audio track and shifts
audio timing correctly -- not just that our own mocks were satisfied."""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import wave

import pytest

from modules.core import utils, utils_helpers

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="real ffmpeg/ffprobe binaries not available",
)


def _run_ffmpeg(args: list[str]) -> None:
    result = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], capture_output=True, check=False)
    assert result.returncode == 0, result.stderr.decode()


def _build_multi_track_media(tmp_path) -> str:
    """A real 2-audio-track container: stream 0 = silence/eng, stream 1 = 440Hz tone/fre."""
    path = str(tmp_path / "multi_track.mkv")
    _run_ffmpeg(
        [
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono",
            "-t",
            "1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000",
            "-t",
            "1",
            "-map",
            "0:a",
            "-map",
            "1:a",
            "-c:a",
            "pcm_s16le",
            "-metadata:s:a:0",
            "language=eng",
            "-metadata:s:a:1",
            "language=fre",
            path,
        ]
    )
    return path


def _build_delayed_tone(tmp_path, offset_sec: float) -> str:
    """A real file with a picture and one track whose audio only starts `offset_sec` in,
    giving ffprobe a genuine nonzero first-packet PTS to detect (mirrors a real
    audio/video sync offset baked into a source file)."""
    path = str(tmp_path / "delayed.mkv")
    _run_ffmpeg(
        [
            "-itsoffset",
            str(offset_sec),
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=16000:duration=1",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=25:duration=2",
            "-map",
            "0:a",
            "-map",
            "1:v",
            "-c:v",
            "mpeg4",
            "-c:a",
            "pcm_s16le",
            "-fflags",
            "+genpts",
            path,
        ]
    )
    return path


def _wav_rms(path: str, *, start_sec: float = 0.0, duration_sec: float | None = None) -> float:
    """RMS amplitude of a WAV file's samples in the given time window (16-bit PCM)."""
    with wave.open(path, "rb") as wav_file:
        rate = wav_file.getframerate()
        wav_file.setpos(int(start_sec * rate))
        n_frames = wav_file.getnframes() - wav_file.tell() if duration_sec is None else int(duration_sec * rate)
        n_frames = max(0, min(n_frames, wav_file.getnframes() - wav_file.tell()))
        raw = wav_file.readframes(n_frames)
    if not raw:
        return 0.0
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    return (sum(s * s for s in samples) / len(samples)) ** 0.5


_SILENCE_RMS_THRESHOLD = 100.0  # well below a real 440Hz tone's RMS at any reasonable volume


def test_real_probe_streams_and_packets_reads_actual_language_tags(tmp_path):
    """Real ffprobe (no mocking) must report both tracks' language tags correctly."""
    media_path = _build_multi_track_media(tmp_path)
    result = getattr(utils_helpers, "_probe_streams_and_packets")(media_path)

    streams = getattr(utils_helpers, "_extract_audio_streams")(result)
    assert {"index": 0, "language": "eng"} in streams
    assert {"index": 1, "language": "fre"} in streams


def test_real_select_audio_stream_index_picks_correct_track_for_target_language(tmp_path):
    """End-to-end (real ffprobe): selecting language 'fr' must resolve to the French
    track (index 1), not the default-first English/silent track (index 0)."""
    media_path = _build_multi_track_media(tmp_path)

    stream_index, _delay_filter = utils.get_stream_alignment_directives(media_path, "fr")

    assert stream_index == 1


def test_real_select_audio_stream_index_english_target_picks_first_track(tmp_path):
    """Selecting 'en' must resolve to the English track (index 0)."""
    media_path = _build_multi_track_media(tmp_path)

    stream_index, _delay_filter = utils.get_stream_alignment_directives(media_path, "en")

    assert stream_index == 0


def test_real_select_audio_stream_index_no_target_language_returns_none(tmp_path):
    """With no target language, real probing must still run cleanly but select nothing
    explicit (ffmpeg's own default stream selection applies)."""
    media_path = _build_multi_track_media(tmp_path)

    stream_index, _delay_filter = utils.get_stream_alignment_directives(media_path, None)

    assert stream_index is None


def test_real_build_stream_alignment_directives_detects_delay_from_itsoffset(tmp_path):
    """Real ffprobe must detect the genuine first-packet PTS offset baked into the
    file by -itsoffset, and build the correct adelay filter for it."""
    media_path = _build_delayed_tone(tmp_path, offset_sec=0.5)

    stream_index, delay_filter = utils.get_stream_alignment_directives(media_path, None)

    assert stream_index is None  # single track, no language tag to match against
    # ffprobe PTS rounding may produce 499 or 501 ms depending on codec granularity;
    # accept ±1 ms while still requiring the exact adelay=<value>:all=1 filter form.
    assert delay_filter is not None
    m = re.fullmatch(r"adelay=(\d+):all=1", delay_filter)
    assert m is not None, f"Unexpected delay_filter format: {delay_filter!r}"
    assert 499 <= int(m.group(1)) <= 501, f"Delay out of tolerance: {delay_filter!r}"


def test_real_build_stream_alignment_directives_no_delay_for_zero_offset_media(tmp_path):
    """A normal file with no PTS offset must not trigger any delay correction."""
    media_path = _build_delayed_tone(tmp_path, offset_sec=0.0)

    _stream_index, delay_filter = utils.get_stream_alignment_directives(media_path, None)

    assert delay_filter is None


def test_real_convert_to_wav_stream_index_selects_the_correct_audio_track(tmp_path):
    """End-to-end (real ffmpeg execution): converting with stream_index=1 must produce
    a WAV containing the actual tone (French track), not the silent English track that
    ffmpeg would pick by default with no -map at all."""
    media_path = _build_multi_track_media(tmp_path)

    default_output = utils.convert_to_wav(media_path)
    try:
        selected_output = utils.convert_to_wav(media_path, stream_index=1)
        try:
            assert _wav_rms(default_output) < _SILENCE_RMS_THRESHOLD  # default (no -map) picks the silent track
            assert _wav_rms(selected_output) > _SILENCE_RMS_THRESHOLD  # explicit -map 0:1 picks the real tone
        finally:
            os.remove(selected_output)
    finally:
        os.remove(default_output)


def _build_beep(path: str) -> str:
    """Eight seconds of picture and AAC sound with a beep at 6.3 s, and a key frame every four seconds."""
    beep = "aevalsrc='0.5*sin(2*PI*440*t)*between(t,6.3,6.5)':s=48000:d=8"
    picture = ["-f", "lavfi", "-i", "testsrc=size=64x64:rate=25:duration=8"]
    _run_ffmpeg([*picture, "-f", "lavfi", "-i", beep, "-c:v", "mpeg4", "-g", "100", "-c:a", "aac", path])
    return path


def _seconds_to_beep(path: str) -> float:
    """Where the beep starts in a WAV file."""
    with wave.open(path, "rb") as wav_file:
        rate = wav_file.getframerate()
        raw = wav_file.readframes(wav_file.getnframes())
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    loud = 0.3 * max(map(abs, samples))
    return next(i for i, sample in enumerate(samples) if abs(sample) > loud) / rate


@pytest.mark.parametrize(
    ("name", "cut", "beep_at", "tolerance"),
    [
        ("whole.mp4", [], 6.3, 0.015),
        ("cut.mp4", ["-ss", "4.3"], 2.0, 0.015),
        # An .mkv can't say "start at 4.3", so its copy begins at the key frame at 4.0, to one audio packet.
        ("cut.mkv", ["-ss", "4.3", "-avoid_negative_ts", "disabled"], 2.3, 0.05),
    ],
)
def test_real_file_with_sound_before_zero_keeps_its_beep_in_place(tmp_path, name, cut, beep_at, tolerance):
    """The first audio packet lies before zero in all three. ffmpeg has dealt with that, so the beep stays with its picture."""
    source = _build_beep(str(tmp_path / "source.mp4"))
    seek, options = cut[:2], cut[2:]
    film = str(tmp_path / name)
    _run_ffmpeg([*seek, "-i", source, "-c", "copy", *options, film])
    probed = getattr(utils_helpers, "_probe_streams_and_packets")(film)
    assert float(probed["packets"][0]["pts_time"]) < -0.02

    stream_index, delay_filter = utils.get_stream_alignment_directives(film, None)
    converted = utils.convert_to_wav(film, stream_index=stream_index, delay_filter=delay_filter)
    try:
        assert _seconds_to_beep(converted) == pytest.approx(beep_at, abs=tolerance)
    finally:
        os.remove(converted)


def test_real_convert_to_wav_delay_filter_inserts_leading_silence(tmp_path):
    """End-to-end (real ffmpeg execution): applying the detected delay_filter must
    shift the tone later in the output, inserting real silence at the front that
    matches the original file's true (video-relative) offset -- exactly the correction
    Bazarr's own client applies before uploading."""
    media_path = _build_delayed_tone(tmp_path, offset_sec=0.5)
    _stream_index, delay_filter = utils.get_stream_alignment_directives(media_path, None)
    assert delay_filter is not None
    assert re.fullmatch(r"adelay=(?:499|500|501):all=1", delay_filter)

    uncorrected = utils.convert_to_wav(media_path)
    try:
        corrected = utils.convert_to_wav(media_path, delay_filter=delay_filter)
        try:
            # Without correction, ffmpeg normalizes the demuxed audio to start immediately.
            assert _wav_rms(uncorrected, start_sec=0.0, duration_sec=0.1) > _SILENCE_RMS_THRESHOLD
            # With correction, the first ~0.4s must be silent (the reinserted offset), and the
            # tone must still be present later in the file.
            assert _wav_rms(corrected, start_sec=0.0, duration_sec=0.4) < _SILENCE_RMS_THRESHOLD
            assert _wav_rms(corrected, start_sec=0.6, duration_sec=0.3) > _SILENCE_RMS_THRESHOLD
        finally:
            os.remove(corrected)
    finally:
        os.remove(uncorrected)


def _build_film(path: str, *, starts_at: float, audio_late: float) -> str:
    """Six seconds of picture whose tone starts ``audio_late`` in, on a clock that starts at ``starts_at``."""
    picture = ["-f", "lavfi", "-i", "testsrc=size=64x64:rate=25:duration=6"]
    tone = ["-itsoffset", str(audio_late), "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=2"]
    codecs = ["-map", "0:v", "-map", "1:a", "-c:v", "mpeg4", "-c:a", "ac3"]
    _run_ffmpeg([*picture, *tone, *codecs, "-output_ts_offset", str(starts_at), path])
    return path


@pytest.mark.parametrize("starts_at", [0, 2000], ids=["ordinary", "recording"])
@pytest.mark.parametrize("suffix", ["ts", "mkv", "mp4"])
def test_real_file_keeps_its_audio_where_the_picture_has_it(tmp_path, suffix, starts_at):
    """Whatever time a file's clock starts at (1.4 s in an ordinary .ts), only audio later than the picture gets silence."""
    together = _build_film(str(tmp_path / f"together.{suffix}"), starts_at=starts_at, audio_late=0)
    late = _build_film(str(tmp_path / f"late.{suffix}"), starts_at=starts_at, audio_late=3)

    assert utils.get_stream_alignment_directives(together, None) == (None, None)
    _stream_index, delay_filter = utils.get_stream_alignment_directives(late, None)
    # AC-3's first packet is 5 ms of padding before the tone.
    assert re.fullmatch(r"adelay=(?:299\d|300[01]):all=1", delay_filter or "")

    corrected = utils.convert_to_wav(late, delay_filter=delay_filter)
    try:
        assert _wav_rms(corrected, start_sec=0.0, duration_sec=2.9) < _SILENCE_RMS_THRESHOLD
        assert _wav_rms(corrected, start_sec=3.1, duration_sec=1.5) > _SILENCE_RMS_THRESHOLD
    finally:
        os.remove(corrected)


def test_real_mp3_keeps_its_whole_length(tmp_path):
    """ffprobe says an .mp3 starts at 0.025 s, the encoder's padding. ffmpeg drops that itself, so nothing may be trimmed on top."""
    song = str(tmp_path / "song.mp3")
    _run_ffmpeg(["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=2", "-c:a", "libmp3lame", song])

    stream_index, delay_filter = utils.get_stream_alignment_directives(song, None)
    converted = utils.convert_to_wav(song, stream_index=stream_index, delay_filter=delay_filter)
    try:
        with wave.open(converted, "rb") as wav_file:
            assert wav_file.getnframes() / wav_file.getframerate() == pytest.approx(2.0, abs=0.002)
    finally:
        os.remove(converted)
