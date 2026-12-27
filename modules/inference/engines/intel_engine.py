"""Intel Whisper Engine: Whisper on Intel hardware (NPU/GPU/CPU) via the OpenVINO GenAI pipeline."""

import gc
import importlib
import logging
import os
import time
from argparse import Namespace
from typing import Any, List, Optional, Tuple

import numpy as np

from modules.core import config, model_integrity, model_precision, model_provisioning, utils
from modules.inference.engines import intel_cpu_fallback, intel_pace, intel_timing, intel_window_pad, intel_words, worker_errors
from modules.inference.engines.base import decoded_together
from modules.inference.pipeline import vad

logger = logging.getLogger(__name__)

# Deliberately broad handlers catch through this name: pylint flags a bare `except Exception` and inline disables are banned.
_ANY_EXCEPTION: tuple[type[Exception], ...] = (Exception,)

_VAD_FAILURE_SENTINEL = object()

# One Whisper encoder window. Language ID reads the language token from a single window,
# which is also what the faster-whisper and openai-whisper engines see.
_LANGUAGE_ID_WINDOW_SAMPLES = 30 * 16000


def find_split_points(audio_len_sec: float, speech_ts: List[dict], target_chunk_len: float = 300.0) -> List[float]:
    """Find split points at silent gaps closest to target_chunk_len, so words are never split."""
    if target_chunk_len <= 0:
        raise ValueError("Intel chunk duration must be positive")
    split_points = [0.0]
    gaps = intel_timing.build_speech_gaps(audio_len_sec, speech_ts)

    while split_points[-1] < audio_len_sec:
        target_end = split_points[-1] + target_chunk_len
        if target_end >= audio_len_sec - 10.0:
            split_points.append(audio_len_sec)
            break
        candidate = _resolve_next_split_point(gaps, target_end)
        split_points.append(candidate if candidate > split_points[-1] else target_end)

    return split_points


def _resolve_next_split_point(gaps: List[tuple], target_end: float) -> float:
    candidates = _gap_midpoints_in_window(gaps, target_end, 30.0)
    if candidates:
        return _closest_midpoint(candidates, target_end)
    candidates = _gap_midpoints_in_window(gaps, target_end, 60.0)
    if candidates:
        return _closest_midpoint(candidates, target_end)
    return target_end


def _should_return_empty_vad_result(kwargs, speech_ts) -> bool:
    if not kwargs.get("vad_filter", False):
        return False
    if speech_ts is _VAD_FAILURE_SENTINEL:
        return False
    return not speech_ts


def _empty_vad_result(language):
    return iter(()), Namespace(language=language or "en", language_probability=0.0, duration=0.0)


def _gap_midpoints_in_window(gaps: List[tuple], target_end: float, window_half: float) -> List[float]:
    window_start = target_end - window_half
    window_end = target_end + window_half
    return [((g_start + g_end) / 2.0) for g_start, g_end in gaps if window_start <= ((g_start + g_end) / 2.0) <= window_end]


def _closest_midpoint(candidates: List[float], target_end: float) -> float:
    return min(candidates, key=lambda x: abs(x - target_end))


def _init_intel_pipeline(model_path: str, device: str):
    ov_genai = importlib.import_module("openvino_genai")
    return intel_words.build_pipeline(ov_genai, model_path, device)


def _vad_tuning(kwargs: dict) -> tuple[float, int, int]:
    """Resolve the VAD threshold, silence window and pad from either kwarg shape.

    model_manager sends the nested ``vad_parameters`` dict that faster-whisper's API takes,
    while this engine only ever read the flat ``vad_threshold``/``min_silence_duration_ms``
    names -- so the nested form fell through to the defaults and a configured VAD_THRESHOLD
    was silently ignored on INTEL-WHISPER. The hardcoded 0.35 default made that invisible:
    it is neither the configured value nor config's own 0.5, so Intel quietly ran a
    different VAD sensitivity than every other engine. Flat names win when both are given,
    since a caller naming this engine's own parameter is being specific.
    """
    nested = kwargs.get("vad_parameters") or {}
    threshold = kwargs.get("vad_threshold", nested.get("threshold", config.VAD_THRESHOLD))
    min_silence = kwargs.get("min_silence_duration_ms", nested.get("min_silence_duration_ms", config.VAD_MIN_SILENCE_DURATION_MS))
    pad = kwargs.get("speech_pad_ms", nested.get("speech_pad_ms", config.VAD_SPEECH_PAD_MS))
    return threshold, min_silence, pad


class IntelWhisperEngine:
    """ASR Engine using OpenVINO GenAI for Intel hardware acceleration."""

    #: engine_registry.ENGINE_INTEL_WHISPER (pinned by a test), for callers holding only the model.
    engine_type = "INTEL-WHISPER"
    #: Seconds of decoding per second of audio in the last decode (see intel_pace); 0 before one.
    _pace = 0.0

    def __init__(self, model_path: str, device: str = "NPU"):
        self.device = device
        self.model_path = model_path
        self.pipeline = None

        logger.info("[Intel] Initializing OpenVINO GenAI pipeline on %s...", device)
        try:
            self._load_pipeline(model_path, device)
        except (RuntimeError, ValueError, ImportError, OSError) as e:
            self._log_init_error(model_path, e)
            if not self._maybe_retry_pipeline(model_path, device) and not self._fallback_accelerator_to_cpu(model_path, device, e):
                raise
        self._verify_device_executes(model_path)

    def _fallback_accelerator_to_cpu(self, model_path: str, device: str, error: Exception) -> bool:
        """GPU/NPU load failures recover on CPU; a CPU request has nowhere left to go."""
        if str(device).upper() == "CPU":
            return False
        detail = str(error).replace("\n", " ")[:200]
        return intel_cpu_fallback.fallback_to_cpu(
            self,
            model_path,
            self._load_pipeline,
            f"{device} could not initialize ({detail}).",
        )

    def _verify_device_executes(self, model_path: str) -> None:
        """Prove the device can actually run inference, not merely build a pipeline.

        The NPU builds a WhisperPipeline happily and then fails on every generate() with
        `L0 pfnAppendGraphExecute ... ZE_RESULT_ERROR_UNKNOWN`, because the exported IR is
        dynamic-shaped ('[?,?,1280]') and the NPU plugin needs static upper bounds. Without
        this check the service starts healthy, reports 'ASR Runtime: OpenVINO (NPU)', and
        returns HTTP 500 for every request -- a broken service that looks configured.

        Scoped to the NPU deliberately: the GPU path is exercised constantly and does not
        need a warmup tax on every start.
        """
        if not getattr(config, "VERIFY_RUNTIME", True):
            return
        if not self.device.upper().startswith("NPU"):
            return

        try:
            self.pipeline.generate(np.zeros(16000, dtype=np.float32))
            logger.info("[Intel] NPU verified: a warmup inference completed.")
            return
        except _ANY_EXCEPTION as e:
            # Deliberately broad. This is a warmup probe whose entire purpose is to decide
            # whether the NPU can execute, and the OpenVINO/Level Zero stack raises through
            # pybind11 as types that are neither RuntimeError nor ValueError. Anything that
            # escaped here aborted IntelWhisperEngine.__init__ instead of reaching
            # _fallback_to_cpu, turning a recoverable "this NPU cannot run this model" into
            # a dead service.
            detail = str(e).replace("\n", " ")[:200]

        logger.error(
            "[Intel] The NPU built the pipeline but cannot execute it: %s. This model's "
            "OpenVINO IR is dynamic-shaped and the NPU plugin requires static upper bounds.",
            detail,
        )
        if not intel_cpu_fallback.fallback_to_cpu(
            self,
            model_path,
            self._load_pipeline,
            "this NPU unit cannot execute the model. The NPU remains available for UVR preprocessing.",
        ):
            raise RuntimeError(
                "Intel NPU cannot execute this model (dynamic input shapes) and the CPU "
                "fallback could not be loaded either. Re-run with ASR_DEVICE=GPU."
            )

    def _maybe_retry_pipeline(self, model_path: str, device: str) -> bool:
        if not self._restore_corrupted_model(model_path):
            return False
        try:
            self._load_pipeline(model_path, device)
            return True
        except (RuntimeError, ValueError, ImportError, OSError) as retry_error:
            logger.exception("[Intel] Retry after corrupted-model purge failed: %s", retry_error)
        return False

    @staticmethod
    def _restore_corrupted_model(model_path: str) -> bool:
        """Purge a corrupted OpenVINO directory and fetch the IR again. False if it cannot.

        Purging deletes the directory, so a retry that skipped the re-provision could only
        fail with "path does not exist" -- a bounded retry guaranteed to spend an attempt and
        bury the real initialization error under a less informative one. The operator's own
        directory is left alone: it can hold other files, and the download is another model.
        """
        repo = model_precision.repo_to_restore(model_path)
        if repo is None:
            return False
        if not model_integrity.purge_corrupted_path(model_path, description=f"OpenVINO model ({model_path})"):
            return False
        if model_provisioning.ensure_openvino_whisper(model_path, repo):
            return True
        logger.error("[Intel] Could not re-provision the OpenVINO IR after purging %s.", model_path)
        return False

    def _load_pipeline(self, model_path: str, device: str):
        self.pipeline = _init_intel_pipeline(model_path, device)
        logger.info("[Intel] OpenVINO GenAI pipeline loaded successfully.")

    def _log_init_error(self, model_path: str, e: Exception):
        if os.path.isdir(model_path):
            logger.error("[Intel] Initialization failed. Path: %s. Content: %s", model_path, os.listdir(model_path))
        logger.error("[Intel] Initialization error details: %s", e)

    def transcribe(self, audio_data: Any, language: Optional[str] = None, task: str = "transcribe", **kwargs: Any) -> Tuple[Any, Namespace]:
        """
        Transcribe audio data using the OpenVINO pipeline in a chunked manner
        to support incremental progress logging, live updates, and status checks.
        """
        if self.pipeline is None:
            raise RuntimeError("Intel Whisper pipeline not initialized.")

        audio_data = self._prepare_transcription_audio(audio_data)
        total_duration = len(audio_data) / 16000.0
        clips = kwargs.pop("clip_timestamps", None)
        if clips:
            # The pipeline already ran VAD and selected this language's regions.
            # Decoding across a gap here would replay another language's speech.
            info = Namespace(language=language or "en", language_probability=1.0, duration=total_duration)
            gen_config = self.prepare_gen_config(language, task, **kwargs)
            return self._decode_clips(audio_data, clips, gen_config, info, language), info
        return self._whole_file(audio_data, total_duration, language, task, kwargs)

    def _whole_file(self, audio_data, total_duration, language, task, kwargs):
        unpadded, speech_ts = self._get_speech_ts_safe(audio_data, **kwargs)
        speech_ts_for_split = [] if speech_ts is _VAD_FAILURE_SENTINEL else speech_ts
        audio_data = self._apply_vad_filter_if_requested(audio_data, speech_ts_for_split, **kwargs)
        empty_result = self._empty_result_if_no_vad_speech(kwargs, speech_ts, language)
        if empty_result is not None:
            return empty_result

        gen_config = self.prepare_gen_config(language, task, **kwargs)
        info = Namespace(language=language or "en", language_probability=1.0, duration=total_duration)
        split_points = find_split_points(total_duration, speech_ts_for_split, float(config.INTEL_ASR_CHUNK_DURATION))
        blocks = intel_pace.point_blocks(audio_data, split_points, speech_ts_for_split)
        vad_filter = kwargs.get("vad_filter", False)
        generator = self._decode_blocks(audio_data, blocks, gen_config, info, lock=not language, skip_silent=vad_filter)
        return intel_timing.corrected(generator, unpadded, vad_filter=vad_filter, padded=speech_ts_for_split), info

    def _decode_clips(self, audio, clips, gen_config, info, language):
        """Bound each decode and keep the segment and word offsets on the source timeline."""
        spans = intel_timing.clip_spans(clips, info.duration, config.INTEL_ASR_CHUNK_DURATION)
        blocks = intel_pace.span_blocks(audio, spans, clips)
        return self._decode_blocks(audio, blocks, gen_config, info, lock=not language, skip_silent=False)

    def _decode_blocks(self, audio, blocks, gen_config, info, *, lock, skip_silent):
        """Decode ``(start, end, open_end)`` blocks; one after an open end starts where the last kept line ended."""
        resume = None
        for index, (start, end, open_end) in enumerate(blocks):
            start = intel_pace.earlier(start, resume)
            first, stop = round(start * 16000), round(end * 16000)
            samples, resume = audio[first:stop], None
            # Skip completely silent/zeroed-out chunks if VAD is active
            if skip_silent and not np.any(samples):
                continue
            chunk = (index + 1, len(blocks), start, end)
            # Update and lock language dynamically if auto-detected on the first chunk
            first_lock = lock and index == 0
            resume = yield from self._transcribe_chunk(
                samples, chunk, gen_config=gen_config, info=info, lock_language=first_lock, open_end=open_end
            )

    def _empty_result_if_no_vad_speech(self, kwargs, speech_ts, language):
        if not _should_return_empty_vad_result(kwargs, speech_ts):
            return None
        return _empty_vad_result(language)

    def _prepare_transcription_audio(self, audio_data: Any):
        if isinstance(audio_data, str):
            logger.debug("[Intel] Input is path, decoding: %s", audio_data)
            audio_data = vad.decode_audio(audio_data)
        return IntelWhisperEngine.sanitize_audio(self, audio_data)

    def _get_speech_ts_safe(self, audio_data, **kwargs) -> tuple:
        """``(unpadded, padded)`` speech regions (see intel_timing), or ``(None, sentinel)`` on failure."""
        try:
            threshold, min_silence, pad = _vad_tuning(kwargs)
            detect = vad.get_speech_timestamps
            return intel_timing.speech_regions(detect, audio_data, threshold=threshold, min_silence_ms=min_silence, pad_ms=pad)
        except (RuntimeError, ValueError) as e:
            logger.warning("[Intel] VAD detection failed: %s", e)
            return None, _VAD_FAILURE_SENTINEL

    def _apply_vad_filter_if_requested(self, audio_data, speech_ts, **kwargs):
        if kwargs.get("vad_filter", False) and speech_ts:
            audio_data = self._apply_vad_mask(audio_data, speech_ts)
            logger.debug("[Intel] VAD suppression applied to %d speech segments.", len(speech_ts))
        return audio_data

    def _lock_first_chunk_language(self, detected_lang, gen_config, info):
        info.language = detected_lang
        token = self.resolve_language(detected_lang, gen_config)
        if token:
            gen_config.language = token

    def _transcribe_chunk(self, chunk_audio, chunk, *, gen_config, info, lock_language, open_end=False):
        """Transcribe one chunk (number, total, start, end), in shorter parts on a slow device.

        Returns where the next chunk must start when a line at an open end was held back.
        """
        number, total, start, end = chunk
        resume = None
        for first, stop in intel_pace.parts(chunk_audio, self._pace):
            begin = intel_pace.earlier(start + first / 16000, resume)
            last = stop == len(chunk_audio)
            part = (number, total, begin, end if last else start + stop / 16000)
            offset = round((begin - start) * 16000)
            samples = chunk_audio[offset:stop]
            options = {"gen_config": gen_config, "info": info, "lock_language": lock_language and not first}
            resume = yield from self._transcribe_part(samples, part, **options, open_end=open_end or not last)
        return resume

    def _transcribe_part(self, chunk_audio, chunk, *, gen_config, info, lock_language, open_end):
        """Decode one part in one call, yielding segments on the full-audio timeline."""
        chunk_number, total_chunks, chunk_start, chunk_end = chunk
        logger.info(
            "[Intel] Transcribing chunk %d/%d (Audio range: %s - %s)...",
            chunk_number,
            total_chunks,
            utils.format_duration(chunk_start),
            utils.format_duration(chunk_end),
        )

        try:
            logger.info("[Intel] Detecting: Beam: %d, Timestamps: True", gen_config.num_beams)
            began = time.monotonic()
            result = intel_window_pad.generate(self.pipeline, chunk_audio, gen_config)
            self._pace = intel_pace.measured(time.monotonic() - began, len(chunk_audio))
            res_segments, res_info = self._parse_response(result, info.language)

            if lock_language:
                self._lock_first_chunk_language(res_info.language, gen_config, info)

            words = intel_words.words_from_result(result, ends=(len(chunk_audio) / 16000.0,))
            lines = list(intel_words.on_timeline(res_segments, words, chunk_start, chunk_end=chunk_end))
            kept, resume = intel_pace.hold_back(lines, chunk_start, open_end)
            yield from decoded_together(kept)
            return resume
        except (RuntimeError, ValueError) as e:
            logger.exception("[Intel] Chunk transcription failed: %s", e)
            raise

    def _apply_vad_mask(self, audio_data: np.ndarray, speech_ts: List[dict]) -> np.ndarray:
        """Create a boolean mask from speech timestamps and zero out non-speech.

        Returns a new masked audio array, leaving the original audio_data unchanged.
        """
        return intel_timing.mask_audio(audio_data, speech_ts)

    def apply_vad(self, audio_data: np.ndarray, **kwargs: Any) -> np.ndarray:
        """Apply Voice Activity Detection to suppress silence."""
        try:
            v_threshold, v_min_silence, v_pad = _vad_tuning(kwargs)

            speech_ts = vad.get_speech_timestamps(
                audio_data, threshold=v_threshold, min_silence_duration_ms=v_min_silence, speech_pad_ms=v_pad
            )

            if not speech_ts:
                logger.info("[Intel] VAD found no speech.")
                return np.zeros_like(audio_data)

            # Use shared helper for mask creation
            audio_data = self._apply_vad_mask(audio_data, speech_ts)
            logger.debug("[Intel] VAD suppression applied to %d speech segments.", len(speech_ts))
        except (RuntimeError, ValueError) as e:
            logger.warning("[Intel] VAD suppression failed: %s", e)
        return audio_data

    def prepare_gen_config(self, language: Optional[str], task: str, **kwargs: Any) -> Any:
        """Prepare WhisperGenerationConfig for inference."""
        gen_config = self._load_generation_config()
        # An English-only model (".en") has no task or language token, and OpenVINO GenAI
        # refuses the whole request when either is set.
        if getattr(gen_config, "is_multilingual", True):
            self._resolve_generation_task(gen_config, task)
            self._resolve_generation_language(gen_config, language)
        self._apply_generation_quality_params(gen_config, **kwargs)
        intel_words.apply_word_timestamps(gen_config, kwargs.get("word_timestamps", False))
        self._apply_initial_prompt(gen_config, kwargs.get("initial_prompt", config.INITIAL_PROMPT))
        return gen_config

    def _load_generation_config(self) -> Any:
        ov_genai = importlib.import_module("openvino_genai")
        try:
            return self.pipeline.get_generation_config()
        except (RuntimeError, AttributeError):
            return ov_genai.WhisperGenerationConfig()

    def _resolve_generation_task(self, gen_config: Any, task: str):
        gen_config.task = task
        supported_tasks = getattr(gen_config, "task_to_id", {})
        if task not in supported_tasks and supported_tasks:
            logger.debug("[Intel] Task '%s' not in model mapping, defaulting to transcribe.", task)
            gen_config.task = "transcribe"

    def _resolve_generation_language(self, gen_config: Any, language: Optional[str]):
        if not language:
            return
        token = self.resolve_language(language, gen_config)
        if token:
            gen_config.language = token
            return
        logger.warning("[Intel] Language '%s' not found in model map. Using auto-detection.", language)

    def _resolve_num_beams(self, requested: int) -> int:
        """Clamp beam search to greedy on Intel GPU/NPU devices.

        OpenVINO GenAI's WhisperPipeline cannot run beam search on a non-CPU device:
        the beam scorer reads logits through ov::Tensor::data(), which is unimplemented
        for the remote tensors a GPU/NPU pipeline produces. It surfaces as
        "iremote_tensor.hpp:32: Not Implemented" (or, with timestamps enabled, as a beam
        vs. logits batch-size mismatch). Greedy decoding is the only working mode, and
        it supports timestamps. Verified on openvino-genai 2026.3.1 / Intel UHD Graphics.
        """
        if requested <= 1 or self.device.upper().startswith("CPU"):
            return requested
        logger.warning(
            "[Intel] Beam search (beam_size=%d) is unsupported by OpenVINO GenAI on %s; falling back to greedy decoding.",
            requested,
            self.device,
        )
        return 1

    def _apply_generation_quality_params(self, gen_config: Any, **kwargs):
        gen_config.num_beams = self._resolve_num_beams(kwargs.get("beam_size", config.DEFAULT_BEAM_SIZE))
        gen_config.max_new_tokens = kwargs.get("max_new_tokens", 448)
        gen_config.temperature = kwargs.get("temperature", 0.0)
        gen_config.length_penalty = 1.0
        gen_config.return_timestamps = True
        # Break runaway decoding. Without this the long-form clip produced 15 consecutive
        # repeats of 'el lujo de la luna' -- a phrase absent from the ground truth -- all
        # inside one chunk, 357s to 373s, the same five words back to back.
        #
        # repetition_penalty, NOT no_repeat_ngram_size. WhisperGenerationConfig exposes
        # no_repeat_ngram_size and accepts the assignment (it reads back as 3, from a
        # default of 2**64-1), but OpenVINO GenAI's WhisperPipeline does not act on it:
        # setting it left the loop at exactly 15 repeats, unchanged. Its presence on the
        # config object makes it look supported, so this comment is the only warning.
        # repetition_penalty is honoured -- the same run dropped to 10 repeats of a real
        # fixture sentence, within the 12 the timeline itself contains.
        #
        # Greedy decoding only. OpenVINO GenAI validates the two against each other and
        # rejects the combination outright:
        #
        #     'repetition_penalty' is not currently supported by beam search and should be
        #     1.0f, but got 1.15
        #
        # which is a hard RuntimeError on every request, not a warning. It never showed on
        # an Intel GPU or NPU because _resolve_num_beams already clamps those to greedy;
        # the CPU path keeps beam search, so it surfaced only there -- including the
        # NPU-cannot-execute fallback, which rewrites self.device to CPU and thereby
        # re-enables beam search on a config built for greedy. Verified on the Intel NUC.
        #
        # Beam search is the better accuracy trade where it is available, so it wins here
        # and the loop guard applies to the greedy paths, which is where the runaway
        # decoding was actually recorded.
        if gen_config.num_beams <= 1:
            gen_config.repetition_penalty = kwargs.get("repetition_penalty", 1.15)

    def _apply_initial_prompt(self, gen_config: Any, initial_prompt: Optional[str]):
        if not initial_prompt:
            return
        try:
            gen_config.initial_prompt = initial_prompt
        except (RuntimeError, AttributeError) as e:
            logger.debug("[Intel] Could not set initial_prompt: %s", e)

    def resolve_language(self, language: str, gen_config: Any) -> Optional[str]:
        """Map language code to model tokens."""
        supported_langs = getattr(gen_config, "lang_to_id", {})
        if not supported_langs:
            return None
        token = _resolve_language_token_exact(language, supported_langs)
        if token:
            return token
        return _resolve_language_token_partial(language, supported_langs)

    def sanitize_audio(self, audio_data: Any) -> np.ndarray:
        """Ensure audio tensor meets requirements."""
        if not isinstance(audio_data, np.ndarray):
            audio_data = np.array(audio_data, dtype=np.float32)
        if audio_data.ndim > 1:
            audio_data = audio_data.flatten()
        if audio_data.dtype != np.float32:
            audio_data = audio_data.astype(np.float32)
        if not audio_data.flags.c_contiguous:
            audio_data = np.ascontiguousarray(audio_data)
        return audio_data

    def unload(self) -> None:
        """Release the OpenVINO GenAI pipeline and clear memory."""
        if self.pipeline is not None:
            logger.info("[Intel] Unloading pipeline from %s", self.device)
            self.pipeline = None
            # Force GC to release the C++ resources associated with the pipeline
            gc.collect()

    def detect_language(self, audio_data: Any) -> Tuple[str, float, List[Tuple[str, float]]]:
        """
        Identify the language of the audio data without full transcription.
        Returns (lang_code, probability, all_probabilities).
        """
        if self.pipeline is None:
            raise RuntimeError("Intel Whisper pipeline not initialized.")

        # A path, not samples, is what gap_filling hands every engine: it extracts each gap
        # to its own file because an IsolatedEngine can only be given a path across the
        # process boundary. sanitize_audio on a str produced a nonsense array, so gap
        # language detection silently failed on the Intel path -- and every gap was then
        # skipped, which is the dropped-code-switched-legs defect gap-fill exists to fix.
        if isinstance(audio_data, str):
            audio_data = vad.decode_audio(audio_data)

        # Ensure sanitized numpy array
        audio_data = self.sanitize_audio(audio_data)

        # Only the first 30s window. With max_new_tokens=1, WhisperPipeline.generate() on
        # anything longer never returns (reproduced on CPU and an Arc A310 GPU with
        # openvino-genai 2026.3.1: 30.0s answers in seconds, 31s spins indefinitely). Every
        # full-file detection fallback therefore hung the unit and starved the queue behind it.
        # The first window is what faster-whisper and openai-whisper (pad_or_trim) detect on.
        audio_data = audio_data[:_LANGUAGE_ID_WINDOW_SAMPLES]

        # Detect language using the pipeline
        # OpenVINO GenAI WhisperPipeline.generate with a specific config can be used
        # to just get the language token.
        gen_config = self.pipeline.get_generation_config()
        gen_config.max_new_tokens = 1  # Only get the language token
        gen_config.return_timestamps = False
        intel_words.apply_word_timestamps(gen_config, False)

        try:
            result = self.pipeline.generate(audio_data, gen_config)
            lang_code = getattr(result, "language", "en")
            # We don't get full probs from OV GenAI easily without full inference,
            # so we return 1.0 for the detected one.
            return lang_code, 1.0, [(lang_code, 1.0)]
        except (RuntimeError, ValueError) as e:
            if worker_errors.is_device_fault(e):
                raise  # "en" at 0% would hide a broken GPU context, and the next window may hang on it
            logger.exception("[Intel] Language detection failed: %s", e)
            # Fallback
            return "en", 0.0, [("en", 0.0)]

    def _parse_response(self, result: Any, requested_language: Optional[str]) -> Tuple[List[Namespace], Namespace]:
        """Convert OpenVINO GenAI result to standard (segments, info) tuple."""
        segments = []
        res_segments = getattr(result, "chunks", None)
        if res_segments is not None:
            for segment in res_segments:
                start = getattr(segment, "start_ts", getattr(segment, "start_time", 0.0))
                end = getattr(segment, "end_ts", getattr(segment, "end_time", 0.0))
                text = getattr(segment, "text", "")
                segments.append(Namespace(text=text, start=float(start), end=float(end)))

        # Extract final text and language info
        info = Namespace(
            language=getattr(result, "language", requested_language or "en"),
            language_probability=1.0,
            duration=0.0,  # Placeholder
        )
        return segments, info


def _resolve_language_token_exact(language: str, supported_langs: dict) -> Optional[str]:
    candidates = [language, f"<|{language}|>", f"<|{language.lower()}|>"]
    for cand in candidates:
        if cand in supported_langs:
            return cand
    return None


def _resolve_language_token_partial(language: str, supported_langs: dict) -> Optional[str]:
    lang_bare = language.lower().strip("<|>")
    for key in supported_langs.keys():
        if lang_bare in key.lower():
            return key
    return None
