"""Parent-side proxy presenting an out-of-process engine as a normal engine.

``IsolatedEngine`` satisfies :class:`BaseASREngine`, so the scheduler, model pool and
transcription pipeline treat it exactly like an in-process engine while the model
actually lives in a worker owned by :mod:`worker_channel`.

Channels are keyed by *engine type*, not hardware unit: one CUDA worker holds every CUDA
unit's model, one Intel worker holds every Intel unit's. That keeps the resident-model
count identical to the in-process design -- isolation moves the models, it does not
copy them -- while still letting mutually exclusive runtimes (CUDA vs OpenVINO, CUDA
torch vs ROCm torch) coexist in one deployment.
"""

import hashlib
import importlib
import json
import logging
import os
import threading
from collections.abc import Iterator
from itertools import islice
from typing import Any, Optional

from modules.inference.engines import inference_worker, worker_channel, worker_runtime
from modules.inference.engines.base import BaseASREngine, InferenceInfo, SegmentWrapper
from modules.inference.engines.engine_recovery import recovery_for

logger = logging.getLogger(__name__)


def _extend_prefix(previous: bytes, segment: dict) -> bytes:
    """Keep constant-size evidence of all delivered text, times and word details."""
    data = json.dumps(segment, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(previous + data).digest()


def _skip_delivered(stream: Iterator[dict], count: int, expected: bytes) -> None:
    """Consume only the known prefix. Never splice a different decode onto live text."""
    actual = b""
    while count:
        event = next(stream, None)
        if event is None:
            raise RuntimeError("CUDA replay ended before the delivered prefix")
        if event.get("event") == "segment":
            actual = _extend_prefix(actual, event["segment"])
            count -= 1
    if actual != expected:
        raise RuntimeError("CUDA replay differs from the delivered prefix")


#: A finite deadline for one worker call. Without it a call that never returns holds the
#: channel lock forever -- and because a channel is shared by every unit of that engine
#: type, that wedges the OTHER units too, while the scheduler goes on dispatching to them
#: because it sees free hardware and knows nothing about the lock.
#:
#: Observed on the Intel NUC (2026-09-06): INTEL-WHISPER serving a GPU unit and an NPU unit
#: through one channel logged "Blocked on lock for >5.0s during generation" and then nothing
#: for 2h40m, with 2 tasks active and 9 queued behind them at exactly the client's own
#: 15-minute timeout. WorkerChannel's default is 0.0, which it reads as "no deadline", and
#: this call site passed nothing -- whisperx_worker_client had a 1800s deadline all along,
#: which is why the same hang never appeared there.
#:
#: On expiry the channel shuts the worker down and the next call respawns it, so a hung
#: generate() costs one failed request instead of the whole service.
_CALL_TIMEOUT_SEC = float(os.environ.get("ASR_WORKER_CALL_TIMEOUT_SEC", "1800"))

#: Detection answers once per window of at most 30 s, so silence means a hang long before the
#: transcription limit does. With only that limit, one hung window held up a detect-language
#: request, and the unit behind it, for half an hour.
_DETECTION_TIMEOUT_SEC = 600.0
_COMMAND_TIMEOUTS = dict.fromkeys(("detect_language", "detect_language_batch", "detect_language_regions"), _DETECTION_TIMEOUT_SEC)

_CHANNELS: dict[str, worker_channel.WorkerChannel] = {}

# Serialises the cache-miss path. Two units of the same engine type initialising together
# each built a channel, and the loser's was overwritten in the dict while still owning a
# spawned worker process -- orphaned for the life of the service, holding whatever device
# memory its model had loaded. The same race the shared preprocessor pool had.
_CHANNELS_LOCK = threading.Lock()


def channel_for(engine_type: str) -> worker_channel.WorkerChannel:
    """Return (creating on first use) the single channel for ``engine_type``."""
    channel = _CHANNELS.get(engine_type)
    if channel is not None:
        return channel
    with _CHANNELS_LOCK:
        # Re-checked under the lock: another caller may have finished building this key
        # while this one waited, and replacing its entry would strand a live worker.
        channel = _CHANNELS.get(engine_type)
        if channel is None:
            slug = engine_type.lower().replace("-", "_")
            channel = worker_channel.WorkerChannel(
                inference_worker.worker_main,
                name=f"{slug}-worker",
                log_tag=f"{engine_type} worker",
                call_timeout_sec=_CALL_TIMEOUT_SEC,
                command_timeouts=_COMMAND_TIMEOUTS,
            )
            _CHANNELS[engine_type] = channel
    return channel


def active_channels() -> dict[str, worker_channel.WorkerChannel]:
    """Every channel created so far, for lifecycle callers (idle purge, shutdown)."""
    return dict(_CHANNELS)


def shutdown_all() -> None:
    """Terminate every worker, reclaiming all device memory they hold.

    This is the reclamation the in-process path cannot achieve: killing the process
    returns the CUDA/ROCm/OpenVINO context's device memory to the OS outright.
    """
    # Snapshot (tuple) rather than live iteration: another thread may register a channel meanwhile.
    for engine_type, channel in tuple(_CHANNELS.items()):
        logger.info("[Isolated] Shutting down %s worker", engine_type)
        channel.shutdown()


class IsolatedEngine(BaseASREngine):
    """Runs a real engine in a worker process, presenting the in-process interface."""

    #: Marks this class as an out-of-process engine proxy, so a caller can recognise one
    #: without importing it. language_detection_core needs that answer and sits on the
    #: other side of an import cycle; a class attribute crosses it where an import cannot.
    #: Read off the *type*, never the instance -- a MagicMock invents any attribute asked
    #: of an instance and would claim to be a proxy.
    IS_ISOLATED_ENGINE = True
    #: Set once this unit's accelerator failed twice on one request; see :meth:`restart`.
    _on_cpu = False

    def __init__(self, engine_type: str, model_id: str, unit: dict) -> None:
        self.engine_type = engine_type
        self.model_id = model_id
        self.unit = unit
        # Through importlib for the reason _worker_env gives: a module-level import of
        # modules.core here closes an import cycle at load.
        registry = importlib.import_module("modules.core.engine_registry")
        self._channel = channel_for(registry.worker_key(engine_type, unit.get("type", "")))
        self.handle, self._generation = self._first_load()
        #: The device the worker's engine actually settled on. Read once per load rather
        #: than per call: execution_status prefers a loaded engine's own answer over a
        #: prediction, and without this attribute the proxy had none to give -- so with
        #: isolation on, which is the default, the dashboard's ASR chip was always a
        #: configuration guess. That is precisely the case the chip exists to catch: an
        #: NPU engine that fell back to the CPU still read as "NPU, accelerated".
        self.device = self._worker_device()

    def _worker_device(self) -> Optional[str]:
        """Ask the worker what device its engine reports, tolerating a worker that cannot say."""
        try:
            return self._channel.call("engine_device", handle=self.handle)
        except worker_channel.WorkerError as exc:
            # Never fatal: this is reporting metadata, and an engine that loaded fine must
            # not be failed over a status field. execution_status falls back to prediction.
            logger.debug("[Isolated] %s worker could not report its device: %s", self.engine_type, exc)
            return None

    def _worker_env(self) -> dict[str, str]:
        """Environment the worker starts from: vendor isolation plus resolved settings.

        The worker skips hardware detection (WHISPER_WORKER_CONTEXT), so anything the
        parent derived from probing has to be handed over explicitly. COMPUTE_TYPE
        especially: a worker that re-detected as CPU would quietly load a CUDA model as
        int8 instead of the float16 the parent resolved.
        """
        # importlib, not a deferred `from ... import`: the import must stay inside the
        # function to avoid an import cycle at module load, and a function-level import
        # statement needs two inline suppressions (ruff PLC0415, pylint
        # import-outside-toplevel) that this repository bans. A call is not an import
        # statement, so neither linter has anything to say about it.
        config = importlib.import_module("modules.core.config")

        env = dict(worker_runtime.ISOLATION_ENV.get(self.unit.get("type", ""), {}))
        env["WHISPER_WORKER_CONTEXT"] = "1"
        env["ASR_ENGINE"] = self.engine_type
        # The engine is dictated to the worker but the device was not, so the worker
        # re-detected hardware and could disagree with the unit it serves -- emitting
        # "INTEL-WHISPER requested but no Intel GPU/NPU available. Falling back to
        # FASTER-WHISPER" while faithfully running the Intel engine the parent handed it.
        # The device it serves is not a thing for it to work out; it is a given.
        unit_type = self.unit.get("type", "")
        if unit_type:
            env["ASR_DEVICE"] = unit_type
        env["ASR_COMPUTE_TYPE"] = str(getattr(config, "COMPUTE_TYPE", "AUTO"))
        return env

    def _first_load(self) -> tuple[str, int]:
        """Load the model, with the attempts a request gets: a full card must not fail the job.

        Later loads happen inside a request, whose own attempts cover them.
        """
        self._generation = -1  # no worker of ours to replace yet
        recover = recovery_for(self)
        while True:
            try:
                return self._load()
            except worker_channel.WorkerError as exc:
                if not recover(exc):
                    raise

    def _load(self) -> tuple[str, int]:
        return self._channel.call_with_generation(
            "load_model",
            engine_type=self.engine_type,
            model_id=self.model_id,
            unit={**self.unit, "asr_device": "CPU"} if self._on_cpu else self.unit,
            env=self._worker_env(),
        )

    def can_move_to_cpu(self) -> bool:
        """Whether the engine can run the same weights on the CPU and is not doing so already."""
        movable = self.engine_type == "INTEL-WHISPER" or (self.engine_type, self.unit.get("type")) == ("FASTER-WHISPER", "CUDA")
        return movable and not self._on_cpu

    def restart(self, *, failed: Optional[int] = None, on_cpu: bool = False) -> None:
        """Replace the worker this engine last used; the next request loads the model again.

        ``failed`` names the worker that broke when that is known. It is a newer one than this
        engine last used when the replacement itself broke while loading the model.

        ``on_cpu`` keeps the unit but runs the model on the CPU, until the pool next unloads it:
        long enough for the jobs already waiting, short enough that a recovered device returns.
        """
        self._channel.recycle(self._generation if failed is None else failed)
        self._on_cpu = self._on_cpu or on_cpu

    def _ensure_loaded(self) -> None:
        """Reload if the worker restarted since this engine's model was loaded.

        A crash and respawn leaves the handle pointing at a pool that no longer exists;
        reloading transparently is what turns a worker death into a slow request rather
        than a failed one.
        """
        if self._generation == self._channel.generation():
            return
        logger.info("[Isolated] %s worker restarted; reloading model for %s", self.engine_type, self.unit["id"])
        self.handle, self._generation = self._load()
        # Refreshed on reload: a respawned worker may settle on a different device -- an NPU
        # that failed warmup last time can succeed now, or the reverse -- and a stale value
        # would report the previous worker's answer as this one's.
        self.device = self._worker_device()

    def transcribe(
        self,
        audio_path: str,
        *,
        language: Optional[str] = None,
        task: str = "transcribe",
        initial_prompt: Optional[str] = None,
        vad_filter: bool = True,
        word_timestamps: bool = False,
        **kwargs: Any,
    ) -> tuple[Iterator[SegmentWrapper], InferenceInfo]:
        """Start a streaming transcription and return ``(segments, info)``.

        ``info`` arrives as the stream's first event, so the caller gets it before
        consuming segments -- matching the in-process contract. The returned generator
        owns the worker for its lifetime; abandoning it early (which cooperative
        preemption does routinely) cancels the worker-side decode.
        """
        self._ensure_loaded()
        params = {
            "language": language,
            "task": task,
            "initial_prompt": initial_prompt,
            "vad_filter": vad_filter,
            "word_timestamps": word_timestamps,
            **kwargs,
        }
        stream = self._transcription_events(audio_path, params)

        info = self._read_leading_info(stream)
        return self._iter_segments(stream, info), info

    def _transcription_events(self, audio_path: str, params: dict[str, Any]) -> Iterator[dict]:
        """Replay a native CUDA abort once, only while no output would be duplicated."""
        retryable = (self.engine_type, self.unit.get("type")) == ("FASTER-WHISPER", "CUDA")
        count, prefix = 0, b""
        stream = self._channel.stream("transcribe", handle=self.handle, audio_path=audio_path, params=params)
        if not retryable:
            yield from stream
            return
        try:
            for event in stream:
                if event.get("event") == "segment":
                    prefix = _extend_prefix(prefix, event["segment"])
                    count += 1
                yield event
            return
        except worker_channel.WorkerAborted:
            logger.exception("[Isolated] CUDA transcription aborted after %d segments, retrying once", count)
        finally:
            stream.close()

        # Release the channel lock before checking generation. A second info event
        # updates the original InferenceInfo in place, just like language settlement.
        self._ensure_loaded()
        replay = self._channel.stream("transcribe", handle=self.handle, audio_path=audio_path, params=params)
        try:
            _skip_delivered(replay, count, prefix)
            yield from replay
        finally:
            replay.close()

    def _read_leading_info(self, stream: Iterator[dict]) -> InferenceInfo:
        for event in stream:
            if event.get("event") == "info":
                return _info_from_dict(event["info"])
            break
        stream.close()
        raise worker_channel.WorkerError(f"{self.engine_type} worker sent no info event")

    def _iter_segments(self, stream: Iterator[dict], info: Optional[InferenceInfo] = None) -> Iterator[SegmentWrapper]:
        # try/finally, because callers routinely stop early: a cancelled task, an HTTP client
        # that disconnects, or any exception mid-transcription abandons this generator. Without
        # the finally the stream was never closed on those paths, so the worker kept producing
        # segments into a pipe nobody would read and the channel lock stayed held until the
        # call deadline expired.
        try:
            for event in stream:
                if event.get("event") == "segment":
                    yield _segment_from_dict(event["segment"])
                elif event.get("event") == "info" and info is not None:
                    # The worker settled the language mid-stream: update the caller's info in
                    # place, as an in-process engine's own info object would be.
                    settled = _info_from_dict(event["info"])
                    info.language, info.language_probability = settled.language, settled.language_probability
        finally:
            stream.close()

    def detect_language(self, audio: Any) -> tuple[str, float, list[tuple[str, float]]]:
        """Detect language for an audio *path*.

        Only paths are accepted: sending decoded samples would copy the audio across the
        pipe, and the pipeline's batch detection already runs entirely worker-side.
        """
        if not isinstance(audio, str):
            raise TypeError("IsolatedEngine.detect_language requires an audio path, not decoded samples")
        recover = recovery_for(self)
        while True:
            try:
                self._ensure_loaded()
                result = self._channel.call("detect_language", handle=self.handle, audio_path=audio)
                break
            except worker_channel.WorkerError as exc:
                if not recover(exc):
                    raise
        return result["language"], result["probability"], result["all_probs"]

    def detect_language_batch(self, audio_path: str, segment_count: int) -> Iterator[dict[str, Any]]:
        """Stream per-window detection results, decoded entirely inside the worker."""
        yield from self._detections("detect_language_batch", audio_path=audio_path, segment_count=segment_count)

    def detect_language_regions(self, audio_path: str, regions: list) -> Iterator[dict[str, Any]]:
        """Stream one detection result per caller-supplied speech region."""
        yield from self._detections("detect_language_regions", audio_path=audio_path, regions=regions)

    def _detections(self, cmd: str, **args: Any) -> Iterator[dict[str, Any]]:
        """Stream ``cmd``'s results, starting over on a fresh worker when this one fails.

        Results come in a fixed order, so the ones already delivered are skipped by count.
        """
        recover = recovery_for(self)
        delivered = 0
        while True:
            try:
                for event in islice(self._detection_events(cmd, args), delivered, None):
                    delivered += 1
                    yield event
                return
            except worker_channel.WorkerError as exc:
                if not recover(exc):
                    raise

    def _detection_events(self, cmd: str, args: dict[str, Any]) -> Iterator[dict[str, Any]]:
        self._ensure_loaded()
        # Held and closed explicitly, exactly as _iter_segments does and for the same reason:
        # language detection is abandoned routinely (a cancelled task, a disconnected client),
        # and without the close the worker kept decoding windows into a pipe nobody would read
        # while the channel lock stayed held until the call deadline expired.
        stream = self._channel.stream(cmd, handle=self.handle, **args)
        try:
            for event in stream:
                if event.get("event") == "detection":
                    yield event
        finally:
            stream.close()

    def release_region_audio(self, audio_path: str) -> None:
        """Let the worker drop the samples it decoded for ``audio_path``'s region detection.

        Once per file, after its last chunk of regions: the samples are kept across chunks
        (and across a pause between them) on purpose, and released here so they do not
        outlive the request. By path, because the worker serves every unit of this engine
        type and another unit's file may be mid-detection. A dead worker has nothing left
        to release.
        """
        try:
            self._channel.call("release_region_audio", audio_path=audio_path)
        except worker_channel.WorkerError as exc:
            logger.info("[Isolated] Region audio release skipped for %s: %s", self.unit["id"], exc)

    def cancel(self) -> None:
        """Ask the worker to stop the in-flight stream (cooperative preemption)."""
        self._channel.cancel_in_stream()

    def unload(self) -> None:
        """Drop this unit's model in the worker, leaving the process up for other units."""
        self._on_cpu = False  # the next load tries the accelerator again
        try:
            self._channel.call("unload_model", handle=self.handle)
        except worker_channel.WorkerError as exc:
            # A dead worker has already released everything this call would have freed.
            logger.info("[Isolated] Unload skipped for %s: %s", self.unit["id"], exc)


def _info_from_dict(payload: dict[str, Any]) -> InferenceInfo:
    probs = payload.get("all_language_probs")
    return InferenceInfo(
        language=payload.get("language", "en"),
        language_probability=payload.get("language_probability", 0.0),
        duration=payload.get("duration", 0.0),
        all_language_probs=[tuple(item) for item in probs] if probs else None,
    )


def _segment_from_dict(payload: dict[str, Any]) -> SegmentWrapper:
    return SegmentWrapper(
        start=payload.get("start", 0.0),
        end=payload.get("end", 0.0),
        text=payload.get("text", ""),
        words=payload.get("words"),
        more_ready=payload.get("more_ready"),
    )
