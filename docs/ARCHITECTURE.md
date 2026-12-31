# Technical Architecture

Whisper Pro ASR implements a **Heterogeneous Model Pool** architecture designed to extract maximum performance from modern hybrid silicon (Intel Meteor Lake, NVIDIA RTX, AMD Radeon), with integrated speaker diarization and configurable model lifecycle management.

## Concurrency Priority Policy

The architecture is concurrency-first: deadlock/livelock safety and bounded progress are treated as hard requirements.

- Throughput optimizations cannot weaken lock-safety or liveness guarantees.
- Priority/preemption pathways use indefinite waiting semantics under saturation; queued work must wait instead of failing on scheduler timeout.
- Scheduler changes must preserve documented lock-order constraints and be validated with liveness regression tests.

## 🧬 Module Ecosystem

Native diagnostics classify worker output before offering it to a shared local writer.
The writer accepts up to 32 blocks of 8 KiB. When stderr stalls, further local output can
be dropped while each worker reader continues draining and can release its socket.
The reporting hook strips paths from structured frames and retains module, function and
line information. Server-side conversion setup failures preserve their cause for HTTP 500
handling. Other standardization exceptions retain their traceback in the application
log before conversion returns no result. A missing client input still follows the source lookup path.

The ASR completion field `queue_sec` measures time from registration to the most recent
hardware acquisition. It can include preprocessing and an earlier detection pass. Pauses
after acquisition are excluded, so this value alone cannot diagnose scheduler contention.

When opening CT2 metadata fails with an I/O error, provisioning preserves the cached
weights and reports the failure. Malformed JSON still triggers integrity repair.
If a provisioned custom export passes JSON checks but the decoder rejects it, the
loader tries the original repository once without purging either copy. This covers
tokenizer errors that report a line and column without a specific exception type.

For Intel vocal separation, a CPU-only device list and unavailable enumeration have
different meanings. A confirmed CPU-only list routes the current request through CPU
isolation without disabling the GPU or NPU for the process. Empty enumeration leaves
the explicit accelerator probe available. An actual session failure still uses the
provider fallback and circuit breaker. CPU-only separators log CPU at initialization,
start and completion even when the transcription task owns a GPU unit.

Direction tests wait for a measurable wave and finish pending status requests before teardown.
Dashboard task and resource bars use the document direction. Logical CSS edges position
the fill and end marker, and RTL reverses the wave animation and visual gap. Percentage
labels isolate their digits from surrounding bidirectional text. The Playwright dashboard
fixture loads the same shared, page and M3 styles as the server.

The provisioner and Faster-Whisper engine share a size-specific cache for the ten Systran
80-bin exports and their short names. These exports use the default feature extractor
when `preprocessor_config.json` is absent. Validation requires weights, tokenizer, config
and a nonempty text vocabulary. Large-v3 and unknown exports keep strict metadata checks.
Other repository IDs use a hashed directory suffix so an alternate model cannot replace
the default weights. A load failure in a validated, provisioned directory leaves unrelated
Hub snapshots untouched.

### Core Runtime Modules (`modules/core/`)

All core runtime modules are consolidated under `modules/core/` for improved organization and import clarity:

| Component | Responsibility |
| :--- | :--- |
| `modules/core/bootstrap.py` | Hardware path patching and library redirection. Ensures correct hardware-optimized libraries are injected into `sys.path` before any AI modules are imported. |
| `modules/core/config.py` | Centralized hardware detection (CUDA/NPU/iGPU), unit pool initialization, and feature flags (`DIARIZATION_HF_TOKEN`, `MODEL_IDLE_TIMEOUT`, `INITIAL_PROMPT`). |
| `modules/core/logging_setup.py` | Orchestrates hardware banners and thread-local context filtering. |
| `modules/core/betterstack_logs.py` | Ships redacted logs when configured. The SDK excludes the structured analytics logger to prevent duplicate events and breadcrumbs. |
| `modules/monitoring/error_reporting.py` | Routes informational analytics (`app.started`, `task.completed`, `task.preempted`) only to configured Logs. Catalogued warnings and errors also reach Errors. A failed Errors submission does not block the Logs attempt. |
| `modules/core/constants.py` | Static constants such as `HALLUCINATION_PHRASES` used across the codebase. |
| `modules/core/utils.py` | Managed FFmpeg normalization, **16kHz WAV Standardization**, subtitle generation with `wrap_text()` layout control, speaker label formatting, and cross-platform utilities. |
| `modules/core/subtitles.py` | Subtitle format generation (SRT, VTT, TSV, TXT) with text wrapping, speaker labels, and layout customization. |

### Application Modules

| Component | Responsibility |
| :--- | :--- |
| `modules/inference/` | Inference stack grouped by concern: `runtime/` (`model_manager`, `concurrency`, segment consumption), `scheduler/` (nesting-safe locking via non-locking "_direct" sub-stage entry points, state/order/task helpers), `pipeline/` (`preprocessing/` package with orchestrator in `__init__.py` plus `helpers.py`, `provider.py`, `execution.py`, alongside `vad`, `language_detection`, `diarization`, `post_processing`), and `engines/` (`base`, `engine_factory`, `faster_whisper_engine`, `openai_whisper_engine`, `whisperx_engine`, `intel_engine` with `intel_words` and `intel_cpu_fallback`, and the `nemo_*` modules behind `PARAKEET`/`CANARY`). |
| `modules/api/` | FastAPI application layer grouped by concern: `routes/` (`asr`, `detect`, `system`) and `support/` (`request_utils`, `upload_extraction`, `local_path`, `security`) for shared request/materialization/path-approval/security logic. |
| `modules/monitoring/` | `dashboard` & `dashboard_ui` (Material Design UI renderer loading manifest-ordered modules from `templates/dashboard_js_files.txt`), `analytics_ui` (analytics dashboard loaded from `templates/analytics_js_files.txt`), `telemetry` & `telemetry_manager` (persistent telemetry history), `history_manager` (task history with dual-tier storage), and `metrics_discovery` (hardware metrics). |

### 🧩 Hardware Compatibility Matrix

| Pipeline Stage | CPU (Generic) | NVIDIA (CUDA) | AMD (ROCm/DirectML) | Intel iGPU / Arc | Intel NPU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Media Standardization** | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Vocal Isolation (UVR)** | ✅ | ✅ | ❔ (ONNX ROCm on native Linux `/dev/kfd`; DirectML on Windows host only — not inside Linux Docker/WSL2) | ✅ (OpenVINO) | ✅ (OpenVINO) |
| **VAD Verification** | ✅ | ✅ | ❔ | ✅ | ✅ |
| **Whisper ASR Inference** | ✅ | ✅ | ⚠️ (CPU Fallback) | ✅ *with `ASR_ENGINE=INTEL-WHISPER`; otherwise CPU* | ⚠️ (CPU Fallback) |
| **Speaker Diarization** | ✅ | ✅ | ❔ | ✅ | ✅ |

✅ measured on real hardware &nbsp;·&nbsp; ⚠️ works, but on CPU &nbsp;·&nbsp; ❔ **implemented, never exercised on supported AMD silicon**

The AMD column records what is implemented, not what has been measured -- see the AMD note
in `README.md` and the architecture table in `docs/SETUP.md`, which must stay in step.

---

## 🏎 Processing Pipelines

When the server opens a media file itself (`local_path`, `video_file`), it adds silence for audio that
starts later than the file does. The delay is the first audio packet's time minus the container's start
time, because the clock of a `.ts` file or a TV recording can start anywhere. Audio before the start is
left to ffmpeg, which has already dealt with it.

Multipart uploads retry a failed asynchronous copy once when the source can be rewound.
Terminal storage errors reach the HTTP 500 handler with their original cause. Empty input
remains a client error. On cancellation, the open or close completion callback removes
the partial file after the worker finishes, without retrying the upload.

### Transcription Flow (/asr)

The isolated Faster-Whisper CUDA proxy retries a receive-side SIGABRT once per decode.
It closes the failed stream before checking the channel generation and reloading the model.
Before any output, retry metadata updates the original language information. After output, the proxy
consumes the previously delivered segments without emitting them again. It compares a rolling SHA-256
digest of their text, timestamps and word details before forwarding new segments. Truncated or changed
prefixes fail the request, as does a second abort. The proxy retains only the digest and segment count.
Timeouts, shutdowns and worker-reported errors do not trigger this retry.

On POSIX, a dedicated reader drains Faster-Whisper stderr independently of the RPC lock.
The worker uses a nonblocking descriptor and teardown waits at most 250 ms for the reader.
Only fixed failure categories can enter the parent exception. The original text stays local.
Inference and preprocessing workers attach handled failures to existing replies, one per stage.
The parent releases the channel lock before reporting them. A worker that dies before replying can lose these diagnostics.

```mermaid
graph TD
    EP["Endpoint Surface: /asr or /v1/audio/..."] --> A["Source Media"]
    A --> STD["Standardization: 16kHz WAV"]
    STD -->|Check| L{"Lang Given?"}
    L -->|No| LD["Optimized Language ID"]
    L -->|Yes| PRE["Preprocessing (UVR)"]
    LD --> PRE
    
    subgraph CORE ["Heterogeneous Engine Pool"]
    PRE -->|16kHz Stereo| C{"Isolation?"}
    C -->|Enabled| D["UVR Separation (Direct, No Re-Lock)"]
    C -->|Disabled| E["Standard Signal"]
    
    D --> VAD{"Single-Pass VAD"}
    VAD -->|Isolated Silent| E
    VAD -->|Isolated Speech| F["Processing Signal"]
    E --> F
    
    F --> G["Faster-Whisper Inference"]
    G -->|Heterogeneous Parallel| H{"Unit Pool"}
    H -->|NVIDIA| I["CUDA Acceleration"]
    H -->|AMD| AMD["ONNX ROCm/DirectML (UVR) + CPU ASR"]
    H -->|Intel| J["OpenVINO/CPU Pipeline"]
    I --> K["Segment Assembly"]
    AMD --> K
    J --> K
    end

    K --> DIAR{"Diarize?"}
    DIAR -->|No| FMT["Format Output"]
    DIAR -->|Yes| ALIGN["WhisperX Alignment"]
    ALIGN --> SPEAK["Speaker Diarization (PyAnnote)"]
    SPEAK --> ASSIGN["Speaker Assignment"]
    ASSIGN --> FMT
    FMT --> OUT["SRT / VTT / JSON / TXT / TSV"]
```

**Post-processing filters** (`modules/inference/pipeline/post_processing.py`) run on the assembled segments before any output is formatted. They drop low-confidence segments (below `HALLUCINATION_SILENCE_THRESHOLD`), segments containing a `HALLUCINATION_PHRASES` entry, and identical back-to-back segments past `HALLUCINATION_REPETITION_THRESHOLD`. A segment a filter empties, or one with punctuation only (".", "...": no letter, digit or music note), is removed from the result, not kept as an empty cue. The SRT, VTT and TXT writers apply the same rule, a segment's own `text` (word lists alone do not count), so no cue ever has a time and nothing to show. When a result has a `segments` list and none has text, SRT and VTT write their `[No dialogue detected]` placeholder and TXT is empty. The top-level `text` is used only when there is no `segments` list, because by the time a route renders the result, the pipeline has already stored the rendered SRT there.

### Speaker Diarization Pipeline

```mermaid
graph LR
    SEG["Raw Segments"] --> ALIGN["whisperx.align() (in worker process)"]
    ALIGN --> DIAR["DiarizationPipeline (DIARIZATION_HF_TOKEN)"]
    DIAR --> ASSIGN["assign_word_speakers()"]
    ASSIGN --> LABELED["Speaker-Labeled Segments"]
    
    subgraph CACHE ["Model Cache Pools"]
    AP["ALIGN_POOL (per unit)"]
    DP["DIARIZE_POOL (per unit)"]
    end
```

**WhisperX Process Isolation & Packaging**: `whisperx` is not imported in the main service process. WhisperX 3.8.6 hard-pins a torch/torchaudio/torchvision/huggingface-hub stack that is incompatible with the versions the rest of the application uses, and that stack cannot be safely reloaded inside one live interpreter. `whisperx_engine.py` instead calls `whisperx_worker_client.call(...)` / `call_with_generation(...)`, which lazily spawns and owns a dedicated child process (`whisperx_worker.py`, launched via `multiprocessing.get_context("spawn")` against the isolated install at `WHISPERX_LIB_PATH`). Spawn re-imports app `__main__` as `__mp_main__`; `whisper_pro_asr.py` skips FastAPI/torch construction on that path, and `modules` / `modules.inference.engines` package inits stay lazy so importing `whisperx_worker` does not pull the main stack before `_activate_isolated_lib_path()` runs. `diarization.py` talks to alignment/diarization models through this client using opaque handles instead of live Python objects. `ALIGN_POOL`/`DIARIZE_POOL` still track per-unit handles in the main process; the underlying models live in the worker. Load paths that cache handles use `call_with_generation(...)`, which returns `(result, generation)` under the same `_LOCK` so the stamped generation cannot race a mid-load worker respawn. Parent-side access remains serialized under one shared `_LOCK` (a deliberate single-worker design for this isolation layer; concurrent WhisperX across distinct scheduler hardware units is not multiplexed yet). Callers that block beyond `WHISPERX_WORKER_LOCK_WARN_SEC` (default 5s) emit an operational warning identifying the waiting operation (`call`/`generation`/`shutdown`) without changing lock semantics. RPC calls carry a finite deadline of 1800 seconds (`WHISPERX_WORKER_CALL_TIMEOUT_SEC`, default `1800`); set `0` to disable it. The isolated install is pinned with hashes via `requirements/whisperx.lock.txt` (`pip install --require-hashes`), and ships in the `full` and `nvidia-whisperx` targets (`full` is ~29.8 GB uncompressed); every other target (`cpu`, `intel`, `intel-xpu`, `nvidia`, `nvidia-intel`, `amd`, `amd-rocm-torch`) omits this layer entirely. The lock pins a CPU torch, but that copy is **deleted** from the isolated directory at build time so the import falls through to the CUDA torch stack the image already carries via `deps-cuda`/`sys-full` -- WhisperX therefore runs on the GPU, and the ~1.2 GB duplicate does not ship. What stays segregated is the older `transformers`/`huggingface-hub` pair, which is the actual reason for the separate directory. If diarization is invoked on a non-`full` image or when `WHISPERX_LIB_PATH` is absent, `run_diarization()` cleanly falls back to unlabeled segments with an operational notice without raising an exception. Releasing GPU/VRAM for these models (`unload_models()` / idle cleanup) shuts down and respawns the worker rather than just dropping references. A `WhisperXWorkerError` from the client falls back to unlabeled segments rather than failing the whole transcription.

The `full` image size cited for disk planning is ~29.8 GB uncompressed on disk, measured locally with `docker images`; registry transfer sizes may be lower because layers are compressed. On an RPC timeout the worker is shut down, and the next alignment or diarization request respawns it.

### NVIDIA NeMo Engines (PARAKEET / CANARY)

`NemoOnnxEngine` is one engine object per hardware unit, so the scheduler, `MODEL_POOL` and the decode pipeline are unchanged. It holds two models in the same isolated worker:

- the NeMo model, loaded by onnx-asr from `<OV_CACHE_DIR>/nemo/<model>` -- weights the provisioner downloads at the revision pinned in `nemo_catalog`, so onnx-asr only ever loads offline -- on the ONNX Runtime build bootstrap activated for that worker (CUDA EP, OpenVINO EP for an Intel GPU, CPU EP otherwise);
- a Whisper **companion**, a `FasterWhisperEngine` on `ASR_MODEL`, built by the same factory path as `FASTER-WHISPER` (on the unit, or on the CPU with `NEMO_COMPANION_DEVICE=CPU`).

`detect_language()` always goes to the companion, so every detection path behaves as on `FASTER-WHISPER`. `transcribe()` is routed per call by `nemo_routing`: a language outside the model's set, no language at all, or a translation Parakeet cannot do goes to the companion with its arguments untouched; anything else is decoded by the NeMo model. Because `run_decoding` already issues one call per language run with `language=` forced, a code-switched file is split between the two models run by run. The NeMo path honours `clip_timestamps` (so decoding by speech region and `resumable_decode`'s pause/resume work unchanged), splits anything over `NEMO_MAX_CHUNK_SEC` at its quietest frame, and yields segments lazily a batch at a time. A batch that exhausts device memory is retried chunk by chunk on the same device; any other accelerator failure moves the engine to the CPU, which it then reports.

NeMo workers are keyed per ONNX Runtime family (`PARAKEET-CUDA`, `PARAKEET-INTEL`, `PARAKEET-CPU`, `engine_registry.worker_key`) rather than per engine: a process can import only one vendor's ONNX Runtime, and units load lazily, so a shared worker would let whichever unit arrived first choose the runtime for all of them. The scheduler's `unit_choice` prefers the fastest idle drivable unit (`AUTO_DEVICE_PRIORITY`), so on a CUDA + Intel host idle work lands on the card rather than rotating onto the iGPU.

### Priority Detection Flow (/detect-language)

```mermaid
graph TD
    START["Detection Request: /detect-language or /detectlang"] --> SAMPLING["Strategic Sampling: 1-15 Zones"]
    SAMPLING --> MONTAGE["Batch Montage: FFmpeg Concat (16kHz Stereo)"]
    
    subgraph BATCH ["Consolidated Batch Pipeline"]
    MONTAGE --> ISOLATE["UVR Isolation (Single Pass - Direct, No Re-Lock)"]
    ISOLATE --> VAD["Global VAD Scan (One Pass)"]
    VAD --> BATCH_INF["Batch Inference Session"]
    
    subgraph LOOP ["In-Memory Slicing"]
    BATCH_INF --> SLICE["NumPy 30s Slice"]
    SLICE --> SPEECH{"Has Speech?"}
    SPEECH -->|Yes| ID["Whisper Identification (No VAD)"]
    SPEECH -->|No| NEXT["Next Slice"]
    ID --> NEXT
    end
    
    NEXT -->|All Done| VOTE["Squared Weighting Vote"]
    VOTE --> RETURN
    end
```

---

## 🔒 Granular Resource Orchestration

### 1. Nesting-Safe Hardware Locks

The system avoids re-locking during nested sub-stages structurally rather than through a reentrant lock: a high-level task (like a full transcription request) claims a hardware unit once via `model_lock_ctx()` (gated by a single global `threading.Semaphore(accel_limit)` that bounds total concurrent hardware claims; which *specific* unit is assigned comes from `STATE.hw_pool`, a separate FIFO queue of hardware-unit entries), and internal sub-stages call dedicated non-locking "_direct" entry points (e.g. `run_vocal_isolation_direct`, `run_batch_language_detection_direct`, `run_language_detection_core`) that skip acquisition entirely, so the already-claimed unit is shared across:

1. **Vocal Isolation (UVR)**
2. **Language Identification (Whisper)**
3. **ASR Transcription (Whisper)**
4. **Speaker Diarization (WhisperX)**

This prevents deadlocks where a task might release a unit between stages and be unable to reclaim it due to high queue volume, without requiring the lock itself to support reentry.

### 2. Deadlock-Free Priority Resumption

The system utilizes a **Cooperative Yielding** pattern combined with an automated `release_priority` cleanup. High-priority tasks (like `/detect-language`) can signal active transcriptions to pause. Priority tasks are not globally serialized and may run in parallel across multiple available/borrowed units, while same-priority FIFO ordering is preserved at acquisition boundaries. Once a priority task completes, the context manager automatically triggers unit-scoped resumption signaling, ensuring paused tasks continue exactly where they left off.

Intel-Whisper preserves whole-file decoding and the original VAD settings when a single language group matches the file language or has no label. Decoding adjacent sentences independently can lose context across a pause. A group in a different language still gets its own clips and excludes the file-language prompt. Multiple groups use separate calls.

Intel-Whisper accepts ordered, disjoint pairs of `clip_timestamps` in seconds. Each clip belongs to the language group being decoded. The engine splits long clips internally, skips the gaps between clips, and keeps segment and word times relative to the original file. The pipeline has already selected speech regions, so the engine skips its own VAD pass for this path.

Intel splits explicit clips at sample boundaries using the configured positive chunk duration. Whole-file splitting still prefers silence and advances to the target if the chosen gap would repeat an earlier boundary. OpenVINO segments with an open end retain that marker during word attachment and close at the source chunk end before delivery.

A paused decode resumes from the end of its last kept segment (`resumable_decode`). INTEL-WHISPER, PARAKEET, CANARY, OPENAI-WHISPER and WHISPERX produce many segments per decode; a pause keeps all of them (`more_ready`, `engines.base.decoded_together`) and is taken before the next decode. Requests that began with clips continue with the remaining clips. For whole-file calls, FASTER-WHISPER, PARAKEET and CANARY resume with clips. INTEL-WHISPER, OPENAI-WHISPER and WHISPERX resume from a physical audio slice (`resume_tail`), preserving the original VAD setting and language. The initial clip decision uses `ASR_ENGINE`, while the whole-file resume decision uses the engine serving the unit under `HYBRID_ENGINES`. See docs/CONCURRENCY.md.

A worker failure takes the same road (`engine_recovery`). When an engine worker is killed, reports
nothing until its deadline, finds its graphics card full (`CUDA failed with error out of memory`,
also while loading the model), or loses its Intel GPU context (`CL_OUT_OF_RESOURCES`), the segments
already delivered are kept, the worker is replaced and only the rest is decoded. There is one such
retry per decode. INTEL-WHISPER, or FASTER-WHISPER on an NVIDIA card, that fails again then finishes on the CPU, and stays there until
its model is next unloaded; `/status` shows the real device. A request the engine rejects is not
retried. Language detection recovers the same way, and each window may take at most 10 minutes
(or `ASR_WORKER_CALL_TIMEOUT_SEC`, if that is lower). Vocal separation replaces its worker after a
GPU fault too, and uses the CPU if the fresh one fails.

- **Standard Task Yielding**: Standard tasks yield resource acquisition and loop-sleep instead of blocking on the model lock semaphore whenever priority tasks are present in the registry, preventing priority starvation.
- **Priority Preemption Bypass**: Running priority tasks ignore preemption requests, preventing them from pausing themselves if multiple priority tasks are queued.
- **Preemption Visibility**: Preempted tasks temporarily transition to `"queued"` status with a `"Paused for Priority Task"` stage, ensuring they display in the dashboard queue.
- **Unit-Scoped Gating Only**: Pause/resume gates that affect execution are limited to per-hardware-unit sync entries in `STATE.unit_sync[unit_id]`. Shared scheduler events are compatibility mirrors only and are not used as execution gates.
- **Arrival-Aware FIFO Acquisition**: The scheduler records a `task_arrival_order` timestamp for each task and uses `has_earlier_task()` to enforce FIFO only among tasks of the same priority tier at hardware-acquisition time.
- **Waiting-Only Blocking Rule**: Same-tier FIFO blocking applies only while earlier tasks are still waiting for hardware (`initializing`/`queued` without `unit_id`), avoiding starvation when earlier tasks are already actively executing on another accelerator.
- **Centralized Storage Hygiene**: Implements a request-scoped `tracked_files` registry. Every transient file (uploaded media, standardized WAVs, HQ prepared files, and isolated stems) is registered upon creation; AnyIO worker-thread context copies share that registry with the route. A mandatory `cleanup_files()` call in the request's `finally` block ensures a **100% deletion rate**, eliminating storage leaks even after fatal errors.

### 3. Model Lifecycle & Idle Timeout

The system supports two model lifecycle strategies, configured via environment variables:

| Strategy | Config | Behavior |
| :--- | :--- | :--- |
| **Aggressive Offload** | `AGGRESSIVE_OFFLOAD=false` | Models are unloaded from memory immediately when active sessions drop to zero. |
| **Idle Timeout** | `MODEL_IDLE_TIMEOUT=300` (default) | A deferred `threading.Timer` is started after the last task completes. Models are only purged after the configured idle period (in seconds) elapses with zero active sessions. New incoming tasks cancel the pending timer, keeping models warm for bursty workloads. |

When `MODEL_IDLE_TIMEOUT > 0` (or defaults to `300`), it takes precedence over `AGGRESSIVE_OFFLOAD`. The timer is started lazily on the first session decrement that brings the active count to zero. If a new task arrives while the cleanup routine is actively executing, the system allows the cleanup to complete and re-initializes models on demand.

```mermaid
graph TD
    DEC["Session Decrement"] --> CHK{"Active == 0?"}
    CHK -->|No| DONE["Continue"]
    CHK -->|Yes| TIMEOUT{"IDLE_TIMEOUT > 0?"}
    TIMEOUT -->|Yes| CANCEL["Cancel Existing Timer (if any)"]
    CANCEL --> START["Start Deferred Timer"]
    TIMEOUT -->|No| AGG{"AGGRESSIVE_OFFLOAD?"}
    AGG -->|Yes| UNLOAD["unload_models()"]
    AGG -->|No| DONE
    START --> WAIT["Wait (IDLE_TIMEOUT seconds)"]
    WAIT -->|Timer Fires| LOCKCHK{"Active still == 0?"}
    LOCKCHK -->|Yes| UNLOAD
    LOCKCHK -->|No| DONE
    WAIT -->|New Task Arrives| CANCEL2["Timer Cancelled"]
    CANCEL2 --> DONE
```

### 4. Real-time Observability Engine

The system features a thread-aware logging and telemetry engine designed for industrial reliability:

- **Hardened Diagnostic Logging**: Implements a persistent, idempotent logging architecture. The `whisper_pro.log` stream is guaranteed across application lifecycles via a hardened initialization sequence that survives global resets.
- **Thread-Isolated Buffers**: Utilizing a custom `TaskLogFilter`, logs are redirected to a thread-local buffer (`TASK_LOGS`) in real-time. This allows the dashboard to display execution logs specific to an active task without inter-thread noise.
- **Real-Time Synchronization**: The log download endpoint features a mandatory flush-to-disk sequence and zero-caching headers, ensuring diagnostics are always current.
- **Telemetry Downsampling**: A dual-layer downsampling strategy caps telemetry data at 300 points for dashboard chart rendering. Server-side downsampling in `telemetry.py` reduces payloads before transmission, while client-side downsampling in `dashboard_ui.py` provides an additional safety net for chart performance.
- **Hardware Utilization Probes**: `metrics_discovery.py` assembles per-unit utilization for CUDA, Intel GPU, and Intel NPU. CUDA uses `nvidia-smi` as the primary source and falls back to activity inference when direct telemetry is unavailable. Intel GPU and NPU probe in strict order: native Linux device counters, then Windows performance counters, and only then task/activity inference. The dashboard consumes the resulting `telemetry.hardware_util` map keyed by unit id, with legacy fields kept only for compatibility.
- **Engine Precision in `/status`**: `engines.whisper.compute_type` reports the precision of the weights the configured engine runs (`modules/core/model_precision.py`). For INTEL-WHISPER it is read from the element types of the decoder IR's constant (weight) layers, once per file version (a failed read is retried on the next poll): `int4` or `int8` when any integer weight type is present, else `fp16`/`bf16`/`fp32`. Before the IR exists it is taken from the model name, and the default cache directory answers with the provisioned export (`OpenVINO/whisper-large-v3-fp16-ov`, so `fp16`); only the directory's own name counts, and a custom directory with no hint reports `unverified`. Parakeet and Canary report the onnx-asr export each of their units loads (`int8` or `fp32`; `int8/fp32` when a pool runs both, such as NPU and CUDA under `NEMO_QUANTIZATION=AUTO`). The CTranslate2 engines report `COMPUTE_TYPE` as each assigned unit runs it: CUDA keeps the configured type, and CPU, Intel GPU, and NPU units report the `int8` fallback. A mixed pool lists both values. After load, only units running that engine are counted, so a WhisperX worker that selected the CPU reports `int8`. Before WhisperX loads, `/status` reports `unverified` because the worker has not yet chosen its device. The loaded-device pool is read once for that check and for the precision conversion, so a worker unload between the two cannot fall back to the configured CUDA unit and invent `float16`. openai-whisper reports `fp16`, or `fp32` where torch put it on the CPU, from the device each loaded engine reports (an Intel GPU whose image has no XPU torch reads `fp32`); before it loads, `fp32` on CPU or NPU, `fp16` on CUDA, and `unverified` on an Intel or AMD GPU, without importing torch in the status process. `compute_type` describes the primary engine; `precision_by_engine` lists every engine in use, which on a hybrid host includes the OpenVINO unit. Before this, every engine showed `COMPUTE_TYPE`, so an Intel GPU running the fp16 export reported `int8`.
- **Service Analytics**: The `/analytics` endpoint and dedicated analytics UI (`analytics_ui.py`) provide cumulative and daily breakdowns of task counts, durations, and usage patterns separated by HTTP endpoint surface (`/asr`, `/detect-language`/`/detectlang`, and `/v1/audio/...`) from persistent task history. The analytics dashboard composes modular HTML/CSS plus foldered JS under `modules/monitoring/templates/analytics/`, loaded in deterministic order from `templates/analytics_js_files.txt`.
- **Industrial Quality Standard**: The entire ecosystem is maintained with a strict **10.00/10 Pylint score**, strict **Ruff static analysis and formatting compliance** at `140` columns, strict **Flake8 compliance** (`max-line-length=140`, no ignore directives), and **>90% test coverage** across all modules and tests, representing a zero-regression baseline for enterprise deployments.
- **Incremental Dashboard Updates**: The monitoring UI utilizes an incremental DOM update pattern to maintain scroll positions in log buffers and live streams while polling the `/status` endpoint every 2 seconds. Dashboard JS is split across `modules/monitoring/templates/dashboard/core/`, `modules/monitoring/templates/dashboard/features/`, plus the orchestration entrypoint `modules/monitoring/templates/dashboard/main.js`, and concatenated in deterministic manifest order from `templates/dashboard_js_files.txt`.
- **O(1) Live Subtitle Updates**: Appends pre-formatted subtitle blocks incrementally to the live SRT display stream during processing instead of doing full $O(N^2)$ stream reconstructions, preventing performance bottlenecks and memory bloat on large media files.

### 5. Long-Movie Processing & Audio Chunking

- **Intel ASR Chunking & Streaming**: Refactored OpenVINO engine transcription (`IntelWhisperEngine`) to split long media files dynamically into structured chunks (configured via `INTEL_ASR_CHUNK_DURATION`, default 300 seconds), guided by speech VAD timestamps (`find_split_points()`), and auto-detecting/locking the language on the first chunk to ensure stability on very long movies. Standalone language detection on the Intel engine reads only the first 30-second window: OpenVINO GenAI's `generate()` with `max_new_tokens=1` never returns on longer audio, so the engine cuts its input to one encoder window, matching the faster-whisper and openai-whisper engines.
- **UVR Chunk Progress Tracking**: Patches the UVR vocal separation process dynamically on the scheduler to compute and emit real-time chunk progress status according to `UVR_CHUNK_DURATION` (default 600 seconds) to prevent visual hangs. Duration probing utilizes native container probe precedence in `modules.core.pcm_helpers` so video containers (`.mkv`, `.mp4`) and high-sample-rate stereo WAV files are accurately measured without inflation from raw-PCM input flags.
- **UVR Progress Across Pauses**: `modules/inference/pipeline/separation_progress.py` keeps what an interrupted separation has finished. In the isolated worker, a pause stops an MDX model before its next step (a few seconds of audio) instead of at the next chunk. The steps of the unfinished chunk stay in memory (about 280 MB for the default chunk, at most 512 MB) and the stems of finished chunks are kept in the temporary directory under a file lease. Both are found by content, so the result has the same samples as an uninterrupted separation. A resumed separation can be paused again only after 10 seconds of new work. A paused separation keeps its worker from being released to free memory, but not from being replaced: when another request on the same device reports a device fault or runs out of device memory, the broken process has to go, and the paused separation starts over. It costs time, not output. One separation replaces a worker for a device fault only once, pauses included; after that it finishes on the CPU in the worker it has.
- **Graceful Temp-Storage Fallback**: Establishes a 2GB minimum free space threshold and 1.5x file-size headroom multiplier to fallback gracefully to persistent storage (`PERSISTENT_TEMP_DIR`) when tmpfs runs low on space. If the persistent directory is also unwritable, runtime uses `{temp}/whisper-runtime/temp`. Startup also sweeps that owned fallback directory. A listing error while claiming a temp directory leaves it unmarked and does not abort startup.

### 6. Model Download Integrity & Self-Healing

All ingested models and neural weights are protected by `modules/core/model_integrity.py`:

- **Failure diagnosis**. Terminal CTranslate2 validation errors distinguish missing directories, missing or undersized weights and unusable configuration files. A caught download or validation exception preserves cached bytes for the next bounded attempt. Provisioning releases waiting tasks before reporting a terminal exception and leaves readiness false.

- **Structural & Checksum Verification**: Validates artifact completeness before inference (CTranslate2 structure & binary size $\ge 10\text{ MB}$, OpenVINO XML/BIN pairs with binary size $\ge 50\text{ MB}$, and SHA-256 for UVR & Silero VAD ONNX models).
- **Auto-Purge & Redownload**: Damaged or truncated model files are automatically purged from disk cache with bounded retry mechanisms (`download_with_integrity_retry`) in preload scripts and inference engine initializers.
- **Faster-Whisper cache directories**: A missing configured CTranslate2 cache directory (`CT2_CACHE_DIR`) is provisioned before load. Any other missing local model directory fails instead of receiving the default weights. An existing OpenVINO IR directory is refused, because CTranslate2 cannot read it. A Hugging Face repo id is left as a repo id and is never treated as a path.

---

## 🏐 Hardware Interface & Host Dependencies

- **Intel NPU/GPU**: Leverages `/dev/dri` and `/dev/accel` nodes.
- **NVIDIA CUDA**: Requires the **NVIDIA Container Toolkit** on the host.
- **AMD GPU (ROCm)**: Leverages `/dev/kfd` and `/dev/dri` on Linux, and `/dev/dxg` (the WSL2 GPU bridge) when running under WSL2 -- the same ROCm stack either way, not a separate DirectML path. `onnxruntime-rocm` is isolated under `/app/libs/amd` and loaded automatically when AMD hardware is detected; published images ship ROCm kernels for consumer Radeon RDNA2/RDNA3/RDNA4. What runs where differs by target: on `amd`, UVR vocal isolation offloads to the AMD GPU through ONNX Runtime ROCm while Whisper ASR stays on the CPU, because CTranslate2 has no ROCm backend. The opt-in `amd-rocm-torch` target adds a ROCm PyTorch build, which puts OpenAI-Whisper on the GPU as well; Faster-Whisper remains on the CPU there too.
- **SSD Optimization**: All transient I/O is redirected to a RAM-backed `tmpfs` volume to prevent physical wear.
- **Standardization Layer**: All incoming media (MKV, AVI, MP4, etc.) is standardized to 16kHz Mono WAV before entering the pipeline, ensuring consistent results across all formats.
- **Diarization Models**: WhisperX alignment and PyAnnote diarization models are cached per hardware unit in `ALIGN_POOL` and `DIARIZE_POOL`. These are purged alongside Whisper models during `unload_models()`.

---

## 🛡️ Security & Access Control Architecture

The system incorporates a defense-in-depth security layer implemented in `modules/api/support/security.py`:

```mermaid
graph TD
    REQ["Incoming HTTP Request"] --> CORS["CORS Resolution & Origin Verification"]
    CORS -->|Invalid Origin (browser headers blocked)| AUTH{"Auth Configured?"}
    CORS -->|Valid / Local Origin| AUTH{"Auth Configured?"}
    
    AUTH -->|API_KEY / ADMIN_API_KEY| KEY_CHK{"Constant-Time Key Match"}
    KEY_CHK -->|Mismatch / Missing| REJ_AUTH["401 Unauthorized"]
    KEY_CHK -->|Authorized| ROUTE["Protected Handler"]
    
    AUTH -->|No Keys Set (Local Mode)| CSRF{"State Changing Endpoint?"}
    CSRF -->|Yes: /system/settings, /system/...|     ORIGIN_CHK{"Origin / Referer Present And Match Host?"}
    ORIGIN_CHK -->|Missing Headers Or Cross-Origin Mismatch| REJ_CSRF["403 Forbidden (CSRF)"]
    ORIGIN_CHK -->|Trusted / Same-Host| AUDIT["Audit Logger"]
    CSRF -->|No: Read-Only| ROUTE
    
    AUDIT --> VALIDATE{"Payload Validation"}
    VALIDATE -->|Disallowed Model| REJ_MODEL["400 Bad Request (Model Allowlist)"]
    VALIDATE -->|Invalid Device| REJ_DEV["400 Bad Request (Device Whitelist)"]
    VALIDATE -->|Valid| ROUTE
```

### 1. CORS Defense-in-Depth

- **No Wildcard Default**: Unlike standard FastAPI defaults, wildcard cross-origin access (`*`) is disabled unless `CORS_ALLOW_ALL=true` or `CORS_ORIGINS=*` is explicitly set.
- **Strict Allowlist**: Only explicit domains configured in `CORS_ORIGINS` are accepted.

### 2. Dual-Tier Authentication & Anti-CSRF

- **`API_KEY`**: Authenticates general API usage (`/asr`, `/detect-language`, `/status`, `/history`).
- **`ADMIN_API_KEY`**: Distinct, explicitly configured credential for administrative endpoints (`/system/settings`, `/system/history/clear`, `/system/telemetry/clear`, `/system/cleanup`, `/logs/download`). Does not fall back to `API_KEY`.
- **Anti-CSRF Origin Validation**: In unauthenticated/local setups, state-modifying administrative endpoints require Origin or Referer and verify the value against the request host or CORS allowlist. Missing both headers, or a cross-origin mismatch, returns `403` to prevent browser drive-by data destruction.

### 3. Model Supply Chain & Parameter Hardening

- **Strict Model Allowlist (`is_valid_model_name`)**: Restricts runtime model changes to standard Faster-Whisper/OpenAI models, official Hugging Face repositories (`Systran/faster-whisper-*`, `openai/whisper-*`), local `/app/system_models` or `/models` paths, and explicit entries in `ALLOWED_MODELS`. Rejects arbitrary repositories and path traversals (`..`).
- **Device & Range Whitelists**: Restricts hardware targets to `{"AUTO", "CUDA", "CPU", "NPU", "GPU", "AMD"}` and bounds retention configurations within safe limits (1-720 hours for telemetry, 1-90 days for logs).
- **Security Audit Logging**: Logs administrative modifications (`audit_log_admin_action`) recording caller IP, User-Agent, and modified parameters.

---

## 🛠 Project Structure

```text
/
├── whisper_pro_asr.py        # Master entry point
├── modules/                 # Service Logic
│   ├── core/                # Core runtime modules
│   │   ├── bootstrap.py     # Hardware path patching & library redirection
│   │   ├── config.py        # Global settings (DIARIZATION_HF_TOKEN, MODEL_IDLE_TIMEOUT, etc.)
│   │   ├── config_helpers.py # Hardware detection helpers (AMD, Intel, CUDA state)
│   │   ├── constants.py     # Shared constants
│   │   ├── engine_registry.py # AUTO default engine + device ordering, NeMo engine tables
│   │   ├── nemo_catalog.py  # Pinned NeMo ONNX models (Parakeet/Canary) and their files
│   │   ├── config_nemo.py   # NEMO_* settings
│   │   ├── config_intel.py  # INTEL_WORD_TIMESTAMPS, INTEL_WORD_LEAD_SEC
│   │   ├── config_intel_timing.py # INTEL_SEGMENT_TIMING
│   │   ├── logging_setup.py # Task-specific logging
│   │   ├── betterstack_logs.py # Better Stack Logs handler
│   │   ├── logtail_delivery.py # Optional SDK worker with bounded shutdown
│   │   ├── process_exec.py  # Subprocess execution helpers
│   │   ├── subtitles.py     # Subtitle formatting (SRT/VTT wrapping, promo card)
│   │   ├── utils.py         # System & audio utilities
│   │   └── utils_helpers.py # Low-level utility helpers
│   ├── api/                 # API Layer
│   │   ├── routes/          # Endpoint modules
│   │   │   ├── asr.py       # /asr, /v1/audio/transcriptions, /v1/audio/translations
│   │   │   ├── detect.py    # /detect-language
│   │   │   └── system.py    # /dashboard, /status, /system/settings, /analytics, /history
│   │   └── support/         # Shared route helpers
│   │       ├── request_utils.py
│   │       ├── security.py  # CORS, API key auth, admin endpoint protection
│   │       ├── upload_extraction.py
│   │       └── local_path.py
│   ├── inference/           # ML Engine
│   │   ├── runtime/         # Orchestration and lifecycle
│   │   │   ├── model_manager.py
│   │   │   ├── model_segment_processing.py
│   │   │   └── concurrency.py
│   │   ├── scheduler/       # Scheduling state and policies
│   │   │   ├── __init__.py
│   │   │   ├── state_helpers.py
│   │   │   ├── task_helpers.py
│   │   │   └── ordering.py
│   │   ├── pipeline/        # Audio and transcript pipeline stages
│   │   │   ├── preprocessing/ # UVR vocal separation subpackage
│   │   │   │   ├── __init__.py
│   │   │   │   ├── execution.py
│   │   │   │   ├── helpers.py
│   │   │   │   └── provider.py
│   │   │   ├── openvino_provider_dispatch.py
│   │   │   ├── vad.py
│   │   │   ├── language_detection.py
│   │   │   ├── language_detection_core.py
│   │   │   ├── diarization.py
│   │   │   └── post_processing.py
│   │   └── engines/         # Backend-specific ASR engines
│   │       ├── base.py
│   │       ├── engine_factory.py
│   │       ├── faster_whisper_engine.py
│   │       ├── openai_whisper_engine.py
│   │       ├── intel_engine.py
│   │       ├── intel_cpu_fallback.py  # GPU/NPU load failure -> OpenVINO on CPU
│   │       ├── alignment_guard.py   # A window without word times keeps its text (Faster-Whisper)
│   │       ├── intel_words.py       # OpenVINO word timings -> words per segment (INTEL_WORD_TIMESTAMPS)
│   │       ├── intel_timing.py      # INTEL speech mask + segment times corrected after decoding
│   │       ├── whisperx_engine.py
│   │       ├── whisperx_worker.py         # Isolated child-process entrypoint (spawn)
│   │       ├── whisperx_worker_client.py  # Parent-side client that owns the worker
│   │       ├── nemo_onnx_engine.py  # PARAKEET/CANARY: NeMo model + Whisper companion
│   │       ├── nemo_routing.py      # Which model serves a call
│   │       ├── nemo_chunking.py     # Clips / VAD / quiet-point splitting to <=20 s
│   │       ├── nemo_segments.py     # Token times -> words -> subtitle lines
│   │       └── nemo_runtime.py      # ONNX Runtime provider choice, warm-up, CPU fallback
│   └── monitoring/          # Dashboard, Telemetry & Metrics
│       ├── dashboard.py     # Dashboard entry point
│       ├── error_reporting.py # Errors capture and analytics routing by severity
│       ├── task_analytics.py  # task.completed / task.preempted properties and startup hardware tags for Better Stack
│       ├── dashboard_ui.py  # Material Design dashboard renderer (loads from templates)
│       ├── analytics_ui.py  # Dynamic loader for analytics UI (loads from templates)
│       ├── templates/       # HTML, CSS, and JS dashboard/analytics templates
│       │   ├── dashboard.html
│       │   ├── dashboard.css
│       │   ├── responsive_shared.css   # breakpoints, loaded first
│       │   ├── m3_expressive.css       # Material 3 Expressive tokens + components, loaded last
│       │   ├── dashboard_js_files.txt
│       │   ├── dashboard/
│       │   │   ├── core/
│       │   │   │   ├── state.js
│       │   │   │   └── utils.js
│       │   │   ├── main.js
│       │   │   └── features/
│       │   │       ├── charts.js
│       │   │       ├── audit.js
│       │   │       ├── task_filter_history.js
│       │   │       ├── speed_status.js
│       │   │       ├── runtime.js
│       │   │       └── active_tasks.js
│       │   ├── analytics.html
│       │   ├── analytics.css
│       │   ├── analytics_js_files.txt
│       │   └── analytics/
│       │       └── main.js
│       ├── telemetry.py     # Real-time telemetry collection
│       ├── installation_id.py    # Random id sent with error reports
│       ├── io_utils.py           # Loads and saves history files without ever losing one
│       ├── report_throttle.py    # Limits repeats of one error report
│       ├── telemetry_manager.py  # Persistent telemetry history
│       ├── history_manager.py    # Task history (dual-tier storage)
│       ├── metrics_discovery.py  # Hardware metrics detection
│       └── metrics_amd.py   # AMD GPU utilization tracking
├── tests/                   # Performance & Unit Test Suites
│   ├── e2e/                 # Playwright Frontend E2E UI Specs (Lifecycle, Filters, Concurrency)
│   ├── inference/           # Diarization, Language Detection, Scheduler tests
│   ├── integration/         # API routes, Concurrency (matrix, traffic volume, yielding, idle timeout)
│   │   └── concurrency/     # End-to-end hardware matrix, preemption stages, and idle reclamation
│   ├── monitoring/          # Dashboard, History, Telemetry tests
│   ├── performance/         # Coverage, RAM, SSD optimization tests
│   └── unit/                # Config, Logging, Utils tests
├── Dockerfile               # Packaging Definition
└── docker-compose.yml       # Orchestration Template
```
