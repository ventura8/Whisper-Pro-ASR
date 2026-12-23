# Performance Tuning

## Concurrency Safety First

Before throughput tuning, keep liveness and lock safety stable:

- Do not increase parallelism at the expense of queue fairness and scheduler liveness.
- Keep priority preemption behavior deterministic while allowing parallel execution across available hardware units.
- Validate tuning changes with concurrency stress tests, not only single-request benchmarks.

### Liveness-Related Runtime Guards

The scheduler uses queued waiting and cooperative yielding under contention. Tune throughput carefully and always validate with matching stress-test coverage so queued work eventually progresses.

## Default "Golden Standard"

| Setting | Value | Reason |
| --------- | ------- | -------- |
| Quantization | INT8 | Best accuracy |
| Batch Size | 1 | Safe for all systems |
| Beam Size | 5 | Highest accuracy (Max 4 if NPU load fails) |

## Profiles

| Goal | Batch | Beam | OpenVINO Mode | Notes |
| ------ | ------- | ------ | --------------- | ------- |
| **Quality** | 1-2 | 5 | `LATENCY` | Default, ~0.65x realtime |
| **Speed** | 4-8 | 1 | `THROUGHPUT` | Fastest, lower accuracy |
| **Low RAM** | 1 | 1 | `LATENCY` | For <16GB systems |

> [!NOTE]
> The OpenVINO mode and stream count are now automatically optimized based on your `ASR_BATCH_SIZE`. You can manually override them using `OV_PERFORMANCE_HINT` and `OV_NUM_STREAMS`.
>
> UVR preprocessing uses a dedicated OpenVINO configuration for stability under mixed GPU/NPU detect-language bursts:
>
> - OpenVINO UVR sessions are pinned to `num_streams=1`.
> - OpenVINO UVR cache is partitioned per accelerator family (`.../uvr/gpu`, `.../uvr/npu`) to avoid first-batch cross-device cache contention.

## Changing Quantization

Edit `Dockerfile`:

```dockerfile
# INT8 (default)
--weight-format int8

# INT4 (faster, less accurate)
--weight-format int4
```

Then rebuild: `docker compose up -d --build`

## Long Movies (4h+)

- **Intel ASR Chunking & Streaming**: For Intel Whisper runtime workloads, set `INTEL_ASR_CHUNK_DURATION` (default `300` seconds) to chunk audio processing. This keeps long jobs bounded and preserves continuous progress metrics. `INTEL-WHISPER` accelerates ASR on Intel GPUs. On a host with no Intel GPU or NPU, it decodes with `FASTER-WHISPER` instead (logged), on CUDA where the host has it, otherwise on the CPU. An NPU unit runs the Intel engine, which falls back to OpenVINO on the CPU when the NPU can't execute the model. A GPU unit whose OpenVINO context cannot initialize also falls back to the CPU. On a device that decodes slower than half of real time, later chunks are shortened automatically. The aim is about a third of `ASR_WORKER_CALL_TIMEOUT_SEC` (default `1800`) for each decode, based on how long the previous one took. It is not a guarantee: the first decode is not measured yet and keeps the full chunk, parts are never made shorter than about a minute, and a device can slow down. If a decode still passes the limit, lower `INTEL_ASR_CHUNK_DURATION` or raise the limit.
- **Intel segment timing**: see [Intel segment timing](#intel-segment-timing) below.
- **UVR Preprocessing Chunking**: Set `UVR_CHUNK_DURATION` (default `600` seconds / 10 minutes) to segment vocal separation. This caps peak RAM utilization and enables periodic chunk-level progress updates on the dashboard. A language detection that interrupts the separation loses nothing with the default MDX model, as long as the finished chunks can be stored. A chunk that cannot be stored is separated again. With another model architecture, only finished chunks are kept, so a smaller value helps there. With `0`, an MDX model remembers about 18 minutes of a file across a pause; past that, a resumed separation runs to the end before the next pause. Other architectures remember nothing with `0`.
- **Bazarr timeout**: Set to `36000` (10 hours) for high reliability.
- **RAM**: 32GB recommended for language detection on extremely large libraries.

## Troubleshooting

| Issue | Fix |
| ------- | ----- |
| NPU preprocessing fails or hangs | Use `ASR_PREPROCESS_DEVICE=CPU`, or reduce `UVR_CHUNK_DURATION` so each separation pass fits the NPU's static-shape memory budget. `ASR_BEAM_SIZE` and `ASR_BATCH_SIZE` are decoder settings and do not affect UVR. The NPU is not an ASR execution target. |
| Model load fails | Reduce `ASR_BEAM_SIZE` to 4 |
| Build fails | Check disk space/RAM (~17GB needed) |
| Slow first run | Normal — OpenVINO compilation for Intel GPU/NPU preprocessing can take 2–5 min |

## 🛠 Hardware Acceleration (FFmpeg)

By default, media standardization runs on the CPU to ensure maximum compatibility. You can offload this to your GPU to reduce CPU load:

| Variable | Value | Hardware |
| :--- | :--- | :--- |
| `FFMPEG_HWACCEL` | `cuda` | NVIDIA GPUs |
| `FFMPEG_HWACCEL` | `qsv` | Intel GPUs (Recommended) |
| `FFMPEG_HWACCEL` | `vaapi` | AMD / Generic Linux |

## 🧩 Granular Resource Orchestration

As of v1.0.4, you can control exactly how many hardware units the service utilizes:

- **`MAX_CUDA_UNITS`**: Caps NVIDIA GPUs utilized.
- **`MAX_GPU_UNITS` / `MAX_NPU_UNITS`**: Caps Intel Silicon units.
- **`MAX_CPU_UNITS`**: Caps concurrent multi-threaded CPU tasks (VAD, FFmpeg). Set to `AUTO` to let the system decide based on your core count.

## 🧠 Model Lifecycle Management

The service provides two strategies for managing model memory when the system is idle:

### Aggressive Offload (Default)

```yaml
environment:
  - AGGRESSIVE_OFFLOAD=true
```

Models are immediately unloaded from memory when all active sessions complete and no tasks remain waiting in the queue. This is ideal for shared-resource environments where RAM must be reclaimed as fast as possible without interrupting work that is already queued.
Reclaim logs report process RSS explicitly (`RAM(RSS)`) and, on NVIDIA hosts with `nvidia-smi` available, include CUDA VRAM before/after plus delta.

### CUDA aborts on Docker Desktop

When a worker reports `CUDA unknown error`, compare its timestamp with Windows
Resource-Exhaustion-Detector event 2004 and Task Manager's committed memory limit.
GPU memory alone cannot show whether Windows ran out of virtual memory. If commit
is near its limit, stagger memory-heavy jobs and check free space on the pagefile drive.
Record both host and worker evidence before attributing an abort to a driver.

### Idle Timeout

```yaml
environment:
  - MODEL_IDLE_TIMEOUT=300
```

When set to a positive value (in seconds), models remain warm in memory after the last session completes. A deferred `threading.Timer` is started after the last task finishes and only purges models after the timeout elapses. If new tasks arrive during the waiting period, the timer is automatically cancelled and rescheduled, keeping models warm for bursty workloads.

> [!TIP]
> Set `MODEL_IDLE_TIMEOUT=300` (5 minutes) for a good balance between memory efficiency and response latency. The deferred timer has zero CPU overhead while waiting (compared to the previous polling approach).

When `MODEL_IDLE_TIMEOUT > 0`, it takes precedence over `AGGRESSIVE_OFFLOAD`.

## WhisperX Worker Deadline

WhisperX runs in its own process (it pins an older torch/transformers stack than the rest
of the app). A call across that boundary has a finite deadline, so a wedged worker cannot
hold the channel lock forever -- on expiry the channel shuts the worker down and the next
call respawns it.

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `WHISPERX_WORKER_CALL_TIMEOUT_SEC` | `1800` | Deadline for one worker call (transcription, alignment, or diarization). |

Setting `WHISPERX_WORKER_CALL_TIMEOUT_SEC=0` **disables the deadline entirely**: the channel
then waits indefinitely for the worker while holding the lock that serialises every WhisperX
call, so one wedged worker stops all diarization for the life of the process rather than
being replaced. Keep a non-zero value in production. Raise it instead of clearing it when a
legitimate call is being cut short -- a multi-hour CPU-only alignment can exceed 1800s, and
the symptom is a call that dies at exactly the deadline.
| `WHISPERX_WORKER_LOCK_WARN_SEC` | `5` | Log a warning when a caller blocks this long waiting for serialized worker access. |

**Raise it for long media on a CPU-only image.** 1800s is comfortable for a feature-length
file on CUDA, where the measured long-form RTF is 0.0134 -- about 16 seconds of compute for
a 20-minute clip. It is *not* generous on a host with no GPU: WhisperX falls back to CPU
there, diarization is the slowest stage, and a multi-hour source can exceed the deadline
and be killed mid-run. If transcription of long files stops with a worker timeout, raise
this before assuming the model is at fault:

```yaml
environment:
  - WHISPERX_WORKER_CALL_TIMEOUT_SEC=7200
```

## ⚙️ ASR Backend Engines (ASR_ENGINE)

The service supports multiple ASR backend engines to run inference. You can configure this using the `ASR_ENGINE` environment variable. The following options are available:

- **`AUTO`** (Default): The configured default value of `ASR_ENGINE`. Always resolves to `FASTER-WHISPER`, for reproducible decoding across hardware.
  Hardware selection still chooses the task's unit; CUDA accelerates Faster-Whisper, while
  Intel/AMD units remain available for preprocessing. An explicit `ASR_DEVICE` constrains
  that unit selection, and an explicit engine selects an engine-specific backend.
- **`FASTER-WHISPER`**: Uses the CTranslate2 engine, and is what `AUTO` resolves to. This is the recommended choice for general CPU and NVIDIA CUDA environments, offering extremely fast processing and low memory footprint.
- **`INTEL-WHISPER`**: Uses the Intel Whisper engine (`IntelWhisperEngine`) on Intel Integrated/Arc GPUs. On a host with no Intel GPU or NPU, `INTEL-WHISPER` decodes with `FASTER-WHISPER` instead (logged), on CUDA where the host has it, otherwise on the CPU. An NPU unit runs the Intel engine, which falls back to OpenVINO on the CPU when the NPU can't execute the model. A GPU unit whose OpenVINO context cannot initialize also falls back to the CPU.
- **`OPENAI-WHISPER`**: Uses the reference OpenAI Whisper Python backend.
- **`WHISPERX`**: Uses the WhisperX backend, supporting batch inference.
- **`PARAKEET`** / **`CANARY`**: NVIDIA NeMo models on onnx-asr, with a Whisper companion for language detection and the languages they do not cover (see the README). Tuning knobs:
  - `NEMO_BATCH_SIZE` (default 4): throughput against device memory. Parakeet on an RTX 3080 laptop ran 82x real time at 1 and 123x at 4; Canary-1B-v2 fp32 needs 6.6 GB at 1 and 7.8 GB at 2. It is also the longest a preemption waits, since the stream is checked between batches.
  - `NEMO_MAX_CHUNK_SEC` (default 20): the longest item per call; the exports are not trained past ~30 s.
  - `NEMO_QUANTIZATION`: leave on `AUTO`. int8 halves memory on the CPU at equal speed (4.0x vs 4.3x real time on an i9-11900H, 4 threads) but is 15x slower on CUDA and does not execute on the OpenVINO GPU plugin.
  - `NEMO_COMPANION_DEVICE=CPU` and `NEMO_GPU_MEM_LIMIT_MB` for cards that cannot hold the NeMo model, the companion and CUDA vocal isolation at once (8 GB measured insufficient). A batch that runs out of device memory is retried one chunk at a time on the same device before the engine gives up the GPU.
  - A smaller companion `ASR_MODEL` (e.g. `Systran/faster-whisper-small`) speeds up language detection where the companion runs on the CPU, at the cost of detection accuracy.

Invalid explicit `ASR_ENGINE` values fail startup with a validation error listing supported values.

## 🗣 Transcription Tuning

### Initial Prompt

Use `INITIAL_PROMPT` to provide context that guides the transcription model:

```yaml
environment:
  - INITIAL_PROMPT=This video contains speech in English with technical terminology.
```

This can also be overridden per-request using the `initial_prompt` query parameter.

### VAD Filter

The `vad_filter` parameter (default: `true`) enables Voice Activity Detection to suppress silence and reduce hallucinations. You can disable it per-request with `vad_filter=false` if you need timestamps for silent segments.

### Word Timestamps

Enable `word_timestamps=true` in API calls to get word-level timing information in JSON output. This is useful for precise subtitle alignment and karaoke-style displays.

On `INTEL-WHISPER`, word timings also need `INTEL_WORD_TIMESTAMPS=true` on the server. OpenVINO GenAI computes them from the decoder's cross-attention over the model's alignment heads (the openai-whisper DTW method), which it can only read from a pipeline built for it, so the setting rebuilds the pipeline at load. That pipeline's decoder runs a decomposed cross-attention for every request, so leave it off unless a client needs words; the DTW pass itself runs only for requests that ask (`word_timestamps=true`), and is skipped for language detection. OpenVINO GenAI reports no per-word probability, so Intel words carry `probability: 1.0`. Words are attached to segments by aligning their letters with the segment text, so a word goes to the segment the decoder put it in; a word whose text is in no segment (a hallucinated repeat) is dropped. The first word after a pause gets the same correction faster-whisper applies, so Intel word timings behave like faster-whisper's. A segment whose words mostly sit more than 2 s outside it is returned without words, as on a plain request: on real film audio those were almost always Whisper hallucinations in silence (a lone "you"), whose words DTW had laid over unrelated speech. Both run the openai-whisper DTW method, which places words a little early (about 0.2 s against Parakeet on real film audio); a client that needs tighter word timing than that should use `PARAKEET`.

To measure what the setting costs on your own hardware, run `tests/real_audio/test_intel_word_benchmark.py` against the same build twice, once with `INTEL_WORD_TIMESTAMPS=false` and once with `true`, restarting the service in between:

```bash
RUN_REAL_ASR=1 RUN_ASR_BENCHMARK=1 WHISPER_BASE_URL=http://<host>:9000 \
ASR_BENCH_MEDIA=/path/to/movie.mkv ASR_BENCH_LANGUAGE=en ASR_BENCH_SETTING=on \
python3 -m pytest -s tests/real_audio/test_intel_word_benchmark.py
```

`ASR_BENCH_SETTING` (`on` or `off`, required) states how `INTEL_WORD_TIMESTAMPS` is set on the server, since the server does not report it; a run said to be `off` fails if words come back. Each run times a plain request and (when words are available) a word request on the same audio, and writes a report to `reports/intel_words`. The second run also writes `intel-words-compare-<time>.md` with the plain-request slowdown, the extra cost of asking for words, how much the transcript changed, and sanity counts for the words. `ASR_BENCH_MAX_SEC` caps the audio for a shorter run and `ASR_BENCH_REPEATS` takes the median of several requests. `ASR_BENCH_SAVE_RESPONSE=1` also saves each word request's full JSON response next to the report, so word attachment can be replayed offline.

## SSD Protection (RAM-disk)

For high-volume transcription, it is highly recommended to use a `tmpfs` mount to protect your SSD from write wear.

### Configuration

In your `docker-compose.yml`, add:

```yaml
environment:
  - WHISPER_TEMP_DIR=/tmp/whisper
tmpfs:
  - /tmp/whisper:size=2G,mode=1777
```

`mode=1777` is required for restart-safe uploads: `docker compose restart`
remounts tmpfs, so permissions from the image layer are not retained.

### Sizing Guidance

- **Default (2GB)**: Sufficient for 95% of use cases (including ≤4h movies).
- **Large (4GB+)**: Recommended if you frequently process 4h+ movies or 4K videos with large upload sizes.
- **Dynamic Fallback**: If the free space in the RAM-disk drops below `WHISPER_TEMP_MIN_FREE_MB` (default `2048` MB), or if the estimated audio size exceeds the tmpfs capacity factoring in a 1.5× headroom multiplier, the service automatically falls back to persistent storage (`PERSISTENT_TEMP_DIR` / SSD) to prevent ENOSPC crashes. If that persistent directory is also unwritable, runtime uses `{temp}/whisper-runtime/temp` rather than handing callers a path that raises `PermissionError`. Startup sweeps that owned fallback directory as well as `TEMP_DIR` and `PERSISTENT_TEMP_DIR`, and only when the directory carries the `.whisper-owned` marker. Startup writes that marker only when the dedicated directory is new, empty, or already marked. If listing that directory fails, startup leaves it unmarked and continues.

## Intel segment timing

`INTEL-WHISPER` silences the audio outside VAD speech before decoding (padded by `VAD_SPEECH_PAD_MS`, default 500 ms), and Whisper puts many segment starts inside that silence. On a full film (Cars, 2006, scored against a Parakeet run and the human subtitle), 187 of 426 starts after a pause were more than 0.3 s early, some by many seconds. `INTEL_SEGMENT_TIMING=true` (the default) corrects the times after decoding:

- **Starts in silence.** A segment start where the detector heard no speech (the silenced audio, or the pad either side of speech) moves to the detector's own unpadded speech start less 300 ms. Silero reports a start about 0.25 to 0.3 s after speech audibly begins. Measured live on an Arc A380, the median start error after a pause on that film went from -0.26 s to -0.04 s, and the share within 0.2 s from 43% to 70%. The 300 ms lead was chosen by replaying leads of 0 to 400 ms offline; that replay used a separate VAD pass whose speech edges differ slightly from the server's, and gave 58% for the same lead. A move that would leave a segment shorter than 0.1 s is not made, so a hallucinated line lying wholly in silence keeps its times. On a word request a start never passes its first word, and the first word is clamped to the new start.
- **Whole-second grid segments (word requests).** Decoding greedily, Whisper large-v3 often falls into a rhythm of whole-second timestamps: runs of segments a whole number of seconds long (at least 1 s, within 5 ms) that drift up to 2 s from the speech while the words stay right. This is the decoder's own timestamp tokens, not an OpenVINO GenAI cut, and it happens with VAD on or off and with any repetition penalty. When the segments carry word timings, such a segment takes its start from its first word (never before the previous segment ends) and its end from its last word (never shorter, never past the next segment's start). A request without word timings has nothing inside such a run to correct from, so only its starts in silence are corrected. `INTEL-WHISPER` itself returns no word timings yet, so until it does this rule does not act.
- **Ends are left alone.** They run early rather than late (about -0.3 s before a pause), so moving them by the same rule made them worse.

The model hears exactly the same audio either way: VAD runs once unpadded and the engine applies the pad with Silero's own rule, which gives identical regions. Transcripts are therefore unchanged; only times move. Fading the mask edges, attenuating instead of zeroing, and a 200 ms pad were each measured and rejected: each changed 17 to 24% of the transcript, and lost speech or added hallucinations, for a smaller timing gain. Set `INTEL_SEGMENT_TIMING=false` to get the decoder's raw times.
