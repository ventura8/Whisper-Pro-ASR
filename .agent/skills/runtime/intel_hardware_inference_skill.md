# Intel Hardware Inference Skill

This skill documents instructions for configuring, debugging, and testing OpenVINO-based ASR execution on Intel Meteor Lake NPU/GPU hardware.

## Runtime Resilience Notes

- For explicit UVR Intel targets, preserve the hybrid CUDA safety check first. If OpenVINO returns exactly `["CPU"]`, select CPU without forcing an OpenVINO session or disabling the requested family. Empty discovery is inconclusive. Keep the CPU separator warm, clear OpenVINO context, use the CPU lock, and check for acceleration again before reuse. Test both GPU.0 and NPU.0 recovery in `test_preprocessing_cpu_only.py`.

- Production runtime auto-falls back to writable `/tmp`-based paths when mounted state/cache directories are not writable, preventing UVR and telemetry failures from host ACL mismatches.
- OpenVINO device enumeration is authoritative for runnable Intel GPU/NPU scheduler units. Linux device nodes (`/dev/accel/accel0`, `/dev/dri`) are diagnostic signals only when OpenVINO reports no usable accelerator devices; do not register node-only Intel units for scheduling.
- Docker deployments must pass `/dev/dri` and `/dev/accel`. Compose uses non-root runtime (`user: "65534:65534"`) with `group_add: ["991"]` on Intel NUC hosts so Intel device-node access works without root.
- UVR OpenVINO provider options resolve preprocess targets against the OpenVINO runtime device list. Generic `GPU` requests should resolve to a concrete GPU slot in provider `device_type` (`GPU.0`, `GPU.1`, ...), while NPU slot selection is encoded via OpenVINO `load_config` using `DEVICE_ID` and provider `device_type` remains generic `NPU`, because ORT/OpenVINO session initialization rejects dotted NPU `device_type` values in this runtime.
- UVR OpenVINO first-load initialization is serialized per accelerator family (`GPU` and `NPU` lock independently) so first GPU and first NPU initialization paths do not block each other under mixed first-batch traffic.
- UVR OpenVINO provider cache is partitioned per accelerator family (`.../uvr/gpu`, `.../uvr/npu`) so first-batch GPU/NPU initialization does not contend on a shared cache path.
- UVR sessions get their OpenVINO device even when audio-separator builds the `InferenceSession` without provider options: `openvino_resolver.set_openvino_context_options` remembers the last requested options for the process and `session_openvino_options` applies them (with a warning) to a session that asks for the OpenVINO EP without a device. The UVR worker rebinds a module's stale `ort` to the onnxruntime in `sys.modules` (`rebind_replaced_onnxruntime`) and re-runs `apply_onnx_optimizations()` before the separator is created, because bootstrap re-imports onnxruntime after the package imported it. Each session logs the device it runs on; a GPU/NPU request that lands on CPU, or a model load that adds no patched session (`onnx_session_watch`), logs a warning.
- UVR OpenVINO uses `num_streams=1` for preprocessing sessions to avoid first-batch GPU stall behavior under mixed GPU/NPU priority bursts.
- If OpenVINO initialization falls back to CPU for a family (`NPU` or `GPU`), a runtime circuit-breaker disables further OpenVINO attempts for that family in the current process and routes UVR directly to CPU to prevent repeated ORT provider errors.
- If ORT reports the global OpenVINO loader failure (`INTEL_OPENVINO_DIR is set but OpenVINO library wasn't able to be loaded`), runtime opens a process-wide circuit-breaker for both Intel families (`NPU` and `GPU`) immediately and aborts further OpenVINO retries in that process.
- If an OpenVINO model directory fails structural integrity during pipeline initialization, runtime purges it and makes one bounded pipeline reload attempt. A failed purge or reload returns to the original initialization failure without retrying indefinitely.
- If the Intel GPU pipeline cannot initialize (`Context was not initialized`, missing `/dev/dri`), `IntelWhisperEngine` falls back to OpenVINO on the CPU and rewrites `self.device` so `/status` reports what actually ran. A CPU fallback is not hardware validation.
- ONNX Runtime loading is deterministic by path (`/app/libs/cpu`, `/app/libs/nvidia`, `/app/libs/intel`) to avoid transitive CPU-only ONNX packages overriding Intel OpenVINO execution.
- Runtime image policy pins OpenVINO 2026.5.1. Startup diagnostics must log ORT/OpenVINO versions, provider paths, OpenVINO devices, Intel runtime env (`INTEL_OPENVINO_DIR`, `LD_LIBRARY_PATH`, `LIBVA_DRIVER_NAME`, `ONEAPI_DEVICE_SELECTOR`, `ZE_AFFINITY_MASK`, `OCL_ICD_VENDORS`), and Linux node visibility before diagnosing Intel runtime failures. A successful hardware validation requires provider/device metadata identifying `GPU`; CPU fallback is reported as a validation failure.
- The Intel compose override passes through the runtime env knobs above and hard-sets `INTEL_OPENVINO_DIR=/opt/intel/openvino` so OpenVINO loader issues are visible immediately in banner logs.
- Hybrid CUDA+Intel images keep the system OpenCL ICD loader before CUDA's bundled `libOpenCL.so`; reversing that order masks `intel.icd` and makes OpenVINO report only `CPU` despite a usable mapped GPU.
- `INTEL_DEEP_OV_PROBE=true` enables a one-time startup probe for `GPU`, `GPU.0`, `NPU`, and `NPU.0`; keep it disabled by default unless you are actively troubleshooting target visibility.
- For explicit Intel preprocess targets (`NPU`, `GPU`, `OpenVINO`), UVR retries alternate available OpenVINO Intel devices when the requested device fails to initialize, logs any ORT CPU provider fallback, and then falls back to CPU preprocessing if Intel acceleration is unavailable. `AUTO` may select CPU when OpenVINO exposes no Intel accelerators.

## Objective

Enforce robust OpenVINO execution on long media streams by testing VAD-guided audio slicing, language identification locks, and silent region masking.

---

## Technical Flow & Configurations

- **Model Precision**: the default model is the fp16 OpenVINO export `OpenVINO/whisper-large-v3-fp16-ov`, and the GPU plugin runs it at fp16. `config.COMPUTE_TYPE` (`int8` off CUDA) is a CTranslate2 setting this engine never reads; `/status` reports the IR's real precision through `model_precision.whisper_compute_type()`. To check a host by hand, count the `element_type` values of `type="Const"` layers in `openvino_decoder_model.xml`: any `u4`, `i4`, `nf4`, `u8` or `i8` means a compressed export. On a hybrid host, `/status` also lists `precision_by_engine`.
- **Slow devices** (`intel_pace.py`): one decode reports nothing until it returns, and the parent gives up after `ASR_WORKER_CALL_TIMEOUT_SEC`. Each decode is timed and the next ones are cut, at the quietest moment nearby, to take about a third of that limit. This is a target, not a bound: it relies on the previous measurement, a part is never shorter than about a minute, and a cut may move by 5 s. Devices faster than half of real time are unaffected with the defaults. The first decode has no measurement yet and keeps the full chunk.
- **Chunk edges**: an edge the VAD placed in a silence stays. One that falls inside speech moves to the quietest 0.2 s within 5 s (`intel_pace.quiet_points`, `quiet_spans`). Such an end is open: the last line before it is held back, and the next decode starts at the end of the line before (`intel_pace.hold_back`), so no word is lost to a cut. The edges of a clip never move and are never open, because another language may follow.
- **Chunked Slicing**: Splits files longer than `INTEL_ASR_CHUNK_DURATION` (default 300 seconds) dynamically to prevent engine hangs.
- **Whole-file context** Keep the original Intel call and VAD settings when the only group matches the file language or lacks a label. Splitting adjacent sentences at a pause caused the accuracy fixture to merge “Whisper Pro” into one word. Verify the known-speech fixture alongside the bilingual tests. Keep clips for a conflicting language and for multiple groups.
- **Speech regions**: Keep `INTEL-WHISPER` in `CLIP_TIMESTAMP_ENGINES`. Decode each ordered, disjoint pair of `clip_timestamps` separately, split long spans within their boundaries and preserve original segment and word offsets. Skip the engine VAD pass for these pipeline-selected regions. Test both languages of `mix_en_fr` in transcription and translation with vocal separation enabled.
- **Resume**: Keep explicit clips on the clip path. Whole-file Intel calls still use a physical slice with the original VAD setting and resolved language.
- **VAD Split Identification**: Whole-file decoding uses global Voice Activity Detection (VAD) via `find_split_points()` to split chunks precisely in speech gaps instead of hard time boundaries.
- **Language Lock**: When no language is supplied, auto-detects the source language on the first chunk and forces it on subsequent chunks to prevent language drift.
- **Silent Masking**: Quiet chunks are skipped, while chunks containing speech are padded/masked to preserve timing alignment.
- **Language ID Window**: `IntelWhisperEngine.detect_language()` passes only the first 30s window (`_LANGUAGE_ID_WINDOW_SAMPLES`) to `WhisperPipeline.generate()`. With `max_new_tokens=1`, OpenVINO GenAI never returns on audio longer than 30s (CPU and GPU alike), so any longer input -- the full-file detection fallback, a long gap -- hangs the unit and starves the queue. faster-whisper and openai-whisper (`pad_or_trim`) detect on the same first window. Keep the cut in place until upstream fixes long-form + `max_new_tokens=1`.
- **Word Timestamps (opt-in)**: `INTEL_WORD_TIMESTAMPS=true` (`modules/core/config_intel.py`) builds the `WhisperPipeline` with the `word_timestamps` constructor property via `intel_words.build_pipeline()`. OpenVINO GenAI rejects per-request `word_timestamps` on a pipeline built without it, and needs `alignment_heads` in `generation_config.json`. The property decomposes the decoder's cross-attention for every request, so it stays off by default. `intel_words.apply_word_timestamps()` sets the generation config's `word_timestamps` only when the request asked and the pipeline can (warning once otherwise), and `detect_language()` always clears it. `result.words` is one flat list per `generate()` call: `drop_redecoded_tails()` removes the words of a segment a 30-second window abandoned and the next window re-decoded (detected as a start going backwards; every earlier word starting at or after the re-decoded word goes, and one starting up to 0.2 s before it only if it spells the same word), `attach_words()` aligns the letters of the word list with the letters of the segment text (`difflib`, letters and digits, case folded) and gives each word to the segment most of its letters land in; a word with fewer than half its letters matched anywhere (`LETTER_MATCH_SHARE`) is dropped, and only a word with no letters at all is placed by overlap. The decision is per word, never per `generate()` call: deciding per call sent a whole 300 s chunk to overlap over one missing word. `apply_whisper_word_rules()` then adds the faster-whisper adjustments OpenVINO GenAI leaves out (first word after a pause held to twice the median word, segment boundary preferred over a first or last word that overshoots it by more than 0.5 s), and `drop_far_segments()` takes the words off a segment when most of them sit more than `FAR_OUTSIDE_SEC` (2 s) outside it -- checked against Cars' human subtitle, those are nearly all hallucinated segments. Segment times are never changed. Known limits that attachment cannot fix: segment text with words OpenVINO gave no timings for, one word token spanning two segments (`begins......you`), and a segment whose text repeats the one before it. A device that cannot build the word pipeline falls back to a plain one, logged at ERROR.
- **Silent Masking**: Quiet chunks are skipped, while chunks containing speech are padded/masked to preserve timing alignment. VAD runs once unpadded (`intel_timing.speech_regions`) and the pad is applied by `intel_timing.pad_regions` with faster-whisper's own rule, which gives regions identical to a padded VAD call (checked on a full film: 743 regions, bit-identical mask). With `INTEL_SEGMENT_TIMING=false` the engine makes the single padded call instead.
- **Segment Timing (`INTEL_SEGMENT_TIMING`, default on)**: `intel_timing.correct_segments()` wraps the segment stream returned by `transcribe()`, only when the mask applied (`vad_filter` on and VAD succeeded). A start in non-speech (zeroed audio or a pad) moves to the next unpadded speech start less `START_LEAD_SEC` (0.3 s), unless the segment would be left shorter than 0.1 s; with words it never passes its first word's end less 0.05 s, and the first word is clamped. A whole-second-grid segment with words (`is_grid`) takes its start from its first word (never before the previous segment's end) and its end from its last word (never shorter, capped at the next corrected start); only such a segment is held back one step. Ends are otherwise untouched (they run early). Text is never changed, and closing the stream closes the decoder's. Mask shape changes (fade, attenuate, 200 ms pad) were measured and rejected; the evidence is in docs/TUNING.md. Gap-fill slices go through `transcribe()` and are corrected on their own timeline before `gap_filling` offsets them.

---

## Verification & Testing Procedure

### 1. Execute OpenVINO Tests

Verify that the slicing helper and chunk assembly logic are error-free:

```bash
python3 -m pytest tests/inference/engines/test_intel_engine.py
```

### 2. Verify VAD Slicing

- Validate `find_split_points()` by feeding it mock VAD speech segments.
- Assert that splits occur only within silence zones and that chunks do not exceed maximum duration limits.

### 3. Verify Silent Masking

- Verify that sections of chunks with no speech are successfully masked (zeroed out) in the numpy arrays before being sent to the inference engine.
- Verify that entirely silent chunks bypass the Whisper inference session entirely.
- Verify segment timing on real media: after a pause, starts should sit within a few tenths of a second of the speech (compare against a `PARAKEET` run or a human subtitle), and with `INTEL_SEGMENT_TIMING=false` the same request returns the identical transcript with the decoder's raw times. `tests/inference/engines/test_intel_timing.py` and `test_intel_engine_timing.py` pin the rules; real timing needs an Intel GPU host.

### 4. Verify Word Timestamps

```bash
python3 -m pytest tests/inference/engines/test_intel_words.py
```

- The mocked suite pins the shaping. Real word timings need an Intel GPU host with `INTEL_WORD_TIMESTAMPS=true`: send `word_timestamps=true&output=json` and check that each segment's `words`, where it has them, run in order (no word starting before the one before it) with no repeated words around the 30-second marks, and sit inside their segment. Expected exceptions, not failures: a segment with no `words` (its words were mostly more than 2 s outside it and `drop_far_segments()` removed them, or OpenVINO returned no timings for it), a segment a word short (text OpenVINO gave no timings for, or one word token spanning two segments), and a word up to 2 s outside a segment cut at a 30-second window edge. The benchmark's `text_mismatch`, `outside_segment` and `backwards` checks are the measured form of this.
- Cost and sanity on real media: `tests/real_audio/test_intel_word_benchmark.py` (gated by `RUN_REAL_ASR=1`, `RUN_ASR_BENCHMARK=1`, `ASR_BENCH_MEDIA` and `ASR_BENCH_SETTING=on|off`, which states the server's setting because `/status` does not report it). Run it once with the setting off and once on, against the same build; the second run writes the comparison. Its arithmetic is pinned by `tests/unit/test_word_bench_metrics.py`. Never run it under pytest-xdist. Set `ASR_BENCH_SAVE_RESPONSE=1` to also keep each word request's full response (`intel-words-response-<time>-rep<N>.json`) for an offline replay of word attachment; the report keeps only the first ten mismatched segments.

### 5. Verify Language Lock

- Verify that `lock_language=True` successfully propagates the detected language code of the first chunk to the remaining transcription iterations.
