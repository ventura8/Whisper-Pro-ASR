# Language Detection Priority Skill

Use this skill for scheduler/preemption changes affecting `/detect-language` (`/detectlang` alias) vs `/asr` (including `/v1/audio/...`) behavior.

## Objective

Preserve the intended policy:

1. Detect-language (`/detect-language` and `/detectlang`) is high priority and can preempt ASR.
2. FIFO is preserved within each priority tier where applicable.
3. Paused ASR does not resume while queued priority work still exists.
4. Priority execution can use available parallel unit capacity.
5. Detect-language tasks are not globally serialized for their full lifetime; only hardware acquisition order remains FIFO-aware.
6. Cloud ASR engines (CLOUD-WHISPER etc.) detect cloud-first: with a ready provider the detect route calls `initialize_task_context(..., preempt=False)`, `run_voting_detection` votes through `cloud_detection.CloudOnlyDetector` without a unit, UVR, or preemption, and only `CloudProvidersUnavailable` triggers `scheduler.request_priority_preemption()` (one-shot, consumes `THREAD_CONTEXT.priority_preemption_deferred`) plus the unit-scoped local path. Never let the cloud-only detector reach `CloudWhisperEngine.transcribe`/`_run_local` -- the task holds no unit.
7. Deferred priority tokens are uncounted: `wait_for_priority(preempt=False)` sets `THREAD_CONTEXT.priority_request_uncounted` and does not touch `STATE.priority_requests`; `request_priority_preemption()` counts then preempts; `release_priority()` decrements only counted tokens. The detect route resolves `cloud_detection_engine()` once and passes it as `run_voting_detection(..., cloud_engine=...)` -- do not add a second readiness check.
8. After a failed cloud scan only a priority task (`THREAD_CONTEXT.is_priority`) is relabelled `queued`/"Waiting for Priority Slot"; standard `/asr` auto-LD is left to `model_lock_ctx`. Votes collected before the cascade was exhausted are kept (`IS_CLOUD_UNAVAILABLE` marker in `language_detection_core._detect_segments`); an empty provider answer is a no-speech window.
9. `PRIVACY_MODE` / per-request `local_only` make `cloud_detection_engine()` return None and every cloud engine skip its providers (`cloud_request_policy`); `local_only` detect requests use a distinct coalescing key.

## Behavioral Scenarios to Validate

1. 1 ASR + 1 detect-language: ASR yields, detect completes, ASR resumes.
2. 2 ASR on 2 units + multiple detect-language: detect uses both units in parallel when available.
3. 3 busy accelerators (NPU + GPU + CUDA) + multiple detect-language: at least two detect tasks may overlap on borrowed units while FIFO is preserved for queued same-priority tasks.
4. Mixed bursts (ASR, many detect, ASR): no stuck waiting-hardware states.
5. Priority backlog drain: resume only after queued priority tasks are exhausted.
6. ASR stage checkpoints: ASR invokes cooperative yield before vocal separation and again immediately before inference starts.
7. CLOUD-WHISPER + active cloud transcription + priority detect: no `Priority task targeting unit` log, no UVR, no local engine load; with all providers down the deferred preemption fires once and the local path runs (`tests/inference/pipeline/test_cloud_priority_detection.py`).
8. Edge cases (standard-vs-priority relabel, partial votes, empty answers, single readiness check, uncounted deferred tokens, local_only, telemetry with isolated workers): `tests/inference/pipeline/test_cloud_detection_edge_cases.py`; engine-level shared state, thread safety, fallback routing and strict language codes: `tests/inference/engines/test_cloud_engine_edge_cases.py`.

## Validation Commands

```bash
.venv/bin/python -m pytest tests/inference/scheduler/priority/test_priority_concurrency.py tests/inference/scheduler/priority/test_priority_concurrency_core_tests.py tests/inference/scheduler/priority/test_priority_concurrency_extended_tests.py tests/inference/scheduler/priority/test_priority_fifo_ordering.py tests/inference/scheduler/priority/test_priority_fifo_ordering_regressions.py -q
.venv/bin/python -m pytest tests/inference/scheduler/test_scheduler.py tests/inference/scheduler/test_scheduler_priority_and_fifo.py tests/inference/scheduler/test_scheduler_pause_and_metadata.py -q
```

## Done Criteria

- Priority tests pass for liveness, fairness, and throughput.
- No deadlocks/timeouts under bursty mixed workloads.
- Multi-accelerator detect-language bursts prove the scheduler does not collapse to one priority task at a time.
- Stage-aware preemption tests confirm pre-vocal and pre-inference ASR yield checkpoints.
