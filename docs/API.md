# API Reference

## Endpoints

## Endpoint Treatment Policy

Request handling is normalized into two execution classes:

- **Standard ASR class**: `/asr`, `/v1/audio/transcriptions`, `/v1/audio/translations`
  - Same scheduler priority (standard)
  - Same preprocessing/inference pipeline
  - `/v1/audio/translations` forces `task=translate`
- **Priority Language-ID class**: `/detect-language`, `/detectlang`
  - Same scheduler priority (high)
  - Same language-detection pipeline

Operationally, `/v1/audio/...` is treated as an OpenAI-compatible surface over the same ASR core behavior used by `/asr`.

### `GET /`

Health check and dashboard entry point. Returns JSON with service identity when called programmatically, or renders the HTML monitoring dashboard when accessed via browser (`Accept: text/html`).

### `GET /status`

Returns hardware pool status, active sessions, telemetry history, and version.

Three version-ish fields travel together: `version` is the bare release number (`"1.4.0"`),
`edition` names the image variant (`"nvidia-intel"`, `"full"`, ...), and `version_display`
combines the two (`"1.4.0 nvidia-intel"`). **Prefer `version_display` when showing a version
to a person** -- two hosts on the same release can be running different images, and only that
field distinguishes them.

Each entry in `hardware_units` carries `asr_execution` and `uvr_execution`, describing where
that stage actually runs on that unit — `device`, `accelerated`, `fallback` (an accelerator
unit whose work landed on the CPU), and `measured` (read from a loaded engine, rather than
resolved from configuration). A unit in the pool is where a task is *dispatched*; these say
where it executed, which differs whenever the engine has no backend for that silicon.

`asr_engine` names the engine and `supported_asr_engines` lists every accepted value,
including `PARAKEET` and `CANARY`. When a NeMo engine runs, `engines.nemo` says which model:
`model` (e.g. `nemo-parakeet-tdt-0.6b-v3`), its pinned `revision`, `quantization`,
`companion_device`, and the `languages` it transcribes itself -- everything else goes to its
Whisper companion. The engine name alone does not identify the model, so benchmark reports
record this block.

**Ordering Guarantee**: Returned task lists are sorted by task start/arrival time (`start_time`, then `task_id`) so dashboard and API consumers observe a stable FIFO chronology.

### `POST /detect-language`

Detect audio language with **High Priority**. All ingested audio is automatically standardized to **16kHz, mono, 16-bit PCM WAV** before entering the voting consensus, ensuring maximum compatibility across Intel iGPU/NPU and NVIDIA backends.

`/detectlang` is a compatibility alias with identical behavior.

**Concurrency Semantics**:

- Priority requests can run in parallel across multiple accelerators when units are available or borrowed.
- Under hardware saturation, detect-language can preempt standard ASR work at cooperative checkpoints.
- Priority synchronization waits remain indefinite under saturation and do not fail just because a scheduler timeout elapses; requests stay queued until handoff is available.

**Parameters**: `audio_file` (upload) OR `local_path` (server path)

**Success Response (JSON)**:

| Field | Type | Description |
| :--- | :--- | :--- |
| `detected_language` | string | ISO 639-1 code (e.g. `en`) |
| `language_code` | string | The same code, or `und` when no language is clear. Bazarr decides by this field |
| `language_name` | string | Full English name (e.g. `english`) |
| `confidence` | float | 0.0 to 1.0 confidence score |
| `voting_details` | dict | Weights for all detected candidates |

**Observability**: Task status is visible on the dashboard with a `translate` icon and `/detect-language` label.

```bash
curl -X POST -F "audio_file=@movie.mp4" http://localhost:9000/detect-language

# Alias (same behavior)
curl -X POST -F "audio_file=@movie.mp4" http://localhost:9000/detectlang
```

### `POST /asr`

Transcribe audio to SRT/VTT/JSON with optional speaker diarization. All incoming media is automatically standardized to **16kHz Mono WAV** via an optimized FFmpeg pipeline before inference.

**Concurrency Semantics**:

- ASR tasks follow FIFO order within standard-priority tier.
- ASR can be temporarily paused/resumed to honor queued high-priority detect-language requests.
- Cooperative preemption checkpoints exist before vocal separation, during HQ-prep FFmpeg progress, and before inference starts.
- Hardware acquisition waits until a unit is available; scheduler timeouts do not terminate queued work.

**Input Precedence**:

- If `local_path` is readable inside the service container (volume mapping works), the request uses that path directly and skips upload materialization.
- If `local_path` is unavailable, a readable `video_file` inside the approved roots is used directly without upload materialization.
- Media volume mounts are optional. When neither mapped path resolves, the uploaded `audio_file` is materialized under a writable temp dir (`TEMP_DIR`, falling back to `PERSISTENT_TEMP_DIR` if needed).
- If neither path is usable, the service falls back to the uploaded payload (`audio_file`/`file`) when present.

**Approved roots**. A `local_path` is only read when it resolves under an approved root, so
this is what a request may ask the service to open on its behalf. The roots are the temp and
persistent directories, the working directory, anything listed in `WHISPER_APPROVED_ROOTS`
(comma-separated), and — by default — every non-system bind mount the container has, which is
what makes a mounted media library work without further configuration. The auto-approved
mounts are named in a startup log line. Set `WHISPER_AUTO_APPROVE_MOUNTS=false` to drop that
last source and confine local-path reads to `WHISPER_APPROVED_ROOTS`; deployments that rely on
local-path optimisation must then list their media roots explicitly.

**Parameters**:

| Param | Type | Default | Description |
| ------- | ------ | --------- | ------------- |
| `audio_file` | file | - | Binary upload |
| `local_path` | string | - | Server file path (faster) |
| `task` | string | `transcribe` | `transcribe` or `translate` |
| `language` | string | auto | Source language (`en`, `es`, etc.) |
| `output` | string | `srt` | `srt`, `vtt`, `txt`, `tsv`, or `json`. `response_format` is accepted as an alias (OpenAI-compatible clients send this name); its `text` and `verbose_json` values map to `txt` and `json` respectively. |
| `initial_prompt` | string | config | Context prompt to guide transcription. `prompt` is accepted as an alias (the field name OpenAI SDKs send); `initial_prompt` takes precedence if both are provided. |
| `vad_filter` | bool | `true` | Enable Voice Activity Detection filtering |
| `word_timestamps` | bool | `false` | Include word-level timestamps. On `INTEL-WHISPER` this needs `INTEL_WORD_TIMESTAMPS=true` on the server; without it the response carries segment timings only. An `INTEL-WHISPER` JSON answer that carries words also has a top-level `word_lead_corrected_sec`: the lead already added back to its word times (the configured `INTEL_WORD_LEAD_SEC`, the most any word moved, since a word near the end of its audio moves less; `0` when that correction is off), so a client that corrects word times itself doesn't do it twice. |
| `vad_filter` | bool | `true` | Enable Voice Activity Detection filtering. On `INTEL-WHISPER`, segment times are corrected only when this is on, `INTEL_SEGMENT_TIMING` is on (the default), and VAD succeeded; otherwise they are the decoder's own. |
| `word_timestamps` | bool | `false` | Include word-level timestamps. If the words of one window cannot be timed, its segments have an empty `words` list |
| `subtitle_highlight_words` | bool | `false` | Highlight active word in SRT/VTT (enables `word_timestamps` automatically) |
| `diarize` | bool | `false` | Enable speaker diarization (WhisperX) |
| `min_speakers` | int | - | Minimum expected speakers (diarization) |
| `max_speakers` | int | - | Maximum expected speakers (diarization) |
| `hf_token` | string | config | Hugging Face token (required for diarization) |
| `max_line_width` | int | - | Max characters per subtitle line |
| `max_line_count` | int | - | Max lines per subtitle block |
| `clean_audio` | bool | - | Enable/disable vocal isolation (WhisperX prep). Canonical parameter: overrides `vocal_separation` and `enable_vocal_separation`. If omitted, falls back to `ENABLE_VOCAL_SEPARATION`. |
| `encode` | bool | `true` | When `false`, the input is treated as raw 16 kHz mono s16le PCM (Bazarr compatibility); FFmpeg still runs, using the raw-PCM input flags instead of format auto-detection |

**Bazarr raw PCM (`encode=false`)**:

- Bazarr may send pre-standardized PCM with `encode=false`.
- The service still runs FFmpeg in that case, passing the raw-PCM format flags (`-f s16le -ar 16000 -ac 1`) so the headerless input can be decoded — this differs from `encode=true` only in the flags passed to FFmpeg, not in whether FFmpeg runs.
- `encode=true` (default) runs the normal FFmpeg standardization path to 16 kHz mono WAV with format auto-detection.
- A readable `local_path` or `video_file` is treated as the original media container and takes precedence over a bypassed upload. Raw-PCM flags are cleared for that mapped path so FFmpeg uses container auto-detection rather than interpreting it as headerless PCM.

**Vocal Isolation (`clean_audio`) precedence**:

When using vocal isolation (UVR/WhisperX prep), the request parameter precedence is:

1. `clean_audio` (canonical, when explicitly provided)
2. `vocal_separation` (legacy alias)
3. `enable_vocal_separation` (legacy alias)
4. `ENABLE_VOCAL_SEPARATION` (runtime default when no request params are provided)

This precedence only controls whether the vocal isolation/prep stage runs; it does not change the `encode` raw-PCM behavior. A request that turns isolation on runs it even when `ENABLE_VOCAL_SEPARATION=false`: the transcription path forces the isolation it decided on, as language detection already did.

**Speaker Diarization**:
When `diarize=true`, the service runs the WhisperX post-processing pipeline:

1. **Alignment**: Aligns transcription segments to audio using `whisperx.align`.
2. **Diarization**: Identifies speakers using `whisperx.diarize.DiarizationPipeline` (requires `DIARIZATION_HF_TOKEN` or request `hf_token`).
3. **Speaker Assignment**: Maps speaker IDs to segments via `whisperx.assign_word_speakers`.

Output formats (SRT, VTT, TXT, TSV) will include speaker labels (e.g., `[SPEAKER_00]: Hello world`).

**Subtitle Customization**:
Use `max_line_width` and `max_line_count` to control subtitle layout for SRT and VTT formats:

- `max_line_width=42` wraps text at 42 characters per line.
- `max_line_count=2` limits each subtitle block to 2 lines maximum.

**Subtitle Filename & Plex AI Tagging**:
All subtitle responses are returned with a structured filename of the form `<source>.<language>-ai.<format>` (e.g. `movie.en-ai.srt`, `episode.es-ai.vtt`). The `-ai` regional suffix uses the ISO 3166-1 country code for **Anguilla** (`AI`), which Plex maps via its regional layout parser to display as **`<Language> (AI)`** — e.g. `English (AI)`, `Spanish (AI)`. This correctly labels both transcriptions and translations in all target languages without falling back to `xx (Unknown)`.

**Observability**:

- **Live Stream**: Monitor progress via real-time SRT stream on the dashboard.
- **Persistence**: Completed transcriptions are saved to persistent history for download.
- **Hardware Selection Log**: Before inference begins, the runtime logs which hardware unit (`unit_id`) will execute the transcription/translation task.
- **Performance Auditing**: JSON responses include a `performance` object with `queue_sec`, `isolation_sec`, and `inference_sec`.
- **Iconography**: Identified on the dashboard with a `record_voice_over` icon and `/asr` label.

**Error Codes**:

- `400`: Malformed request or media format standardization failed.
- `503`: Inference engine unavailable or warming up.

```bash
# Local file (fast)
curl -X POST "http://localhost:9000/asr?local_path=/movies/avatar.mkv&language=en"

# Upload
curl -X POST -F "audio_file=@video.mp4" http://localhost:9000/asr

# With speaker diarization
curl -X POST -F "audio_file=@meeting.mp3" "http://localhost:9000/asr?diarize=true&min_speakers=2&max_speakers=5"

# With custom subtitles
curl -X POST -F "audio_file=@video.mp4" "http://localhost:9000/asr?output=vtt&max_line_width=42&max_line_count=2"

# With ASR tuning
curl -X POST -F "audio_file=@video.mp4" "http://localhost:9000/asr?initial_prompt=Medical%20terminology&vad_filter=true&word_timestamps=true"
```

### `POST /v1/audio/translations`

OpenAI-compatible translation endpoint. Behaves identically to `/asr` with `task=translate`. Accepts the same parameters.

### `POST /v1/audio/transcriptions`

OpenAI-compatible transcription endpoint. Behaves identically to `/asr` with `task=transcribe` defaults and accepts equivalent parameters.

**OpenAI SDK compatibility**: both endpoints accept the multipart field name `file` (OpenAI SDKs' upload field) as an alias for `audio_file` (Bazarr's field name) — if both are sent in the same request, `audio_file` takes precedence. They also accept `model` (any value; the service has one active model and the field is accepted but not used to select it), `prompt` (alias for `initial_prompt`), and `response_format` (alias for `output`, including the OpenAI-spec values `text` and `verbose_json`). `temperature`, `timestamp_granularities[]`, and `stream` are accepted and ignored — sending them (as most OpenAI client libraries do by default) will not fail the request.

---

## Error responses

The transcription and language-detection routes (`/asr`, `/v1/audio/*`, `/detect-language` and its `/detectlang` alias) and, for the exceptions they handle, the log download and the settings update (`GET /logs/download`, `POST /system/settings`) turn an exception into JSON, `{"error": "<message>"}`, with the HTTP status below. A failed language detection adds `"detected_language": "und"` and `"language_code": "und"`, because Bazarr reads those fields without checking the status. Other refusals keep their own bodies, such as authentication, request validation, size limits, a route's own 404 for an unknown id, or the log download's `Log file not found` when no log file exists yet (no exception and nothing internal in it).

| status | when | message |
| --- | --- | --- |
| `400` | a `ValueError`; transcription and language detection only. It's meant for the caller's input, and is usually something they can fix | the `ValueError`'s own text, e.g. what was wrong with `task` |
| `404` | a file is missing (`FileNotFoundError`), usually the one the request named | `Not found (error id 1a2b3c4d)` |
| `500` | anything else, including a `ValueError` on the log-download and settings routes | `Service error (error id 1a2b3c4d)` |

Since 2026-12-15, `404` and `500` bodies carry no exception text: it could name internal paths. The 8-character error id appears in the service log: a `500` at ERROR with the full exception and traceback; a `404`, a client-side condition, at WARNING with the exception (its traceback at DEBUG). Quote it when reporting a problem. Before that change, those bodies were `Service Error: <exception>` and the bare exception text.

## System Management Endpoints

### `GET /analytics`

Returns cumulative and daily breakdown of task counts and durations separated by category (`asr`, `detectlang`, and `audio`). When accessed via browser (`Accept: text/html`), renders a dedicated analytics dashboard with interactive charts and an **Export Data** action that downloads the currently rendered analytics payload as JSON.

```bash
# JSON response
curl http://localhost:9000/analytics

# HTML dashboard (open in browser)
http://localhost:9000/analytics
```

#### JSON Response Schema

The response contains structured cumulative and daily statistics. Each breakdown segments tasks and processing durations (seconds) into three categories corresponding to endpoint scopes:

- `asr`: Transcription tasks triggered via `/asr`.
- `detectlang`: Language ID tasks triggered via `/detect-language`.
- `audio`: OpenAI-compatible transcription or translation calls under `/v1/audio/...`.

**Example Payload**:

```json
{
  "cumulative": {
    "all_time": 150.0,
    "today": 150.0,
    "this_month": 150.0,
    "this_year": 150.0,
    "count_all_time": 3,
    "count_today": 3,
    "asr": {
      "count": 1,
      "duration": 60.0
    },
    "detectlang": {
      "count": 1,
      "duration": 40.0
    },
    "audio": {
      "count": 1,
      "duration": 50.0
    }
  },
  "daily": {
    "2026-06-21": {
      "count": 3,
      "duration": 150.0,
      "asr": {
        "count": 1,
        "duration": 60.0
      },
      "detectlang": {
        "count": 1,
        "duration": 40.0
      },
      "audio": {
        "count": 1,
        "duration": 50.0
      }
    }
  }
}
```

### `POST /system/client-error`

Used by the dashboard to report its own uncaught JS errors. The body is JSON such as `{"kind": "error", "page": "/analytics"}` and may be at most 4 KB. `kind` is `error` or `unhandledrejection`; `page` is the dashboard's path: `/` or `/dashboard`, or `/analytics` or `/system/analytics`. Anything else is reported as `other`. The endpoint always returns `204`, whether or not anything was reported. When crash reporting is on (the default), it sends a `dashboard.js_error` event to Better Stack with the `kind` and a `page` tag of `dashboard`, `analytics` or `other`. Any other field, such as a message, is never forwarded. An empty, malformed or oversized body, or a report beyond 30 per minute, produces no event. When reporting is turned off, it does nothing. See [OBSERVABILITY.md](OBSERVABILITY.md).

### `GET/POST /system/settings`

View or update service settings at runtime.

**GET**: Returns current configuration values (`ASR_MODEL`, `ASR_DEVICE`, `ASR_ENGINE`, `TELEMETRY_RETENTION_HOURS`, `LOG_RETENTION_DAYS`, and `CRASH_REPORTING` as `{"enabled": bool, "locked": bool}`; `locked` is true when `SENTRY_ENABLED=false` forces it off).

**POST** (JSON body):

| Field | Type | Description |
| :--- | :--- | :--- |
| `ASR_MODEL` | string | Update the active model (triggers reload) |
| `ASR_DEVICE` | string | Update inference target |
| `telemetry_retention_hours` | int | Telemetry history retention |
| `log_retention_days` | int | Retention of this service's rotated logs, in days; other files in the log directory are never removed |
| `crash_reporting_enabled` | bool | Turn Better Stack crash reporting on or off now; saved across restarts. `400` if not a boolean, `409` when enabling while `SENTRY_ENABLED=false`, `500` when the choice cannot be saved (turning it off still takes effect) or reporting cannot start |

```bash
# View settings
curl -H "X-API-Key: <ADMIN_KEY>" http://localhost:9000/system/settings

# Update model
curl -X POST -H "Content-Type: application/json" -H "X-API-Key: <ADMIN_KEY>" \
  -d '{"ASR_MODEL": "Systran/faster-whisper-large-v3"}' http://localhost:9000/system/settings
```

### `GET /history`

Retrieves the full list of completed and active tasks from persistent storage.

```bash
curl -H "X-API-Key: <KEY>" http://localhost:9000/history
```

### `POST /system/history/clear`

Purges all task records from the history manager. Answers `500` when a file could not be deleted, so the purge can be repeated.

```bash
curl -X POST -H "X-API-Key: <ADMIN_KEY>" http://localhost:9000/system/history/clear
```

### `POST /system/cleanup`

Manually triggers removal of old temporary audio files and transient assets.

```bash
curl -X POST -H "X-API-Key: <ADMIN_KEY>" http://localhost:9000/system/cleanup
```

### `GET /logs/download`

Downloads the system log file (`whisper_pro.log`) with forced flush-to-disk and zero-caching headers for guaranteed freshness. The log is read atomically into memory before the response is sent, preventing `RuntimeError: Response content longer than Content-Length` failures that could occur when the log file is written to during an active streaming download.

```bash
curl -H "X-API-Key: <ADMIN_KEY>" -O http://localhost:9000/logs/download
```

### `GET /help`

API discovery endpoint. Returns a list of all available endpoints and a link to the Swagger documentation.

```bash
curl http://localhost:9000/help
```

---

## Security & Access Control

### Authentication (`API_KEY` & `ADMIN_API_KEY`)

When configured via environment variables, the service supports API key authentication:

- **`API_KEY`**: Secures transcription, language detection, status, and history endpoints.
- **`ADMIN_API_KEY`**: Distinct administrative credential that must be set explicitly. Secures `/system/settings`, `/system/history/clear`, `/system/telemetry/clear`, `/system/cleanup`, and `/logs/download`. It does not fall back to `API_KEY`.

Pass the key using either standard header:

```bash
# Using X-API-Key header
curl -H "X-API-Key: <KEY>" http://localhost:9000/status

# Using Authorization Bearer header
curl -H "Authorization: Bearer <KEY>" http://localhost:9000/status
```

### CORS Configuration (`CORS_ORIGINS` & `CORS_ALLOW_ALL`)

- **`CORS_ORIGINS`**: Comma-separated list of allowed cross-origin URLs (e.g. `http://localhost:3000,https://app.example.com`).
  - This controls what browsers are allowed to read (i.e. it affects CORS response headers such as `Access-Control-Allow-Origin` via CORSMiddleware).
- **`CORS_ALLOW_ALL`**: Set to `true` to enable wildcard CORS (`*`). Defaults to `false` for defense-in-depth against cross-origin data exfiltration.
  - Wildcard CORS does **not** disable administrative anti-CSRF protection.
- **Unauthenticated administrative mutations**: If `ADMIN_API_KEY` is not configured, state-changing admin endpoints require an `Origin` or `Referer` header and validate it against the request host / trusted origins; missing both returns `403`.

### Model Allowlist & Validation (`ALLOWED_MODELS`)

To prevent arbitrary model downloads and model supply chain attacks, runtime model changes via `/system/settings` are restricted to:

- Standard Faster-Whisper / OpenAI models (`tiny`, `tiny.en`, `base`, `base.en`, `small`, `small.en`, `medium`, `medium.en`, `large`, `large-v1`, `large-v2`, `large-v3`, `large-v3-turbo`, `turbo`, `distil-*`).
- Official model repositories (`Systran/faster-whisper-*`, `openai/whisper-*`, `guillaumekln/faster-whisper-*`, `deepdml/faster-whisper-*`).
- Local system models in `/app/system_models`, `/models`, `model_cache`.
- Additional custom models specified in the `ALLOWED_MODELS` environment variable (comma-separated).

---

## Bazarr Integration

1. Settings → Providers → Whisper
2. Endpoint: `http://<IP_OR_HOSTNAME>:9000`
3. Read Timeout: `54000` (for long movies)

When Bazarr sends `encode=false` with an uploaded audio stream, the service expects raw 16 kHz mono s16le PCM and runs FFmpeg normalization using raw-PCM input flags. If a readable mapped `local_path` or `video_file` takes precedence, it is treated as a media container and uses FFmpeg format auto-detection instead.

Some Bazarr builds send the media path as a JSON object key (for example `{"/tv/show.mkv": ""}`) instead of a `local_path` field. The service recovers those paths for processing and dashboard history display, including failed tasks where history retains normalized request metadata, error payloads, and execution logs.

## Subtitle Edit Integration

1. Video → Audio-to-text (Whisper)
2. Provider: `OpenAI / Custom`
3. URL: `http://<IP>:9000/v1/audio/transcriptions`
