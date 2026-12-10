# Day 7 Release Report — Production Hardening and End-to-End Integration

**Project:** VJ Assist AI Smart Support Ticket Classifier  
**Repository:** <https://github.com/Trinath8055/AIFullStackProject>  
**Release:** Day 7  
**Application version:** 0.7.0  
**Release date:** 2026-12-10  
**Branch:** `develop`  
**Commit message:** `Day 7: Production hardening and end-to-end integration`  
**Status:** Complete and verified

---

## 1. Objective

Day 7 hardens the existing Day 1–6 application for production-style operation
without rebuilding or removing working functionality. The release adds:

- configuration management through `config.json` and environment variables;
- structured JSON logging to the console and `logs/app.log`;
- batch prediction, model information, and retraining integration endpoints;
- validation, safe error handling, and request IDs;
- feedback ticket IDs and consolidated model metadata;
- automated tests that separate real-model integration from controlled mocks;
- updated README documentation and this release report.

All Day 1–6 routes and response contracts remain intact.

---

## 2. Features and Files

### New modules

| Path | Purpose |
| --- | --- |
| `app/logging_config.py` | JSON Lines formatter, console handler, rotating file handler, `log_event()` helper |
| `app/routes/day7.py` | `POST /predict-batch`, `GET /model-info`, `POST /retrain` |
| `app/schemas/day7.py` | Pydantic request/response models for Day 7 endpoints |
| `app/services/review_service.py` | Shared low-confidence queue routing with safe failure handling |
| `app/services/model_metadata.py` | Build, atomically write, and sync `artifacts/model_metadata.json` |
| `config.json` | Non-secret local defaults for paths, thresholds, logging, and batch size |
| `tests/test_config.py` | Configuration precedence, defaults, and validation tests |
| `tests/test_day7_api.py` | End-to-end Day 7 API, logging, queue, feedback, and retraining tests |

### Modified modules

| Path | Change |
| --- | --- |
| `config.py` | JSON + environment settings with validation; preserves existing constants and threshold helpers |
| `app/main.py` | Day 7 router, lifespan metadata sync, request middleware, safe exception handler, feedback ticket IDs, structured event logging |
| `feedback_log.py` | Optional validated `ticket_id` persisted with feedback |
| `review_queue.py` | Queue path from configuration; feedback ticket ID carried into the queue |
| `model_registry.py` | Registry, model, data, and report paths from configuration |
| `models/pipeline_predict.py` | Active model path from configuration |
| `retraining.py` | Training, report, model, queue, and registry paths from configuration |
| `reporting.py` | Reports directory from configuration |
| `train.py`, `train_model.py` | Training data/model paths from configuration |
| `main.py` | Day 1–7 smoke runner with temporary isolation for all write paths |
| `tests/conftest.py` | Isolates consolidated model metadata path |
| `tests/test_feedback.py` | Exact-key assertion updated for additive `ticket_id` field |

### Generated evidence

| Path | Purpose |
| --- | --- |
| `artifacts/model_metadata.json` | Active version snapshot: classes, thresholds, metrics, artifact, version count |
| `logs/app.log` | Runtime structured log, created at runtime and gitignored |
| `reports/day7_release_report.md` | This report |

---

## 3. API Summary

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/health` | Existing health check; now logged with request ID |
| `POST` | `/predict` | Existing Day 3 Naive Bayes prediction; contract unchanged |
| `POST` | `/predict/logistic` | Existing explainable Logistic Regression prediction; contract unchanged, shared queue routing |
| `POST` | `/predict-batch` | New: bounded multi-ticket inference with per-result confidence, probabilities, explanations, review flags, and queue status |
| `GET` | `/review-queue` | Existing review queue listing |
| `POST` | `/feedback` | Existing feedback storage; optional validated `ticket_id` |
| `POST` | `/retrain` | New: controlled-retraining alias; returns the actual report and `activated: false` |
| `GET` | `/model-info` | New: active version, artifact, classes, metrics, thresholds, supported labels, version count |
| `GET` | `/models/versions` | Existing registry listing |
| `POST` | `/models/retrain` | Existing controlled-retraining endpoint; preserved |
| `POST` | `/models/activate/{version_id}` | Existing validated activation; metadata is re-synced |

---

## 4. Configuration

Precedence: environment variables → explicit/default JSON → built-in defaults.

`VJ_CONFIG_PATH` selects an alternate JSON file. A missing default `config.json`
is allowed; a missing or malformed explicit path raises `ConfigurationError`.

Supported settings:

| JSON key | Environment variable | Default |
| --- | --- | --- |
| `model_artifact_path` | `VJ_MODEL_ARTIFACT_PATH` | `models/model.joblib` |
| `review_queue_path` | `VJ_REVIEW_QUEUE_PATH` | `data/review_queue/review_queue.json` |
| `feedback_path` | `VJ_FEEDBACK_PATH` | `logs/feedback.jsonl` |
| `model_registry_path` | `VJ_MODEL_REGISTRY_PATH` | `metadata/model_registry.json` |
| `model_metadata_path` | `VJ_MODEL_METADATA_PATH` | `artifacts/model_metadata.json` |
| `training_data_path` | `VJ_TRAINING_DATA_PATH` | `data/processed_tickets.csv` |
| `tickets_data_path` | `VJ_TICKETS_DATA_PATH` | `data/tickets.csv` |
| `reports_dir` | `VJ_REPORTS_DIR` | `reports` |
| `log_file` | `VJ_LOG_FILE` | `logs/app.log` |
| `confidence_threshold` | `VJ_CONFIDENCE_THRESHOLD` or `VJ_REVIEW_THRESHOLD` | `0.6` |
| `review_queue_threshold` | `VJ_REVIEW_QUEUE_THRESHOLD` | `0.65` |
| `model_version` | `VJ_MODEL_VERSION` | `v1-initial` |
| `logging_level` | `VJ_LOG_LEVEL` or `VJ_LOGGING_LEVEL` | `INFO` |
| `max_batch_size` | `VJ_MAX_BATCH_SIZE` | `100` (limit `1000`) |

Validation rejects non-finite or out-of-range thresholds, invalid log levels,
unsafe model-version identifiers, non-positive batch limits, blank paths, and
malformed JSON.

---

## 5. Structured Logging

- One JSON object per event, written to stderr and `logs/app.log`.
- Rotating file handler: 2 MB per file, three backups.
- Request ID accepted from a safe `X-Request-ID` header or generated as a UUID.
- `X-Request-ID` echoed on every response; `X-Content-Type-Options: nosniff` set.
- Logged event families: startup/shutdown, request completed/failed, prediction,
  queue enqueue/duplicate/failure, feedback submitted, review decision, flag,
  model activation, metadata sync, retraining start/completion/failure, and
  unhandled exception.
- Raw ticket text and reviewer free-text notes are not logged.
- Unexpected exceptions return a generic JSON `500` with the request ID and no
  stack trace.

---

## 6. Persistence and Safety

### Review queue and feedback

- Review queue remains deduplicated by normalized ticket text; existing reviewer
  decisions are preserved.
- Queue records include stable ticket IDs, confidence, source, status, reviewer,
  timestamps, and optional corrected labels.
- Feedback remains append-only JSONL.
- Optional `ticket_id` is validated (safe identifier characters, maximum 100
  characters), persisted with the record, and carried into queue mirroring.
- Feedback and queue writes remain atomic where applicable; storage failures do
  not turn a successful prediction into an error.

### Batch safety

- All inference completes before any queue write.
- A mid-batch failure returns a generic `500` and leaves the queue unchanged.
- Malformed, empty, oversized, or duplicate input is rejected with `422` before
  inference.
- Low-confidence results below `0.65` are queued idempotently.

### Controlled retraining

- `/retrain` delegates to the existing approved-feedback-only `run_retraining()`
  implementation.
- Only approved records with a corrected label and reviewer can be used.
- The fixed held-out split is preserved; approved feedback is merged into the
  training portion only.
- A new versioned artifact is written and registered as **inactive**.
- The response always reports `activated: false`; the active version is
  unchanged.
- On failure, partial artifacts are removed and the previous active model stays
  active.
- Consolidated metadata is re-synced after retraining and activation. The
  snapshot write is idempotent: an unchanged restart preserves the existing
  timestamp and file bytes.

---

## 7. Error Handling

| Condition | Result |
| --- | --- |
| Blank/missing/malformed single prediction text | `422` |
| Empty/oversized/malformed/duplicate batch | `422` |
| Unsafe `ticket_id` | `422` |
| Missing model artifact for prediction/batch/model-info | `503` |
| Missing active artifact for model-info | `503` |
| Unsupported retraining action | `422` before training |
| No approved corrected feedback | `422`; active model unchanged |
| Unknown review ticket or model version | `404` |
| Invalid state transition | `409` |
| Storage failure | `500` with a generic message |
| Unexpected endpoint failure | `500` with request ID, no stack trace or private detail |
| Invalid configuration | Startup `ConfigurationError` naming the setting |

---

## 8. Verification

### Automated tests

```text
.\.venv\Scripts\python.exe -m pytest -q
266 passed, 1 warning in 15.61s
```

The warning is the upstream Starlette/httpx `TestClient` deprecation notice. It
does not indicate a test failure.

Test composition:

| Area | Tests |
| --- | ---: |
| Preserved Day 1–6 suite | 225 |
| `tests/test_config.py` | 17 |
| `tests/test_day7_api.py` | 24 |
| **Total** | **266** |

Day 7 coverage includes:

- configuration precedence and rejection of invalid values;
- real `/model-info` against the saved registry and pipeline;
- real two-ticket `/predict-batch` inference;
- low-confidence queue insertion, duplicate handling, and pending listing;
- batch validation, oversized batches, duplicate IDs/text, missing model;
- no partial queue writes when inference fails mid-batch;
- feedback `ticket_id` persistence and invalid-ID rejection;
- unsupported `/retrain` action with no artifact write;
- no-approved-feedback `422` with the active model unchanged;
- real end-to-end retraining with a new inactive version and metadata sync;
- structured JSON logging and exclusion of raw ticket text;
- safe generic `500` responses with request IDs;
- OpenAPI registration of Day 7 schemas and routes.

### Real versus mocked tests

- **Real integration:** health, model-info, batch prediction, end-to-end
  retraining, metadata sync, feedback persistence. These use the actual saved
  TF-IDF + Logistic Regression artifact and real HTTP/file storage.
- **Controlled mocks:** deterministic low-confidence score, mid-batch failure,
  missing model path, and unexpected endpoint failure. HTTP behavior, queue
  storage, feedback storage, and response validation remain real.
- **Configuration/logging tests:** temporary JSON files, environment variables,
  and temporary log files; no production evidence is modified.

### Smoke runner

```text
.\.venv\Scripts\python.exe main.py
Smoke checks passed.
```

The smoke run exercises all Day 1–7 routes, including a real batch request, a
rejected unsupported retraining action, and a valid feedback record. Queue,
feedback, registry, model, report, and metadata writes are redirected to a
temporary directory; the dashboard preview evidence file is refreshed from the
real, read-only feedback log.

### Current active model

```text
Active version:   v1-initial
Artifact:         models/model.joblib
Architecture:     TF-IDF + Logistic Regression
Classes:          Account, Billing, General, Technical
Review threshold: 0.60
Queue threshold:  0.65
Registered versions: 2 (v1-initial active; v2-... inactive)
```

---

## 9. Artifact and Documentation Locations

| Item | Location |
| --- | --- |
| Application configuration | `config.json`, `config.py` |
| Structured runtime log | `logs/app.log` |
| Active model | `models/model.joblib` |
| Model registry | `metadata/model_registry.json` |
| Consolidated metadata | `artifacts/model_metadata.json` |
| Review queue | `data/review_queue/review_queue.json` |
| Feedback log | `logs/feedback.jsonl` |
| Retraining reports | `reports/retraining_report_*.json` |
| Day 7 tests | `tests/test_config.py`, `tests/test_day7_api.py` |
| Main documentation | `README.md` |
| Release report | `reports/day7_release_report.md` |

---

## 10. Outstanding Issues and Limitations

1. **Local file storage.** Configuration, feedback, queue, registry, and
   metadata are local files without database transactions or multi-process
   locking.
2. **No authentication or authorization.** Reviewer decisions, retraining, and
   activation are unauthenticated. Bind the API to `127.0.0.1` for local use.
3. **Synchronous retraining.** Training runs inside the HTTP request and can
   block other requests; a production deployment should use a background worker.
4. **Operational logging is not an audit trail.** The rotating log can be edited
   or deleted by anyone with filesystem access.
5. **Process-local activation.** The inference cache is cleared in the current
   process only; other workers need a restart or shared activation state.
6. **Joblib trust boundary.** Model artifacts can execute code when loaded; only
   trusted artifacts generated by this project should be used.
7. **Demonstration-scale data.** The project still has only 32 cleaned tickets
   and an 8-row holdout. Day 7 hardens the application, but it does not claim
   production-grade model quality.

---

## 11. Final Status

Day 7 is complete: all required endpoints are implemented and documented, the
configuration and logging layers are active, persistence and retraining safety
are preserved, 266 tests pass, the in-process smoke runner passes, and no Day
1–6 functionality was removed or rebuilt.
