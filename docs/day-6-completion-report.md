# Day 6 Completion Report

## Scope

Day 6 adds a human-in-the-loop review queue, reviewer decisions, a model version
registry, controlled retraining from approved feedback only, safe model
activation, and retraining reports. Day 1–5 routes, response contracts, and
stored data were preserved.

## Baseline and final test result

- Day 1–5 baseline before Day 6: **174 passed**, one upstream
  Starlette/httpx deprecation warning.
- Final full suite: **225 passed**, one upstream Starlette/httpx deprecation
  warning.
- Day 6 adds **51 tests** across four files; all 174 pre-existing tests still
  pass.
- The saved full-suite output is in `reports/day6_pytest_output.txt`.
- Day 6 evidence run output is in `reports/day6_smoke_output.txt`.
- No commit or push was performed.

## Requirement matrix

Status values are exactly **PASS**, **FAIL**, or **NOT IMPLEMENTED**.

| # | Requirement | Status | Actual evidence |
| ---: | --- | --- | --- |
| 1 | Review records contain `ticket_id`, `text`, `predicted_category`, `confidence`, `source`, `suggested_label`, `status`, `reviewer`, `review_comment`, `created_at`, `reviewed_at`. | PASS | `review_queue._validate_record()` requires and returns all eleven fields; `ReviewQueueRecord` exposes the same shape. Actual records are in `data/review_queue/review_queue.json`. |
| 2 | Auto-enqueue predictions below a configurable threshold (example `0.65`). | PASS | `config.REVIEW_QUEUE_THRESHOLD` defaults to `0.65` with `VJ_REVIEW_QUEUE_THRESHOLD`; `POST /predict/logistic` queues lower-confidence results silently. Actual five demo predictions below `0.65` were queued. |
| 3 | Capture user-flagged misclassifications. | PASS | `POST /review-queue/flag` and `review_queue.enqueue_user_flag()`; two actual demo flags enriched existing pending records. |
| 4 | Capture disputed/corrected Day 5 feedback. | PASS | `review_queue.import_feedback()` and `POST /review-queue/import-feedback`; one actual corrected feedback record was imported as `pending`. |
| 5 | Prevent duplicate queue records. | PASS | Dedupe uses normalized ticket text; tests cover prediction/flag/import duplicates. The demo flag calls returned `created=false` for existing texts. |
| 6 | New records start `pending`. | PASS | `enqueue_prediction()` writes `"status": "pending"`; tests and actual queue records confirm it. |
| 7 | Preserve existing records and decisions. | PASS | Writes validate then atomically replace the queue; duplicate submissions never rewrite terminal decisions. Tests cover append/duplicate behavior. |
| 8 | Handle missing and empty queue files. | PASS | `review_queue.load_queue()` returns `[]` for a missing or zero-byte file; `test_missing_and_empty_queue_files_are_valid`. |
| 9 | Add `GET /review-queue`. | PASS | Implemented in `app/main.py`; supports optional `?status=` filtering and returns `422` for an invalid status. |
| 10 | Add `POST /review-queue/{ticket_id}/approve`, `reject`, and `defer`. | PASS | All three routes implemented and covered by `tests/test_day6_api.py`. |
| 11 | Record reviewer, comment, timestamp, and status. | PASS | `apply_action()` sets `reviewer`, `review_comment`, `reviewed_at`, and `status`; approved/rejected records require a reviewer and timestamp. |
| 12 | Validate reviewer/action inputs. | PASS | Blank reviewer, invalid label, invalid confidence, missing text, and unknown field values are rejected; HTTP paths return `422` or `404`. |
| 13 | Prevent invalid status transitions. | PASS | `pending -> approved/rejected/deferred`, `deferred -> approved/rejected`; approved/rejected are terminal. Invalid transitions return `409`; tests cover all terminal/deferred cases. |
| 14 | Only approved records with an explicit valid corrected label are retraining-eligible. | PASS | `approved_training_records()` excludes non-approved records and approved records without `suggested_label`; the predicted label is never used as a fallback. Tests verify this. |
| 15 | Import Day 5 feedback without modifying it or auto-approving it. | PASS | Import only reads `logs/feedback.jsonl`; imported records stay `pending` with `reviewer=null` and `reviewed_at=null`. Tests compare feedback bytes before and after. |
| 16 | Distinguish predicted from corrected labels. | PASS | `predicted_category` stores the model label; `suggested_label` stores only a human correction. The actual queue records show both. |
| 17 | Create `metadata/model_registry.json`. | PASS | The file exists with `v1-initial` and `v2-20261209T055309729633Z`. |
| 18 | Register the existing model as the initial version. | PASS | `v1-initial` points to `models/model.joblib` and is active; registration is idempotent. |
| 19 | Register every successful retrain as a new version. | PASS | One real retrain created `v2-...`; a test runs retraining twice and verifies `v1`, `v2`, and `v3` are all registered. |
| 20 | Never overwrite model artifacts. | PASS | New names use the version ID; `run_retraining()` refuses an existing artifact path. Tests verify the original artifact bytes remain and both retrained files still exist after a second run. |
| 21 | Track the active version separately. | PASS | `active_version_id` plus per-version `active` flags are validated for consistency; activation changes only the pointer/flags. |
| 22 | Add `GET /models/versions`. | PASS | Implemented and tested; actual response lists both versions and the active one. |
| 23 | Add `POST /models/retrain`. | PASS | Implemented; the actual call returned `200` and wrote the report and inactive artifact. |
| 24 | Add `POST /models/activate/{version_id}`. | PASS | Implemented; validates the artifact, updates the active pointer, and clears the inference cache. Unknown versions return `404`; invalid artifacts return `422` without changing the active model. |
| 25 | Retrain from original data plus approved corrected feedback only. | PASS | `retraining.py` loads `data/processed_tickets.csv` and merges `approved_training_records()` only. Actual run: 24 original train + 3 approved = 27. |
| 26 | Deduplicate retraining feedback. | PASS | Normalized feedback text is skipped if already in train, duplicated in feedback, or blank. Actual run and tests record skipped counts. |
| 27 | Avoid holdout leakage. | PASS | The deterministic 8-row holdout is recreated; any feedback text matching holdout text is skipped. Test `test_retraining_skips_duplicate_and_holdout_feedback` passes. |
| 28 | Reproducible seed. | PASS | The split uses `random_state=42`; the pipeline uses its fixed `random_state=42`. Repeated demo predictions are stable. |
| 29 | Handle missing classes and insufficient data. | PASS | Retraining rejects fewer than two classes, missing holdout classes in the active model, and missing holdout classes in the new training set; tests cover a one-class dataset and a simulated fit failure. |
| 30 | Save a separate retrained artifact. | PASS | Actual artifact: `models/ticket_model_v2-20261209T055309729633Z.joblib`; `models/model.joblib` is unchanged. |
| 31 | Evaluate old and new models on the same holdout. | PASS | Both are evaluated on the same 8 rows from the fixed split. The report's old metrics match an independent evaluation of the old artifact. New/old label sets are pinned to the old model's classes. |
| 32 | Never auto-activate a retrained model. | PASS | `run_retraining()` registers with `activate=False`; actual retraining left `v1-initial` active and `v2-...` inactive. |
| 33 | Preserve the active model on failure. | PASS | On exception the registry is restored and any partial artifact is removed. Tests assert the active version, original artifact bytes, and no new model file after fit, dump, or validation failure. |
| 34 | Report accuracy, macro precision, macro recall, macro F1, and per-class metrics. | PASS | Report includes all four metrics, `per_class` with precision/recall/F1/support, labels, confusion matrix, and sample count. |
| 35 | Do not claim improvement without evidence. | PASS | Actual old/new metrics were identical; the README and this report explicitly state that no improvement is claimed. |
| 36 | Write `reports/retraining_report_YYYYMMDD_HHMMSS.json` with actual values. | PASS | Actual file: `reports/retraining_report_20261209_055309.json`; test verifies the filename pattern and JSON round-trip. |
| 37 | Add Day 6 tests using `TestClient`. | PASS | `tests/test_day6_api.py` has 15 endpoint tests; all queue/registry/retraining tests also run in the same suite. |
| 38 | Use temporary/isolated files and never overwrite real feedback/model artifacts in tests. | PASS | The autouse `isolate_day6_default_storage` fixture redirects queue, registry, feedback, model, and report paths to `tmp_path`; Day 6 tests use isolated fixtures. The full suite leaves the real registry, queue, artifacts, and feedback untouched. |
| 39 | Run the full Day 1–5 regression suite. | PASS | **225 passed**; all 174 pre-Day 6 tests pass. |
| 40 | Update `README.md` with features, workflow, APIs, activation, report location, and testing. | PASS | README has a complete Day 6 section, API table rows, activation command, report location, and test instructions. |
| 41 | Final report marks every requirement PASS/FAIL/NOT IMPLEMENTED and uses actual results. | PASS | This report; no requirement is marked PASS without test or artifact evidence. |
| 42 | Explain important code changes simply for a beginner. | PASS | See "What changed, in plain language" below. |
| 43 | Do not commit or push unless explicitly asked. | PASS | No commit or push was made. |

No requirement is marked **FAIL** or **NOT IMPLEMENTED**.

## What changed, in plain language

- **`review_queue.py`** is the notebook for uncertain tickets. It reads and
  writes a JSON list, blocks the same ticket text from being added twice, and
  only lets a ticket move through sensible review states. A correction is kept
  separately from the model's prediction.
- **`model_registry.py`** is the version shelf. It records which model file is
  active and keeps every older file. Activating a version only moves a pointer
  after the file has been loaded and checked.
- **`retraining.py`** is the controlled training recipe. It starts from the
  original training rows, adds only approved corrections to the training side,
  keeps the same test rows untouched, evaluates both models on those same rows,
  saves a new file, and writes a report. If anything fails, it restores the old
  registry and removes the partial file.
- **`model_evaluation.py`** computes the metrics once, so the old and new models
  are compared with the same code and the same class labels.
- **`app/main.py`** exposes the queue and model endpoints. The low-confidence
  queue write is a silent side effect: the existing prediction response keys do
  not change.
- **Tests** use temporary directories so they never edit the real queue,
  registry, feedback log, or model files.

## Actual Day 6 evidence

### Review queue

```text
Total records: 6
By status: pending 1, approved 3, rejected 1, deferred 1
By source: low_confidence_prediction 3, user_flag 2, day5_feedback 1
Approved with an explicit corrected label: 3
```

### Registry

```text
v1-initial                    active    models/model.joblib
v2-20261209T055309729633Z     inactive  models/ticket_model_v2-20261209T055309729633Z.joblib
```

### Retraining comparison

```text
Report: reports/retraining_report_20261209_055309.json
Original train rows: 24
Approved feedback used: 3
Combined train rows: 27
Holdout rows: 8 (same rows for old and new)
Dataset version: processed-tickets-2a3c3c8098a0+approved-3

Metric              Old v1      New v2
Accuracy            0.750000    0.750000
Macro precision     0.428571    0.428571
Macro recall        0.375000    0.375000
Macro F1            0.375000    0.375000
```

Per-class F1 for both models: Account `0.666667`, Billing `0.0`, General `0.0`
(zero holdout support), Technical `0.833333`. The new model was **not** claimed
to be better, and it was **not** activated automatically.

### Activation drill

A temporary activation was performed and then reverted:

```text
v1-initial -> "Technical" (0.336805)
v2-...      -> "Billing"   (0.489761)
v1-initial -> "Technical" (0.336805)  # restored
```

This proves that activation changes inference and that reverting restores the
previous model. It does not prove that the retrained model is better.

## Limitations, security, and deployment notes

1. **Limited dataset.** The project contains only 32 cleaned tickets and an
   8-row holdout. The `General` category has zero holdout samples, so its
   performance cannot be reliably evaluated. These metrics are
   demonstration-scale and unstable.
2. **Insufficient feedback for model replacement.** Only three approved
   feedback records were available. The retrained model had identical holdout
   metrics to the active model, which is not enough evidence to justify
   replacing it. The new version remains inactive until further validation.
3. **Local storage and security.** The review queue and model registry are local
   JSON files with no authentication, authorization, per-user audit identity, or
   multi-process locking. Reviewer names are self-asserted, and the files can be
   edited outside the API. This is a local demonstration, not a shared or
   production service.
4. **Synchronous retraining.** Retraining runs synchronously inside the request.
   This is acceptable for a small local demo but can block requests during
   longer training operations. Production use should move training to a
   background job or dedicated training service.
5. **Joblib artifact security.** Joblib artifacts can execute code when loaded.
   Only load trusted artifacts generated by this project. Never load untrusted
   or externally supplied Joblib files.

The queue intentionally deduplicates by normalized text, so the same message
under different ticket IDs collapses to one record.

### Deployment notes

Keep this build on a trusted local machine, bound to `127.0.0.1`, and do not
expose it to an untrusted network. A shared deployment would need
authentication and authorization, transactional queue/registry storage with
locking, background retraining with resource limits, restricted model-directory
permissions, artifact provenance checks, and audit logging for review,
retraining, and activation actions.

## Reproduce

```powershell
uv run python model_registry.py
uv run python analysis/validation_analysis.py
uv run pytest -q
uv run python main.py
```

The actual Day 6 evidence can be regenerated by following the same API sequence
documented in the README: predict, flag, import feedback, approve/reject/defer,
retrain, inspect versions, and optionally activate/revert.

## Conclusion

Day 6 is implemented and verified against the stated requirements. The system
demonstrates the complete human-review-to-retraining loop without weakening Day
1–5 behavior, without overwriting model artifacts, and without claiming an
improvement that the data does not support.
