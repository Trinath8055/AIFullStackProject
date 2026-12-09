# VJ Assist AI — Day 5 Completion Report

**Project:** VJ Assist AI / Smart Support Ticket Classifier API  
**Task:** Day 5 — Explainable Inference, Error Analysis Dashboard, and Feedback Logging  
**Repository:** <https://github.com/Trinath8055/AIFullStackProject>  
**Actual working branch:** `develop`  
**Verification date:** 09 December 2026  
**Model reused:** `models/model.joblib` (Day 4 TF-IDF + Logistic Regression pipeline)

## 1. Features implemented

| Requirement | Status | Evidence |
| --- | --- | --- |
| Explainable predictions from the real saved pipeline | Complete | `models/pipeline_predict.py`, 29 explanation tests |
| Top positive contributing tokens with importance | Complete | Up to five real TF-IDF tokens; no fabricated tokens |
| Configurable `REVIEW_THRESHOLD = 0.60` | Complete | `config.py`, validated and shared |
| `review_required` prediction flag | Complete | `POST /predict/logistic` |
| `POST /feedback` | Complete | `app/main.py`, `feedback_log.py` |
| Append-only local feedback storage | Complete | `logs/feedback.jsonl` (JSON Lines) |
| Validation analysis utility | Complete | `analysis/validation_analysis.py` |
| `GET /analysis/summary` | Complete | Actual held-out results |
| `GET /dashboard` HTML | Complete | `dashboard.py`, `reports/dashboard_preview.html` |
| Recent feedback on dashboard | Complete | Newest-first table, escaped |
| HTML escaping of untrusted text | Complete | `tests/test_dashboard.py` XSS tests |
| README / implementation notes | Complete | `README.md`, `docs/implementation.md` |
| Automated Day 5 tests | Complete | 93 Day 5 tests |
| Full regression suite | Complete | **174 passed** |
| Actual sample responses / dashboard evidence | Complete | `reports/day5_*.json`, `reports/dashboard_preview.html` |
| Live browser/uvicorn verification | Not claimed | Not required; `TestClient` used instead |

## 2. Files created

- `config.py` — shared threshold, label set, validation.
- `feedback_log.py` — append-only JSONL feedback store.
- `dashboard.py` — escaped HTML dashboard renderer.
- `analysis/__init__.py` — analysis package.
- `analysis/validation_analysis.py` — held-out metrics and endpoint support.
- `tests/test_prediction_explanation.py` — 29 tests.
- `tests/test_feedback.py` — 35 tests.
- `tests/test_analysis.py` — 12 tests.
- `tests/test_dashboard.py` — 9 tests.
- `docs/day-5-completion-report.md` — this report.
- `reports/dashboard_preview.html` — actual dashboard HTML output.
- `reports/day5_model_structure.json` — actual saved pipeline inspection.
- `reports/day5_validation_source.json` — actual held-out split provenance.
- `reports/day5_analysis_summary.json` — actual analysis response.
- `reports/day5_analysis_cli_output.json` — actual analysis CLI output.
- `reports/day5_prediction_sample.json` — actual explanation response.
- `reports/day5_smoke_output.txt` — full smoke-test output.

## 3. Files modified

- `app/main.py` — Day 5 response fields and three new routes.
- `models/pipeline_predict.py` — coefficient-based explanations and shared flag.
- `tests/test_pipeline_predict_api.py` — updated to assert the Day 5 response
  additions and the cache-refresh regression.
- `main.py` — smoke checks for analysis, dashboard, explanations.
- `README.md` — Day 5 documentation and actual results.
- `docs/implementation.md` — architecture and implementation details.
- `.gitignore` — ignore runtime `logs/`.
- `pyproject.toml` — version `0.5.0` and description.

No existing route was renamed or removed. The saved model artifact was not
modified or retrained.

## 4. API endpoints

| Method | Path | Status |
| --- | --- | --- |
| POST | `/predict/logistic` | Updated: adds `top_features`, `review_required`, and `manual_review`; keeps the existing `predicted_category` contract |
| POST | `/feedback` | Added: `201` on success |
| GET | `/analysis/summary` | Added: held-out metrics |
| GET | `/dashboard` | Added: HTML dashboard |

Existing Day 1–4 routes remain unchanged: `/health`, `/tickets`,
`/tickets/{ticket_id}`, `/tickets/preview`, `/t/preview`, `/predict`.

## 5. Explanation method

### Artifact inspection first

Before implementing explanations, `models/model.joblib` was inspected. It is a
single complete scikit-learn `Pipeline`, not separate vectorizer and classifier
files:

```text
artifact_type:       sklearn.pipeline.Pipeline
steps:               tfidf, classifier
vectorizer:          TfidfVectorizer
classifier:          LogisticRegression
classes:             Account, Billing, General, Technical
coefficient shape:   (4, 417)
vocabulary size:     417
```

Actual evidence is saved in `reports/day5_model_structure.json`. The test
`test_saved_artifact_is_a_complete_pipeline` guards the structure.

### Contribution calculation

For one input:

1. Normalize the text with the Day 2 rules.
2. Transform it with the fitted TF-IDF vectorizer.
3. Select the Logistic Regression coefficient row for the predicted class,
   using `classifier.classes_` order.
4. For binary models, negate the single coefficient row for `classes_[0]`.
5. Compute `tfidf_value × coefficient` for each active feature.
6. Keep positive contributions, sort descending, and return up to five real
   tokens.

This is a local explanation for one prediction, not global feature importance
and not a causal explanation. Out-of-vocabulary text produces no invented
tokens; if nothing has a positive contribution, the list is empty. Negative
contributions are calculated but deliberately excluded from the positive
explanation list. Multiclass row order, binary negation, and non-positive or
non-finite filtering have dedicated tests.

Actual example (rounded): for
`"The invoice total is incorrect and I was charged twice."` the model predicts
`Billing` at `0.333587`, with `total`, `invoice`, `incorrect`, and
`total incorrect` as positive contributors. `review_required` is `true`. The
sentence is an illustrative input; the numbers are actual output from the saved
model, captured through `TestClient`.

## 6. Feedback storage

- Location: `logs/feedback.jsonl`.
- Format: one JSON object per line.
- Parent directory created automatically.
- Records include `ticket_text`, `predicted_label`, `confidence`,
  `corrected_label`, `reviewer_notes`, and a UTC ISO 8601 `timestamp`.
- The original `predicted_label` and the optional `corrected_label` are stored
  as separate fields; non-string fields and unsupported labels are rejected.
- New records append; earlier records are never rewritten. Tests verify the
  original bytes remain at the start of the file and isolate all writes under
  `tmp_path`.
- Missing/empty files are valid empty logs.
- Invalid confidence, labels, or required text return `422`.
- Storage failures return `500` with a generic message.
- `logs/` is gitignored. No fabricated feedback was written to the real log;
  the sample response in the README was captured with a temporary path.

## 7. Validation analysis results

The project has no separate validation CSV. The analysis uses the existing
deterministic 25% held-out split from `train_model.split_dataset`
(`random_state=42`), which is excluded from training. No new split was created
for Day 5, and training rows are not used for evaluation. Actual provenance is
saved in `reports/day5_validation_source.json`:

```text
data files:                    processed_tickets.csv, raw_tickets.csv, tickets.csv
separate validation file:      not found
validation rows:               8
training rows:                 24
train/test indices disjoint:   true
evaluates on training rows:    false
new split created for Day 5:   false
```

If a separate validation file is desired later, it should be approved and added
explicitly rather than silently replacing this reuse.

```text
Total validation samples: 8
Correct:                  6
Incorrect:                2
Overall accuracy:         0.7500
Low-confidence count:     8
Review threshold:         0.6000
```

| Category | Samples | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| Account | 2 | 1 | 0.5000 |
| Billing | 1 | 0 | 0.0000 |
| General | 0 | 0 | N/A (no samples) |
| Technical | 5 | 5 | 1.0000 |

Misclassification pairs: Account→Technical (1), Billing→Technical (1).
`General` is a singleton held in training by the Day 4 split, so its accuracy
is `null`, not `0.0`.

## 8. Summary endpoint and dashboard

`GET /analysis/summary` returns total samples, overall accuracy, class-wise
accuracy, misclassification pairs, low-confidence count/examples, the review
threshold, model name, and validation source. The same summary prints locally
with `python analysis/validation_analysis.py`; its actual output is in
`reports/day5_analysis_cli_output.json`.

`GET /dashboard` renders the same data plus recent feedback. Every dynamic
value is escaped with `html.escape(..., quote=True)`. The page uses no
JavaScript and includes empty-state messages for missing feedback or
unavailable validation. The dashboard displays the threshold returned by the
shared analysis function; it does not define a separate threshold. Actual HTML
was saved through `TestClient` to `reports/dashboard_preview.html`.

## 9. Tests and actual results

Command:

```bash
python -m pytest -q
```

Actual result:

```text
174 passed, 1 warning
```

The warning is the upstream Starlette/httpx `TestClient` deprecation warning.
Day 5 tests:

| File | Tests |
| --- | ---: |
| `tests/test_prediction_explanation.py` | 29 |
| `tests/test_feedback.py` | 35 |
| `tests/test_analysis.py` | 12 |
| `tests/test_dashboard.py` | 9 |
| **New Day 5 files total** | **85** |

Day 5 also adds eight tests to the Day 4 pipeline API suite: seven review and
explanation tests plus one cache-refresh regression. That makes 93 Day 5 tests
in total.

The 81 pre-existing Day 1–4 tests still pass, including the Day 3 `/predict`
route and the Day 4 `/predict/logistic` route. The Day 4 response test was
updated only because the response intentionally gained three new fields
(`manual_review`, `review_required`, and `top_features`); the existing fields
and route were preserved.

Smoke command:

```bash
python main.py
```

Actual result: `Smoke checks passed.` It verified all prediction routes,
`/analysis/summary`, `/dashboard`, blank-text `422` responses, and an invalid
feedback request that was not stored. Full output is in
`reports/day5_smoke_output.txt`.

## 10. Remaining limitations

- The dataset is tiny: 32 cleaned tickets and 8 held-out validation rows.
- `General` has no validation samples, so its accuracy is unavailable.
- Probabilities are not calibrated.
- Explanations are faithful coefficient contributions but not causal reasons.
- Feedback storage is local, has no authentication or reviewer identity, and
  does not trigger retraining. The API validates the submitted prediction label
  as a supported canonical label, but it cannot independently re-check an older
  model output because prediction IDs are not stored.
- The dashboard is a local reviewer tool and should not be exposed publicly.
- No browser or live Uvicorn server was used for Day 5; a server/browser was
  not required, so verification used `TestClient`.

## 11. Result provenance

The ticket messages in `sample_requests.json` and in documentation examples are
illustrative fictional inputs. The predicted labels, probabilities, feature
contributions, metrics, and HTML in `reports/` are actual outputs from the saved
local models, captured through `TestClient`; they are not hand-written expected
values. They remain results from a small demonstration dataset, not production
benchmarks.

## 12. Requirement-by-requirement checklist

| # | Requirement | Status | Supporting evidence |
| ---: | --- | --- | --- |
| 1 | Inspect the actual `model.joblib` structure before implementing explanations; adapt logic if it is a Pipeline or separate objects. | **PASS** | `reports/day5_model_structure.json` shows one `sklearn.pipeline.Pipeline` with `tfidf` and `classifier`; `test_saved_artifact_is_a_complete_pipeline` guards it. |
| 2 | Use TF-IDF value × class coefficient; handle binary, multiclass, class ordering, negative contributions; state it is not causation. | **PASS** | `test_explanation_matches_manual_contribution_calculation`, `test_binary_coefficient_order_is_handled`, `test_multiclass_coefficient_row_matches_class_order`, `test_non_positive_and_non_finite_contributions_are_excluded`; docs label explanations as local, non-causal contributions. |
| 3 | Identify the actual validation data; report a missing separate validation set; do not silently evaluate on training data; ask before creating a split. | **PASS** | No separate validation file exists. `reports/day5_validation_source.json` records 8 held-out rows, 24 training rows, disjoint indices, and `new_split_created_for_day5: false`. `test_validation_rows_belong_to_test_split_not_training` verifies reuse of the test partition, not training rows. A separate validation file requires explicit approval. |
| 4 | Use the same configurable `REVIEW_THRESHOLD` in prediction, analysis, and dashboard. | **PASS** | `test_prediction_endpoint_threshold_is_configurable`, `test_configured_threshold_is_used_by_analysis`, `test_dashboard_displays_analysis_review_threshold`; `config.py` is the single source, dashboard renders the analysis value. |
| 5 | Feedback logging is append-only; tests use temporary/isolated files and never overwrite real records. | **PASS** | `test_second_feedback_appends_without_overwriting` checks original bytes remain; `test_first_feedback_creates_file_and_record` reads back persisted JSONL; autouse `isolated_feedback_path` fixture points `FEEDBACK_LOG_PATH` at `tmp_path` for every feedback/dashboard test. Real `logs/` directory is absent. |
| 6 | Keep `/predict/logistic` backward-compatible: preserve existing response fields while adding new ones. | **PASS** | `LogisticPredictionResponse` extends `PredictionResponse`; `test_logistic_endpoint_returns_valid_predictions` asserts the Day 4 `predicted_category`, `confidence`, and `class_probabilities` fields remain, plus the new Day 5 fields. Day 3 regression tests pass. |
| 7 | Do not blindly trust a reviewer-supplied label; validate types and confidence; separate original prediction from correction. | **PASS** | `test_invalid_confidence_is_rejected`, `test_invalid_labels_and_ticket_text_are_rejected`, `test_non_string_fields_are_rejected`, `test_optional_corrected_label_and_notes_are_stored`; `predicted_label` and `corrected_label` are separate validated fields. Limitation: no prediction ID exists to re-check an older model output. |
| 8 | Escape all user-provided dashboard text and safely format values. | **PASS** | `test_dashboard_escapes_ticket_text_and_notes`, `test_dashboard_escapes_analysis_error_message`, `test_dashboard_handles_feedback_read_error`, and `test_dashboard_formats_non_finite_metrics_as_na`; `dashboard.py` uses `html.escape(..., quote=True)` on every dynamic value, formats non-finite metrics as `N/A`, and displays no JavaScript. |
| 9 | Test actual JSON structures, HTTP status codes, file persistence, and HTML with `TestClient`. | **PASS** | `test_logistic_endpoint_returns_valid_predictions` (JSON/status), `test_first_feedback_creates_file_and_record` (persistence), `test_analysis_summary_endpoint_uses_actual_saved_model` (JSON), `test_dashboard_returns_html_with_required_sections` (HTML). |
| 10 | Do not present illustrative samples as real model results; label examples clearly. | **PASS** | “Result provenance” notes in README, implementation guide, submission report, and this report state that ticket inputs are fictional while metrics/responses are actual `TestClient` outputs from the saved model. |
| 11 | Provide a requirement-by-requirement PASS/FAIL/NOT IMPLEMENTED checklist with test evidence. | **PASS** | This table and the completion summary in the final response. |

No requirement is marked **FAIL** or **NOT IMPLEMENTED**.

## 13. Day 1–4 regression confirmation

The full suite passes: **174 passed**. This includes all Day 1 API tests, Day 2
preprocessing/preview tests, Day 3 training/prediction tests, Day 4 pipeline
and report tests, and the updated Day 4 response-shape test. The saved
model artifact remains loadable and useful; no retraining was required for
Day 5.
