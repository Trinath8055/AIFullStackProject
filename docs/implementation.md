# Implementation Guide

This document describes how the VJ Assist AI Day 1, Day 2, Day 3, and Day 4
features are implemented. The original specifications are preserved in
[`requirements/`](../requirements/).

## 1. Architecture at a glance

VJ Assist AI is a single FastAPI application. Day 1 ticket access, Day 2
preview, Day 3 Naive Bayes prediction, and Day 4 Logistic Regression prediction
live in the same `app/` package and are served by the same entry point,
`app.main:app`.

```text
Client
  |
  v
FastAPI app (app/main.py)
  |-- startup: load and validate data/tickets.csv into memory
  |-- GET /health
  |-- GET /tickets
  |-- GET /tickets/{ticket_id}
  |-- GET /tickets/preview  --\
  |-- GET /t/preview        --- read data/processed_tickets.csv per request
  |-- POST /predict         --- models/predict.py -> artifacts/*.pkl
  |-- POST /predict/logistic --- models/pipeline_predict.py -> models/model.joblib
  |
  +-- preprocess.py (offline CLI)
  |     data/raw_tickets.csv -> data/processed_tickets.csv
  |
  +-- train_model.py (offline CLI)
  |     data/processed_tickets.csv -> artifacts/trained_model.pkl
  |                                -> artifacts/vectorizer.pkl
  |
  +-- train.py (offline CLI)
        data/processed_tickets.csv -> models/model.joblib
```

Key decisions:

- One project, one app, one entry point. There is no `app.py`, no
  `day1_app/`, and no day-specific API module.
- Day 1 data is loaded and validated once at application startup.
- Day 2 preprocessing runs only through the `preprocess.py` CLI. API requests
  read the processed CSV and never run the pipeline.
- Day 3 training runs only through the `train_model.py` CLI. Prediction
  requests load saved artifacts and never train a model.
- Day 4 training runs only through the `train.py` CLI. It saves one complete
  pipeline, so the vectorizer and classifier cannot drift out of sync.
- The static preview routes are registered before `/tickets/{ticket_id}` so
  `/tickets/preview` is not captured as a ticket ID.
- Trained artifacts are cached per resolved path so repeated predictions do not
  reload the joblib files.

## 2. Runtime behavior

### Startup

`app/main.py` calls `load_tickets()` at import time and stores the result in
`TICKETS` and `TICKETS_BY_ID`. Loading fails fast with a descriptive
`RuntimeError` when the dataset is missing, malformed, or contains invalid
values. A failed load prevents the application from starting.

### Preview requests

`load_preview_records()` is called for every preview request. It reads only
the first ten rows of `data/processed_tickets.csv`, converts CSV values to
native Python types, and validates each row with the `PreviewTicket` model.

This keeps startup independent of Day 2 output: the app can start before
`processed_tickets.csv` exists, and the preview route returns a clear error
until the pipeline has been run.

### Day 3 prediction requests

`POST /predict` validates the request body with `PredictionRequest`, then calls
`models.predict.predict_ticket_category()`. That function normalizes the text,
loads the cached vectorizer and classifier, and returns the predicted category,
confidence, and class probabilities. Model artifacts are loaded lazily on the
first prediction and checked again on later calls if the path changes.

The route never substitutes a hardcoded category. If artifacts are missing it
returns `503`; if inference raises an unexpected exception it returns `500`.

### Day 4 prediction requests

`POST /predict/logistic` uses the same request and response models but calls
`models.pipeline_predict.predict_ticket_category_pipeline()`. That function
normalizes the text, loads the cached `models/model.joblib` pipeline, and runs
`predict()` plus `predict_proba()` on the raw text. The pipeline applies the
same TF-IDF transformation that was fitted during training.

The Day 4 route is separate from `/predict` so the Day 3 contract remains
stable. Missing `model.joblib` returns `503` with a reminder to run `train.py`;
blank or punctuation-only text returns `422`; unexpected failures return `500`.

### Error mapping

| Condition | Result |
| --- | --- |
| Processed CSV missing | `404` with a reminder to run `preprocess.py` |
| Processed CSV has a header but no data rows | `200` with `[]` |
| Processed CSV has no header at all | `503` |
| Required processed columns missing | `503` |
| Invalid integer/boolean value or invalid row | `503` |
| Day 1 ticket ID not found | `404` |
| Prediction text blank or malformed | `422` |
| Day 3 prediction artifacts missing | `503` with a reminder to run `train_model.py` |
| Day 4 `models/model.joblib` missing | `503` with a reminder to run `train.py` |
| Unexpected prediction failure | `500` with a generic message |

## 3. Day 1: ticket access API

### Dataset

`data/tickets.csv` contains 30 fictional tickets (`TKT-1001` to `TKT-1030`)
with eight columns:

```text
ticket_id,customer_name,product,issue_text,priority,category,status,created_at
```

### Startup validation

`load_tickets()` enforces:

- The file exists and is non-empty.
- Columns match the required eight-column order exactly.
- No required field is blank.
- Ticket IDs are unique.
- `priority` is one of `low`, `medium`, `high`, `critical`.
- `category` is one of the documented support categories.
- `status` is one of `open`, `in_progress`, `pending`, `resolved`.
- `created_at` parses as ISO 8601.

### Models and routes

| Model | Purpose |
| --- | --- |
| `SupportTicket` | Validates one Day 1 ticket response. |
| `HealthResponse` | Validates the health-check payload. |
| `PreviewTicket` | Validates one cleaned Day 2 preview record. |
| `PredictionRequest` | Validates one Day 3 prediction request. |
| `PredictionResponse` | Validates one Day 3 prediction response. |

| Method | Path | Implementation |
| --- | --- | --- |
| GET | `/health` | Returns `status`, `message`, and `total_tickets`. |
| GET | `/tickets` | Returns the full in-memory ticket list. |
| GET | `/tickets/{ticket_id}` | Case-sensitive lookup; unknown IDs return `404`. |

## 4. Day 2: data pipeline

`preprocess.py` turns the noisy raw dataset into deterministic, ML-ready
records. It uses no randomness, so repeated runs produce identical output.

### Raw dataset

`data/raw_tickets.csv` has 35 rows and six required columns:

```text
ticket_id,subject,description,priority,channel,category
```

The file intentionally includes blank categorical values, invalid categories,
mixed casing, extra whitespace, missing text, and three rows where both
`subject` and `description` are empty.

### Pipeline stages

1. Load the raw CSV as strings, preserving blank values.
2. Validate the six required columns.
3. Reject blank, null, or duplicate ticket IDs.
4. Normalize text: lowercase, trim, replace punctuation/symbols with spaces,
   and collapse repeated whitespace.
5. Normalize categorical values and apply defaults:
   - invalid or blank priority -> `medium`
   - invalid or blank channel -> `portal`
   - invalid or blank category -> `general`
6. Drop rows where both `subject` and `description` are empty.
7. Build `model_text` by joining the cleaned subject and description.
8. Add derived features:
   - `text_length`: character count of `model_text`
   - `word_count`: whitespace-separated token count
   - `has_urgent_words`: whole-word match for
     `urgent`, `asap`, `down`, `error`, `failed`, or `issue`
9. Validate all output invariants and write the CSV with `index=False`.

### Output contract

`data/processed_tickets.csv` has exactly these ten columns in order:

```text
ticket_id,subject,description,priority,channel,category,model_text,text_length,word_count,has_urgent_words
```

Validation checks the column order, non-empty IDs and text, unique IDs,
allowed priorities/channels, integer and boolean dtypes, and that each derived
feature matches `model_text`.

### Actual result

```text
Input rows: 35
Dropped rows (both subject and description empty): 3
Output rows: 32
Output path: .../data/processed_tickets.csv
```

Example record:

```json
{
  "ticket_id": "TKT-2001",
  "subject": "login fails after password reset",
  "description": "the client portal rejects the new password and shows invalid credentials",
  "priority": "high",
  "channel": "email",
  "category": "authentication",
  "model_text": "login fails after password reset the client portal rejects the new password and shows invalid credentials",
  "text_length": 105,
  "word_count": 16,
  "has_urgent_words": false
}
```

## 5. Day 2: preview API

| Method | Path | Behavior |
| --- | --- | --- |
| GET | `/tickets/preview` | Returns at most 10 processed records. |
| GET | `/t/preview` | Alias returning identical data. |

The response model `PreviewTicket` guarantees all ten processed fields and
native JSON types. CSV text values are decoded as strings, `text_length` and
`word_count` as integers, and `has_urgent_words` as a real boolean.

## 6. Day 3: training pipeline

`train_model.py` trains a lightweight ticket-category classifier from the Day 2
processed CSV and writes local joblib artifacts.

### Training source

The input is `data/processed_tickets.csv`: 32 usable rows and 10 columns. The
`model_text` column is the only text feature used by the baseline. No external
data, API, embedding, or database is used.

Actual source category counts:

```text
authentication: 4   billing: 4        data: 4
deployment: 4       general: 1        integration: 4
notifications: 3    performance: 3    permissions: 2
ui: 3
```

### Category mapping

Source labels are trimmed and lowercased, then mapped to four broad targets:

| Source categories | Target |
| --- | --- |
| `billing` | `Billing` |
| `authentication`, `permissions`, `account` | `Account` |
| `integration`, `deployment`, `performance`, `data`, `notifications`, `ui`, `technical` | `Technical` |
| `general`, `other` | `General` |

Unknown non-blank labels raise `TrainingDataError`; they are never silently
mapped to a misleading class. Rows with blank text or a blank category are
dropped and counted. The run fails if no usable rows remain or if fewer than two
target classes remain.

Actual mapped class counts:

```text
Account: 6     Billing: 4     General: 1     Technical: 21
```

### Split

The split is deterministic:

```text
Random state: 42
Test size: 0.25
Usable rows: 32
Train rows: 24
Test rows: 8
```

Train distribution: `Account 4`, `Billing 3`, `General 1`, `Technical 16`.

Test distribution: `Account 2`, `Billing 1`, `Technical 5`, `General 0`.

`General` has only one row, so it cannot be safely stratified. The split logic
holds singleton classes in training, which keeps the test split valid while
preserving the class in the model. The trade-off is that `General` recall is
not measured by the held-out split.

### Vectorizer and model

```python
TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=5000,
)
MultinomialNB(alpha=0.1, fit_prior=False)
```

The vectorizer is fit on training text only during evaluation. The model uses a
uniform class prior and lighter smoothing because the dataset is tiny and
imbalanced. With the default learned prior, the baseline predicted `Technical`
for every held-out row. This adjustment is a small-data baseline choice, not a
claim of production quality.

### Actual metrics

```text
Accuracy: 0.6250
Macro F1: 0.5357
```

```text
              precision    recall  f1-score   support

     Account       0.40      1.00      0.57         2
     Billing       1.00      1.00      1.00         1
     General       0.00      0.00      0.00         0
   Technical       1.00      0.40      0.57         5

    accuracy                           0.62         8
   macro avg       0.60      0.60      0.54         8
weighted avg       0.85      0.62      0.62         8
```

Confusion matrix:

```text
           Account  Billing  General  Technical
Account          2        0        0          0
Billing          0        1        0          0
General          0        0        0          0
Technical        3        0        0          2
```

The macro F1 includes `General` as a zero-support class, so it is a
conservative summary. The test set contains only eight rows; these numbers are
sensitive to the fixed split and should not be read as production accuracy.

### Artifacts and reload

```text
artifacts/trained_model.pkl   27,639 bytes
artifacts/vectorizer.pkl      17,553 bytes
```

The training CLI checks that both files are non-empty, clears the inference
cache, and reloads the saved artifacts. It then predicts on a training sample:

```text
Reload check on: 'login fails after password reset the client portal rejects the new password and shows invalid credentials'
Reloaded prediction: {
  'predicted_category': 'Account',
  'confidence': 0.9821676143717144,
  'class_probabilities': {
    'Account': 0.9821676143717144,
    'Billing': 0.005821617865067556,
    'General': 0.011756379157906496,
    'Technical': 0.00025438860531205447
  }
}
```

## 7. Day 3: inference and prediction API

`models/predict.py` is the reusable inference boundary:

- `load_model_artifacts()` checks that both files exist, loads them with
  joblib, and caches them per resolved path.
- `predict_ticket_category()` rejects non-string and blank text, normalizes the
  input with `preprocess.normalize_text()`, transforms it with the saved
  vectorizer, and predicts with the saved classifier.
- The return value has `predicted_category`, nullable `confidence`, and
  nullable `class_probabilities`.
- Missing artifacts raise `ModelArtifactsNotFound`; invalid or failed inference
  raises `ModelInferenceError`.
- The module never trains a model or downloads anything.

### API contract

Request:

```json
{"text": "The invoice total is incorrect and I was charged twice."}
```

Response:

```json
{
  "predicted_category": "Billing",
  "confidence": 0.9386,
  "class_probabilities": {
    "Account": 0.0161,
    "Billing": 0.9386,
    "General": 0.0351,
    "Technical": 0.0102
  }
}
```

`PredictionRequest` rejects empty or whitespace-only text. `PredictionResponse`
validates that every probability is in `[0, 1]` and that the probabilities sum
to 1. Confidence is the predicted class probability; for Naive Bayes it is a
confidence-like score, not a calibrated probability.

### Actual sample results

`sample_requests.json` contains five fictional messages. `TestClient` results
with the saved artifacts:

| Scenario | Text | Predicted | Confidence |
| --- | --- | --- | --- |
| Billing | Incorrect invoice total and duplicate charge | `Billing` | 0.9386 |
| Technical | API gateway timeout during deployment | `Technical` | 0.5604 |
| Account | Login and permission problem after password reset | `Account` | 0.7007 |
| General | Question about leave balance | `General` | 0.9231 |
| Technical | Slow mobile page and failed report export | `Technical` | 0.5558 |

### Error behavior

| Condition | Result |
| --- | --- |
| `{"text": "   "}` or `{"text": ""}` | `422` from `PredictionRequest` |
| Missing artifact files | `503` with a `train_model.py` reminder |
| Unexpected inference exception | `500` with a generic message |
| Successful prediction | `200` |

Tests monkeypatch missing artifacts and a simulated inference failure to verify
the `503` and `500` paths. The route never returns a hardcoded category.

## 8. Day 4: Logistic Regression pipeline

### Training source and reuse

`train.py` reads the same `data/processed_tickets.csv` as Day 3 and reuses the
validated Day 3 helpers:

- `prepare_training_data()` validates text and labels, maps the ten detailed
  categories to the four broad classes, and drops unusable rows.
- `split_dataset()` creates the deterministic 75/25 split and holds the
  singleton `General` class in training.

Reusing these functions avoids duplicating the Day 3 edge-case handling and
keeps the comparison between models fair.

### Pipeline configuration

```text
TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=5000,
    sublinear_tf=True,
)
LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    solver="lbfgs",
    random_state=42,
)
```

The pipeline is fitted on training text only:

```python
pipeline.fit(train_data[TEXT_COLUMN], train_data[TARGET_COLUMN])
```

This fits TF-IDF on the training vocabulary and then fits Logistic Regression
on the transformed training matrix. Test text is transformed with the training
vocabulary, so the held-out rows do not leak into the feature space.

### Split and actual metrics

```text
Train rows: 24
Test rows: 8
Random state: 42
Test size: 0.25
Singleton class held in training: General
```

```text
Accuracy: 0.7500
Macro F1: 0.3750
```

```text
              precision    recall  f1-score   support

     Account       1.00      0.50      0.67         2
     Billing       0.00      0.00      0.00         1
     General       0.00      0.00      0.00         0
   Technical       0.71      1.00      0.83         5

    accuracy                           0.75         8
   macro avg       0.43      0.38      0.38         8
weighted avg       0.70      0.75      0.69         8
```

Confusion matrix:

```text
           Account  Billing  General  Technical
Account          1        0        0          1
Billing          0        0        0          1
General          0        0        0          0
Technical        0        0        0          5
```

### Day 3 vs Day 4

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Day 3 Naive Bayes | 0.625 | 0.536 |
| Day 4 Logistic Regression | 0.750 | 0.375 |

Day 4 has higher accuracy but lower macro F1. It finds the majority Technical
class reliably, but it misses the only Billing test ticket. This is the
accuracy trap: a higher headline number can hide a model that ignores a rare
but important class.

The Billing failure is explainable from the training data. The Billing examples
are all tax-column issues, so the model associates Billing with `tax`,
`billing dashboard`, `column`, `blank`, and `eu`. The test Billing ticket is an
export timeout with a 500 error, which looks Technical. A Technical training
ticket also contains “billing dashboard refund approval emails”, creating label
overlap. The problem is data volume and label ambiguity, not a pipeline bug.

### Artifact and inference

```text
models/model.joblib    31,852 bytes
```

The saved object is the complete fitted pipeline. It contains:

- the TF-IDF vocabulary and IDF weights;
- the Logistic Regression coefficients;
- the class labels and pipeline structure.

`models/pipeline_predict.py`:

- checks that `models/model.joblib` exists;
- loads it with joblib and caches it per resolved path;
- normalizes input with `preprocess.normalize_text()`;
- rejects non-string, blank, and punctuation-only input;
- runs `predict()` and `predict_proba()`;
- maps probabilities to `classifier.classes_`;
- validates probability ranges and the sum-to-one rule;
- distinguishes a missing file from an inference failure.

### API contract

Request:

```json
{"text": "The billing dashboard shows an incorrect invoice total and a duplicate charge for the same subscription."}
```

Response:

```json
{
  "predicted_category": "Billing",
  "confidence": 0.4309,
  "class_probabilities": {
    "Account": 0.1860,
    "Billing": 0.4309,
    "General": 0.1209,
    "Technical": 0.2622
  }
}
```

The response shape is identical to Day 3. The Day 4 probabilities are lower and
less extreme because Logistic Regression with balanced class weights is less
confident than the Day 3 Naive Bayes baseline. Neither model is calibrated on
32 tickets.

### Day 4 sample results

| Scenario | Predicted | Confidence |
| --- | --- | --- |
| Billing | `Billing` | 0.4309 |
| Technical | `Technical` | 0.4358 |
| Account | `Account` | 0.3508 |
| General | `General` | 0.4523 |
| Technical | `Technical` | 0.4362 |

### Error behavior

| Condition | Result |
| --- | --- |
| Blank, whitespace-only, or punctuation-only text | `422` |
| Missing `models/model.joblib` | `503` with a `train.py` reminder |
| Unexpected inference exception | `500` with a generic message |
| Successful prediction | `200` |

## 9. Verification

### Automated tests

The suite contains 66 tests:

| File | Tests | Coverage |
| --- | --- | --- |
| `tests/test_api.py` | 6 | Health, list, detail, 404, unique IDs, allowed values |
| `tests/test_preprocess.py` | 16 | Cleaning, defaults, drops, features, schema, export, errors |
| `tests/test_preview_api.py` | 5 | Preview limit/fields, alias, 404, header-only, invalid schema |
| `tests/test_training.py` | 12 | Mapping, validation, split, artifacts, reload, failure paths |
| `tests/test_predict_api.py` | 13 | Samples, probabilities, 422/503/500, Day 1/2 regressions |
| `tests/test_pipeline_predict_api.py` | 14 | Day 4 samples, probabilities, 422/503/500, Day 3 regression, OpenAPI |

Run them with:

```bash
uv run pytest -v
# or without uv:
python -m pytest -v
```

Latest result: **66 passed** (one upstream Starlette/httpx deprecation
warning). Reproducibility was also checked: Day 2 regenerated identical
processed data, Day 3 reproduced 0.6250 accuracy / 0.5357 macro F1, and Day 4
reproduced 0.7500 accuracy / 0.3750 macro F1.

### Smoke runner

`main.py` uses `TestClient` and checks every route without starting a server:

```bash
uv run python main.py
```

It checks `/health`, `/tickets`, `/tickets/TKT-1001`,
`/tickets/TKT-9999`, both preview paths, all five `/predict` samples, all five
`/predict/logistic` samples, and blank predictions for both endpoints. Actual
results:

```text
GET /health -> 200
GET /tickets -> 200 (30 tickets)
GET /tickets/TKT-1001 -> 200
GET /tickets/TKT-9999 -> 404
GET /tickets/preview -> 200 (10 records)
GET /t/preview -> 200 (10 records)
POST /predict (Billing) -> 200 -> Billing
POST /predict (Technical) -> 200 -> Technical
POST /predict (Account) -> 200 -> Account
POST /predict (General) -> 200 -> General
POST /predict (Technical) -> 200 -> Technical
POST /predict/logistic (Billing) -> 200 -> Billing
POST /predict/logistic (Technical) -> 200 -> Technical
POST /predict/logistic (Account) -> 200 -> Account
POST /predict/logistic (General) -> 200 -> General
POST /predict/logistic (Technical) -> 200 -> Technical
POST /predict (blank) -> 422
POST /predict/logistic (blank) -> 422
Smoke checks passed.
```

Day 3 verification used `TestClient` only. Day 4 was also verified with a live
Uvicorn server.

### Live server check (Day 4)

I started `uv run uvicorn app.main:app --host 127.0.0.1 --port 8000` and checked
the running server over HTTP:

| Request | Result |
| --- | --- |
| `GET /health` | `200`, 30 tickets |
| `GET /docs` | `200`, Swagger UI HTML |
| `GET /openapi.json` | `200` |
| `POST /predict` | `200`, Billing at 0.9386 |
| `POST /predict/logistic` | `200`, Billing at 0.4309 |
| `POST /predict/logistic` with blank text | `422` |

The server was stopped after the checks.

## 10. Design decisions

- **Single application:** extending one `app/` package avoids duplicated
  entry points and keeps Day 1 behavior intact as later days are added.
- **Fail-fast Day 1 data:** validating the curated CSV at startup prevents the
  API from serving incomplete or inconsistent records.
- **Per-request preview reads:** preview always reflects the current processed
  file and does not require an application restart after preprocessing.
- **Offline pipeline:** preprocessing is a CLI concern, not an API concern, so
  requests stay fast and predictable.
- **Offline training:** model fitting is a CLI concern; prediction requests only
  load artifacts and run inference.
- **Explicit error mapping:** missing data (`404`) is distinguished from
  unreadable or invalid data (`503`), and prediction errors distinguish
  validation (`422`), missing artifacts (`503`), and unexpected failures
  (`500`).
- **Deterministic data and split:** the raw dataset, preprocessing pipeline, and
  training split are repeatable for review and testing.
- **Fit on training text only:** the evaluation vectorizer never sees the test
  split, preventing leakage in the reported metrics.
- **Small-data adjustment:** a uniform class prior and lighter smoothing keep
  the baseline from collapsing to the majority class; this is documented as a
  demo baseline, not a production model.
- **Cached artifacts:** repeated predictions reuse the loaded vectorizer and
  classifier, while a retrain clears the cache.
- **One pipeline artifact:** Day 4 saves the vectorizer and classifier together,
  so a model can never be served with a mismatched transformation.
- **Separate prediction routes:** `/predict` keeps the Day 3 contract stable
  while `/predict/logistic` exposes the Day 4 model for comparison.
- **uv first, pip fallback:** `uv sync`/`uv run` is the preferred workflow;
  `requirements.txt` remains aligned for environments without uv.
- **Honest verification claims:** Day 3 was verified with `TestClient`. Day 4
  was verified with both `TestClient` and a live Uvicorn server.

## 11. Extension points and next steps

`models/` and `utils/` remain the extension points for future ML and shared
utility code. The existing prediction boundary can grow without changing the
Day 1 or Day 2 response contracts.

The most important improvement is data, not model complexity: 32 rows and one
`General` example are not enough for reliable routing. Additional labeled
tickets, especially for `General`, `Billing`, and `Account`, would make
evaluation more meaningful. Cross-validation would also give a more stable
estimate than one fixed 24/8 split. Other safe extensions include request
logging, richer prediction metadata, and a model version field in the response.

## 12. Reproduce from scratch

```bash
uv sync
uv run python preprocess.py
uv run python train_model.py
uv run python train.py
uv run pytest
uv run python main.py
```

For an optional local server in a normal terminal:

```bash
uv run uvicorn app.main:app --reload
```

Then open <http://127.0.0.1:8000/docs>. Day 3 checks in this workspace used
`TestClient`; Day 4 was also checked against a live Uvicorn server.
