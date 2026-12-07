# VJ Assist AI

VJ Assist AI is **one full-stack support-ticket triage project** built
incrementally over 14 days. Each day extends the same `app/` package and the
same FastAPI application; there are no separate day-specific applications or
duplicate entry points.

Current progress:

- **Day 1:** CSV-backed ticket access API with health, list, and detail routes.
- **Day 2:** deterministic cleaning/feature pipeline and ML-ready ticket
  preview routes.
- **Day 3:** TF-IDF + MultinomialNB ticket-category classifier with saved
  artifacts and a `POST /predict` route.
- **Day 4:** TF-IDF + Logistic Regression scikit-learn pipeline with held-out
  evaluation, a single `models/model.joblib` artifact, and a
  `POST /predict/logistic` route.

## Project structure

```text
AIFullStackProject/
├── app/
│   ├── __init__.py
│   └── main.py                 # Single app: Day 1 + Day 2 + Day 3 + Day 4 routes
├── artifacts/
│   ├── trained_model.pkl       # Day 3: fitted MultinomialNB classifier
│   └── vectorizer.pkl          # Day 3: fitted TF-IDF vectorizer
├── data/
│   ├── tickets.csv             # Day 1: 30 curated support tickets
│   ├── raw_tickets.csv         # Day 2: 35 deliberately noisy source tickets
│   └── processed_tickets.csv   # Day 2/3/4: 32 cleaned, feature-engineered rows
├── docs/
│   ├── implementation.md       # Architecture, pipeline, model, and verification
│   └── submission-report.md    # Plain-language assessment write-up
├── models/
│   ├── __init__.py
│   ├── model.joblib            # Day 4: saved TF-IDF + Logistic Regression pipeline
│   ├── pipeline_predict.py     # Day 4: cached pipeline loading and inference
│   └── predict.py              # Day 3: cached artifact loading and inference
├── requirements/
│   ├── day-1-foundation.md     # Day 1 specification
│   ├── day-2-data-pipeline.md  # Day 2 specification
│   ├── day-3-model-training.md # Day 3 specification
│   └── day-4-ml-pipeline.md    # Day 4 specification
├── utils/
│   └── __init__.py             # Shared utility extension point
├── tests/
│   ├── conftest.py             # Shared training fixtures
│   ├── test_api.py             # Day 1 endpoint tests
│   ├── test_preprocess.py      # Day 2 pipeline tests
│   ├── test_preview_api.py     # Day 2 preview endpoint tests
│   ├── test_pipeline_predict_api.py # Day 4 prediction API tests
│   ├── test_predict_api.py     # Day 3 prediction and regression tests
│   └── test_training.py        # Day 3 training pipeline tests
├── preprocess.py               # Day 2 pipeline CLI
├── train_model.py              # Day 3 training CLI
├── train.py                    # Day 4 Logistic Regression pipeline CLI
├── sample_requests.json        # Fictional prediction examples
├── main.py                     # In-process TestClient smoke runner
├── requirements.txt            # pip dependency mirror
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

## Stack

- Python 3.10+ (the workspace runs Python 3.14.7)
- FastAPI, Pydantic, Uvicorn
- pandas, NumPy
- scikit-learn, joblib
- pytest and FastAPI `TestClient`
- uv for dependency management, with pip as a fallback

## Quick start

Run these commands from the project root (Windows PowerShell shown):

```powershell
cd C:\Users\trina\OneDrive\Desktop\AIFullStackProject
uv sync
uv run python preprocess.py
uv run python train_model.py
uv run python train.py
uv run pytest
uv run python main.py
```

`uv sync` installs all runtime and development dependencies into `.venv` using
`pyproject.toml` and `uv.lock`; no manual virtual-environment activation is
required.

To start the API locally in a normal terminal, use:

```powershell
uv run uvicorn app.main:app --reload
```

Then open <http://127.0.0.1:8000/docs>. Day 3 verification in this workspace
used `TestClient` only. Day 4 was also checked against a live Uvicorn server;
the Day 1/Day 2 routes had been checked with Uvicorn earlier in the project.

### With pip (fallback)

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install -r requirements.txt
python preprocess.py
python train_model.py
python train.py
python -m pytest
python -m uvicorn app.main:app --reload
```

`requirements.txt` stays aligned with `pyproject.toml` for environments
without uv.

## API

All routes live in the same FastAPI application.

| Progress | Method | Path | Description |
| --- | --- | --- | --- |
| Day 1 | GET | `/health` | API status and curated ticket count. |
| Day 1 | GET | `/tickets` | All 30 curated tickets. |
| Day 1 | GET | `/tickets/{ticket_id}` | One known ticket; unknown IDs return 404. |
| Day 2 | GET | `/tickets/preview` | First 10 processed, ML-ready tickets. |
| Day 2 | GET | `/t/preview` | Alias returning identical data. |
| Day 3 | POST | `/predict` | Predict `Billing`, `Technical`, `Account`, or `General` with Naive Bayes. |
| Day 4 | POST | `/predict/logistic` | Predict the same categories with the Logistic Regression pipeline. |

### Prediction request

```json
{
  "text": "The invoice total is incorrect and I was charged twice."
}
```

### Prediction response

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

`confidence` is the model probability for the predicted class. It is a
confidence-like score, not a calibrated production probability.
`class_probabilities` is nullable for models that do not implement
`predict_proba`.

Prediction error behavior:

| Condition | Result |
| --- | --- |
| Blank or malformed `text` | `422` with validation detail |
| Missing `artifacts/trained_model.pkl` or `artifacts/vectorizer.pkl` | `503` with a reminder to run `train_model.py` |
| Missing `models/model.joblib` | `503` with a reminder to run `train.py` |
| Unexpected inference failure | `500` with a generic message |
| Successful prediction | `200` |

There is no hardcoded fallback category.

## Data pipeline (Day 2)

`data/raw_tickets.csv` contains 35 deliberately noisy records. The
`preprocess.py` pipeline validates the source, cleans text and categoricals,
drops rows where both text fields are empty, engineers features, and writes
`data/processed_tickets.csv`.

Actual result: **35 input -> 3 dropped -> 32 output**.

The processed CSV has exactly these ten columns:

```text
ticket_id,subject,description,priority,channel,category,model_text,text_length,word_count,has_urgent_words
```

Run it with:

```bash
uv run python preprocess.py
```

See [the implementation guide](docs/implementation.md#4-day-2-data-pipeline)
for the full cleaning rules, defaults, feature definitions, and validation
checks.

## Day 3 model

### Training source

`train_model.py` reads `data/processed_tickets.csv` (32 rows, 10 columns) and
uses `model_text` as the text feature. It does not run preprocessing inside the
API.

### Category mapping

| Source category | Broad target |
| --- | --- |
| `billing` | `Billing` |
| `authentication`, `permissions`, `account` | `Account` |
| `integration`, `deployment`, `performance`, `data`, `notifications`, `ui`, `technical` | `Technical` |
| `general`, `other` | `General` |

Source labels are trimmed and lowercased before mapping. Unknown non-blank
labels raise a clear training error instead of being silently mapped.

Actual source and mapped counts:

```text
Source categories:
  authentication: 4   billing: 4        data: 4
  deployment: 4       general: 1        integration: 4
  notifications: 3    performance: 3    permissions: 2
  ui: 3

Mapped classes:
  Account: 6          Billing: 4
  General: 1          Technical: 21
```

### Split and configuration

```text
Usable rows: 32
Train rows: 24
Test rows: 8
Random state: 42
Test size: 0.25
```

Train distribution: `Account 4`, `Billing 3`, `General 1`, `Technical 16`.

Test distribution: `Account 2`, `Billing 1`, `Technical 5`, `General 0`.

The single `General` row is a singleton class, so it is kept in training rather
than forcing an unsafe stratified test split. The test metrics therefore do not
measure `General` recall.

Vectorizer and model:

```text
TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=5000,
)
MultinomialNB(alpha=0.1, fit_prior=False)
```

The vectorizer is fit on training text only during evaluation. The default
learned class prior caused the baseline to predict `Technical` for every
held-out row because the dataset is tiny and imbalanced (21 Technical rows vs 1
General row). The uniform prior and lighter smoothing keep the baseline usable
for this demo; this is not a production model.

### Actual metrics

```text
Accuracy: 0.6250
Macro F1: 0.5357   # includes General as a zero-support class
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

**Small-data caveat:** 32 rows across four classes is far too small for a
reliable classifier. The test set has only eight rows, `General` has no test
rows, and the metrics are sensitive to the fixed split. Treat this as a working
baseline and demonstration, not evidence of production accuracy.

### Artifacts and inference

```text
artifacts/trained_model.pkl   27,639 bytes
artifacts/vectorizer.pkl      17,553 bytes
```

`models/predict.py` loads and caches the artifacts once, normalizes input text
with the Day 2 rules, rejects blank text, and returns the predicted category,
confidence, and class probabilities. The training CLI reloads the saved
artifacts and performs a sample prediction before reporting success.

### Sample requests

`sample_requests.json` contains five fictional messages. Actual `TestClient`
results with the saved artifacts:

| Scenario | Predicted | Confidence |
| --- | --- | --- |
| Billing | `Billing` | 0.9386 |
| Technical | `Technical` | 0.5604 |
| Account | `Account` | 0.7007 |
| General | `General` | 0.9231 |
| Technical | `Technical` | 0.5558 |

## Day 4 model

### Pipeline

`train.py` reuses the validated Day 3 data preparation and split, then trains
one scikit-learn pipeline:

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

The vectorizer is fit on training text only. Test text is transformed with the
training vocabulary, which prevents data leakage.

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

Day 4 has higher accuracy but lower macro F1. It performs better on the
majority Technical class and worse on the rare Billing class. This is the
accuracy trap: a single number can hide a model that ignores an important
category. With eight test rows, neither result is strong enough for a
production decision.

### Artifact and inference

```text
models/model.joblib    31,852 bytes
```

`models/pipeline_predict.py` loads and caches the complete pipeline, normalizes
input with the Day 2 rules, rejects blank text, and returns the predicted
category, confidence, and class probabilities. The pipeline contains both the
TF-IDF vectorizer and the Logistic Regression classifier, so there are no
separate artifacts to keep in sync.

### Day 4 sample results

| Scenario | Predicted | Confidence |
| --- | --- | --- |
| Billing | `Billing` | 0.4309 |
| Technical | `Technical` | 0.4358 |
| Account | `Account` | 0.3508 |
| General | `General` | 0.4523 |
| Technical | `Technical` | 0.4362 |

The Day 4 probabilities are lower and less extreme than the Day 3 Naive Bayes
probabilities. Neither model is calibrated on 32 tickets, so the confidence
values should not be treated as production probabilities.

## Verification

Automated tests:

```bash
uv run pytest -v
```

Latest result: **66 passed** (one upstream Starlette/httpx deprecation
warning).

| File | Tests | Coverage |
| --- | --- | --- |
| `tests/test_api.py` | 6 | Day 1 health, list, detail, 404, unique IDs, allowed values |
| `tests/test_preprocess.py` | 16 | Cleaning, defaults, drops, features, schema, export, errors |
| `tests/test_preview_api.py` | 5 | Preview limit/fields, alias, 404, header-only, invalid schema |
| `tests/test_training.py` | 12 | Mapping, validation, split, artifacts, reload, failure paths |
| `tests/test_predict_api.py` | 13 | Samples, probabilities, `422`/`503`/`500`, Day 1/2 regressions |
| `tests/test_pipeline_predict_api.py` | 14 | Day 4 samples, probabilities, `422`/`503`/`500`, Day 3 regression, OpenAPI |

All 52 Day 1-3 tests are preserved; 14 Day 4 tests bring the suite to 66.

In-process smoke test for every route:

```bash
uv run python main.py
```

The smoke runner checks `/health`, `/tickets`, `/tickets/{ticket_id}`,
`/tickets/preview`, `/t/preview`, all five `/predict` samples, all five
`/predict/logistic` samples, and blank predictions for both endpoints. It
prints actual status codes and JSON, and confirms the preview alias returns
identical data. Day 4 was also verified with a live Uvicorn server: `/health`,
`/docs`, `/openapi.json`, `/predict`, and `/predict/logistic` returned the
expected results over HTTP.

## Documentation

- [`requirements/day-1-foundation.md`](requirements/day-1-foundation.md) -
  Day 1 requirements and constraints.
- [`requirements/day-2-data-pipeline.md`](requirements/day-2-data-pipeline.md) -
  Day 2 requirements and deliverables.
- [`requirements/day-3-model-training.md`](requirements/day-3-model-training.md) -
  Day 3 requirements and deliverables.
- [`requirements/day-4-ml-pipeline.md`](requirements/day-4-ml-pipeline.md) -
  Day 4 requirements and deliverables.
- [`docs/implementation.md`](docs/implementation.md) - architecture, runtime
  behavior, pipeline and model details, API contracts, design decisions, and
  verification evidence.
- [`docs/submission-report.md`](docs/submission-report.md) - plain-language
  assessment write-up.

## Day 4 complete

Day 4 adds a proper scikit-learn pipeline: processed text -> TF-IDF ->
Logistic Regression -> one saved artifact -> cached inference -> validated API
route. The Day 1, Day 2, and Day 3 contracts remain intact.

The main limitation is still the data: 32 cleaned tickets, one General example,
and a single Billing test row. The next improvements should be more labeled
tickets, clearer labeling rules, and cross-validation. A larger dataset matters
more than a more complex model.
