# VJ Assist AI

VJ Assist AI is **one full-stack support-ticket triage project** built
incrementally over 14 days. Each day extends the same `app/` package and the
same FastAPI application; there are no separate day-specific applications or
duplicate entry points.

**GitHub repository:** <https://github.com/Trinath8055/AIFullStackProject>

Current progress:

- **Day 1:** CSV-backed ticket access API with health, list, and detail routes.
- **Day 2:** deterministic cleaning/feature pipeline and ML-ready ticket
  preview routes.
- **Day 3:** TF-IDF + MultinomialNB ticket-category classifier with saved
  artifacts and a `POST /predict` route.
- **Day 4:** TF-IDF + Logistic Regression scikit-learn pipeline with held-out
  evaluation, a single `models/model.joblib` artifact, and a
  `POST /predict/logistic` route.
- **Day 5:** coefficient-based local explanations, a configurable review
  threshold, append-only reviewer feedback, held-out validation analysis, and
  an HTML error-analysis dashboard.
- **Day 6:** a human-in-the-loop review queue with approve/reject/defer
  actions, a model version registry, controlled retraining from approved
  feedback only, and explicit validated model activation.
- **Day 7:** production configuration via JSON/environment variables,
  structured JSON request and prediction logging, batch prediction,
  model-information and consolidated metadata endpoints, and a safe
  `/retrain` alias with end-to-end verification.
- **Day 8:** a server-side OpenAI-compatible LLM gateway with synchronous
  `/chat`, SSE `/chat/stream`, retries/backoff, safe structured errors,
  consolidated system status, and a complete React + TypeScript workspace
  (overview, assistant, history, models, system, settings) served by FastAPI.

## Project structure

```text
AIFullStackProject/
├── app/
│   ├── __init__.py
│   ├── main.py                 # Single app: Day 1 through Day 8
│   ├── version.py              # Day 8: shared application version (0.8.0)
│   ├── logging_config.py       # Day 7: JSON Lines console and rotating file logging
│   ├── routes/
│   │   ├── day7.py             # Day 7: /predict-batch, /retrain, /model-info
│   │   ├── chat.py             # Day 8: /chat, /chat/stream, /chat/config
│   │   └── system.py           # Day 8: /system/status, /system/config
│   ├── schemas/
│   │   ├── day7.py             # Day 7: request/response validation models
│   │   └── chat.py             # Day 8: chat, config, and system models
│   └── services/
│       ├── model_metadata.py   # Day 7: consolidated active-model metadata
│       ├── review_service.py   # Day 7: shared low-confidence queue routing
│       └── llm_service.py      # Day 8: retries, SSE parsing, safe errors
├── analysis/
│   ├── __init__.py
│   └── validation_analysis.py  # Day 5: held-out metrics, mistakes, low confidence
├── artifacts/
│   ├── trained_model.pkl       # Day 3: fitted MultinomialNB classifier
│   ├── vectorizer.pkl          # Day 3: fitted TF-IDF vectorizer
│   └── model_metadata.json     # Day 7: active version, classes, metrics, thresholds
├── data/
│   ├── tickets.csv             # Day 1: 30 curated support tickets
│   ├── raw_tickets.csv         # Day 2: 35 deliberately noisy source tickets
│   ├── processed_tickets.csv   # Day 2/3/4/5/6: 32 cleaned, engineered rows
│   └── review_queue/
│       └── review_queue.json   # Day 6: local human review queue
├── metadata/
│   └── model_registry.json     # Day 6: versions and active model pointer
├── docs/
│   ├── implementation.md       # Architecture, pipeline, model, and verification
│   ├── submission-report.md    # Plain-language assessment write-up
│   ├── day-4-submission-email.md # Day 4 submission email
│   ├── day-5-completion-report.md # Day 5 final completion report
│   └── day-6-completion-report.md # Day 6 requirements matrix and actual evidence
├── logs/
│   ├── feedback.jsonl          # Day 5: created at runtime; gitignored
│   └── app.log                 # Day 7: rotating structured runtime log; gitignored
├── models/
│   ├── __init__.py
│   ├── model.joblib            # Day 4: initial saved TF-IDF + Logistic Regression pipeline
│   ├── ticket_model_v*.joblib  # Day 6: retrained version artifacts, never overwritten
│   ├── pipeline_predict.py     # Day 4/5/6: cached active-model inference and explanations
│   └── predict.py              # Day 3: cached artifact loading and inference
├── reports/
│   ├── metrics_latest.json     # Day 4: latest metrics, report, and confusion matrix
│   ├── confusion_matrix.csv    # Day 4: labeled latest confusion matrix
│   ├── experiments.json        # Day 4: append-only run history
│   ├── dashboard_preview.html  # Day 5: actual TestClient dashboard output
│   ├── day5_model_structure.json # Day 5: actual saved pipeline inspection
│   ├── day5_validation_source.json # Day 5: held-out split provenance evidence
│   ├── day5_analysis_summary.json # Day 5: actual GET /analysis/summary response
│   ├── day5_analysis_cli_output.json # Day 5: actual analysis CLI output
│   ├── day5_prediction_sample.json # Day 5: actual explainable prediction response
│   ├── day5_smoke_output.txt   # Day 5: full in-process smoke-test output
│   ├── day6_smoke_output.txt   # Day 6: actual queue, retraining, and activation evidence
│   ├── day6_pytest_output.txt  # Day 6: saved full-suite pytest output
│   ├── day7_release_report.md  # Day 7: release report and verification summary
│   └── retraining_report_*.json # Day 6: actual controlled-retraining reports
├── requirements/
│   ├── day-1-foundation.md     # Day 1 specification
│   ├── day-2-data-pipeline.md  # Day 2 specification
│   ├── day-3-model-training.md # Day 3 specification
│   └── day-4-ml-pipeline.md    # Day 4 specification
├── utils/
│   └── __init__.py             # Shared utility extension point
├── tests/
│   ├── conftest.py             # Shared training fixtures and Day 6/7 storage isolation
│   ├── test_api.py             # Day 1 endpoint tests
│   ├── test_preprocess.py      # Day 2 pipeline tests
│   ├── test_preview_api.py     # Day 2 preview endpoint tests
│   ├── test_pipeline_predict_api.py # Day 4 prediction API tests
│   ├── test_predict_api.py     # Day 3 prediction and regression tests
│   ├── test_compare_runs.py    # Day 4 run-comparison tests
│   ├── test_reports.py         # Day 4 report and experiment-history tests
│   ├── test_training.py        # Day 3 training pipeline tests
│   ├── test_prediction_explanation.py # Day 5 explanation and threshold tests
│   ├── test_feedback.py        # Day 5 feedback validation and storage tests
│   ├── test_analysis.py        # Day 5 validation analysis and endpoint tests
│   ├── test_dashboard.py       # Day 5 dashboard and HTML-escaping tests
│   ├── test_review_queue.py    # Day 6 queue, actions, and feedback-import tests
│   ├── test_model_registry.py  # Day 6 registry and activation tests
│   ├── test_retraining.py      # Day 6 controlled retraining and rollback tests
│   ├── test_day6_api.py        # Day 6 HTTP endpoint tests with TestClient
│   ├── test_config.py          # Day 7 configuration precedence and validation tests
│   ├── test_day7_api.py        # Day 7 batch, model-info, retrain, logging tests
│   ├── test_day8_llm_service.py # Day 8 mocked retries, errors, and SSE parser
│   └── test_day8_chat_api.py   # Day 8 chat, streaming, CORS, and status tests
├── frontend/                    # Day 8: React + TypeScript + Vite workspace
│   ├── src/
│   │   ├── pages/               # Overview, Chat, History, Models, System, Settings
│   │   ├── components/          # Layout, chat, and shared UI primitives
│   │   ├── context/             # Conversations, preferences, status, toasts
│   │   ├── lib/                 # API client, SSE parser, formatting, storage
│   │   └── test/                # Vitest + Testing Library tests
│   ├── vite.config.ts           # Dev proxy / production base `/app/`
│   └── package.json
├── config.py                   # Day 5-8: validated JSON/env settings and thresholds
├── config.json                 # Day 7-8: non-secret application and LLM defaults
├── .env.example                # Day 8: safe environment-variable template
├── dashboard.py                # Day 5: escaped HTML dashboard renderer
├── feedback_log.py             # Day 5: append-only JSONL feedback storage
├── model_evaluation.py         # Day 6: shared old/new model metrics
├── model_registry.py           # Day 6: version registry and safe activation
├── review_queue.py             # Day 6: review queue storage and actions
├── retraining.py               # Day 6: controlled retraining and reports
├── preprocess.py               # Day 2 pipeline CLI
├── train_model.py              # Day 3 training CLI
├── train.py                    # Day 4 Logistic Regression pipeline CLI
├── reporting.py                # Day 4 report writing and append-only history
├── compare_runs.py             # Day 4 run comparison by macro F1
├── sample_requests.json        # Fictional prediction examples
├── main.py                     # Day 1-7 in-process TestClient smoke runner
├── requirements.txt            # pip dependency mirror
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

## Stack

- Python 3.10+ (the workspace runs Python 3.14.7)
- FastAPI, Pydantic, Uvicorn, httpx
- pandas, NumPy
- scikit-learn, joblib
- React 18, TypeScript, Vite, React Router
- lucide-react icons, react-markdown, custom CSS design system
- pytest + FastAPI `TestClient`; Vitest + Testing Library for the UI
- uv for Python dependencies, npm for the frontend

## Quick start

Run these commands from the project root (Windows PowerShell shown):

```powershell
cd C:\Users\trina\OneDrive\Desktop\AIFullStackProject
uv sync
uv run python preprocess.py
uv run python train_model.py
uv run python train.py
uv run python model_registry.py
uv run pytest
uv run python main.py
```

Day 8 frontend setup and production build:

```powershell
cd frontend
npm install
npm run test
npm run build
cd ..
uv run uvicorn app.main:app --reload
```

When `frontend/dist/` exists, FastAPI serves the React workspace at
<http://127.0.0.1:8000/app/> and redirects `/` there. Without a build, `/`
redirects to `/docs` instead. For frontend development with hot reload, run the
API on port 8000 and `npm run dev` inside `frontend/`; Vite proxies `/chat`,
`/system`, and the classifier APIs to FastAPI.

Chat requires a server-side key. Set it in the API process environment (never
in the frontend or `config.json`):

```powershell
$env:VJ_LLM_API_KEY = "your-provider-key"
$env:VJ_LLM_MODEL = "gpt-4o-mini"
uv run uvicorn app.main:app --reload
```

See [`.env.example`](.env.example) for every optional LLM setting and
[Day 8 chat and streaming](#day-8-secure-llm-chat-and-react-workspace) for
provider-compatible base URLs.

`python model_registry.py` registers the existing `models/model.joblib` as
`v1-initial` if it is not registered yet; it is idempotent. The first
`GET /models/versions` call performs the same registration automatically.

Day 7 reads non-secret defaults from `config.json`; environment variables such
as `VJ_REVIEW_THRESHOLD`, `VJ_REVIEW_QUEUE_THRESHOLD`, `VJ_MODEL_ARTIFACT_PATH`,
and `VJ_LOG_LEVEL` override individual values. Set `VJ_CONFIG_PATH` to load a
different JSON file. See [Day 7 configuration](#day-7-configuration). Runtime
logs are written to `logs/app.log` and mirrored to the console.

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
python model_registry.py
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
| Day 4 | POST | `/predict/logistic` | Predict with the Logistic Regression pipeline; Day 5 adds `top_features`, `review_required`, and the `manual_review` alias. |
| Day 5 | POST | `/feedback` | Append validated reviewer feedback; optional `ticket_id` is validated and persisted. |
| Day 5 | GET | `/analysis/summary` | Held-out accuracy, class-wise metrics, mistakes, and low-confidence cases. |
| Day 5 | GET | `/dashboard` | Browser-viewable HTML error-analysis dashboard. |
| Day 6 | GET | `/review-queue` | List review records; optional `?status=pending` filter. |
| Day 6 | POST | `/review-queue/flag` | Add a user-flagged misclassification; duplicates are prevented. |
| Day 6 | POST | `/review-queue/import-feedback` | Import corrected or low-confidence Day 5 feedback as pending. |
| Day 6 | POST | `/review-queue/{ticket_id}/approve` | Approve a pending/deferred record with reviewer details. |
| Day 6 | POST | `/review-queue/{ticket_id}/reject` | Reject a pending/deferred record with reviewer details. |
| Day 6 | POST | `/review-queue/{ticket_id}/defer` | Defer a pending record for a later decision. |
| Day 6 | GET | `/models/versions` | List registered versions and the active version. |
| Day 6 | POST | `/models/retrain` | Run controlled retraining and return its actual report. |
| Day 6 | POST | `/models/activate/{version_id}` | Validate and activate a registered model version. |
| Day 7 | POST | `/predict-batch` | Classify a bounded batch with the active Logistic Regression model. |
| Day 7 | GET | `/model-info` | Active version, artifact, classes, metrics, thresholds, and version count. |
| Day 7 | POST | `/retrain` | Controlled-retraining alias; registers a new inactive version and never activates it. |
| Day 8 | POST | `/chat` | Complete assistant reply from validated conversation history. |
| Day 8 | POST | `/chat/stream` | Incremental SSE stream (`meta`, `delta`, `done`, `error`). |
| Day 8 | GET | `/chat/config` | Non-secret provider, model, limits, and retry policy. |
| Day 8 | GET | `/system/status` | API, LLM, classifier, and review-queue health snapshot. |
| Day 8 | GET | `/system/config` | Non-secret runtime limits and thresholds. |
| Day 8 | GET | `/app/` | Built React workspace served by FastAPI (when a build exists). |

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

The example above is the Day 3 `/predict` response. The Day 4 route returns the
same three fields under a new path. Day 5 adds `top_features`,
`review_required` (using the shared threshold), and `manual_review`, an alias
that always equals `review_required`. See
[Review threshold](#review-threshold) and
[How explainable predictions work](#how-explainable-predictions-work).

`confidence` is the model probability for the predicted class. It is a
confidence-like score, not a calibrated production probability.
`class_probabilities` is nullable for models that do not implement
`predict_proba`.

Prediction error behavior:

| Condition | Result |
| --- | --- |
| Blank or malformed `text` | `422` with validation detail |
| Missing `artifacts/trained_model.pkl` or `artifacts/vectorizer.pkl` | `503` with a reminder to run `train_model.py` |
| Missing active model artifact or invalid registry | `503` with a reminder to run `train.py` or activate a valid version |
| Invalid feedback confidence or label | `422` with validation detail |
| Invalid or unsafe `ticket_id` | `422` with validation detail |
| Feedback file cannot be written | `500` with a generic storage message |
| Missing validation data or model | `503` from `/analysis/summary`; `/dashboard` still renders an explanatory message |
| Invalid review action input | `422` with validation detail |
| Unknown review ticket ID | `404` |
| Approved/rejected record ordered to change again | `409` with the current status |
| Review queue cannot be read | `503` from `GET /review-queue` |
| Review queue cannot be written | `500` with a generic storage message |
| Empty, oversized, malformed, or duplicate `/predict-batch` input | `422` with validation detail before inference |
| Missing active model for `/predict-batch` or `/model-info` | `503` with an actionable message |
| Unexpected batch inference failure | `500` with a generic message; no partial queue writes |
| Unsupported `/retrain` action | `422` before any training or artifact write |
| Retraining has no usable approved feedback, insufficient data, or missing training classes | `422` with a clear reason; the previous active model stays active |
| Unknown model version | `404` |
| Activation of an invalid or missing artifact | `422`; the previously active version stays active |
| Invalid configuration file or value | Application startup fails with a `ConfigurationError` naming the setting |
| Unexpected inference, analysis, queue, retraining, or activation failure | `500` with a generic message and request ID |
| Successful prediction, analysis, or feedback write | `200` (`201` for a new feedback record) |

There is no hardcoded fallback category and no fabricated explanation token.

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
category, confidence, and class probabilities. Day 5 adds the explanation and
review fields. The pipeline contains both the TF-IDF vectorizer and the Logistic
Regression classifier, so there are no separate artifacts to keep in sync.

### Day 4 results on illustrative inputs

Day 4 returned only `predicted_category`, `confidence`, and
`class_probabilities`. Applying the later Day 5 review rule to those
confidences gives:

| Scenario | Predicted | Confidence | Below 0.60 threshold |
| --- | --- | --- | --- |
| Billing | `Billing` | 0.4309 | `true` |
| Technical | `Technical` | 0.4358 | `true` |
| Account | `Account` | 0.3508 | `true` |
| General | `General` | 0.4523 | `true` |
| Technical | `Technical` | 0.4362 | `true` |

The Day 4 probabilities are lower and less extreme than the Day 3 Naive Bayes
probabilities. Neither model is calibrated on 32 tickets, so the confidence
values should not be treated as production probabilities. All five fall below
the Day 5 threshold and would be flagged for review.

### Manual review threshold

`POST /predict/logistic` flags low-confidence predictions. The single setting
now lives in `config.py` as `REVIEW_THRESHOLD` (default `0.60`, optional
`VJ_REVIEW_THRESHOLD` override) and is shared by live prediction and validation
analysis. `manual_review` is a Day 5 alias and is always equal to
`review_required`.

This Day 4 response was captured before the Day 5 fields were added:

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

The current Day 5 response adds `review_required`, `manual_review`, and
`top_features`; see the
[Day 5 section](#day-5-explainable-inference-and-error-analysis) for an actual
current response.

### Reports and experiment tracking

Every `train.py` run writes three files under `reports/`:

| File | Contents |
| --- | --- |
| `reports/metrics_latest.json` | Latest accuracy, macro F1, per-class report, labels, confusion matrix, split metadata, and the review threshold. |
| `reports/confusion_matrix.csv` | The latest labeled confusion matrix, one row and column per class. |
| `reports/experiments.json` | Append-only JSON array of every recorded run. Existing entries are preserved; duplicate `run_id` values are rejected. |

Actual generated confusion matrix:

```text
,Account,Billing,General,Technical
Account,1,0,0,1
Billing,0,0,0,1
General,0,0,0,0
Technical,0,0,0,5
```

Compare at least two recorded runs by held-out macro F1:

```bash
uv run python compare_runs.py
```

Actual output from two recorded runs:

```text
Experiments: reports/experiments.json
Rank  Macro F1  Accuracy  Run ID                          Model
----  --------  --------  ------------------------------  -------------------------
1     0.3750    0.7500    day4-20261207T080922474511Z     tfidf_logistic_regression
2     0.3750    0.7500    day4-20261207T080926631834Z     tfidf_logistic_regression

Best macro F1: 0.3750 (day4-20261207T080922474511Z)
Worst macro F1: 0.3750 (day4-20261207T080926631834Z)
Best - worst delta: 0.0000
```

Both runs use the same fixed split and configuration, so the metrics are
identical; the different run IDs prove the history is append-only.

## Day 5 explainable inference and error analysis

### What Day 5 adds

Day 5 keeps the Day 4 pipeline and adds five reviewer-facing capabilities:

1. Local per-prediction explanations from the actual Logistic Regression
   coefficients.
2. A configurable `REVIEW_THRESHOLD` shared by predictions and analysis.
3. `POST /feedback` with append-only local storage.
4. Held-out validation analysis at `GET /analysis/summary`.
5. An HTML error-analysis dashboard at `GET /dashboard`.

### How explainable predictions work

Before adding explanations, the saved artifact was inspected. It is **one
complete scikit-learn `Pipeline`**, not separate vectorizer and classifier
files. Actual inspection result:

```text
artifact_type:       sklearn.pipeline.Pipeline
steps:               ["tfidf", "classifier"]
vectorizer:          TfidfVectorizer
classifier:          LogisticRegression
classes:             Account, Billing, General, Technical
coefficient shape:   (4, 417)
vocabulary size:     417
```

The full machine-readable evidence is in
`reports/day5_model_structure.json`, and
`test_saved_artifact_is_a_complete_pipeline` guards this structure. Because the
artifact is a complete pipeline, Day 5 reuses it directly instead of trying to
load separate objects. For one input text the code:

1. Normalizes the text with the Day 2 `normalize_text` rules.
2. Extracts the active TF-IDF features with
   `pipeline.named_steps["tfidf"].transform(...)`.
3. Reads `pipeline.named_steps["classifier"].coef_`.
4. Finds the predicted class's index in `classifier.classes_`.
5. Multiplies each active TF-IDF value by that class's coefficient:
   `contribution = tfidf_value * coefficient`.
6. Keeps positive contributions, sorts them descending, and returns up to five
   real tokens.

This is a **local explanation** for one prediction, not global feature
importance and not a causal claim. The intercept is constant for the predicted
class and does not change the ranking. Negative and non-finite contributions are
calculated but deliberately excluded from the positive explanation list;
`test_non_positive_and_non_finite_contributions_are_excluded` verifies that.

Class-order handling:

- **Multiclass:** `coef_` has one row per class in `classes_` order.
- **Binary:** scikit-learn stores one coefficient row for `classes_[1]`; the
  negative class uses the negated row.
- **Unknown tokens:** the vectorizer ignores out-of-vocabulary tokens. If no
  active feature has a positive contribution, `top_features` is an empty list;
  the code never invents a token.
- **Stop words:** tokens removed by the vectorizer's English stop-word list
  never appear in the explanation.

Actual response from `POST /predict/logistic` for
`"The invoice total is incorrect and I was charged twice."` (numbers rounded
to six decimals for display):

```json
{
  "predicted_category": "Billing",
  "confidence": 0.333587,
  "class_probabilities": {
    "Account": 0.219960,
    "Billing": 0.333587,
    "General": 0.125272,
    "Technical": 0.321181
  },
  "manual_review": true,
  "review_required": true,
  "top_features": [
    {"token": "total", "importance": 0.162811},
    {"token": "invoice", "importance": 0.145190},
    {"token": "incorrect", "importance": 0.096159},
    {"token": "total incorrect", "importance": 0.096159}
  ]
}
```

`predicted_category` is retained as the Day 4 API contract; it is the predicted
label. `manual_review` is a Day 5 alias for `review_required` and is always
equal to it. The full actual response is saved in
`reports/day5_prediction_sample.json`. The sentence above is an illustrative
input; the JSON is an actual response captured from the saved model through
`TestClient`.

The utility function `get_prediction_explanation(text)` returns the shorter
Day 5 shape: `predicted_label`, `confidence`, `top_features`, and
`review_required`. It uses the same pipeline and the same contribution
calculation.

### Review threshold

The single setting lives in `config.py`:

```python
DEFAULT_REVIEW_THRESHOLD = 0.60
REVIEW_THRESHOLD = load_review_threshold()
```

- Confidence **below** 0.60 means `review_required = true`.
- Confidence **equal to or above** 0.60 means `review_required = false`.
- An optional environment variable, `VJ_REVIEW_THRESHOLD`, can override the
  default. It is read once at import and validated as a finite number between
  0 and 1.
- `config.validate_review_threshold()` rejects negative values, values above
  1, `NaN`, infinity, booleans, and non-numeric values.
- Prediction and validation analysis both call
  `models.pipeline_predict.get_review_threshold()`, so they cannot drift.

### Reviewer feedback

`POST /feedback` accepts:

| Field | Required | Validation |
| --- | --- | --- |
| `ticket_text` | Yes | Non-blank, trimmed, at most 5,000 characters |
| `predicted_label` | Yes | One of `Account`, `Billing`, `General`, `Technical`; case-insensitive |
| `confidence` | Yes | Finite number from 0 to 1 inclusive |
| `corrected_label` | No | Same supported labels, or `null`/blank |
| `reviewer_notes` | No | Trimmed; blank becomes `null`; at most 2,000 characters |

Example request:

```json
{
  "ticket_text": "The invoice total is incorrect and I was charged twice.",
  "predicted_label": "Billing",
  "confidence": 0.4309,
  "corrected_label": "Billing",
  "reviewer_notes": "Confirmed duplicate charge; refund requested."
}
```

Actual response captured with a **temporary** log path, so no fabricated record
was added to the real feedback log:

```json
{
  "status": "success",
  "message": "Feedback logged successfully.",
  "record": {
    "ticket_text": "The invoice total is incorrect and I was charged twice.",
    "predicted_label": "Billing",
    "confidence": 0.4309,
    "corrected_label": "Billing",
    "reviewer_notes": "Confirmed duplicate charge; refund requested.",
    "timestamp": "2026-12-09T03:50:16.042534+00:00"
  }
}
```

Storage details:

- Location: `logs/feedback.jsonl`.
- Format: one JSON object per line (JSON Lines). This avoids CSV quoting
  problems when ticket text or notes contain commas, quotes, or newlines.
- The parent directory is created automatically.
- Every successful call appends one line; earlier records are never rewritten.
- A missing file or a zero-byte file is treated as an empty log.
- Blank lines are skipped.
- Malformed JSON lines are reported as a storage error rather than silently
  ignored.
- The `logs/` directory is gitignored because feedback is runtime data.
- Storage failures return `500` with a generic message and do not expose the
  filesystem path.

### Validation error analysis

There is no separate validation CSV in this project. Day 5 does **not** create a
new split and does **not** evaluate on training rows. It reuses the existing
deterministic 25% held-out test split from `train_model.split_dataset` (the same
unseen rows used for Day 4 evaluation): **8 validation rows**. Those rows are
never used to fit the pipeline. Validation labels are used only for comparison,
never as model inputs. If a separate validation file is desired later, it should
be added and approved explicitly rather than silently replacing this split.

Actual evidence is saved in `reports/day5_validation_source.json`:

```text
data files:                    processed_tickets.csv, raw_tickets.csv, tickets.csv
separate validation file:      not found
validation source:             deterministic 25% held-out test split
validation rows:               8
training rows:                 24
train/test indices disjoint:   true
evaluates on training rows:    false
new split created for Day 5:   false
```

The `General` class is a singleton held in training by the existing Day 4
split, so its validation sample count is `0` and its class-wise accuracy is
`null` (unavailable), not `0.0`.

Actual `GET /analysis/summary` result:

```text
Total validation samples: 8
Correct predictions:       6
Incorrect predictions:     2
Overall accuracy:          0.7500
Low-confidence cases:      8
Review threshold:          0.6000
```

| Category | Validation samples | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| Account | 2 | 1 | 0.5000 |
| Billing | 1 | 0 | 0.0000 |
| General | 0 | 0 | N/A (no samples) |
| Technical | 5 | 5 | 1.0000 |

Common misclassification pairs:

| Actual | Predicted | Count |
| --- | --- | ---: |
| Account | Technical | 1 |
| Billing | Technical | 1 |

All eight validation predictions have confidence below 0.60, so all eight are
counted as low-confidence and listed (lowest confidence first) in
`low_confidence_examples`. The full actual response is saved in
`reports/day5_analysis_summary.json`. The same summary can be printed locally
with `python analysis/validation_analysis.py` or
`python -m analysis.validation_analysis`; its actual output is saved in
`reports/day5_analysis_cli_output.json`.

The analysis handles missing data or a missing model with a clear `503`
response. `/dashboard` catches the same errors and still renders a useful page.

### HTML dashboard

`GET /dashboard` returns `HTMLResponse` from `dashboard.py`. Jinja2 is not used.
The page shows:

- project name;
- total validation samples;
- overall accuracy;
- correct and incorrect counts;
- low-confidence count;
- configured review threshold;
- class-wise performance table;
- common misclassification table;
- low-confidence examples with correct/incorrect badges;
- recent reviewer feedback, newest first.

Every dynamic value — including ticket text, reviewer notes, labels, and error
messages — is passed through `html.escape(..., quote=True)` before insertion.
There is no JavaScript and no unescaped user content. Empty feedback and
unavailable validation results each have a clear message. The dashboard
displays the same configured threshold returned by the shared analysis
function; it does not define a separate threshold.

Actual TestClient output was saved to `reports/dashboard_preview.html`; the full
smoke log is in `reports/day5_smoke_output.txt`.

### Known Day 5 limitations

- The validation set has only eight rows and no `General` samples. Metrics are
  unstable and should not be treated as production evidence.
- Explanations show which TF-IDF features push the model toward the predicted
  class. They are not causal explanations and should not be read as reasons a
  human would accept.
- The model's probabilities are not calibrated.
- Feedback is local JSONL with no authentication, no reviewer identity, and no
  automatic retraining. It is a review log, not a production feedback service.
  Labels are validated, but prediction IDs are not stored, so the original
  prediction is recorded rather than independently re-checked against the
  model.
- The dashboard is a local reviewer tool; it should not be exposed publicly.
- The tiny vocabulary means some reasonable words (or all words in an
  out-of-vocabulary sentence) produce few or no positive explanation tokens.

### Result provenance

The ticket messages in `sample_requests.json` and in the examples above are
**illustrative fictional inputs**. The predicted labels, probabilities, feature
contributions, metrics, and HTML shown in this README and in `reports/` are
**actual outputs from the saved local models**, captured through
`fastapi.testclient.TestClient`; they are not hand-written expected values.
They are still results from a tiny demonstration dataset, not production
benchmarks.

## Day 6 human review and model versioning

### What Day 6 adds

Day 6 keeps the Day 4/5 prediction contract and adds a complete human-in-the-loop
cycle:

1. Predictions below a configurable **queue** threshold are captured silently.
2. Users can flag a misclassification; the same text is never queued twice.
3. Corrected or low-confidence Day 5 feedback can be imported into the queue.
4. Reviewers approve, reject, or defer each pending record with a name and
   optional comment.
5. Only approved records with an explicit corrected label can feed retraining.
6. Each successful retrain creates a new artifact and registry version, and is
   evaluated against the same held-out rows as the active model.
7. Activation is a separate, validated action. Retraining never activates a
   model automatically.

The Day 5 **manual-review** flag (default `0.60`) and the Day 6 **queue**
threshold (default `0.65`) are deliberately separate settings. A prediction can
be flagged in the response, queued, both, or neither.

### Review queue

Storage is a local JSON list at `data/review_queue/review_queue.json`. Every
record contains:

| Field | Meaning |
| --- | --- |
| `ticket_id` | Stable ID generated from the normalized text (`PRED-`, `FLAG-`, or `FB-` prefix). |
| `text` | Ticket message exactly as submitted, after trimming. |
| `predicted_category` | The model prediction that triggered the record. |
| `confidence` | Prediction confidence in `[0, 1]`. |
| `source` | `low_confidence_prediction`, `user_flag`, or `day5_feedback`. |
| `suggested_label` | Human-supplied corrected label; `null` until someone provides one. |
| `status` | `pending`, `approved`, `rejected`, or `deferred`. |
| `reviewer` | Reviewer name; required after a decision. |
| `review_comment` | Optional reviewer note. |
| `created_at` | UTC ISO 8601 creation timestamp. |
| `reviewed_at` | UTC decision timestamp; `null` while pending. |

Queue behavior:

- New records always start as `pending`.
- A missing queue file or a zero-byte file is a valid empty queue.
- Writes validate every record and use an atomic replace.
- Duplicate prevention uses the normalized ticket text, not the ticket ID, so
  the same message cannot enter twice from prediction, flagging, and feedback
  import.
- Existing decisions are never rewritten by a duplicate submission.
- Allowed transitions are `pending -> approved`, `pending -> rejected`,
  `pending -> deferred`, `deferred -> approved`, and `deferred -> rejected`.
  Approved and rejected are terminal; deferring a deferred record is rejected.
- A reviewer name is trimmed and cannot be blank. Corrected labels must be one
  of the four supported categories.

Actual Day 6 demo queue evidence:

```text
Total records: 6
By status: pending 1, approved 3, rejected 1, deferred 1
By source: low_confidence_prediction 3, user_flag 2, day5_feedback 1
Approved with an explicit corrected label: 3
```

The five illustrative prediction messages used for the demo all had confidence
below `0.65`, so they were queued without changing the prediction response.
The user-flag calls enriched two existing pending records instead of creating
duplicates (`created=false`). The full evidence is in
`reports/day6_smoke_output.txt`.

Example reviewer action:

```http
POST /review-queue/PRED-792262E16493/approve
Content-Type: application/json

{
  "reviewer": "demo-reviewer",
  "review_comment": "Duplicate invoice charge is a billing issue.",
  "corrected_label": "Billing"
}
```

The response is `200` with the updated record: `status` is `approved`,
`suggested_label` is `Billing`, `reviewer` and `reviewed_at` are populated, and
the original `predicted_category` (`Technical`) is preserved. Repeating an
action on an approved or rejected record returns `409`; an unknown ticket ID
returns `404`.

### Day 5 feedback import

`POST /review-queue/import-feedback` reads `logs/feedback.jsonl` without
modifying it. A feedback record is considered disputed when it has an explicit
`corrected_label` or when its confidence is below the queue threshold. The
import:

- stores `predicted_label` in `predicted_category`;
- stores `corrected_label` in `suggested_label`;
- sets `source` to `day5_feedback`;
- leaves the record `pending` with `reviewer=null` and `reviewed_at=null`;
- skips high-confidence feedback that has no correction;
- skips duplicates already in the queue.

`POST /feedback` also mirrors a corrected/low-confidence record into the queue
after a successful append. That mirroring does not modify the JSONL feedback
record and never approves anything.

### Approved-only retraining

`POST /models/retrain` reads the original `data/processed_tickets.csv`, recreates
the same deterministic split used by Day 4 (`random_state=42`, 24 train / 8
holdout), and merges feedback only into the training portion. A queue record is
eligible only when all of these are true:

- `status == "approved"`;
- `suggested_label` is present and valid;
- the reviewer is recorded;
- the text is non-blank;
- the normalized text is not already in the training data and is not in the
  holdout.

Pending, rejected, and deferred records are excluded. An approved record without
a corrected label is excluded too. The predicted category is never treated as
ground truth. Duplicate and holdout texts are skipped and counted in the report.

The retraining flow:

1. Load and validate the active model artifact.
2. Evaluate the active model on the fixed 8-row holdout.
3. Validate the original training data and split.
4. Merge approved feedback into the training rows only.
5. Fit one new TF-IDF + Logistic Regression pipeline.
6. Evaluate the new pipeline on the **same** holdout.
7. Save a new `models/ticket_model_<version>.joblib`; an existing artifact is
   never overwritten.
8. Register the new version as **inactive**.
9. Write the actual metrics and provenance to a report.

If anything fails, the registry pointer is restored, any partial new artifact is
removed, and the previously active model remains active. There is no automatic
activation.

### Model registry and activation

`metadata/model_registry.json` is the source of truth for versions and the
active pointer:

```text
v1-initial                      models/model.joblib                         active
v2-20261209T055309729633Z       models/ticket_model_v2-...joblib            inactive
```

`GET /models/versions` lists both versions. `v1-initial` was registered from the
existing Day 4 model; `v2-...` came from one successful controlled retrain using
three approved corrected records.

Activate a version explicitly:

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/models/activate/v2-20261209T055309729633Z"
```

The endpoint loads and validates the artifact before changing the registry. It
then clears the inference cache, so the next prediction uses the new artifact
without a server restart. An unknown version returns `404`; a missing or invalid
artifact returns `422` and leaves the old version active.

A temporary live activation drill was performed and then reverted:

```text
Before:  v1-initial -> "Technical" (0.336805)
During:  v2-...      -> "Billing"   (0.489761)
Restored:v1-initial -> "Technical" (0.336805)
```

This proves that activation switches inference and that reverting restores the
previous model. It is **not** evidence that v2 is better.

### Actual retraining result

The successful run produced:

```text
Report:        reports/retraining_report_20261209_055309.json
Old version:   v1-initial
New version:   v2-20261209T055309729633Z
Original train:24 rows
Approved used: 3 rows
Combined train:27 rows
Holdout:       8 rows (unchanged)
Dataset:       processed-tickets-2a3c3c8098a0+approved-3
Status:        success
Active after:  v1-initial (new version is inactive)
```

| Metric | Old v1 | New v2 |
| --- | ---: | ---: |
| Accuracy | 0.750000 | 0.750000 |
| Macro precision | 0.428571 | 0.428571 |
| Macro recall | 0.375000 | 0.375000 |
| Macro F1 | 0.375000 | 0.375000 |
| Holdout samples | 8 | 8 |

Per-class F1 was also identical: Account `0.666667`, Billing `0.0`, General
`0.0` (zero holdout support), Technical `0.833333`. The retrained model is
therefore **not** claimed to be an improvement. With three added records and an
eight-row holdout, the honest conclusion is that this run produced no measurable
change.

Every report is written as
`reports/retraining_report_YYYYMMDD_HHMMSS.json` and includes the old/new
version IDs, training timestamp, sample counts, dataset version, old/new
metrics with per-class values and confusion matrices, artifact path, active
version after the run, skipped duplicate/holdout counts, and the approved ticket
IDs.

### Day 6 limitations and security considerations

1. **Limited dataset.** The project contains only 32 cleaned tickets and an
   8-row holdout. The `General` category has zero holdout samples, so its
   performance cannot be reliably evaluated. Day 6 metrics are
   demonstration-scale.
2. **Insufficient feedback for model replacement.** Only three approved
   feedback records were available. That is not enough evidence to replace the
   active model. The retrained model is retained as a separate inactive version
   until there is sufficient validation evidence.
3. **Local storage and security.** The review queue and model registry are local
   JSON files. They have no authentication, authorization, per-user audit
   identity, or multi-process locking. Reviewer names are self-asserted, and the
   files can be edited outside the API. This implementation is intended for a
   local demonstration, not a shared or production environment.
4. **Synchronous retraining.** Retraining runs synchronously inside the API
   request. This is acceptable for a small local demo but can block requests
   during longer training operations. A production system should use a
   background job or a dedicated training service.
5. **Joblib artifact security.** Joblib model artifacts can execute code when
   loaded. Only load trusted artifacts generated by this project. Never load
   untrusted or externally supplied Joblib files.

Duplicate prevention intentionally collapses the same normalized ticket text
even if it arrives under different ticket IDs.

### Deployment notes

This build is intended to run on a trusted local machine. Keep the server bound
to `127.0.0.1` and do not expose it to an untrusted network. Before any shared or
production deployment:

- add authentication and authorization for reviewers, retraining, and model
  activation;
- replace the JSON queue and registry with transactional storage that supports
  locking, backups, and concurrent access;
- run retraining in a background worker with timeouts and resource limits;
- restrict write access to the model directory and verify artifact provenance
  with checksums or signatures;
- add audit logging for review decisions, retraining runs, and activations;
- keep the dashboard and review UI behind the same access controls.

## Day 7 production hardening

### What Day 7 adds

Day 7 hardens the existing application without changing the Day 1–6 response
contracts:

- validated JSON + environment configuration, with startup-time checks;
- structured JSON Lines logging to the console and `logs/app.log`, including a
  per-request ID and safe prediction, queue, feedback, retraining, and error
  events;
- `POST /predict-batch` for bounded multi-ticket inference with low-confidence
  routing;
- `GET /model-info` plus a consolidated `artifacts/model_metadata.json`
  snapshot;
- `POST /retrain` as a controlled-retraining alias that always reports
  `activated: false`;
- a request-level fallback that returns clean JSON for unexpected errors and
  never exposes stack traces or raw ticket text in logs or responses.

### Day 7 configuration

Configuration is resolved once at import time with this precedence:

1. environment variables (`VJ_*`);
2. `config.json` (or the file named by `VJ_CONFIG_PATH`);
3. built-in safe defaults.

A missing default `config.json` is valid. A missing or malformed **explicit**
`VJ_CONFIG_PATH` is an error so a deployment typo cannot silently change
settings. Relative paths are resolved against the project root.

| JSON key | Environment override | Default |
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
| `max_batch_size` | `VJ_MAX_BATCH_SIZE` | `100` (maximum `1000`) |

Thresholds must be finite values in `[0, 1]`; the batch limit must be a positive
integer; the log level must be a standard level name; and the model version must
contain only safe identifier characters. Invalid values raise a
`ConfigurationError` with the setting name.

### Structured logging

`configure_logging()` installs the same JSON formatter on a console handler and
a rotating file handler (`2 MB`, three backups). Each event is one JSON object:

```json
{
  "timestamp": "2026-12-10T08:19:14.310979+00:00",
  "level": "INFO",
  "event": "prediction_completed",
  "logger": "vj_assist",
  "batch_index": 1,
  "ticket_id": "TKT-1002",
  "predicted_category": "Account",
  "confidence": 0.358755,
  "review_required": true,
  "queued_for_review": true,
  "endpoint": "/predict-batch",
  "request_id": "581fd96a271f4146b079a14d0d89736f"
}
```

Logged event families include startup/shutdown, request completion/failure,
predictions, confidence/queue decisions, feedback, review decisions, model
activation, metadata synchronization, retraining start/completion/failure, and
unhandled exceptions. Ticket text and reviewer free-text notes are deliberately
never logged. A caller-provided `X-Request-ID` is accepted only when it is short
and log-safe; otherwise a UUID is generated. The request ID is echoed in the
`X-Request-ID` response header, and responses also set
`X-Content-Type-Options: nosniff`.

### Batch prediction

```json
{
  "tickets": [
    {
      "ticket_id": "TKT-1001",
      "text": "The invoice total is incorrect and I was charged twice."
    },
    {
      "text": "I cannot log in after a password reset."
    }
  ]
}
```

```json
{
  "total": 2,
  "review_required_count": 2,
  "queued_for_review_count": 2,
  "results": [
    {
      "index": 0,
      "ticket_id": "TKT-1001",
      "predicted_category": "Billing",
      "confidence": 0.333587,
      "class_probabilities": {"Account": 0.12, "Billing": 0.34, "General": 0.21, "Technical": 0.33},
      "manual_review": true,
      "review_required": true,
      "top_features": [{"token": "invoice", "importance": 0.117332}],
      "queued_for_review": true
    }
  ]
}
```

Batch behavior:

- text is trimmed and must be non-blank and at most 5,000 characters;
- the batch must contain 1 to `max_batch_size` tickets;
- `ticket_id` values must be unique when supplied;
- normalized ticket text must be unique within the batch;
- results are returned in input order with zero-based `index`;
- inference for the whole batch completes before any queue write, so a
  mid-batch inference failure cannot leave a partial queue side effect;
- low-confidence results use the same deduplicated review queue as single
  predictions; `queued_for_review` is true when the record is represented in the
  queue, including an existing pending duplicate;
- missing model artifacts return `503`; malformed input returns `422`.

### Model information and metadata

`GET /model-info` reports the active registry version, artifact path and
existence, architecture, classes, dataset version, training time, stored metrics,
both thresholds, supported labels, total registered versions, application
version, and update timestamp. The same information is written atomically to
`artifacts/model_metadata.json` at startup (when a registry already exists), after
successful retraining, and after explicit model activation. The registry remains
the source of truth; the metadata file is a read-only snapshot. Synchronization is
idempotent: if only the timestamp would change, the existing snapshot is kept.

If the active artifact is missing or invalid, `/model-info` returns `503` with an
actionable message and does not expose a traceback.

### Controlled retraining alias

`POST /retrain` accepts an optional body:

```json
{"action": "retrain"}
```

Omitting the body or `action` also selects `retrain`. Any other action returns
`422` before training starts. The endpoint delegates to the existing Day 6
`retraining.run_retraining()` flow, returns the actual report, and always reports
`activated: false`. The new version is registered as inactive; the active
version is unchanged. No approved feedback returns `422`, and a failed run leaves
the previous model active. The existing `POST /models/retrain` endpoint remains
available for backward compatibility.

### Day 7 tests: real versus mocked

The Day 7 suite uses FastAPI `TestClient` end to end. Tests whose docstring
starts with **Real model** use the actual saved TF-IDF + Logistic Regression
artifact and real JSON persistence. Mocking is limited to cases where a
deterministic score or a controlled failure is required:

| Test area | Real or mocked |
| --- | --- |
| `/health`, real `/model-info`, real `/predict-batch`, end-to-end `/retrain`, actual feedback persistence | Real model/artifacts and real HTTP + file storage |
| Low-confidence batch queueing | Prediction function mocked only to force `0.42`; HTTP, queue, dedupe, and JSON storage are real |
| Mid-batch inference failure | Prediction function mocked to fail on the second ticket; asserts no partial queue writes |
| Missing model artifact | Model path redirected to a missing temp file; HTTP error path is real |
| Configuration loading | Temporary JSON files and environment variables; no production files touched |
| Structured logging | Temporary log file and real formatter/handlers |

### Day 7 limitations

1. Configuration and JSON storage are local-file based; there is no secret
   manager, database transaction, or multi-process locking.
2. Reviewer identity, retraining, and activation still have no authentication or
   authorization; keep the API bound to `127.0.0.1`.
3. Retraining remains synchronous inside the request; production should use a
   background job with timeouts.
4. The rotating file log is operational evidence, not a tamper-proof audit log.
5. Model activation is process-local: the inference cache is cleared in this
   process, but other worker processes would need a restart or shared state.
6. Joblib artifacts can execute code when loaded; only load trusted artifacts
   generated by this project.

## Day 8 secure LLM chat and React workspace

Day 8 adds the assistant without weakening any Day 1–7 route or contract. The
provider key is read only by the backend process from `VJ_LLM_API_KEY`; it is
never placed in `config.json`, returned by an endpoint, stored in the browser,
or written to logs.

### Backend structure

| File | Responsibility |
| --- | --- |
| `app/services/llm_service.py` | Reusable OpenAI-compatible `/chat/completions` client, timeouts, retry/backoff, status mapping, SSE parsing, safe logging. |
| `app/routes/chat.py` | `/chat`, `/chat/stream`, `/chat/config`, SSE framing, disconnect handling, request IDs, error responses. |
| `app/routes/system.py` | `/system/status`, `/system/config`, uptime, classifier/queue/LLM health. |
| `app/schemas/chat.py` | Bounded history validation, structured response/error/config models. |
| `app/version.py` | Shared `APP_VERSION = "0.8.0"`. |

### Configuration

Non-secret defaults live in `config.json`. Environment variables override them:

| Variable | Default | Notes |
| --- | --- | --- |
| `VJ_LLM_API_KEY` | *(none)* | Required for chat. Server-side only. |
| `VJ_LLM_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible endpoint (OpenRouter, Groq, vLLM, Ollama-compatible). |
| `VJ_LLM_MODEL` | `gpt-4o-mini` | Provider model identifier. |
| `VJ_LLM_TEMPERATURE` | `0.7` | `0`–`2`. |
| `VJ_LLM_MAX_TOKENS` | `1024` | `1`–`16384`. |
| `VJ_LLM_TIMEOUT_SECONDS` | `45` | Read timeout; `1`–`120`. |
| `VJ_LLM_CONNECT_TIMEOUT_SECONDS` | `10` | Connection timeout. |
| `VJ_LLM_MAX_RETRIES` | `2` | `0`–`5`. |
| `VJ_LLM_RETRY_BASE_DELAY_SECONDS` | `0.5` | Exponential backoff base. |
| `VJ_LLM_RETRY_MAX_DELAY_SECONDS` | `8` | Backoff cap. |
| `VJ_LLM_SYSTEM_PROMPT` | support-assistant prompt | Server-owned; clients cannot override it. |
| `VJ_CORS_ORIGINS` | localhost Vite origins | Comma-separated browser origins. |

A missing key is a graceful state: `/chat` and `/chat/stream` return a
structured `503 llm_not_configured`, `/chat/config` reports `configured: false`,
and `/system/status` reports `degraded` while every non-LLM feature keeps
working. Copy [`.env.example`](.env.example) values into your shell or process
manager; the file is a template and is not loaded automatically.

### Chat contract

`POST /chat` accepts a bounded conversation:

```json
{
  "conversation_id": "support-1042",
  "messages": [
    { "role": "user", "content": "Draft a reply for a duplicate charge." }
  ]
}
```

The last message must be `user`; only `user` and `assistant` roles are accepted,
so clients cannot replace the server system prompt. Limits are 40 messages,
8,000 characters per message, and 32,000 characters per request. A successful
response contains `id`, `model`, `message.content`, `finish_reason`, `usage`,
`created_at`, and `request_id`:

```json
{
  "id": "chatcmpl-...",
  "model": "gpt-4o-mini",
  "message": { "role": "assistant", "content": "..." },
  "finish_reason": "stop",
  "usage": { "prompt_tokens": 42, "completion_tokens": 96, "total_tokens": 138 },
  "created_at": "2026-12-11T10:00:00+00:00",
  "request_id": "..."
}
```

### Streaming contract

`POST /chat/stream` returns `text/event-stream` with `Cache-Control: no-cache,
no-transform` and `X-Accel-Buffering: no`. Provider handshakes happen before the
stream opens, so authentication, rate-limit, configuration, and validation
failures still use normal HTTP status codes. Once streaming starts, events are:

```text
event: meta
data: {"request_id":"...","model":"gpt-4o-mini","created_at":"..."}

event: delta
data: {"index":1,"delta":"The invoice "}

event: done
data: {"id":"...","content":"The invoice ...","finish_reason":"stop","usage":{...},"request_id":"..."}

event: error
data: {"code":"llm_stream_interrupted","message":"...","retryable":true,"partial_content":true}
```

Disconnects are checked between chunks, the upstream `httpx` response and client
are always closed, and a failed stream emits one typed error event before
closing. The browser client also aborts the request on Stop, navigation, or
conversation switch.

### Retry and error policy

Only transient failures are retried with exponential backoff (base delay,
doubling, capped): HTTP `408`, `429`, `500`, `502`, `503`, `504`, `529`,
timeouts, and transport errors. `400`, `401`, `403`, `404`, `409`, `413`, `422`
are never retried. `Retry-After` is honored up to 60 seconds. Error responses
are structured, safe, and stable:

| Code | HTTP | Retryable | Meaning |
| --- | --- | --- | --- |
| `llm_not_configured` | 503 | no | No server-side API key. |
| `llm_configuration_error` | 503 | no | Invalid `VJ_LLM_*` value. |
| `llm_authentication_failed` | 502 | no | Provider rejected credentials. |
| `llm_rate_limited` | 429 | yes | Provider rate limit; may include `Retry-After`. |
| `llm_timeout` | 504 | yes | Provider timed out. |
| `llm_network_error` | 502 | yes | Provider unreachable. |
| `llm_provider_error` | 502 | no | Provider 5xx or unexpected error after retries. |
| `llm_invalid_request` | 422 | no | Provider rejected the request body. |
| `llm_malformed_response` | 502 | no | Provider body or stream violated the contract. |
| `llm_empty_response` | 502 | no | Successful response contained no text. |
| `llm_stream_interrupted` | 502 | yes | Stream ended before completion. |

### React workspace

The new `frontend/` app is a complete premium SaaS console, not a demo page:

- **Overview** – assistant readiness, classifier accuracy, pending reviews, API
  uptime, health snapshot, review preview, recent conversations.
- **Assistant** – streaming and non-streaming chat, markdown rendering, model
  badge, copy, stop, retry/regenerate after errors, clear conversation,
  auto-scroll, scroll-to-latest, suggestion prompts, mobile layout.
- **History** – search across titles/messages, reopen, delete, clear all.
- **Models** – active classifier, metrics, thresholds, label set, version
  registry table.
- **System** – service health, runtime config, security posture, API surface,
  30-second refresh.
- **Settings** – read-only provider configuration, chat preferences, JSON
  export, local history controls.

Design system: Inter variable font, navy sidebar, restrained indigo accent,
white cards, consistent spacing/typography, lucide icons, responsive layouts at
1080/900/640/560px. Conversations and preferences live in `localStorage`; no
fake responses or placeholder AI output exists in the UI.

Frontend commands:

```powershell
cd frontend
npm install
npm run dev      # http://localhost:5173 (proxies the API)
npm run test     # Vitest + Testing Library
npm run build    # typecheck + production build into frontend/dist
```

The production build uses base path `/app/`; FastAPI mounts `frontend/dist` at
`/app` with an SPA fallback so deep links such as `/app/chat` work.

### Day 8 tests: mocked providers

`tests/test_day8_llm_service.py` and `tests/test_day8_chat_api.py` never call a
real provider. They inject `httpx.MockTransport` or fake streaming services to
verify authenticated requests, retries/backoff counts and delays, no-retry
cases, `Retry-After`, timeouts, network failures, malformed/empty responses,
stream interruption, SSE event order and framing, disconnect cleanup, missing
keys, validation limits, CORS preflight, request IDs, `/chat/config`, and
`/system/status` secrecy. Frontend tests cover the SSE parser, conversation
storage sanitization, and preference fallbacks.

Real-provider behavior requires `VJ_LLM_API_KEY`; no live provider response is
claimed or fabricated in this repository.

### Final Day 8 verification

The complete suite was rerun for submission: **305 passed** (one upstream
Starlette/httpx deprecation warning). The two chat endpoints were additionally
exercised end-to-end against a temporary local OpenAI-compatible mock provider,
not a real vendor:

- `POST /chat` returned `200` with the expected assistant message, model,
  finish reason, usage, and request ID.
- `POST /chat/stream` returned `text/event-stream` with ordered `meta`, 14
  incremental `delta` events, and a terminal `done` carrying the assembled
  content.
- All six React pages loaded, a message was typed and sent through the real UI,
  and the mock reply rendered in the transcript.
- Browser console, runtime exceptions, and failed network requests: **none**.
- 390 × 844 mobile emulation rendered the full overview with no horizontal
  overflow or clipped actions.
- Day 1–7 routes were rechecked live: `/health`, `/tickets`,
  `/tickets/TKT-1001`, `/tickets/preview`, `/t/preview`, `/predict`,
  `/predict/logistic`, `/predict-batch`, `/review-queue`, `/model-info`,
  `/models/versions`, `/analysis/summary`, `/dashboard`, `/docs`,
  `/openapi.json`, and `/system/config` all returned `200`.

### Day 8 limitations

1. No user authentication or per-user authorization; intended for local
   demonstration and internal evaluation only.
2. Conversations and preferences are browser-local, so they do not sync across
   devices and disappear when browser storage is cleared.
3. Chat history is not persisted server-side and is not used for retraining.
4. Provider cost, quotas, and model quality depend on the configured external
   service; only integration behavior is tested here.
5. SSE is one-way; there is no tool calling, file upload, or retrieval layer.
6. Rate limiting and abuse protection for the public chat routes are not
   implemented (provider limits still apply).
7. Model training, activation, and review actions remain API-only; the new
   console is intentionally read-only for model operations.

## Verification

Automated tests:

```bash
uv run pytest -v
```

Latest result: **305 passed** (one upstream Starlette/httpx deprecation
warning). All 225 Day 1–6 tests still pass; the 41 Day 7 tests still cover
configuration, structured logging, batch inference, model information, feedback
ticket IDs, retraining validation, and end-to-end retraining/metadata updates.
**39 Day 8 tests** cover the mocked LLM gateway, retries/backoff, error mapping,
SSE parsing/formatting, streaming lifecycle and disconnects, chat validation,
missing-key handling, CORS, request IDs, `/chat/config`, and `/system/status`
non-disclosure. The frontend suite adds **9 Vitest tests** for the SSE parser,
storage sanitization, and preferences.

| File | Tests | Coverage |
| --- | --- | --- |
| `tests/test_api.py` | 6 | Day 1 health, list, detail, 404, unique IDs, allowed values |
| `tests/test_preprocess.py` | 16 | Cleaning, defaults, drops, features, schema, export, errors |
| `tests/test_preview_api.py` | 5 | Preview limit/fields, alias, 404, header-only, invalid schema |
| `tests/test_training.py` | 12 | Mapping, validation, split, artifacts, reload, failure paths |
| `tests/test_predict_api.py` | 13 | Samples, probabilities, `422`/`503`/`500`, Day 1/2 regressions |
| `tests/test_pipeline_predict_api.py` | 22 | Day 4 samples, probabilities, Day 5 review/explanation additions, cache refresh, `422`/`503`/`500`, Day 3 regression, OpenAPI |
| `tests/test_reports.py` | 8 | Metrics JSON, confusion CSV, append-only history, duplicate IDs, report integration |
| `tests/test_compare_runs.py` | 7 | Ranking by macro F1, table/delta, numeric-string and non-finite handling, CLI success and error paths |
| `tests/test_prediction_explanation.py` | 29 | Artifact structure, real coefficients, class order, binary/multiclass case, non-positive or non-finite filtering, OOV text, top-N bounds, threshold configuration |
| `tests/test_feedback.py` | 35 | First create, append-only bytes, optional fields, invalid input types, empty file, corruption, storage failure |
| `tests/test_analysis.py` | 12 | Class-wise math, unavailable vs zero, pairs, low-confidence limits, held-out split provenance, missing data/model |
| `tests/test_dashboard.py` | 9 | `200` HTML, required sections, empty state, newest-first feedback, escaping, threshold display, non-finite formatting, read errors |
| `tests/test_review_queue.py` | 17 | Missing/empty files, auto-enqueue, dedupe, flags, actions, transitions, eligibility, feedback import, summary |
| `tests/test_model_registry.py` | 10 | Initial registration, version registration, validation, active pointer, activation, malformed registry, inference switching |
| `tests/test_retraining.py` | 9 | Approved-only data, same holdout, duplicate/leakage skips, insufficient data, artifact-write rollback, failure rollback, repeat versioning, report naming |
| `tests/test_day6_api.py` | 15 | Queue endpoints, auto-enqueue, feedback mirroring, versions, retrain, activation, error paths, OpenAPI |
| `tests/test_config.py` | 17 | JSON defaults, environment precedence, explicit missing/malformed files, invalid thresholds, levels, versions, batch sizes |
| `tests/test_day7_api.py` | 24 | Health, real model-info, real batch prediction, low-confidence dedupe, validation, missing model, partial-write safety, feedback IDs, retrain validation/end-to-end, metadata sync, JSON logging, sensitive-data exclusion, safe `500`, OpenAPI |
| `tests/test_day8_llm_service.py` | 15 | Authenticated requests, retries and exponential delays, 429/`Retry-After`, no-retry auth/400, timeouts, transport errors, missing key, malformed/empty bodies, safe config errors, SSE parsing, interruption, pre-token retries, stream auth |
| `tests/test_day8_chat_api.py` | 24 | Sync chat structure and history, validation bounds, 503/502/429/504 paths, retries, config model, SSE event order/headers, pre-stream errors, mid-stream errors, disconnect cleanup, API-key non-disclosure, CORS, system status |

All 225 Day 1–6 tests are preserved; 41 Day 7 and 39 Day 8 tests bring the
backend suite to 305. Day 7 tests isolate queue, feedback, registry, metadata,
models, and reports under pytest `tmp_path`; real-model tests still load the
actual saved pipeline, while mocked tests use real HTTP and file persistence
around a controlled prediction or failure. Day 8 tests never contact a real LLM
provider and assert that credentials never appear in responses.

In-process smoke test:

```bash
uv run python main.py
```

The smoke runner checks the Day 1–7 routes: `/health`, `/tickets`,
`/tickets/{ticket_id}`, `/tickets/preview`, `/t/preview`, all five `/predict`
samples, all five `/predict/logistic` samples (including `top_features` and the
threshold flag), `/review-queue`, `/models/versions`, `/analysis/summary`,
`/dashboard`, `/model-info`, a real two-ticket `/predict-batch`, an unsupported
`/retrain` action that must return `422` without writing an artifact, a valid
feedback record with a ticket ID, blank predictions for both single-prediction
endpoints, and an invalid feedback request that is intentionally **not** stored.
It prints actual status codes and JSON, confirms the preview alias returns
identical data, and saves the actual dashboard HTML to
`reports/dashboard_preview.html`. The smoke runner redirects queue, feedback,
registry, model, report, and metadata writes to a temporary directory, so it does
not change real application state. The dashboard preview evidence file is
refreshed from the real, read-only feedback log.

Day 7 is also verified by the 41 new automated tests above and by the
end-to-end `/retrain` test that trains a real new inactive version, confirms the
active version is unchanged, and checks the consolidated metadata snapshot.
The release summary is in
[`reports/day7_release_report.md`](reports/day7_release_report.md). Day 4 was
also verified with a live Uvicorn server earlier in the project; the other
checks used `TestClient` only.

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
- [`docs/day-5-completion-report.md`](docs/day-5-completion-report.md) - Day 5
  feature, verification, and limitation report.
- [`docs/day-6-completion-report.md`](docs/day-6-completion-report.md) - Day 6
  requirements matrix, implementation notes, and actual verification evidence.
- [`reports/day7_release_report.md`](reports/day7_release_report.md) - Day 7
  production-hardening release report, endpoint contracts, test evidence, and
  outstanding limitations.
- [`docs/day-8-completion-report.md`](docs/day-8-completion-report.md) - Day 8
  final report: created/modified files, backend/frontend/UI summaries, tests,
  security, limitations, and run instructions.
- [`docs/day-8-api.md`](docs/day-8-api.md) - Day 8 endpoint, SSE protocol, and
  error-code reference.
- [`docs/day-8-setup.md`](docs/day-8-setup.md) - LLM provider setup, local chat,
  streaming, testing, and troubleshooting guide.

## Day 5 complete

Day 5 turns the existing classifier into a reviewer-friendly system without
retraining or replacing the Day 4 model. The same saved TF-IDF + Logistic
Regression pipeline now powers coefficient-based local explanations, a shared
0.60 review threshold, an append-only feedback log, held-out validation
analysis, and an escaped HTML dashboard.

The main limitation is still the data: 32 cleaned tickets, only 8 held-out
validation rows, one General example, and one Billing validation row. The
explanations are faithful to the model's coefficients, but the model itself is
a small demonstration baseline. More labeled tickets and cross-validation
matter more than adding a more complex model.

## Day 6 complete

Day 6 closes the loop from prediction to review to controlled retraining without
weakening the Day 1–5 contracts. Low-confidence predictions and user corrections
land in a deduplicated local queue; reviewers make explicit decisions; only
approved records with a human corrected label can be trained on; each retrain
produces a separate artifact, an inactive registry version, and an actual
metrics report; and activation remains an explicit validated action.

The honest result is modest: the retrained model had identical holdout metrics
to the active model, and only three approved records were available. The system
therefore keeps `v1-initial` active by default and documents the comparison
rather than claiming an improvement. The next meaningful step is more labeled
tickets, not a more complex model.

## Day 7 complete

Day 7 keeps every Day 1–6 route and contract intact while adding the production
surface: validated JSON/environment configuration, structured logging with
request IDs, batch inference with atomic queue side effects, a consolidated
model-info/metadata endpoint, optional feedback ticket IDs, and a `/retrain`
alias that cannot activate a model automatically. Controlled retraining still
uses approved feedback only, keeps the previous model on failure, writes a new
inactive version, and updates `artifacts/model_metadata.json` without changing
the active pointer.

Verification is 266 passing tests (225 preserved Day 1–6 tests plus 41 Day 7
tests) and a passing in-process smoke run. Remaining limitations are documented
in the release report: local JSON storage, no authentication, synchronous
retraining, and an operational log that is not a tamper-proof audit trail.

## Day 8 complete

Day 8 preserves every Day 1–7 route, test, and storage contract while adding a
secure AI layer and a new frontend. The backend owns the provider key, validates
bounded conversation history, retries only transient failures, emits safe
structured errors, streams typed SSE events, and closes upstream resources on
client disconnect. `/system/status` and `/chat/config` expose operational state
without credentials.

The `frontend/` React + TypeScript workspace replaces the old ad-hoc browser
surface with a coherent SaaS console: navy sidebar, restrained indigo palette,
Inter typography, lucide icons, shared cards/badges/toggles/dialogs/toasts, and
responsive Overview, Assistant, History, Models, System, and Settings pages.
Chat supports markdown, incremental streaming, stop, retry, clear, auto-scroll,
local history, and error notifications. The production build is served by
FastAPI at `/app/` with deep-link fallback.

Verification is **305 backend tests** (266 preserved + 39 Day 8, all external
LLM calls mocked) plus **9 frontend tests**, a passing TypeScript production
build, and live FastAPI smoke checks of `/app/`, `/app/chat`, `/chat/config`,
and `/system/status`. No real API key is available in this workspace, so live
provider behavior remains documented rather than claimed; set
`VJ_LLM_API_KEY` to exercise the real provider. Full evidence and limitations
are in [`docs/day-8-completion-report.md`](docs/day-8-completion-report.md).
