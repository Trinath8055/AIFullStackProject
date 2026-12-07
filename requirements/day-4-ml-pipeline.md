# VJ Assist AI --- Day 4 Master Prompt

## Mission

Implement Day 4 of VJ Assist AI in the existing project: replace the Day 3
separate vectorizer/classifier workflow with one scikit-learn Pipeline, train a
Logistic Regression classifier, evaluate it on held-out data, save the complete
pipeline with Joblib, and expose it through the same FastAPI application.

Preserve all Day 1, Day 2, and Day 3 behavior. The project keeps one FastAPI
application and one `app.main:app` entry point.

## 1. Inspect and preserve existing work

Inspect the repository before changing it. Preserve:

- `data/tickets.csv`, `data/raw_tickets.csv`, and
  `data/processed_tickets.csv`;
- `preprocess.py`;
- the existing `app.main:app` FastAPI application;
- the Day 1 ticket routes, Day 2 preview routes, and Day 3 `/predict` route;
- the Day 3 artifacts in `artifacts/`;
- all existing tests, docs, and dependency files.

Add Day 4 alongside the existing work. Do not replace the Day 3 endpoint or
break its response contract.

## 2. Training data

Use `data/processed_tickets.csv` as the training source. It contains 32 usable
rows and ten columns:

```text
ticket_id,subject,description,priority,channel,category,model_text,text_length,word_count,has_urgent_words
```

Use `model_text` as the text feature and the mapped broad category as the
label. Reuse the validated Day 3 preparation and split logic:

- normalize and map the detailed source categories to `Account`, `Billing`,
  `General`, and `Technical`;
- drop rows with blank text or a blank label and report the count;
- use a deterministic 75/25 split with `random_state=42`;
- hold the singleton `General` class in training when stratification would
  fail, and report that decision.

## 3. Pipeline and training

Create one scikit-learn `Pipeline` with:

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

Fit the pipeline on training text only. Do not fit the vectorizer on the test
set or on the full dataset before splitting.

Evaluate with:

- accuracy;
- macro F1;
- a per-class classification report;
- a confusion matrix.

Report the actual numbers and the small-data limitation. Do not present the
model as production-ready.

Save the complete fitted pipeline as one non-empty file:

```text
models/model.joblib
```

Reload the saved file and run at least one sample prediction before declaring
success.

## 4. Reusable inference module

Add `models/pipeline_predict.py` that:

- loads `models/model.joblib` once and caches it;
- accepts one ticket message;
- rejects blank, punctuation-only, or non-string input;
- applies the same text normalization used during training;
- returns `predicted_category`, `confidence`, and `class_probabilities`;
- validates that probabilities are in `[0, 1]` and sum to 1;
- distinguishes a missing model file from an inference failure;
- never trains a model during a request.

## 5. Prediction API

Add a new endpoint to the existing FastAPI application:

```text
POST /predict/logistic
```

Request:

```json
{"text": "The invoice total is incorrect and I was charged twice."}
```

Response shape must match the Day 3 prediction response:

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

Error behavior:

| Condition | Status |
| --- | --- |
| Blank or punctuation-only text | `422` |
| Missing `models/model.joblib` | `503` with a reminder to run `train.py` |
| Unexpected inference failure | `500` with a generic message |
| Successful prediction | `200` |

Do not add a hardcoded fallback category.

## 6. Tests and verification

Add tests covering:

- successful predictions and probability validation;
- blank and punctuation-only input returning `422`;
- missing model returning `503`;
- unexpected inference failure returning `500`;
- malformed payloads returning `422`;
- the Day 3 `/predict` route still working;
- both prediction routes appearing in OpenAPI.

Update the smoke runner so it checks both `/predict` and `/predict/logistic`.
Run the full test suite and report the actual count.

## 7. Documentation

Update:

- `README.md` with Day 4 setup, API, model, metrics, and verification;
- `docs/implementation.md` with the Day 4 architecture and runtime behavior;
- `docs/submission-report.md` with the Day 4 work and results.

## 8. Acceptance criteria

Day 4 is complete when:

- `train.py` trains and evaluates the pipeline reproducibly;
- `models/model.joblib` exists and reloads successfully;
- `POST /predict/logistic` returns valid predictions and probabilities;
- Day 1, Day 2, and Day 3 routes still pass their tests;
- the full test suite passes;
- the smoke runner checks both prediction endpoints;
- the README and implementation guide describe Day 4 accurately.
