# VJ Assist AI --- Day 3 Master Prompt

## Mission

Implement Day 3 of VJ Assist AI in the existing project: train a lightweight
support-ticket category classifier on the Day 2 processed data, save the
trained artifacts, and expose prediction through the same FastAPI application.
Preserve all Day 1 and Day 2 behavior.

Do not use external APIs, hosted LLMs, embeddings, databases, cloud services,
or a frontend. Use only local Python, pandas, scikit-learn, and joblib.

## 1. Inspect and preserve existing work

Inspect the repository before changing it. Preserve:

- `data/tickets.csv`
- `data/raw_tickets.csv`
- `data/processed_tickets.csv`
- `preprocess.py`
- the existing `app.main:app` FastAPI application
- the Day 1 routes and Day 2 preview routes
- all existing tests, docs, and dependency files

The project keeps a single FastAPI application; do not create a second
`app.py` entry point or a day-specific API package.

## 2. Training data

Use `data/processed_tickets.csv` as the training source. It contains 32 usable
rows and ten columns:

```text
ticket_id,subject,description,priority,channel,category,model_text,text_length,word_count,has_urgent_words
```

Use the cleaned `model_text` column as the text feature. Do not retrain the
Day 2 pipeline inside the API.

Normalize source labels with `strip()` and `lower()` before mapping. Do not
silently convert unknown labels to a misleading class: unknown non-blank labels
must raise a clear training error.

Map the detailed Day 2 categories to four broad targets:

| Source category | Target |
| --- | --- |
| `billing` | `Billing` |
| `authentication`, `permissions`, `account` | `Account` |
| `integration`, `deployment`, `performance`, `data`, `notifications`, `ui`, `technical` | `Technical` |
| `general`, `other` | `General` |

Rows with blank text or a blank category should be dropped and counted. If no
usable rows remain, or fewer than two target classes remain, fail with an
actionable error.

## 3. Train and evaluate

Build a deterministic baseline:

- `TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=5000)`
- `MultinomialNB`
- fixed `random_state=42`
- a reproducible train/test split (75/25 is acceptable)
- fit the vectorizer on training text only during evaluation

Because the dataset is extremely small and imbalanced, the implementation may
use a uniform class prior (`fit_prior=False`) and lighter smoothing
(`alpha=0.1`) so the baseline does not collapse to the majority class. Document
this clearly as a small-data baseline adjustment, not a production model.

Evaluate with accuracy, macro F1, a per-class classification report, and a
confusion matrix. Hold singleton classes in training when stratification would
fail, and state that in the output.

Save non-empty artifacts:

```text
artifacts/trained_model.pkl
artifacts/vectorizer.pkl
```

Reload both artifacts and run at least one sample prediction before declaring
success.

## 4. Reusable inference module

Add a reusable module under `models/` (for example `models/predict.py`) that:

- loads the artifacts once and caches them;
- accepts one ticket message;
- rejects blank or non-string input;
- applies the same text normalization used during training;
- returns `predicted_category`, nullable `confidence`, and optional
  `class_probabilities`;
- distinguishes missing artifacts from inference failures with clear
  exceptions;
- never trains a model or downloads anything during a request.

## 5. Prediction API

Add `POST /predict` to the existing FastAPI application with a Pydantic request
model containing `text`:

```json
{"text": "The invoice total is incorrect and I was charged twice."}
```

Return:

```json
{
  "predicted_category": "Billing",
  "confidence": 0.93,
  "class_probabilities": {
    "Account": 0.02,
    "Billing": 0.93,
    "General": 0.03,
    "Technical": 0.02
  }
}
```

Error behavior:

| Condition | Status |
| --- | --- |
| Blank or malformed request | `422` |
| Missing model artifacts | `503` with a training command reminder |
| Unexpected inference failure | `500` with a generic message |
| Successful prediction | `200` |

Never return a hardcoded fallback category.

## 6. Sample requests

Add `sample_requests.json` containing three to five fictional messages covering
`Billing`, `Technical`, `Account`, and `General`. Verify them with
`fastapi.testclient.TestClient`.

## 7. Tests

Add `tests/test_training.py` and `tests/test_predict_api.py`.

Training tests should cover:

- missing text/category columns;
- blank text and label handling;
- deterministic category mapping;
- unknown label rejection;
- one-class failure;
- deterministic split;
- singleton-class handling;
- successful artifact creation and reload;
- failure without partial artifacts;
- missing processed file.

Prediction API tests should cover:

- valid sample messages and response shape;
- probability range and sum;
- blank text `422`;
- missing artifacts `503`;
- unexpected inference error `500`;
- malformed payloads `422`;
- Day 1 and Day 2 regression checks.

Preserve all 27 existing tests.

## 8. Dependencies

Use uv as the preferred dependency manager:

```bash
uv add scikit-learn joblib
```

Keep `requirements.txt` aligned and update `uv.lock`.

## 9. Documentation

Update `README.md` with:

- Day 3 architecture and file layout;
- the category mapping;
- training command and artifact paths;
- actual split counts and metrics;
- `POST /predict` request/response examples;
- error behavior;
- the small-data caveat;
- TestClient-based verification.

Do not start Uvicorn or claim Swagger UI, browser, or live-server testing for
Day 3 when the workspace only supports in-process checks.

## 10. Acceptance checklist

- [ ] Day 1 and Day 2 files, routes, and tests preserved.
- [ ] Processed CSV used as the training source.
- [ ] Category mapping implemented and unknown labels rejected.
- [ ] TF-IDF and MultinomialNB baseline trained deterministically.
- [ ] Vectorizer fit on training text only during evaluation.
- [ ] Non-empty model and vectorizer artifacts saved.
- [ ] Artifacts reloaded and used for sample inference.
- [ ] Reusable inference module added.
- [ ] `POST /predict` validates input and maps errors to 422/503/500.
- [ ] `sample_requests.json` contains 3--5 fictional messages.
- [ ] New training and prediction tests added.
- [ ] All existing tests still pass.
- [ ] `scikit-learn` and `joblib` added to dependency files.
- [ ] README and technical docs updated.
- [ ] No external APIs, LLMs, embeddings, databases, cloud services, or
      frontend used.
- [ ] Day 3 verified with TestClient; no false live-server claims.

## 11. Final report

Provide an evidence-based report with:

1. Data source and row/column counts.
2. Original category counts and mapped class counts.
3. Train/test split counts and class distributions.
4. Vectorizer and model configuration.
5. Actual accuracy, macro F1, per-class report, and confusion matrix.
6. Artifact paths and file sizes, plus the reload check.
7. Actual `POST /predict` responses for the sample messages.
8. Actual `422`, `503`, and `500` error checks.
9. Day 1 and Day 2 regression results.
10. Full pytest summary.
11. Deliverables created or changed.
12. Day 4 readiness and known limitations.

Never invent command output, metrics, screenshots, or test results.
