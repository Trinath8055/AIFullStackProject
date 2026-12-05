# VJ Assist AI — Day 1, Day 2, and Day 3 Submission Report

**Submitted by:** Trinath<br>
**Date:** 05 December 2026<br>
**Repository:** <https://github.com/Trinath8055/AIFullStackProject><br>
**Branch:** `develop`

## Introduction

I built the first three days of VJ Assist AI as one small FastAPI project
instead of creating separate applications for each day. Day 1 gives the
project a clean way to read and serve support tickets. Day 2 adds a
data-cleaning pipeline and a preview API that returns machine-learning-ready
records. Day 3 adds a small ticket-category classifier and a prediction API.
All three days use the same application, `app.main:app`, so the project can
keep growing without duplicate entry points.

The main idea was to keep things simple: load the ticket data, validate it,
serve it through a small API, prepare the same kind of data for a
machine-learning model, and then train and expose that model.

## What I built in Day 1

### The dataset

I created `data/tickets.csv` with 30 fictional support tickets. Each ticket
has eight fields: `ticket_id`, `customer_name`, `product`, `issue_text`,
`priority`, `category`, `status`, and `created_at`.

The data is varied on purpose. It includes login problems, slow pages,
billing issues, failed integrations, deployment errors, permission problems,
notification delays, and UI defects. All names and issues are fictional.

### The API

I created a single FastAPI application in `app/main.py` with three endpoints:

| Endpoint | What it does |
| --- | --- |
| `GET /health` | Returns the API status and the total number of tickets. |
| `GET /tickets` | Returns all 30 tickets. |
| `GET /tickets/{ticket_id}` | Returns one ticket, or a 404 if the ID is unknown. |

I used Pydantic response models so every response has a consistent shape.
The ticket data is loaded once when the application starts, not on every
request.

### Validation

Before the API starts serving data, it checks that:

- the CSV file exists and is not empty;
- all eight required columns are present in the correct order;
- ticket IDs are unique;
- required fields are not blank;
- priority, category, and status values are from the allowed sets;
- `created_at` is a valid ISO 8601 timestamp.

If any check fails, the application stops with a clear error instead of
serving bad data.

### Testing

I wrote six tests for Day 1 using FastAPI's `TestClient`. They check the
health endpoint, the full ticket list, a known ticket, an unknown ticket, and
the allowed priority/status values. These tests run without starting a web
server.

## What I built in Day 2

### The raw data

I created `data/raw_tickets.csv` with 35 deliberately noisy tickets. The file
has six columns: `ticket_id`, `subject`, `description`, `priority`, `channel`,
and `category`.

The noise is intentional. It includes blank and invalid priority, channel,
and category values, mixed casing, extra spaces, missing subject or
description text, and three rows where both text fields are empty. This gave
me a realistic dataset to clean.

### The cleaning pipeline

I wrote `preprocess.py` to turn the raw data into clean, repeatable records.
The pipeline does the following:

1. Loads the raw CSV and checks the required columns.
2. Rejects blank, null, or duplicate ticket IDs.
3. Cleans text by lowercasing, trimming, removing punctuation and symbols,
   and collapsing extra whitespace.
4. Normalizes categorical values and applies defaults:
   - invalid or blank priority becomes `medium`;
   - invalid or blank channel becomes `portal`;
   - invalid or blank category becomes `general`.
5. Drops rows only when both `subject` and `description` are empty.
6. Joins the cleaned subject and description into `model_text`.
7. Adds three features:
   - `text_length` — the number of characters in `model_text`;
   - `word_count` — the number of words in `model_text`;
   - `has_urgent_words` — whether the text contains words such as `urgent`,
     `asap`, `down`, `error`, `failed`, or `issue`.
8. Validates the output and writes `data/processed_tickets.csv`.

The pipeline is deterministic, so running it again produces the same result.

### The processed data

The actual result was:

```text
Input rows: 35
Dropped rows (both subject and description empty): 3
Output rows: 32
```

The processed CSV has exactly these ten columns in order:

```text
ticket_id,subject,description,priority,channel,category,model_text,text_length,word_count,has_urgent_words
```

For example, ticket `TKT-2001` has a cleaned subject, a cleaned description,
`text_length` of 105, `word_count` of 16, and `has_urgent_words` set to
`false`.

### The preview API

I added two preview endpoints to the same FastAPI application:

| Endpoint | What it does |
| --- | --- |
| `GET /tickets/preview` | Returns the first 10 processed tickets. |
| `GET /t/preview` | Alias that returns the same data. |

The preview routes read `data/processed_tickets.csv` when a request comes in.
They do not run the cleaning pipeline inside the API request. If the processed
file is missing, the API returns a 404 with a reminder to run
`preprocess.py`. If the file is invalid, it returns a 503. If the file has a
header but no rows, it returns an empty list.

I also made sure the preview routes are registered before
`/tickets/{ticket_id}`. Otherwise, the word `preview` could be treated as a
ticket ID.

## What I built in Day 3

### The training data

I used `data/processed_tickets.csv` as the training source. It has 32 usable
rows and ten columns. I used the cleaned `model_text` column as the text
feature, so I did not need to repeat the Day 2 cleaning work inside the model.

The source data has ten detailed categories, but the classifier predicts four
broad targets:

| Source categories | Broad target |
| --- | --- |
| `billing` | `Billing` |
| `authentication`, `permissions`, `account` | `Account` |
| `integration`, `deployment`, `performance`, `data`, `notifications`, `ui`, `technical` | `Technical` |
| `general`, `other` | `General` |

I trimmed and lowercased the source labels before mapping them. If a non-blank
label is unknown, training stops with a clear error instead of quietly putting
the row in a misleading class.

The actual mapped class counts were:

```text
Account: 6     Billing: 4     General: 1     Technical: 21
```

### The model

I used a TF-IDF vectorizer with one- and two-word features, English stop-word
removal, and a maximum of 5,000 features. The classifier is Multinomial Naive
Bayes, which is a sensible lightweight baseline for this kind of text data.

I split the data with a fixed random seed:

```text
Train rows: 24
Test rows: 8
Random state: 42
Test size: 0.25
```

The single `General` row cannot be safely placed in both the training and test
sets, so I kept it in training. That means the held-out test set does not
measure `General` recall.

The default class prior made the model predict `Technical` for every held-out
row because the data is very imbalanced. I used a uniform prior and lighter
smoothing to keep the baseline usable:

```text
MultinomialNB(alpha=0.1, fit_prior=False)
```

The vectorizer was fit on training text only during evaluation, so the test
rows did not leak into the vocabulary.

### The results

The actual held-out results were:

```text
Accuracy: 0.6250
Macro F1: 0.5357
```

The per-class report was:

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

These numbers are only a demonstration. Eight test rows are not enough to prove
that the model will work well on real tickets, and `General` is represented by
only one training example. I documented this limitation instead of presenting
the model as production-ready.

### Artifacts and inference

The training script saved two non-empty files:

```text
artifacts/trained_model.pkl   27,639 bytes
artifacts/vectorizer.pkl      17,553 bytes
```

I added `models/predict.py` as a reusable inference module. It loads and caches
the two artifacts, cleans the input text with the same Day 2 rules, rejects
blank text, and returns the predicted category, confidence, and class
probabilities. It never trains a model inside a request.

After saving the artifacts, the training script reloads them and makes a sample
prediction. The reload check predicted `Account` for a login/password ticket,
which matches the expected broad category.

### The prediction API

I added `POST /predict` to the same FastAPI application. A request looks like
this:

```json
{"text": "The invoice total is incorrect and I was charged twice."}
```

A successful response looks like this:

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

I tested five fictional messages with `TestClient`. All five matched their
intended broad categories:

| Scenario | Predicted | Confidence |
| --- | --- | --- |
| Billing | `Billing` | 0.9386 |
| Technical | `Technical` | 0.5604 |
| Account | `Account` | 0.7007 |
| General | `General` | 0.9231 |
| Technical | `Technical` | 0.5558 |

The API handles errors explicitly:

- blank or malformed text returns `422`;
- missing model artifacts return `503` with a reminder to run
  `train_model.py`;
- an unexpected inference failure returns `500` with a generic message.

There is no hardcoded fallback category.

## How I verified everything

I used `uv` to manage the project and its dependencies. The commands I ran
were:

```bash
uv sync
uv run python preprocess.py
uv run python train_model.py
uv run pytest
uv run python main.py
```

The full test suite has 52 tests:

- 6 tests for the Day 1 API;
- 16 tests for the Day 2 pipeline;
- 5 tests for the Day 2 preview API;
- 12 tests for the Day 3 training pipeline;
- 13 tests for the Day 3 prediction API and regressions.

All 52 tests passed. The only warning is an upstream Starlette/httpx
deprecation warning, which is not caused by this project.

The in-process smoke runner checks every route with `TestClient`, including all
five prediction samples and a blank prediction:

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
POST /predict (blank) -> 422
Smoke checks passed.
```

Day 3 was verified with `TestClient` only. I did not start Uvicorn, Swagger UI,
or a browser for the Day 3 checks.

Earlier in the project, before Day 3, I had also started the Day 1/Day 2
application with Uvicorn and checked those routes over HTTP:

| Request | Result |
| --- | --- |
| `/health` | 200 |
| `/tickets` | 200, 30 tickets |
| `/tickets/TKT-1001` | 200 |
| `/tickets/TKT-9999` | 404 |
| `/tickets/preview` | 200, 10 records |
| `/t/preview` | 200, 10 identical records |
| `/docs` | 200 |

That server was stopped after the earlier checks.

## Problems I faced and decisions I made

One decision was to keep a single application instead of creating a separate
`app.py` for Day 2. The Day 1 project already used an `app/` package, and
having both `app.py` and `app/` can make imports confusing. Using one
`app.main:app` entry point kept the project simple and preserved the Day 1
work.

Another decision was to keep preprocessing outside the API. The pipeline is a
separate CLI step, and the preview endpoints only read the processed file.
This keeps requests fast and makes the data preparation easier to test.

For Day 3, I kept training outside the API too. `train_model.py` is a separate
CLI step, and `POST /predict` only loads the saved artifacts. That separation
makes it possible to retrain without restarting the application and keeps the
request path small.

The biggest model problem was the small, imbalanced dataset. With the default
class prior, Multinomial Naive Bayes predicted `Technical` for every held-out
row because 21 of the 32 rows are Technical. I used a uniform prior and lighter
smoothing to stop the model from collapsing to the majority class. I also kept
the single `General` row in training instead of forcing an unsafe split. This
made the demo usable, but it does not remove the underlying data limitation.

I also had to fix the pytest import path so the tests could find the `app`
package when running through `uv`. Adding the project root to the pytest
`pythonpath` solved that problem.

## What I learned

The biggest lesson was that validation matters more than it looks. A small
check at startup, such as confirming the CSV columns or unique ticket IDs,
prevents confusing errors later.

I also learned the value of separating data preparation from the API. The
pipeline can be tested on its own, and the API can stay focused on serving
records. Writing tests for both parts made it much easier to change the code
with confidence.

Day 3 taught me that a model can look correct in code and still give a useless
answer. The default classifier predicted the majority class for every test row,
so I had to inspect the actual predictions instead of trusting the training
step to be enough. I also learned to report metrics with their context: 62.5%
accuracy on eight rows is not strong evidence, especially when the `General`
class has no test examples.

Finally, small details matter. Route order, consistent response models, cached
artifacts, and clear error messages made the API easier to use and explain.

## What is ready for Day 4

Day 3 completes the basic path from processed text to a saved model to a
validated prediction API. Day 4 can build on the same application without
changing the Day 1 or Day 2 contracts.

The first thing to improve is the data. The model needs many more labeled
tickets, especially for `General` and `Account`, before its metrics mean much.
After that, Day 4 could add request logging, richer prediction metadata, or a
larger held-out evaluation set. I would not add a more complex model before
fixing the data imbalance.

## Conclusion

Day 1, Day 2, and Day 3 are complete and working. The project has a validated
ticket API, a deterministic data-cleaning pipeline, a preview API, a trained
ticket-category classifier, a prediction API, 52 passing tests, and
documentation for setup and verification.

The code is available in the GitHub repository on the `develop` branch. The
project is structured so the next stage can build on it without starting over.

## Deliverables

| File | Purpose |
| --- | --- |
| `app/main.py` | Single FastAPI application for Day 1, Day 2, and Day 3 routes. |
| `preprocess.py` | Data-cleaning and feature-engineering pipeline. |
| `train_model.py` | Day 3 training, evaluation, artifact saving, and reload check. |
| `models/predict.py` | Cached artifact loading and reusable inference. |
| `artifacts/trained_model.pkl` | Saved Multinomial Naive Bayes classifier. |
| `artifacts/vectorizer.pkl` | Saved TF-IDF vectorizer. |
| `sample_requests.json` | Five fictional prediction examples. |
| `data/tickets.csv` | 30 curated Day 1 tickets. |
| `data/raw_tickets.csv` | 35 noisy Day 2 source records. |
| `data/processed_tickets.csv` | 32 cleaned, ML-ready records. |
| `tests/test_api.py` | Six Day 1 API tests. |
| `tests/test_preprocess.py` | Sixteen pipeline tests. |
| `tests/test_preview_api.py` | Five preview API tests. |
| `tests/test_training.py` | Twelve Day 3 training tests. |
| `tests/test_predict_api.py` | Thirteen Day 3 prediction and regression tests. |
| `main.py` | In-process smoke runner for all routes. |
| `docs/implementation.md` | Technical implementation and verification details. |
| `requirements/day-1-foundation.md` | Day 1 specification. |
| `requirements/day-2-data-pipeline.md` | Day 2 specification. |
| `requirements/day-3-model-training.md` | Day 3 specification. |
| `pyproject.toml` | Project metadata and dependencies. |
| `requirements.txt` | pip dependency mirror. |
| `uv.lock` | Reproducible uv lockfile. |
| `README.md` | Setup, API, pipeline, model, and verification guide. |
