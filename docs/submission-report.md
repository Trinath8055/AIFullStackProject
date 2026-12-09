# VJ Assist AI — Day 1 to Day 5 Submission Report

**Submitted by:** Trinath<br>
**Date:** 07 December 2026<br>
**Repository:** <https://github.com/Trinath8055/AIFullStackProject><br>
**Branch:** `develop`

## Introduction

I built the first five days of VJ Assist AI as one small FastAPI project
instead of creating separate applications for each day. Day 1 gives the
project a clean way to read and serve support tickets. Day 2 adds a
data-cleaning pipeline and a preview API that returns machine-learning-ready
records. Day 3 adds a small Naive Bayes ticket-category classifier and a
prediction API. Day 4 adds a scikit-learn Pipeline that combines TF-IDF with
Logistic Regression, evaluates it on held-out data, saves the complete pipeline
with Joblib, and exposes it through a second prediction route. Day 5 explains
individual predictions from the real coefficients, flags low-confidence
results, logs reviewer feedback, analyzes the held-out split, and renders an
HTML error-analysis dashboard. All five days use the same application,
`app.main:app`, so the project can keep growing without duplicate entry points.

The main idea was to keep things simple: load the ticket data, validate it,
serve it through a small API, prepare the same kind of data for a
machine-learning model, then train, evaluate, save, and expose that model.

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

## What I built in Day 4

### The pipeline

Day 4 adds a scikit-learn `Pipeline` that combines the vectorizer and
classifier into one saved object. The pipeline has two steps:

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

`train.py` fits this pipeline on the training text only. The test rows are
transformed with the vocabulary learned from the training rows, so the
evaluation does not leak test data into the model. Saving one pipeline object
also removes the risk of loading a vectorizer and classifier that were not
trained together.

I reused the Day 3 `prepare_training_data()` and `split_dataset()` functions
instead of copying that logic. The data still has 32 usable rows, and the split
is still 24 training rows and 8 test rows with `random_state=42`. The single
`General` row stays in training because it cannot be safely stratified.

### The results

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

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Day 3 Naive Bayes | 0.625 | 0.536 |
| Day 4 Logistic Regression | 0.750 | 0.375 |

Day 4 has higher accuracy but lower macro F1. It predicts the majority
Technical class more reliably and misses the only Billing test ticket. This is
a useful lesson: accuracy alone can hide poor performance on a small but
important class.

The Billing mistake is explainable from the data. The Billing training rows are
all tax-column issues, so the model associates Billing with words such as
`tax`, `column`, and `billing dashboard`. The held-out Billing ticket is an
export timeout with a 500 error, which looks Technical. One Technical training
row also mentions a billing dashboard, so the labels overlap. The cause is the
small, imbalanced dataset and unclear labeling rules, not a broken pipeline.

### The artifact and inference

The complete fitted pipeline is saved as one file:

```text
models/model.joblib    31,852 bytes
```

I added `models/pipeline_predict.py` to load and cache that file. It applies
the same Day 2 text normalization used during training, rejects blank and
punctuation-only input, runs `predict()` and `predict_proba()`, maps the
probabilities to the classifier classes, and checks that the probabilities are
in `[0, 1]` and sum to 1. It never trains a model during a request.

### The prediction API

I added `POST /predict/logistic` to the same application. The Day 3 `/predict`
route remains unchanged, so existing clients still work.

```json
{"text": "The billing dashboard shows an incorrect invoice total and a duplicate charge for the same subscription."}
```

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

The Day 4 results for the fictional sample inputs were:

| Scenario | Predicted | Confidence | Below 0.60 threshold (Day 5 rule) |
| --- | --- | --- | --- |
| Billing | `Billing` | 0.4309 | `true` |
| Technical | `Technical` | 0.4358 | `true` |
| Account | `Account` | 0.3508 | `true` |
| General | `General` | 0.4523 | `true` |
| Technical | `Technical` | 0.4362 | `true` |

The Day 4 probabilities are lower and less extreme than the Day 3 Naive Bayes
probabilities. This does not automatically make Day 4 better or worse. Naive
Bayes is often overconfident on small datasets, and neither model is calibrated.
With 32 tickets, the confidence values should be treated as rough model scores,
not real-world probabilities.

Day 4 itself returned only `predicted_category`, `confidence`, and
`class_probabilities`. Day 5 applies the review rule and adds `manual_review`,
`review_required`, and `top_features`. Each training run writes
`reports/metrics_latest.json`, `reports/confusion_matrix.csv`, and an
append-only `reports/experiments.json`. `compare_runs.py` ranks those runs by
held-out macro F1.

The new route handles errors explicitly:

- blank, whitespace-only, or punctuation-only text returns `422`;
- a missing `models/model.joblib` returns `503` with a reminder to run
  `train.py`;
- an unexpected inference failure returns `500` with a generic message;
- a successful prediction returns `200`.

There is no hardcoded fallback category.

## What I built in Day 5

Day 5 reuses the same saved Day 4 pipeline. It does not train a new model.

Before writing the explanation logic, I inspected `models/model.joblib`. It is
one complete scikit-learn `Pipeline` with `tfidf` and `classifier` steps, not
separate vectorizer and classifier files. The saved classifier has classes
`Account`, `Billing`, `General`, and `Technical`, a coefficient matrix of shape
`(4, 417)`, and a 417-token vocabulary. The actual inspection is saved in
`reports/day5_model_structure.json`, and a test guards the structure.

### Explainable predictions

For each prediction, the API now returns `top_features`. Each feature is a
real TF-IDF token multiplied by the Logistic Regression coefficient for the
predicted class. Positive contributions are sorted and limited to the top
five. The implementation handles multiclass class order, the binary
coefficient case, unknown tokens, and empty text. Negative contributions are
calculated but excluded from the positive explanation list. It never
fabricates a token.

The response keeps the Day 4 `predicted_category`, `confidence`, and
`class_probabilities` fields, and adds `manual_review`, `review_required`, and
`top_features`. The example text is illustrative; any displayed numbers are
actual `TestClient` output from the saved model, not hand-written values.

### Review threshold

`config.py` defines `REVIEW_THRESHOLD = 0.60` and validates it. An optional
`VJ_REVIEW_THRESHOLD` environment variable can override it. Prediction,
validation analysis, and the dashboard use the same setting; the dashboard
renders the threshold returned by the analysis function. Confidence below the
threshold is flagged for review; confidence at or above it is not.

### Feedback

`POST /feedback` validates ticket text, predicted label, confidence, optional
corrected label, and optional notes. It rejects non-string fields, unsupported
labels, and invalid confidence. The original `predicted_label` and the separate
`corrected_label` are stored as distinct fields. Valid records append to
`logs/feedback.jsonl` with a UTC ISO 8601 timestamp. The JSON Lines format
avoids CSV quoting problems, the parent directory is created automatically,
and existing records are never overwritten. Invalid input returns `422`;
storage failures return a safe `500`.

### Validation analysis

There is no separate validation CSV in the project, so I reported that
limitation and reused the existing deterministic 25% held-out test split from
Day 4. I did not create a new split and did not evaluate on training rows. The
split has 8 rows that were never used for training, and the actual provenance
is saved in `reports/day5_validation_source.json`.

`analysis/validation_analysis.py` evaluates the saved model on those 8 rows.
Actual results: 6 correct, 2 incorrect, accuracy 0.7500, low-confidence count 8,
and threshold 0.60. Class-wise accuracy is Account 1/2, Billing 0/1, General
0/0 (N/A), and Technical 5/5. The common mistakes are Account→Technical and
Billing→Technical, one each. A class with no samples returns `null` accuracy,
not `0.0`.

### Dashboard

`GET /dashboard` returns an HTML page with summary cards, class-wise
performance, common misclassifications, low-confidence examples, and recent
feedback. Every dynamic value, including reviewer notes and error messages, is
escaped with `html.escape`. Empty feedback and unavailable analysis each show a
useful message. The response was verified with `TestClient` and saved to
`reports/dashboard_preview.html`; no browser was opened.

## How I verified everything

I used `uv` to manage the project and its dependencies. The commands I ran
were:

```bash
uv sync
uv run python preprocess.py
uv run python train_model.py
uv run python train.py
uv run python compare_runs.py
uv run pytest
uv run python main.py
```

The full test suite has 174 tests:

- 6 tests for the Day 1 API;
- 16 tests for the Day 2 pipeline;
- 5 tests for the Day 2 preview API;
- 12 tests for the Day 3 training pipeline;
- 13 tests for the Day 3 prediction API and regressions;
- 22 tests for the Day 4 pipeline API and Day 5 review, explanation, and cache additions;
- 8 tests for the Day 4 reports and append-only experiment history;
- 7 tests for the Day 4 run-comparison CLI;
- 29 tests for Day 5 explanations, artifact structure, and threshold configuration;
- 35 tests for Day 5 feedback validation and storage;
- 12 tests for Day 5 validation analysis;
- 9 tests for the Day 5 dashboard and HTML escaping.

All 174 tests passed. The only warning is an upstream Starlette/httpx
deprecation warning, which is not caused by this project.

I also checked reproducibility. Running the Day 2 pipeline again produced
exactly the same 32 processed rows. Retraining reproduced Day 3 at 0.6250
accuracy / 0.5357 macro F1 and Day 4 at 0.7500 accuracy / 0.3750 macro F1.

The in-process smoke runner checks every route with `TestClient`, including all
five prediction samples for both endpoints, the analysis summary, the
dashboard, and blank predictions:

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
GET /analysis/summary -> 200
GET /dashboard -> 200 (HTML)
POST /predict (blank) -> 422
POST /predict/logistic (blank) -> 422
POST /feedback (invalid confidence) -> 422 (not stored)
Smoke checks passed.
```

The full smoke output is saved in `reports/day5_smoke_output.txt`, and the
actual dashboard HTML is saved in `reports/dashboard_preview.html`.

The ticket texts in `sample_requests.json` are illustrative fictional inputs.
The labels, probabilities, explanations, metrics, and HTML in this report are
actual outputs from the saved local models, captured through `TestClient`; no
result is a hand-written expected value. They are still results from a small
demonstration dataset, not production benchmarks.

Day 3 and Day 5 were verified with `TestClient` only. I did not start Uvicorn,
Swagger UI, or a browser for the Day 5 checks.

For Day 4, I also started the application with Uvicorn and verified the live
server over HTTP:

| Request | Result |
| --- | --- |
| `GET /health` | 200, 30 tickets |
| `GET /docs` | 200, Swagger UI HTML |
| `GET /openapi.json` | 200 |
| `POST /predict` | 200, Billing at 0.9386 |
| `POST /predict/logistic` | 200, Billing at 0.4309 |
| `POST /predict/logistic` with blank text | 422 |

The server was stopped after the checks.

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

For Day 4, I kept the Day 3 route and added `/predict/logistic` beside it
instead of replacing it. Replacing `/predict` would have broken the Day 3
contract and tests. Keeping both routes also makes it easy to compare the two
models with the same input.

I also chose to save the complete Day 4 pipeline as one artifact instead of
saving the vectorizer and classifier separately. A pipeline guarantees that the
same TF-IDF configuration is always used with the classifier it was trained
with.

The biggest model problem was the small, imbalanced dataset. With the default
class prior, Multinomial Naive Bayes predicted `Technical` for every held-out
row because 21 of the 32 rows are Technical. I used a uniform prior and lighter
smoothing to stop the model from collapsing to the majority class. I also kept
the single `General` row in training instead of forcing an unsafe split. This
made the demo usable, but it does not remove the underlying data limitation.

Day 4 had the same data problem from a different angle. Logistic Regression
reached 0.75 accuracy but only 0.375 macro F1 because it missed the only
Billing test row. The Billing training examples were all tax-column tickets,
while the test ticket was an export timeout. Adding a more complex model would
not fix that; clearer labels and more Billing examples would.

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

Day 4 taught me why a pipeline and held-out evaluation matter. The pipeline
makes training and serving use exactly the same transformations. The held-out
results also showed the accuracy trap: Day 4 improved accuracy from 0.625 to
0.750 while macro F1 fell from 0.536 to 0.375. Looking only at accuracy would
have hidden the Billing failure entirely.

Day 5 taught me that explaining a prediction is separate from making the model
better. A token contribution can show which words pushed the Logistic
Regression toward a class, but it cannot prove the prediction is correct. I
also learned to distinguish unavailable metrics from measured zeros: `General`
has no validation samples, so its accuracy is `null` rather than `0.0`.
Finally, escaping reviewer text before rendering it is mandatory, because
feedback is untrusted input.

Finally, small details matter. Route order, consistent response models, cached
artifacts, and clear error messages made the API easier to use and explain.

## What I would improve next

Day 5 completes the reviewer-facing path from a prediction to an explanation,
a manual-review decision, a feedback record, and a dashboard. All five days
share one application, and the Day 1 to Day 4 contracts still work.

The first improvement is still the data. The model needs many more labeled
tickets, especially for `General`, `Billing`, and `Account`, before its metrics
mean much. The next steps should be clearer labeling rules, a larger dataset,
and cross-validation instead of one fixed 24/8 split. After that, I could add
request logging, reviewer authentication, a feedback review workflow, or a
model version field to the response. A more complex model is not the priority
while the data is this small.

## Conclusion

Day 1, Day 2, Day 3, Day 4, and Day 5 are complete and working. The project
has a validated ticket API, a deterministic data-cleaning pipeline, a preview
API, a Naive Bayes classifier, a Logistic Regression pipeline, two prediction
routes, coefficient-based explanations, a shared review threshold, append-only
feedback storage, validation analysis, an HTML dashboard, append-only
experiment reports, **174 passing tests**, and documentation for setup and
verification.

The code is available in the GitHub repository on the `main` and `develop`
branches. The project is structured so the next stage can build on it without
starting over.

## Deliverables

| File | Purpose |
| --- | --- |
| `app/main.py` | Single FastAPI application for Day 1 to Day 5 routes. |
| `preprocess.py` | Data-cleaning and feature-engineering pipeline. |
| `train_model.py` | Day 3 training, evaluation, artifact saving, and reload check. |
| `train.py` | Day 4 pipeline training, evaluation, Joblib saving, reload check, and report writing. |
| `models/predict.py` | Day 3 cached artifact loading and reusable inference. |
| `models/pipeline_predict.py` | Day 4/5 cached pipeline loading, inference, explanations, and review flag. |
| `config.py` | Day 5 shared review threshold and supported labels. |
| `feedback_log.py` | Day 5 append-only JSONL reviewer feedback storage. |
| `analysis/validation_analysis.py` | Day 5 held-out validation metrics and analysis. |
| `dashboard.py` | Day 5 escaped HTML dashboard renderer. |
| `reporting.py` | Day 4 metrics JSON, confusion CSV, and append-only experiment history. |
| `compare_runs.py` | Day 4 run comparison by held-out macro F1. |
| `reports/metrics_latest.json` | Latest Day 4 metrics, classification report, and confusion matrix. |
| `reports/confusion_matrix.csv` | Latest labeled Day 4 confusion matrix. |
| `reports/experiments.json` | Append-only history of Day 4 runs. |
| `artifacts/trained_model.pkl` | Saved Multinomial Naive Bayes classifier. |
| `artifacts/vectorizer.pkl` | Saved TF-IDF vectorizer. |
| `models/model.joblib` | Saved Day 4 TF-IDF + Logistic Regression pipeline. |
| `sample_requests.json` | Five fictional prediction examples. |
| `data/tickets.csv` | 30 curated Day 1 tickets. |
| `data/raw_tickets.csv` | 35 noisy Day 2 source records. |
| `data/processed_tickets.csv` | 32 cleaned, ML-ready records. |
| `tests/test_api.py` | Six Day 1 API tests. |
| `tests/test_preprocess.py` | Sixteen pipeline tests. |
| `tests/test_preview_api.py` | Five preview API tests. |
| `tests/test_training.py` | Twelve Day 3 training tests. |
| `tests/test_predict_api.py` | Thirteen Day 3 prediction and regression tests. |
| `tests/test_pipeline_predict_api.py` | Twenty-two Day 4 pipeline and Day 5 review, explanation, and cache tests. |
| `tests/test_reports.py` | Eight Day 4 report and experiment-history tests. |
| `tests/test_compare_runs.py` | Seven Day 4 run-comparison tests. |
| `tests/test_prediction_explanation.py` | Twenty-nine Day 5 artifact, explanation, and threshold tests. |
| `tests/test_feedback.py` | Thirty-five Day 5 feedback validation, append-only, and storage tests. |
| `tests/test_analysis.py` | Twelve Day 5 validation analysis and held-out provenance tests. |
| `tests/test_dashboard.py` | Nine Day 5 dashboard, threshold, formatting, and escaping tests. |
| `reports/dashboard_preview.html` | Actual Day 5 dashboard output from TestClient. |
| `reports/day5_model_structure.json` | Actual inspection of the saved pipeline artifact. |
| `reports/day5_validation_source.json` | Actual held-out validation provenance evidence. |
| `reports/day5_analysis_summary.json` | Actual Day 5 analysis response. |
| `reports/day5_analysis_cli_output.json` | Actual Day 5 analysis CLI output. |
| `reports/day5_prediction_sample.json` | Actual Day 5 explainable prediction response. |
| `reports/day5_smoke_output.txt` | Full Day 5 smoke-test output. |
| `main.py` | In-process smoke runner for all routes and both prediction APIs. |
| `docs/implementation.md` | Technical implementation and verification details. |
| `docs/day-5-completion-report.md` | Day 5 feature, verification, and limitation report. |
| `requirements/day-1-foundation.md` | Day 1 specification. |
| `requirements/day-2-data-pipeline.md` | Day 2 specification. |
| `requirements/day-3-model-training.md` | Day 3 specification. |
| `requirements/day-4-ml-pipeline.md` | Day 4 specification. |
| `pyproject.toml` | Project metadata and dependencies. |
| `requirements.txt` | pip dependency mirror. |
| `uv.lock` | Reproducible uv lockfile. |
| `README.md` | Setup, API, pipeline, model, and verification guide. |
