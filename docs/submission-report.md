# VJ Assist AI — Day 1 and Day 2 Submission Report

**Submitted by:** Trinath  
**Date:** 04 December 2026  
**Repository:** <https://github.com/Trinath8055/AIFullStackProject>  
**Branch:** `develop`

## Introduction

I built the first two days of VJ Assist AI as one small FastAPI project
instead of creating separate applications for each day. Day 1 gives the
project a clean way to read and serve support tickets. Day 2 adds a
data-cleaning pipeline and a preview API that returns machine-learning-ready
records. Both days use the same application, `app.main:app`, so the project
can keep growing without duplicate entry points.

The main idea was to keep things simple: load the ticket data, validate it,
serve it through a small API, and then prepare the same kind of data for a
future machine-learning model.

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

## How I verified everything

I used `uv` to manage the project and its dependencies. The commands I ran
were:

```bash
uv sync
uv run python preprocess.py
uv run pytest
uv run python main.py
uv run uvicorn app.main:app
```

The full test suite has 27 tests:

- 6 tests for the Day 1 API;
- 16 tests for the Day 2 pipeline;
- 5 tests for the Day 2 preview API.

All 27 tests passed. The only warning is an upstream Starlette/httpx
deprecation warning, which is not caused by this project.

I also started the application with Uvicorn and checked it over HTTP:

| Request | Result |
| --- | --- |
| `/health` | 200 |
| `/tickets` | 200, 30 tickets |
| `/tickets/TKT-1001` | 200 |
| `/tickets/TKT-9999` | 404 |
| `/tickets/preview` | 200, 10 records |
| `/t/preview` | 200, 10 identical records |
| `/docs` | 200 |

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

Finally, small details matter. Route order, consistent response models, and
clear error messages made the API easier to use and explain.

## What is ready for Day 3

The `model_text` column is ready to be used for text vectorization, and
`text_length`, `word_count`, and `has_urgent_words` are ready to be used as
numeric and boolean features.

For Day 3, I can add model training and prediction code under `models/` and
expose it through new routes in the same application. The existing Day 1 and
Day 2 endpoints do not need to change.

## Conclusion

Day 1 and Day 2 are complete and working. The project has a validated ticket
API, a deterministic data-cleaning pipeline, a preview API, 27 passing tests,
and documentation for setup and verification.

The code is available in the GitHub repository on the `develop` branch. The
project is structured so the next stage can build on it without starting over.

## Deliverables

| File | Purpose |
| --- | --- |
| `app/main.py` | Single FastAPI application for Day 1 and Day 2 routes. |
| `preprocess.py` | Data-cleaning and feature-engineering pipeline. |
| `data/tickets.csv` | 30 curated Day 1 tickets. |
| `data/raw_tickets.csv` | 35 noisy Day 2 source records. |
| `data/processed_tickets.csv` | 32 cleaned, ML-ready records. |
| `tests/test_api.py` | Six Day 1 API tests. |
| `tests/test_preprocess.py` | Sixteen pipeline tests. |
| `tests/test_preview_api.py` | Five preview API tests. |
| `main.py` | In-process smoke runner for all routes. |
| `docs/implementation.md` | Technical implementation and verification details. |
| `requirements/day-1-foundation.md` | Day 1 specification. |
| `requirements/day-2-data-pipeline.md` | Day 2 specification. |
| `pyproject.toml` | Project metadata and dependencies. |
| `requirements.txt` | pip dependency mirror. |
| `uv.lock` | Reproducible uv lockfile. |
| `README.md` | Setup, API, pipeline, and verification guide. |
