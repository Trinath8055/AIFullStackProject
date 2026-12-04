# Implementation Guide

This document describes how the VJ Assist AI Day 1 and Day 2 features are
implemented. The original specifications are preserved in
[`requirements/`](../requirements/).

## 1. Architecture at a glance

VJ Assist AI is a single FastAPI application. Day 1 ticket access and Day 2
preview routes live in the same `app/` package and are served by the same
entry point, `app.main:app`.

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
  |
  +-- preprocess.py (offline CLI)
        data/raw_tickets.csv -> data/processed_tickets.csv
```

Key decisions:

- One project, one app, one entry point. There is no `app.py`, no
  `day1_app/`, and no day-specific API module.
- Day 1 data is loaded and validated once at application startup.
- Day 2 preprocessing runs only through the `preprocess.py` CLI. API requests
  read the processed CSV and never run the pipeline.
- The static preview routes are registered before `/tickets/{ticket_id}` so
  `/tickets/preview` is not captured as a ticket ID.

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

### Error mapping

| Condition | Result |
| --- | --- |
| Processed CSV missing | `404` with a reminder to run `preprocess.py` |
| Processed CSV has a header but no data rows | `200` with `[]` |
| Processed CSV has no header at all | `503` |
| Required processed columns missing | `503` |
| Invalid integer/boolean value or invalid row | `503` |
| Day 1 ticket ID not found | `404` |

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

## 6. Verification

### Automated tests

The suite contains 27 tests:

| File | Tests | Coverage |
| --- | --- | --- |
| `tests/test_api.py` | 6 | Health, list, detail, 404, unique IDs, allowed values |
| `tests/test_preprocess.py` | 16 | Cleaning, defaults, drops, features, schema, export, errors |
| `tests/test_preview_api.py` | 5 | Preview limit/fields, alias, 404, header-only, invalid schema |

Run them with:

```bash
uv run pytest -v
# or without uv:
python -m pytest -v
```

Latest result: **27 passed** (one upstream Starlette/httpx deprecation
warning).

### Smoke runner

`main.py` uses `TestClient` and checks every route without starting a server:

```bash
uv run python main.py
```

Expected status codes: `[200, 200, 200, 404, 200, 200]`, with both preview
paths returning identical records.

### Live server check

The combined app was started with `uv run uvicorn app.main:app` and verified
over HTTP:

| Request | Result |
| --- | --- |
| `/health` | `200` |
| `/tickets` | `200`, 30 tickets |
| `/tickets/TKT-1001` | `200` |
| `/tickets/TKT-9999` | `404` |
| `/tickets/preview` | `200`, 10 records |
| `/t/preview` | `200`, 10 identical records |
| `/docs` and `/openapi.json` | `200` |

The server was stopped after verification.

## 7. Design decisions

- **Single application:** extending one `app/` package avoids duplicated
  entry points and keeps Day 1 behavior intact as later days are added.
- **Fail-fast Day 1 data:** validating the curated CSV at startup prevents the
  API from serving incomplete or inconsistent records.
- **Per-request preview reads:** preview always reflects the current processed
  file and does not require an application restart after preprocessing.
- **Offline pipeline:** preprocessing is a CLI concern, not an API concern, so
  requests stay fast and predictable.
- **Explicit error mapping:** missing data (`404`) is distinguished from
  unreadable or invalid data (`503`).
- **Deterministic data:** the raw dataset and pipeline produce repeatable
  results for testing and review.
- **uv first, pip fallback:** `uv sync`/`uv run` is the preferred workflow;
  `requirements.txt` remains aligned for environments without uv.

## 8. Extension points

`models/` and `utils/` are reserved for future ML and shared utility code.
Day 3 can add model training and prediction modules there and expose them
through new routes in the same `app/main.py` application without changing the
existing Day 1 or Day 2 response contracts.

`model_text` is the primary text feature for vectorization, while
`text_length`, `word_count`, and `has_urgent_words` are ready-to-use numeric
and boolean features.

## 9. Reproduce from scratch

```bash
uv sync
uv run python preprocess.py
uv run pytest
uv run uvicorn app.main:app --reload
```

Then open <http://127.0.0.1:8000/docs>.
