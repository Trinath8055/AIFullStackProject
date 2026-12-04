# VJ Assist AI

VJ Assist AI is **one full-stack support-ticket triage project** built
incrementally over 14 days. Each day extends the same `app/` package and the
same FastAPI application; there are no separate Day 1/Day 2 applications or
duplicate entry points.

Current progress:

- **Day 1:** CSV-backed ticket access API with health, list, and detail routes.
- **Day 2:** deterministic cleaning/feature pipeline and ML-ready ticket
  preview routes.

## Project structure

```text
AIFullStackProject/
├── app/
│   ├── __init__.py
│   └── main.py                 # Single app: Day 1 routes + Day 2 preview routes
├── data/
│   ├── tickets.csv             # Day 1: 30 curated support tickets
│   ├── raw_tickets.csv         # Day 2: 35 deliberately noisy source tickets
│   └── processed_tickets.csv   # Day 2: 32 cleaned, feature-engineered tickets
├── docs/
│   ├── implementation.md       # Architecture, pipeline, API, and verification
│   └── submission-report.md    # Day 1-2 assessment write-up
├── models/
│   └── __init__.py             # Future ML model extension point
├── requirements/
│   ├── day-1-foundation.md     # Day 1 specification
│   └── day-2-data-pipeline.md  # Day 2 specification
├── utils/
│   └── __init__.py             # Shared utility extension point
├── tests/
│   ├── test_api.py             # Day 1 endpoint tests
│   ├── test_preprocess.py      # Day 2 pipeline tests
│   └── test_preview_api.py     # Day 2 preview endpoint tests
├── preprocess.py               # Day 2 pipeline CLI
├── main.py                     # In-process smoke runner for all routes
├── requirements.txt            # pip dependency mirror
├── pyproject.toml
├── uv.lock
├── .gitignore
└── README.md
```

## Quick start

### With uv (preferred)

Run these commands from the project root (Windows PowerShell shown):

```powershell
cd C:\Users\trina\OneDrive\Desktop\AIFullStackProject
uv sync
uv run python preprocess.py
uv run pytest
uv run uvicorn app.main:app --reload
```

`uv sync` installs all runtime and development dependencies into `.venv` using
`pyproject.toml` and `uv.lock`; no manual virtual-environment activation is
required. Then open <http://127.0.0.1:8000/docs>. Press `Ctrl+C` in the
terminal to stop Uvicorn.

This workflow was verified live: `/health`, `/tickets`, `/tickets/preview`,
`/t/preview`, and `/docs` all returned HTTP 200.

### With pip (fallback)

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install -r requirements.txt
python preprocess.py
python -m pytest
python -m uvicorn app.main:app --reload
```

`requirements.txt` stays aligned with `pyproject.toml` for environments
without uv.

## API

The Day 1 and Day 2 routes live in the same FastAPI app.

| Progress | Method | Path | Description |
| --- | --- | --- | --- |
| Day 1 | GET | `/health` | API status and curated ticket count. |
| Day 1 | GET | `/tickets` | All 30 curated tickets. |
| Day 1 | GET | `/tickets/{ticket_id}` | One known ticket; unknown IDs return 404. |
| Day 2 | GET | `/tickets/preview` | First 10 processed, ML-ready tickets. |
| Day 2 | GET | `/t/preview` | Alias returning identical data. |

Examples:

```text
GET /health
GET /tickets
GET /tickets/TKT-1001
GET /tickets/TKT-9999          -> 404 {"detail": "Ticket 'TKT-9999' not found"}
GET /tickets/preview           -> 10 processed records
GET /t/preview                 -> identical 10 records
```

Preview behavior:

- Reads `data/processed_tickets.csv` per request; preprocessing is never run
  inside an API request.
- Returns `[]` for a valid header-only processed CSV.
- Returns `404` when processed data is missing, with a reminder to run
  `preprocess.py`.
- Returns `503` when the processed file is unreadable or has an invalid
  schema/data.

## Data pipeline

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

## Verification

Automated tests:

```bash
uv run pytest -v
```

Latest result: **27 passed** (one upstream Starlette/httpx deprecation
warning).

In-process smoke test for every route:

```bash
uv run python main.py
```

The suite covers Day 1 endpoint behavior, preprocessing rules, feature
correctness, output schema/export integrity, preview limits, alias parity,
404 handling for missing processed data, and 503 handling for invalid data.
Live-server results are recorded in the
[implementation guide](docs/implementation.md#6-verification).

## Documentation

- [`requirements/day-1-foundation.md`](requirements/day-1-foundation.md) -
  Day 1 requirements and constraints.
- [`requirements/day-2-data-pipeline.md`](requirements/day-2-data-pipeline.md) -
  Day 2 requirements and deliverables.
- [`docs/implementation.md`](docs/implementation.md) - architecture, runtime
  behavior, pipeline details, API contracts, design decisions, and
  verification evidence.
- [`docs/submission-report.md`](docs/submission-report.md) - plain-language
  Day 1 and Day 2 assessment write-up.

## Day 3 readiness

`model_text` is ready for vectorization, and `text_length`, `word_count`, and
`has_urgent_words` are numeric/boolean features available to a future
classifier. Day 3 can add training and prediction modules under `models/` and
expose them through new routes in the same `app/` application without changing
the existing data contracts.
