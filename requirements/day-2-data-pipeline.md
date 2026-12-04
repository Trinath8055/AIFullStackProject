# VJ Assist AI --- Day 2 Master Prompt

## Senior Principal Engineer implementation brief

### Mission

Act as a Senior Principal Python Engineer for Vijay Software Solutions
Pvt Ltd. Implement Day 2 of VJ Assist AI directly in the open
browser-based Daily Project Tasks workspace. Do not merely provide
instructions: inspect the repository, create and run the code, generate
the processed dataset, test it, fix failures, and report actual
evidence.

Day 2 builds a reproducible pipeline that turns noisy synthetic
support-ticket CSV data into clean, machine-learning-ready records and
exposes a FastAPI preview endpoint. Keep the implementation simple,
modular, deterministic, and ready for Day 3.

### 1. Inspect and preserve Day 1

First inspect the current workspace, Python version, existing files, and
uv availability. The Day 1 repository may already contain `app/` (a
Python package), `data/tickets.csv`, `models/`, `utils/`,
`requirements.txt`, `pyproject.toml`, `README.md`, and tests.

Preserve all useful Day 1 work. Do not delete unrelated files or create
a nested project directory unnecessarily. Retain `data/tickets.csv` if
it exists. Add the Day 2 deliverables:

``` text
project_root/
├── data/
│   ├── raw_tickets.csv
│   ├── processed_tickets.csv
│   └── tickets.csv                 # retain Day 1 file if present
├── preprocess.py
├── app.py
├── tests/
│   ├── test_preprocess.py
│   └── test_preview_api.py
├── requirements.txt
├── pyproject.toml                  # retain/update if present
└── README.md
```

Retain other Day 1 files and folders where appropriate.

**Important import collision:** If both a top-level `app/` package
directory and top-level `app.py` exist, `import app` / `uvicorn app:app`
may resolve to the package rather than the module. Inspect and test the
actual import resolution. Choose a safe, non-destructive solution:
preferably rename the Day 1 package to `day1_app/` and update its
imports/tests, verifying Day 1 behavior; or keep the package and place
the Day 2 FastAPI object in a uniquely named module (for example
`preview_api.py`) with a compatible thin `app.py` entrypoint. Do not
document `uvicorn app:app` unless it actually imports the intended
FastAPI object. Explain the chosen approach.

### 2. Dependencies and uv

Use uv as the preferred dependency manager:

-   Check whether `uv` exists.
-   Reuse existing `pyproject.toml` and lockfile; do not overwrite
    blindly.
-   Ensure dependencies include `fastapi`, `uvicorn[standard]`,
    `pandas`, `numpy`, `pydantic`, `httpx`, and `pytest`.
-   Use `uv add fastapi "uvicorn[standard]" pandas numpy pydantic httpx`
    and `uv add --dev pytest` when compatible with the existing project.
-   Run `uv sync` when supported.
-   Keep `requirements.txt` aligned with the project dependencies.
-   If uv is unavailable or installation is blocked, do not attempt
    privileged system changes. Create valid dependency files, use an
    allowed available workflow if possible, and report the limitation
    honestly.
-   Never install packages from application code.

Suggested configuration (adapt rather than replacing existing project
metadata unnecessarily):

``` toml
[project]
name = "vj-assist-ai"
version = "0.2.0"
description = "Support ticket ingestion and preprocessing pipeline"
requires-python = ">=3.10"
dependencies = [
  "fastapi>=0.110",
  "uvicorn[standard]>=0.27",
  "pandas>=2.0",
  "numpy>=1.24",
  "pydantic>=2.0",
  "httpx>=0.27",
]

[dependency-groups]
dev = ["pytest>=8.0"]
```

### 3. Generate raw synthetic data

Create `data/raw_tickets.csv` with at least 25 records (target 30 or
more), all fictional and deterministic. Required columns, in this exact
order:

``` text
ticket_id,subject,description,priority,channel,category
```

Include realistic software-support incidents across products such as
Client Portal, Billing Dashboard, Inventory Management, HRMS, CRM,
Mobile App, API Gateway, and Cloud Deployment Console. Cover
login/password issues, slow pages, failed exports, incorrect billing,
broken integrations, API errors, deployment failures, permissions,
notification delays, and UI defects.

Include all channels: `email`, `portal`, `chat`.

Intentionally include realistic noise: - missing/blank priority,
channel, and category values; - inconsistent casing; - leading/trailing
and repeated whitespace; - null/empty subject values; - null/empty
description values; - at least a small number of rows where both subject
and description are empty, so drop behavior can be verified.

Use unique IDs such as `TKT-2001` onward. Do not use real customer
information, credentials, secrets, or API keys. Do not regenerate random
records on each run; the CSV is a stable source artifact.

### 4. Implement `preprocess.py`

Keep responsibilities modular and independently testable. Suggested
functions:

``` python
REQUIRED_COLUMNS = [
    "ticket_id", "subject", "description",
    "priority", "channel", "category",
]

def load_raw_data(path: Path) -> pd.DataFrame: ...
def validate_columns(df: pd.DataFrame) -> None: ...
def normalize_text(value: object) -> str: ...
def clean_and_engineer_features(df: pd.DataFrame) -> pd.DataFrame: ...
def preprocess_file(input_path: Path = ..., output_path: Path = ...) -> pd.DataFrame: ...
```

Use pandas. Resolve default input/output paths relative to
`Path(__file__).resolve().parent`, not the process working directory.

#### A. Schema validation

Validate all six required columns before accessing them. If any are
absent, raise an explicit, readable `ValueError` listing all missing
names and identifying the file. Do not silently create missing required
columns or continue with malformed input. Handle unreadable/empty CSVs
with actionable errors.

Validate `ticket_id`: blank or null IDs and duplicate IDs must raise
clear errors. Never invent IDs.

#### B. Missing and invalid values

Normalize categorical values by trimming whitespace and converting to
lowercase.

-   Missing, blank, or invalid `priority` → `medium`.
-   Missing, blank, or invalid `channel` → `portal`.
-   Missing or blank `category` → `general`.
-   Null `subject` and `description` → empty strings before text
    cleaning.
-   Drop a row only when both subject and description are empty after
    trimming/cleaning.
-   Keep a row when either subject or description has content.

Allowed priorities: `low`, `medium`, `high`, `critical`. Allowed
channels: `email`, `portal`, `chat`. For category, preserve any
non-empty normalized category; use `general` only when missing/blank.

#### C. Text cleaning

For subject and description: 1. Convert null to empty string; never
produce literal `"nan"` or `"None"`. 2. Lowercase. 3. Trim
leading/trailing whitespace. 4. Collapse repeated whitespace to one
space. 5. Remove unnecessary symbols/special characters while retaining
letters, digits, and word-separating spaces.

Keep the cleaned `subject` and `description` columns. Create
`model_text` by joining the cleaned subject and description with one
space, then normalize whitespace again. A single non-empty field must
remain intact without leading/trailing spaces.

Every retained record must have non-empty `model_text`.

#### D. Feature engineering

Append these features, computed from final `model_text`:

-   `text_length`: character length of `model_text`.
-   `word_count`: number of whitespace-separated words.
-   `has_urgent_words`: actual boolean indicating whether any whole-word
    keyword occurs: `urgent`, `asap`, `down`, `error`, `failed`,
    `issue`.

Use whole-word matching, for example:

``` python
URGENT_PATTERN = r"\b(urgent|asap|down|error|failed|issue)\b"
```

Avoid substring false positives. Ensure booleans are not stored as
strings.

#### E. Output and integrity

The processed CSV must have exactly this column order:

``` text
ticket_id,subject,description,priority,channel,category,model_text,text_length,word_count,has_urgent_words
```

Save to `data/processed_tickets.csv`, create its parent directory if
needed, and use `index=False`. Return the processed DataFrame from the
processing function.

Validate before export: - exact expected columns/order; - no blank IDs
or duplicate IDs; - no empty `model_text` in retained rows; - no null
derived features; - allowed priority/channel values; - `text_length`
equals the actual character length; - `word_count` follows the specified
whitespace tokenization; - urgent flag matches the whole-word keyword
rule.

Print a concise summary with input row count, number dropped because
both text fields were empty, output row count, and output path. Fail
clearly if an invariant is broken.

Run the pipeline with:

``` bash
uv run python preprocess.py
```

### 5. Implement FastAPI preview API in `app.py`

At the very top, add a README-style comment block with instructions to
run preprocessing first and then start Uvicorn in a normal local
environment. Use the verified import target, for example:

``` python
# 1. Generate processed data: uv run python preprocess.py
# 2. Start API locally: uv run uvicorn app:app --reload
# Browser training workspaces may not support a persistent web server.
# Use FastAPI TestClient for in-workspace endpoint verification.
```

Create a FastAPI instance with a meaningful title such as
`VJ Assist AI — Ticket Preview API` and version `0.2.0`.

Expose both: - `GET /tickets/preview` - `GET /t/preview`

Both paths must use the same handler/logic.

For each request: 1. Resolve `data/processed_tickets.csv` relative to
the API source file. 2. Check the file exists. 3. Read it using pandas.
4. Return the first 10 records as JSON-compatible dictionaries. 5.
Return `[]` if a valid CSV contains headers but no records. 6. Do not
return pandas DataFrames/Series directly. 7. Convert NumPy/pandas values
to native Python values. Preserve booleans as JSON booleans and integers
as integers; never emit non-standard NaN. 8. If the processed file is
absent or unreadable, return a clear HTTP error (404 for missing file;
appropriate 500/503 for invalid/unreadable data). Never fabricate
fallback records.

Use a Pydantic response model if practical, with string ticket/text
fields, integer `text_length` and `word_count`, and boolean
`has_urgent_words`. Do not execute preprocessing inside each API
request; it is a separate pipeline command.

Keep module import safe: importing the API must not launch Uvicorn or
run preprocessing.

### 6. Browser workspace limitation

The training workspace may not support a persistent web server or
browser. If that is the case:

-   Do not start Uvicorn or claim a live server/Swagger UI was tested.
-   Run preprocessing as a separate command first.
-   Verify the API in-process with `fastapi.testclient.TestClient`.
-   Print status codes and concise JSON evidence for both endpoints,
    record count, and one sample record.
-   Run pytest if available.
-   If TestClient fails due to an incompatible httpx/FastAPI
    combination, diagnose and resolve using uv where possible; do not
    conceal the failure.

Example smoke-test pattern (adapt the import to the verified module
name):

``` python
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)
response = client.get("/tickets/preview")
print(response.status_code, len(response.json()))
alias_response = client.get("/t/preview")
print(alias_response.status_code, len(alias_response.json()))
```

Do not blindly use `from app import app` if the Day 1 package/module
collision still exists.

### 7. Automated tests

Create `tests/test_preprocess.py` and `tests/test_preview_api.py`.

Use temporary directories and temporary DataFrames/files. Do not damage
the real project CSVs while testing failure cases.

Preprocessing tests must cover: 1. Valid noisy input processes
successfully. 2. Missing required column raises readable `ValueError`
listing the column. 3. Missing/blank/invalid priority becomes `medium`.
4. Missing/blank/invalid channel becomes `portal`. 5. Missing category
becomes `general`. 6. Both-text-empty rows are dropped. 7. A row with
only subject or only description is retained. 8. Lowercase and
whitespace normalization work. 9. `model_text` joins cleaned text
correctly. 10. `text_length` and `word_count` are correct. 11. Urgent
keywords are detected. 12. Whole-word matching prevents substring false
positives. 13. Blank and duplicate IDs raise readable errors. 14. CSV
export has exact ten-column order and no index column.

API tests must cover: 1. `/tickets/preview` returns 200 when the
processed file exists. 2. Response is a list of at most 10 records. 3.
Records include all ten expected fields. 4. `/t/preview` returns
identical data. 5. Missing processed CSV returns a clear HTTP error. 6.
JSON booleans and integer feature values have correct types.

Use monkeypatch/path overrides or a controlled temporary file so tests
do not depend on or overwrite the user's actual processed dataset.

### 8. README

Update the existing README; do not erase Day 1 content. Add Day 2
purpose, folder layout, stack, pipeline description, endpoints, and
commands:

``` bash
uv sync
uv run python preprocess.py
uv run pytest
uv run uvicorn app:app --reload
```

If the import collision requires another verified API module name,
document that correct Uvicorn command instead.

Document that the browser training workspace may not run a persistent
web server and that TestClient is used there. Do not claim a server was
launched if it was not.

### 9. Acceptance checklist

Verify and report each item truthfully:

-   [ ] Day 1 repository inspected and useful work preserved.
-   [ ] Correct Day 2 files created.
-   [ ] At least 25 raw records, preferably 30+.
-   [ ] All three channels included.
-   [ ] Intentional missing values, whitespace, and casing noise
    included.
-   [ ] Required-column validation occurs before processing.
-   [ ] Priority/channel/category defaults are correct.
-   [ ] Rows missing both text fields are dropped.
-   [ ] Text is normalized and `model_text` populated.
-   [ ] All three derived features are correct and non-null.
-   [ ] Processed CSV has exact ten-column order and no index column.
-   [ ] Processing summary reports before/drop/after counts.
-   [ ] Both preview routes work and return no more than ten records.
-   [ ] Missing processed file handled clearly.
-   [ ] Missing-column validation tested on temporary input.
-   [ ] TestClient checks pass if supported.
-   [ ] pytest passes if supported.
-   [ ] uv used if available; otherwise limitation explained.
-   [ ] README has accurate commands and workspace limitations.
-   [ ] Day 1 functionality remains intact if present.

### 10. Final report

After implementation, provide: 1. Final folder tree and Day 1
compatibility decision. 2. uv availability and commands actually
executed. 3. Raw dataset row count, columns, and noise included. 4.
Preprocessing input, dropped, and output counts. 5. Example processed
record or concise feature verification. 6. Actual status and count for
both API endpoints, with TestClient/server distinction. 7. Actual
missing-column validation result. 8. Actual pytest summary or reason
tests could not run. 9. Deliverables created. 10. Day 3 readiness: how
`model_text` and engineered features support classification.

Never invent command output, test results, screenshots, or server
availability. Distinguish files created, commands executed, tests
passed, and checks not performed.

------------------------------------------------------------------------

## Execution instruction

Start by inspecting the existing repository and Day 1 files. Resolve the
`app.py`/`app/` import collision safely if present. Then create the
deterministic noisy raw CSV, implement and execute preprocessing,
validate the processed CSV, implement both FastAPI preview routes, run
TestClient and pytest checks supported by the workspace, update the
README, fix discovered issues, and deliver the evidence-based report. Do
not stop after planning or writing source files.
