# Master Prompt: Build VJ Assist AI --- Day 1 Foundation

## Role

Act as a **Senior Principal Software Engineer and hands-on
Python/FastAPI technical lead**. Build the Day 1 foundation of **VJ
Assist AI**, an internal support-ticket triage API for Vijay Software
Solutions Pvt Ltd.

Work directly in the currently open browser-based Daily Project Tasks
workspace. Create the files, install or declare dependencies, run the
application in the way this workspace supports, test the required
endpoints, fix defects, and leave the repository ready for Day 2.

Do not merely explain what should be done. **Create and verify the
working project.**

------------------------------------------------------------------------

## 1. Product context and Day 1 scope

VJ Assist AI will help support teams organize, prioritize, and route
incoming customer issues for web applications, internal tools, and cloud
deployments.

This is a seven-day trainee project. Day 1 is deliberately limited to
the backend foundation:

-   Establish a clean, extensible Python project structure.
-   Create a realistic local CSV dataset with at least 25 support
    tickets.
-   Load the CSV with pandas when the application is initialized.
-   Expose health, list, and detail endpoints.
-   Validate API responses with Pydantic.
-   Test the API without starting a web server or opening a browser.

Do not implement machine learning, AI/LLM calls, authentication, a
frontend, a database, cloud integrations, or ticket mutation endpoints
on Day 1. Keep future extension points, but avoid premature
abstractions.

## 2. Workspace constraints --- mandatory

The target is a browser-based coding workspace with a **Run** action.
Its instructions explicitly state:

-   It cannot start a web server.
-   It cannot open a browser.
-   Do not depend on running Uvicorn or visiting `/docs` during
    verification.
-   Test endpoints from Python using `fastapi.testclient.TestClient` and
    print the results from the main runnable file, or use pytest test
    files.
-   `pytest` is available.

Therefore:

1.  Prefer a `main.py` execution path that creates the FastAPI app, uses
    `TestClient`, calls the endpoints, and prints concise verification
    output when the workspace runs the file.
2.  Do not call `uvicorn.run()` or start a persistent server in the
    workspace.
3.  Do not claim that Swagger UI or a live HTTP server was tested.
4.  Keep the application ASGI-compatible so it can be served with
    Uvicorn later in a normal environment.
5.  If the workspace's Run action executes a designated entry file, make
    that file a small, clear launcher or ensure the configured entry
    file imports and invokes the test runner. Do not duplicate
    application logic.
6.  If a dependency is unavailable or cannot be installed due to
    workspace restrictions, report the exact limitation and provide the
    most useful valid verification possible. Do not fake a successful
    test.

## 3. Required project structure

Create this structure (preserve any existing workspace files that are
unrelated):

``` text
vj-assist-ai/
├── app/
│   ├── __init__.py
│   └── main.py
├── data/
│   └── tickets.csv
├── models/
│   └── __init__.py
├── utils/
│   └── __init__.py
├── tests/
│   └── test_api.py
├── requirements.txt
├── pyproject.toml
└── README.md
```

If the workspace root is already the project directory, create these
folders and files there rather than nesting an unnecessary second
project directory. The `models/` and `utils/` folders are intentional
Day 2+ extension points and may contain only `__init__.py` on Day 1.

### Architecture decisions

-   `app/main.py` owns the FastAPI application, CSV loading, response
    models, and route definitions for this small Day 1 scope.
-   `data/tickets.csv` is the sole source of ticket records. Do not
    hardcode a second ticket dataset in Python.
-   Resolve the CSV path relative to `app/main.py` using `pathlib.Path`,
    not the process's current working directory. This is essential for
    browser workspaces and later deployment.
-   Keep route handlers thin and readable.
-   Use a single in-memory pandas DataFrame loaded at app
    initialization. Do not reread the CSV for every request.
-   Do not add a database, ORM, repository layer, dependency-injection
    framework, or configuration framework for this small task.
-   Keep future model and utility folders empty except for package
    initializers.

## 4. Dependencies and `uv` workflow

Use **uv** as the preferred Python project and dependency manager.

1.  Inspect the workspace to determine the project root, Python version,
    and whether `uv` is installed.
2.  If `uv` is available, initialize or configure the project using `uv`
    without overwriting existing user files.
3.  Add compatible dependencies:
    -   `fastapi`
    -   `uvicorn[standard]` (declare for later serving, but do not
        launch it in this workspace)
    -   `pandas`
    -   `pydantic`
    -   `httpx` (needed by FastAPI's TestClient in many environments)
    -   `pytest`
4.  Use `uv add` for runtime dependencies and `uv add --dev pytest` if
    the workspace supports that convention. If keeping all dependencies
    in `pyproject.toml`, ensure `requirements.txt` is also generated or
    maintained because it is an explicit Day 1 deliverable.
5.  If `uv` is not installed or cannot be used in this browser
    environment, do not waste time attempting privileged system changes.
    Create a correct `pyproject.toml` and `requirements.txt`, explain
    that `uv` could not be run in this environment, and use the
    available Python/pip workflow only if permitted.
6.  Pin broad compatible lower bounds rather than freezing arbitrary
    machine-specific versions. Do not use `pip install` commands inside
    application source code.
7.  Do not install unnecessary packages.

Suggested `pyproject.toml` shape (adjust only if required by the
installed uv version):

``` toml
[project]
name = "vj-assist-ai"
version = "0.1.0"
description = "Day 1 FastAPI foundation for the VJ Assist AI support ticket classifier"
requires-python = ">=3.10"
dependencies = [
    "fastapi>=0.110",
    "uvicorn[standard]>=0.27",
    "pandas>=2.0",
    "pydantic>=2.0",
    "httpx>=0.27",
]

[dependency-groups]
dev = ["pytest>=8.0"]
```

Keep `requirements.txt` aligned with the dependencies above, including
`httpx` and `pytest` so the test workflow is reproducible.

## 5. Dataset requirements

Create `data/tickets.csv` with **at least 25 distinct, realistic
records**. Prefer 30 records so there is a comfortable margin.

The header must contain exactly these columns in this order:

``` csv
ticket_id,customer_name,product,issue_text,priority,category,status,created_at
```

### Data quality rules

-   Use unique, stable IDs such as `TKT-1001` through `TKT-1030`.
-   Use plausible customer names and products, such as Client Portal,
    Billing Dashboard, Inventory Management, HRMS, CRM, Mobile App, API
    Gateway, and Cloud Deployment Console.
-   Write varied, specific software support issues. Include examples
    involving login failures, password reset, slow pages, failed
    exports, incorrect totals, broken integrations, API errors,
    deployment failures, permission problems, notification delays, and
    UI defects.
-   Use only these priority values: `low`, `medium`, `high`, `critical`.
-   Use consistent categories such as `authentication`, `performance`,
    `billing`, `integration`, `deployment`, `data`, `permissions`,
    `notifications`, and `ui`.
-   Use consistent statuses such as `open`, `in_progress`, `pending`,
    and `resolved`.
-   Use ISO 8601 timestamps, for example `2026-12-03T09:15:00`.
-   CSV fields containing commas or quotation marks must be quoted and
    escaped correctly.
-   Avoid personally sensitive information, real credentials, real
    customer data, or secrets. All names and issue descriptions must be
    fictional.
-   Ensure every row has all eight fields and no accidental blank IDs.
-   Make the data varied enough to support future classification
    exercises. Do not make every record high priority or open.

After creating the CSV, load it with pandas and validate: - The file
exists and is non-empty. - All required columns exist in the specified
order. - There are at least 25 rows. - `ticket_id` values are unique and
non-empty. - Required text fields are not null or blank. - Priority,
category, and status values belong to the documented sets.

If any check fails, correct the CSV before proceeding.

## 6. API implementation requirements

Implement `app/main.py` with a FastAPI application.

### Application metadata

-   Title: `VJ Assist AI API`
-   Description:
    `Support ticket access API for the VJ Assist AI project.`
-   Version: `0.1.0`

### Data loading and validation

-   Use `pandas.read_csv()` to load the dataset once when the app is
    initialized.
-   Build the path robustly from the source file location, for example:
    `Path(__file__).resolve().parent.parent / "data" / "tickets.csv"`.
-   Fail clearly during initialization if the file is missing, required
    columns are absent, IDs are duplicated, or the dataset is empty. A
    clear startup error is preferable to silently serving bad data.
-   Do not expose pandas-specific objects in API responses.
-   Convert pandas/NumPy scalar values to native Python values before
    returning JSON. Ensure `created_at` is a string in the response and
    no `NaN`, `NaT`, or NumPy scalar leaks into JSON.
-   Do not silently invent fallback records if the CSV cannot be read.

### Pydantic response models

Define a `SupportTicket` Pydantic model containing exactly the CSV
response fields:

-   `ticket_id: str`
-   `customer_name: str`
-   `product: str`
-   `issue_text: str`
-   `priority: str`
-   `category: str`
-   `status: str`
-   `created_at: str`

Define a small health response model as well, with fields equivalent to:

-   `status: str`
-   `message: str`
-   `total_tickets: int`

Use response models on the endpoints. With Pydantic v2, use current APIs
and avoid deprecated configuration patterns. If using `from_attributes`,
use it only where appropriate; a dictionary response is sufficient here.

### Required routes

#### `GET /health`

Return HTTP 200 and a JSON body containing:

-   `status`: `"success"`
-   `message`: a short message confirming the API is running
-   `total_tickets`: the number of records loaded from the CSV

#### `GET /tickets`

Return HTTP 200 and a JSON array containing every ticket in the dataset.

-   Each item must conform to `SupportTicket`.
-   Return all eight fields.
-   Do not return a pandas DataFrame or pandas Series directly.
-   Preserve the CSV data values.

#### `GET /tickets/{ticket_id}`

Return one ticket matching the supplied `ticket_id`.

-   Match IDs exactly and case-sensitively.
-   Return HTTP 200 and a `SupportTicket` response when found.
-   Return HTTP 404 with a clear detail message when not found, for
    example `Ticket 'TKT-9999' not found`.
-   Do not return `null`, an empty object, or HTTP 200 for an unknown
    ticket.

## 7. Test and execution design

Create `tests/test_api.py` using `pytest` and
`fastapi.testclient.TestClient`.

At minimum, test:

1.  `GET /health` returns 200, `status == "success"`, and a
    `total_tickets` value equal to the CSV row count.
2.  `GET /tickets` returns 200, a list with at least 25 entries, and
    each entry has exactly the expected eight response keys.
3.  A known ticket ID returns 200 and the correct record.
4.  An unknown ticket ID returns 404 and a useful detail message.
5.  All ticket IDs in the returned list are unique.
6.  Priority and status values are from the allowed sets.

Use a deterministic known ticket ID from the created CSV rather than
guessing an ID.

### Run-button verification

Because the workspace cannot host a web server, ensure the workspace's
**Run** action can execute a short verification flow. The preferred
design is:

-   Keep `app/main.py` import-safe: importing it creates the app and
    loads the data, but does not start a server or run tests.
-   Put test cases in `tests/test_api.py`.
-   Add a small runner file at the workspace's expected Run entry point
    if needed. It should import the app, create a `TestClient`, make
    calls to `/health`, `/tickets`, a known ticket, and an unknown
    ticket, and print status codes plus compact JSON results.
-   Alternatively, if the workspace explicitly runs `app/main.py` and no
    separate entry point can be configured, use a guarded
    `if __name__ == "__main__":` block in `app/main.py` to run the same
    TestClient smoke checks. Do not run these checks on import.
-   Do not duplicate endpoint implementation in the runner.
-   Do not print the entire dataset unnecessarily. Print total count,
    one representative ticket, and the expected 404 result.
-   Run pytest as an additional check if the workspace supports invoking
    it.

A successful verification must be based on actual execution output. If
the environment prevents execution, state what was created and exactly
which tests remain unverified.

## 8. README requirements

Create a concise `README.md` containing:

-   Project purpose and Day 1 scope.
-   Folder structure.
-   Technology stack.
-   Dependency installation using uv:
    -   `uv sync`
    -   `uv run pytest`
    -   For a normal local environment only:
        `uv run uvicorn app.main:app --reload`
-   Endpoint descriptions and example paths.
-   A clear note that the browser training workspace cannot start a web
    server, so its Day 1 verification uses `TestClient` instead.
-   A short Day 2 extension note (preprocessing and feature preparation
    can build on the CSV and API).

Do not claim that a live server has been launched in the restricted
workspace.

## 9. Code quality and maintainability

-   Use clear names, type hints, and short functions.
-   Add comments only where they explain a non-obvious decision.
-   Follow PEP 8.
-   Keep business logic simple and avoid overengineering.
-   Use `pathlib` for filesystem paths.
-   Keep API responses deterministic.
-   Handle missing files and invalid CSV structure with actionable
    errors.
-   Do not add secrets, `.env` files, external API keys, network calls,
    or services.
-   Do not add unrelated features or dependencies.
-   Do not modify files outside the project unless the workspace
    requires it.
-   Do not delete existing user work.

## 10. Acceptance checklist

Before declaring completion, verify every item below:

-   [ ] Correct project structure exists.
-   [ ] `data/tickets.csv` has at least 25 valid, realistic records.
-   [ ] CSV columns and order match the specification exactly.
-   [ ] `ticket_id` values are unique.
-   [ ] pandas loads the CSV at application initialization using a path
    relative to the source file.
-   [ ] FastAPI app metadata is correct.
-   [ ] Pydantic models validate health and ticket responses.
-   [ ] `GET /health` returns success and the correct ticket count.
-   [ ] `GET /tickets` returns all tickets as valid JSON.
-   [ ] `GET /tickets/{ticket_id}` returns a matching ticket.
-   [ ] Unknown ticket IDs return HTTP 404.
-   [ ] TestClient smoke tests execute in the browser workspace without
    starting a server.
-   [ ] pytest tests pass, if executable in the workspace.
-   [ ] `pyproject.toml` and `requirements.txt` are present and aligned.
-   [ ] uv was used if available; otherwise the limitation is
    documented.
-   [ ] README explains setup, tests, endpoints, and the
    browser-workspace constraint.
-   [ ] No external service, API key, database, or model is required.

## 11. Final response format

When the implementation is complete, report:

1.  **Created structure** --- show the final tree.
2.  **Dependencies** --- state whether uv was available and which
    install/sync command was used, or explain the limitation.
3.  **Dataset** --- report the actual number of records and columns.
4.  **API verification** --- list each endpoint, actual status code, and
    test result.
5.  **Automated tests** --- report the actual pytest result, or clearly
    state if pytest could not run.
6.  **Day 1 deliverables** --- identify the key files.
7.  **Day 2 readiness** --- briefly explain how the structure supports
    the next stage.

Be precise and honest. Distinguish files created from commands actually
executed and tests actually passed. Do not mark an item complete without
evidence.

------------------------------------------------------------------------

## Execution instruction

Start by inspecting the current workspace and its Run configuration.
Then create the project files and dataset, configure dependencies with
uv where possible, implement the FastAPI app and tests, execute the
supported verification workflow, fix any failures, and provide the final
evidence-based report. Do not stop after producing a plan.
