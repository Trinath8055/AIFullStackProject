# Day 8 completion report — secure LLM chat and premium React workspace

**Date:** 11 December 2026  
**Version:** 0.8.0  
**Scope:** One existing FastAPI project, extended in place. No Day 1–7 route,
test, artifact, or storage contract was replaced.

## 1. Outcome

Day 8 adds a secure, server-side AI assistant and a complete React workspace on
top of the existing support-ticket platform:

- OpenAI-compatible LLM gateway with no browser-side credentials.
- Synchronous `POST /chat` and incremental SSE `POST /chat/stream`.
- Bounded conversation validation, retries with exponential backoff, timeouts,
  structured error mapping, and disconnect cleanup.
- Consolidated health/configuration endpoints at `/system/status` and
  `/system/config`.
- New React 18 + TypeScript + Vite console with Overview, Assistant, History,
  Models, System, and Settings pages.
- Production build served by FastAPI at `/app/` with SPA deep-link fallback.
- 39 new backend tests and 9 frontend tests, all mocked; no real provider call
  is made by the suite.

No fake assistant output exists in the product. Because no real
`VJ_LLM_API_KEY` is available in this workspace, live-provider behavior is
documented and mocked rather than claimed.

## 2. Files changed

### Added — backend

| File | Purpose |
| --- | --- |
| `app/services/llm_service.py` | Reusable OpenAI-compatible `/chat/completions` client: config resolution, auth header, timeouts, retries/backoff, status mapping, SSE parsing, safe logging, resource cleanup. |
| `app/schemas/chat.py` | Validated chat request/history, response, usage, non-secret config, system-status models and limits. |
| `app/routes/chat.py` | `POST /chat`, `POST /chat/stream`, `GET /chat/config`, SSE framing, disconnect checks, request IDs, safe error responses. |
| `app/routes/system.py` | `GET /system/status`, `GET /system/config`. |
| `app/version.py` | Single `APP_VERSION = "0.8.0"` source. |
| `tests/test_day8_llm_service.py` | 15 mocked service/retry/stream tests. |
| `tests/test_day8_chat_api.py` | 24 endpoint, validation, SSE, CORS, secrecy, and status tests. |
| `.env.example` | Safe template for every `VJ_*` setting; contains no secret. |
| `docs/day-8-api.md` | Endpoint, SSE protocol, retry, and error-code reference. |
| `docs/day-8-setup.md` | Provider setup, chat/streaming, frontend, testing, and troubleshooting guide. |
| `docs/day-8-completion-report.md` | This report. |

### Added — frontend (`frontend/`)

| Area | Files |
| --- | --- |
| App/scaffolding | `package.json`, `package-lock.json`, `tsconfig.json`, `vite.config.ts`, `index.html`, `src/main.tsx`, `src/App.tsx`, `src/vite-env.d.ts` |
| Design system | `src/styles/tokens.css`, `base.css`, `layout.css`, `pages.css`, `index.css` |
| Shell | `components/layout/AppShell.tsx`, `Sidebar.tsx`, `Topbar.tsx`, `components/ErrorBoundary.tsx` |
| Chat | `pages/ChatPage.tsx`, `components/chat/ChatMessage.tsx`, `ChatComposer.tsx`, `MarkdownMessage.tsx` |
| Pages | `pages/OverviewPage.tsx`, `HistoryPage.tsx`, `ModelsPage.tsx`, `SystemPage.tsx`, `SettingsPage.tsx`, `NotFoundPage.tsx` |
| UI primitives | `components/ui/Button.tsx`, `Badge.tsx`, `Card.tsx`, `Toggle.tsx`, `Feedback.tsx`, `ConfirmDialog.tsx`, `PageHeader.tsx` |
| State/data | `context/AppStatusContext.tsx`, `ConversationsContext.tsx`, `PreferencesContext.tsx`, `ToastContext.tsx`, `hooks/useApiResource.ts`, `lib/api.ts`, `lib/sse.ts`, `lib/storage.ts`, `lib/format.ts`, `types/api.ts` |
| Tests | `src/test/setup.ts`, `sse.test.ts`, `storage.test.ts` |

### Modified

| File | Change |
| --- | --- |
| `app/main.py` | CORS, chat/system routers, global `LLMError` handler, version 0.8.0, `/app` static mount with SPA fallback and safe 404s for missing assets, root redirect. |
| `config.py` | Non-secret LLM defaults, environment overrides, validation, CORS origins; API key deliberately excluded from settings. |
| `config.json` | Non-secret LLM/model/retry/CORS defaults. |
| `app/services/model_metadata.py` | Imports the shared `APP_VERSION`. |
| `artifacts/model_metadata.json` | Regenerated application version 0.8.0 by the existing metadata sync. |
| `tests/test_day7_api.py` | Day 7 version assertion updated from 0.7.0 to 0.8.0 (behavior otherwise unchanged). |
| `README.md` | Day 8 overview, structure, setup, endpoints, configuration, chat/streaming contracts, retry/error policy, UI description, test evidence, limitations, and final Day 8 summary. |

## 3. Backend summary

### Endpoints added

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/chat` | Complete assistant reply from validated history. |
| `POST` | `/chat/stream` | SSE stream: `meta`, `delta`, `done`, terminal `error`. |
| `GET` | `/chat/config` | Non-secret provider, model, limits, retry policy. |
| `GET` | `/system/status` | API, LLM, classifier, and review-queue health. |
| `GET` | `/system/config` | Non-secret runtime limits and thresholds. |
| `GET` | `/app/` | Built React workspace when `frontend/dist/` exists. |

### Validation

- 1–40 messages; only `user` and `assistant` roles.
- Final message must be `user`.
- 1–8,000 characters per message, 32,000 characters per request.
- Optional `conversation_id` restricted to safe characters for logs.
- The server always prepends its own system prompt; clients cannot override it.

### Reliability

- Retries only `408`, `429`, `500`, `502`, `503`, `504`, `529`, transport
  errors, and timeouts.
- Exponential backoff with configurable base/cap; `Retry-After` honored up to
  60 seconds.
- No retry for `400`, `401`, `403`, `404`, `409`, `413`, `422`, configuration
  errors, or malformed provider payloads.
- Provider handshake precedes stream opening, so pre-stream failures return
  normal HTTP status codes.
- Upstream `httpx` client/response are closed in `finally`; disconnects are
  checked before the first event and between chunks.
- Stable error codes: `llm_not_configured`, `llm_configuration_error`,
  `llm_authentication_failed`, `llm_rate_limited`, `llm_timeout`,
  `llm_network_error`, `llm_provider_error`, `llm_invalid_request`,
  `llm_malformed_response`, `llm_empty_response`, `llm_stream_interrupted`.

## 4. Frontend and UI summary

The frontend is a new workspace, not a replacement of any backend feature. It
uses React Router, a shared custom CSS token system, Inter Variable,
lucide-react icons, react-markdown/remark-gfm, and browser-local persistence.

### Pages

- **Overview** — assistant readiness, classifier accuracy, pending reviews, API
  uptime, system health, review preview, recent conversations, prompt shortcuts.
- **Assistant** — markdown chat bubbles, streaming and complete modes,
  auto-resize composer, Enter/Ctrl+Enter policy, stop, retry after failure,
  regenerate, copy, clear conversation, scroll-to-latest, mobile layout,
  missing-key warning.
- **History** — title/message search, reopen, delete one, clear all.
- **Models** — active classifier, metrics, thresholds, label set, version
  registry table, artifact status.
- **System** — service cards, runtime configuration, security posture, API
  surface, 30-second refresh.
- **Settings** — read-only provider configuration, chat preferences, JSON
  export, local history controls, data notices.

### Design system

- Navy sidebar `#0b1220`, light canvas `#f6f7fb`, indigo `#4f46e5`.
- Restrained borders, subtle shadows, no gradients, compact 23px page titles.
- Shared buttons, icon buttons, cards, badges, toggles, notices, empty/error
  states, skeletons, confirm dialogs, and toasts.
- Responsive at 1080/900/640/560px; sidebar becomes a drawer, actions wrap, and
  chat keeps a usable composer on narrow screens.
- Keyboard focus, ARIA labels, live-region toasts, and a top-level error
  boundary.

## 5. Security

- Provider key is read only from `VJ_LLM_API_KEY` by the API process.
- The key is not in `Settings`, `config.json`, frontend code, browser storage,
  API responses, or logs.
- `/chat/config` exposes only the provider hostname, never full URLs with
  credentials or query strings.
- Client system messages are rejected; prompt injection cannot replace the
  server-owned system prompt through the request schema.
- CORS is restricted to configured origins; credentials are not allowed.
- Error messages are safe and stable; prompts/completions are not logged.
- `.env.example` contains names and placeholder values only.
- Tests assert that credentials do not appear in responses.

## 6. Tests and results

### Backend

```text
.\.venv\Scripts\python.exe -m pytest -q
305 passed, 1 warning in 11.79s
```

- 266 pre-existing tests remain passing (225 Day 1–6 + 41 Day 7).
- 39 new Day 8 tests: 15 service + 24 API.
- The only warning is the upstream Starlette/httpx `TestClient` deprecation.

Day 8 coverage includes authenticated provider requests, retry counts and
delays, no-retry cases, `Retry-After`, timeouts, transport failures, malformed
and empty responses, missing keys, pre-token stream retries, stream auth
failures, SSE event order/framing, disconnect cleanup, request validation
bounds, CORS preflight, request IDs, `/chat/config`, `/system/status`
non-disclosure, and safe structured errors.

### Frontend

```text
npm test
9 passed (2 files)
```

- `sse.test.ts` — split chunks, CRLF, comments, multi-line data, flush, default
  event name.
- `storage.test.ts` — conversation round-trip, interrupted stream recovery,
  corrupt JSON handling, malformed record filtering, preference defaults.

### Build and smoke checks

```text
npm run build
tsc --noEmit && vite build  → success
```

Live verification used a temporary local OpenAI-compatible mock provider (no
vendor call, no real key) plus a normal no-key run:

- `POST /chat` → `200` with assistant content, model, finish reason, usage, and
  request ID.
- `POST /chat/stream` → `200 text/event-stream` with ordered `meta`, 14
  incremental `delta` events, and terminal `done` carrying the assembled reply.
- `GET /app/`, `/app/chat`, `/app/history`, `/app/models`, `/app/system`, and
  `/app/settings` → `200` and rendered the expected headings.
- A message was typed and submitted through the real React UI; the mock reply
  rendered in the transcript.
- Browser console errors, uncaught exceptions, and failed requests: **none**.
- 390 × 844 mobile emulation showed no horizontal overflow or clipped actions.
- Without a key: `/chat/config` reports `configured: false`, `/system/status`
  reports `degraded` with LLM `not_configured`, and chat returns the structured
  `503 llm_not_configured` response.
- Production assets and Inter fonts load successfully.
- Day 1–7 live check: `/health`, `/tickets`, `/tickets/TKT-1001`,
  `/tickets/preview`, `/t/preview`, `/predict`, `/predict/logistic`,
  `/predict-batch`, `/review-queue`, `/model-info`, `/models/versions`,
  `/analysis/summary`, `/dashboard`, `/docs`, `/openapi.json`, and
  `/system/config` all returned `200`.

The temporary mock provider is not part of the repository or submission ZIP,
and verification-created review-queue records were reverted afterward.

## 7. How to run

```powershell
# API dependencies already installed in .venv
$env:VJ_LLM_API_KEY = "your-provider-key"   # omit to inspect graceful degradation
uv run uvicorn app.main:app --reload

# In another terminal: frontend dev server
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173> for development. For the production build served
by FastAPI:

```powershell
cd frontend
npm run build
cd ..
uv run uvicorn app.main:app
```

Open <http://127.0.0.1:8000/app/>. Without a build, `/` redirects to `/docs`.

Tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
cd frontend
npm test
npm run typecheck
```

Environment reference: `.env.example`. Provider examples and troubleshooting:
`docs/day-8-setup.md`. Endpoint contracts: `docs/day-8-api.md`.

## 8. Days 1–7 preserved

- All 266 pre-existing backend tests still pass unchanged, except the Day 7
  version assertion deliberately updated to 0.8.0.
- Existing routes (`/health`, `/tickets`, preprocessing, `/predict`,
  `/predict/logistic`, review queue, feedback, analysis, dashboard, batch,
  `/retrain`, model info, registry) remain registered and functional.
- Day 7 configuration, logging, batch inference, retraining, metadata, and
  review behavior are untouched.
- Existing artifacts and JSON persistence formats are retained; the only
  metadata change is the application version string.
- The new frontend is additive and served under `/app`; API paths and docs are
  unchanged.

## 9. Known limitations

1. No user authentication or per-user authorization; intended for local or
   trusted internal use.
2. Conversations and preferences live in `localStorage`; they do not sync
   across devices and are lost when browser storage is cleared.
3. Chat history is not persisted server-side and is not used for retraining.
4. No server-side rate limiting or abuse protection on the chat routes.
5. Provider cost, quota, latency, and model quality depend on the external
   service; only integration behavior is tested.
6. Live provider behavior is unverified in this workspace because no real key
   exists. Tests mock all provider calls.
7. SSE is one-way; there is no tool calling, file upload, or retrieval layer.
8. Model retraining/activation and review actions remain API-only by design;
   the console is read-only for model operations.
9. Streaming through some reverse proxies may require buffering disabled; the
   app sends `X-Accel-Buffering: no`, but deployment configuration is outside
   this project.
