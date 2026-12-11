import { useCallback, useEffect } from "react";
import {
  Activity,
  BookOpen,
  Boxes,
  Database,
  Inbox,
  RefreshCw,
  Server,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { Badge, StatusDot } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card, CardHeader } from "../components/ui/Card";
import { ErrorState, InlineNotice } from "../components/ui/Feedback";
import { PageHeader } from "../components/ui/PageHeader";
import { useApiResource } from "../hooks/useApiResource";
import {
  getHealth,
  getSystemConfig,
  getSystemStatus,
} from "../lib/api";
import {
  formatDateTime,
  formatDuration,
  formatNumber,
  formatPercent,
  formatRelativeTime,
} from "../lib/format";
import type { SystemStatus } from "../types/api";

const STATUS_TONES = {
  ok: "success",
  degraded: "warning",
  ready: "success",
  not_configured: "warning",
  misconfigured: "danger",
  unavailable: "danger",
  uninitialized: "warning",
} as const;

const ENDPOINTS = [
  { method: "GET", path: "/health", description: "Liveness and ticket count" },
  { method: "POST", path: "/chat", description: "Complete assistant reply" },
  {
    method: "POST",
    path: "/chat/stream",
    description: "SSE token stream",
  },
  { method: "GET", path: "/chat/config", description: "Non-secret LLM config" },
  { method: "GET", path: "/system/status", description: "Consolidated health" },
  { method: "GET", path: "/system/config", description: "Runtime limits" },
  { method: "GET", path: "/model-info", description: "Active classifier details" },
  { method: "GET", path: "/models/versions", description: "Version registry" },
  { method: "POST", path: "/predict", description: "Single-ticket prediction" },
  { method: "POST", path: "/predict-batch", description: "Bounded batch inference" },
  { method: "GET", path: "/review-queue", description: "Human review records" },
  { method: "GET", path: "/analysis/summary", description: "Validation analysis" },
] as const;

function toneFor(value: keyof typeof STATUS_TONES) {
  return STATUS_TONES[value];
}

function healthLabel(status: SystemStatus | null): string {
  if (!status) {
    return "Unknown";
  }
  return status.status === "ok" ? "All systems normal" : "Degraded";
}

export function SystemPage() {
  const {
    data: status,
    loading: statusLoading,
    error: statusError,
    refresh: refreshStatus,
  } = useApiResource(getSystemStatus, []);
  const {
    data: config,
    error: configError,
    refresh: refreshConfig,
  } = useApiResource(getSystemConfig, []);
  const {
    data: health,
    error: healthError,
    refresh: refreshHealth,
  } = useApiResource(getHealth, []);

  const refreshAll = useCallback(() => {
    refreshStatus();
    refreshConfig();
    refreshHealth();
  }, [refreshStatus, refreshConfig, refreshHealth]);

  useEffect(() => {
    const interval = window.setInterval(refreshAll, 30000);
    return () => window.clearInterval(interval);
  }, [refreshAll]);

  const llm = status?.llm;
  const classifier = status?.classifier;
  const queue = status?.review_queue;
  const apiHealthy = !healthError && health?.status === "ok";

  return (
    <div className="system-page">
      <PageHeader
        eyebrow="Operations"
        title="System health"
        description="Live status for the API, the AI gateway, the classifier registry, and the human review queue. Refreshes every 30 seconds."
        actions={
          <>
            <Button
              variant="secondary"
              icon={<RefreshCw size={15} />}
              onClick={refreshAll}
            >
              Refresh now
            </Button>
            <a
              className="btn btn--secondary btn--md"
              href="/docs"
              target="_blank"
              rel="noreferrer"
            >
              <BookOpen size={15} aria-hidden="true" />
              API docs
            </a>
          </>
        }
      />

      {statusError && healthError ? (
        <ErrorState
          title="System status is unavailable"
          message={
            statusError.message ??
            "The API did not answer. Confirm the FastAPI process is running."
          }
          onRetry={refreshAll}
        />
      ) : null}

      {llm?.status === "not_configured" ? (
        <InlineNotice
          tone="warning"
          title="The AI assistant is not configured"
          description="All other features stay available. Set VJ_LLM_API_KEY on the server to enable chat and streaming."
        />
      ) : null}

      <div className="service-grid">
        <div className="service-card">
          <div className="service-card__head">
            <span className="service-card__icon" aria-hidden="true">
              <Server size={15} />
            </span>
            <Badge tone={apiHealthy ? "success" : "danger"} dot>
              {apiHealthy ? "Operational" : healthError ? "Unreachable" : "Failing"}
            </Badge>
          </div>
          <p className="service-card__title">FastAPI service</p>
          <p className="service-card__detail">
            {health
              ? `${health.message} · ${formatNumber(health.total_tickets)} tickets loaded`
              : healthError?.message ?? "Waiting for /health"}
          </p>
          <p className="service-card__meta">GET /health</p>
        </div>

        <div className="service-card">
          <div className="service-card__head">
            <span className="service-card__icon" aria-hidden="true">
              <Sparkles size={15} />
            </span>
            <Badge tone={llm ? toneFor(llm.status) : "neutral"} dot>
              {llm
                ? llm.status === "ready"
                  ? "Ready"
                  : llm.status === "not_configured"
                    ? "Not configured"
                    : "Misconfigured"
                : "Unknown"}
            </Badge>
          </div>
          <p className="service-card__title">AI gateway</p>
          <p className="service-card__detail">
            {llm?.status === "ready"
              ? `${llm.model} via ${llm.provider_host} · streaming enabled`
              : llm?.detail ??
                "Server-side key, retries, and streaming are reported here."}
          </p>
          <p className="service-card__meta">POST /chat · /chat/stream</p>
        </div>

        <div className="service-card">
          <div className="service-card__head">
            <span className="service-card__icon" aria-hidden="true">
              <Boxes size={15} />
            </span>
            <Badge
              tone={classifier ? toneFor(classifier.status) : "neutral"}
              dot
            >
              {classifier
                ? classifier.status === "ready"
                  ? "Ready"
                  : classifier.status === "uninitialized"
                    ? "Uninitialized"
                    : "Unavailable"
                : "Unknown"}
            </Badge>
          </div>
          <p className="service-card__title">Ticket classifier</p>
          <p className="service-card__detail">
            {classifier?.active_version_id
              ? `${classifier.active_version_id} · ${
                  classifier.architecture ?? "classifier"
                }`
              : classifier?.detail ?? "No active model version."}
            {classifier?.artifact_exists === false
              ? " · artifact missing"
              : ""}
          </p>
          <p className="service-card__meta">POST /predict</p>
        </div>

        <div className="service-card">
          <div className="service-card__head">
            <span className="service-card__icon" aria-hidden="true">
              <Inbox size={15} />
            </span>
            <Badge tone={queue ? toneFor(queue.status) : "neutral"} dot>
              {queue ? (queue.status === "ready" ? "Ready" : "Unavailable") : "Unknown"}
            </Badge>
          </div>
          <p className="service-card__title">Review queue</p>
          <p className="service-card__detail">
            {queue?.status === "ready"
              ? `${formatNumber(queue.pending_count ?? 0)} pending of ${formatNumber(
                  queue.total_count ?? 0,
                )} total records`
              : queue?.detail ?? "Queue metrics unavailable."}
          </p>
          <p className="service-card__meta">GET /review-queue</p>
        </div>
      </div>

      <div className="system-grid">
        <Card>
          <CardHeader
            icon={<Database size={15} />}
            title="Runtime configuration"
            description="Validated, non-secret settings loaded by the API process."
            action={
              status ? (
                <span className="status-pill">
                  <StatusDot
                    tone={status.status === "ok" ? "success" : "warning"}
                  />
                  {healthLabel(status)}
                </span>
              ) : null
            }
          />
          {configError ? (
            <ErrorState
              title="Configuration unavailable"
              message={configError.message}
              onRetry={refreshConfig}
            />
          ) : (
            <div className="definition-list">
              <div className="definition-row">
                <dt>Application version</dt>
                <dd>
                  <span className="mono">
                    {config?.application_version ??
                      status?.application.version ??
                      "—"}
                  </span>
                </dd>
              </div>
              <div className="definition-row">
                <dt>Uptime</dt>
                <dd>
                  {status
                    ? formatDuration(status.application.uptime_seconds)
                    : "—"}
                </dd>
              </div>
              <div className="definition-row">
                <dt>Config source</dt>
                <dd>{config?.config_source ?? "—"}</dd>
              </div>
              <div className="definition-row">
                <dt>Review threshold</dt>
                <dd>
                  {config ? formatPercent(config.review_threshold) : "—"}
                </dd>
              </div>
              <div className="definition-row">
                <dt>Queue threshold</dt>
                <dd>
                  {config ? formatPercent(config.queue_threshold) : "—"}
                </dd>
              </div>
              <div className="definition-row">
                <dt>Maximum batch size</dt>
                <dd>
                  {config ? formatNumber(config.max_batch_size) : "—"}
                </dd>
              </div>
              <div className="definition-row">
                <dt>Log level</dt>
                <dd>{config?.log_level ?? "—"}</dd>
              </div>
              <div className="definition-row">
                <dt>CORS origins</dt>
                <dd>
                  {config ? formatNumber(config.cors_origin_count) : "—"}
                </dd>
              </div>
            </div>
          )}
          {status ? (
            <p className="muted" style={{ fontSize: 10.5, marginTop: 12 }}>
              Last checked {formatRelativeTime(status.checked_at)} ·{" "}
              {formatDateTime(status.checked_at)}
            </p>
          ) : statusLoading ? (
            <p className="muted" style={{ fontSize: 10.5, marginTop: 12 }}>
              Checking status…
            </p>
          ) : null}
        </Card>

        <div className="stack">
          <Card>
            <CardHeader
              icon={<ShieldCheck size={15} />}
              title="Security posture"
              description="How the Day 8 integration protects provider credentials."
            />
            <div className="about-list">
              <div className="about-item">
                <ShieldCheck size={14} />
                <span>
                  Provider keys live only in the server environment as{" "}
                  <span className="code-inline">VJ_LLM_API_KEY</span>; they are
                  never returned by an endpoint or written to logs.
                </span>
              </div>
              <div className="about-item">
                <ShieldCheck size={14} />
                <span>
                  CORS is restricted to the configured UI origins, and API
                  credentials are never exposed to browser code.
                </span>
              </div>
              <div className="about-item">
                <ShieldCheck size={14} />
                <span>
                  Retries apply only to rate limits, timeouts, and provider 5xx
                  responses; authentication failures are returned immediately.
                </span>
              </div>
              <div className="about-item">
                <ShieldCheck size={14} />
                <span>
                  Prompts and completions are not logged. Streaming responses
                  are always closed when the client disconnects.
                </span>
              </div>
            </div>
          </Card>

          <Card>
            <CardHeader
              icon={<Activity size={15} />}
              title="Assistant detail"
              description="Gateway state from /system/status."
            />
            <div className="definition-list">
              <div className="definition-row">
                <dt>Status</dt>
                <dd>
                  <Badge tone={llm ? toneFor(llm.status) : "neutral"} dot>
                    {llm?.status ?? "unknown"}
                  </Badge>
                </dd>
              </div>
              <div className="definition-row">
                <dt>Model</dt>
                <dd className="mono">{llm?.model ?? "—"}</dd>
              </div>
              <div className="definition-row">
                <dt>Provider host</dt>
                <dd className="mono">{llm?.provider_host ?? "—"}</dd>
              </div>
              <div className="definition-row">
                <dt>Streaming</dt>
                <dd>{llm?.streaming ? "Enabled" : "Disabled"}</dd>
              </div>
            </div>
            {healthError ? (
              <p className="muted" style={{ fontSize: 10.5, marginTop: 10 }}>
                Health endpoint unavailable: {healthError.message}
              </p>
            ) : null}
          </Card>
        </div>
      </div>

      <Card>
        <CardHeader
          icon={<Server size={15} />}
          title="API surface"
          description="Core endpoints used by this console and available for integrations."
          action={
            <a
              className="card-link"
              href="/docs"
              target="_blank"
              rel="noreferrer"
            >
              OpenAPI explorer
            </a>
          }
        />
        <div className="endpoint-list">
          {ENDPOINTS.map((endpoint) => (
            <div className="endpoint-row" key={`${endpoint.method}-${endpoint.path}`}>
              <span
                className={`method method--${endpoint.method.toLowerCase()}`}
              >
                {endpoint.method}
              </span>
              <span className="endpoint-path">{endpoint.path}</span>
              <span className="endpoint-desc">{endpoint.description}</span>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
