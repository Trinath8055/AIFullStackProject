import { Link, useNavigate } from "react-router-dom";
import {
  ArrowRight,
  ArrowUpRight,
  Boxes,
  Clock3,
  Inbox,
  MessageSquareText,
  RefreshCw,
  Server,
  Sparkles,
  Target,
} from "lucide-react";
import { Badge, StatusDot } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card, CardHeader } from "../components/ui/Card";
import { ErrorState } from "../components/ui/Feedback";
import { PageHeader } from "../components/ui/PageHeader";
import { useAppStatus } from "../context/AppStatusContext";
import { useConversations } from "../context/ConversationsContext";
import { useToast } from "../context/ToastContext";
import { useApiResource } from "../hooks/useApiResource";
import {
  getAnalysisSummary,
  getModelInfo,
  getReviewQueue,
  getSystemStatus,
} from "../lib/api";
import {
  formatDuration,
  formatNumber,
  formatPercent,
  formatRelativeTime,
  metricNumber,
  truncate,
} from "../lib/format";

const PROMPTS = [
  "Draft a reply for a duplicate charge complaint",
  "Summarize this week's billing issues",
  "How should I handle a low-confidence ticket?",
];

const STATUS_PRESENTATION = {
  ready: { label: "Ready", tone: "success" as const },
  ok: { label: "Operational", tone: "success" as const },
  not_configured: { label: "Not configured", tone: "warning" as const },
  misconfigured: { label: "Misconfigured", tone: "danger" as const },
  unavailable: { label: "Unavailable", tone: "danger" as const },
  uninitialized: { label: "Uninitialized", tone: "warning" as const },
  degraded: { label: "Degraded", tone: "warning" as const },
};

export function OverviewPage() {
  const navigate = useNavigate();
  const { pushToast } = useToast();
  const {
    apiReachable,
    llmConfig,
    refresh: refreshAppStatus,
  } = useAppStatus();
  const { conversations } = useConversations();

  const {
    data: status,
    loading: statusLoading,
    error: statusError,
    refresh: refreshStatus,
  } = useApiResource(getSystemStatus, []);
  const {
    data: model,
    loading: modelLoading,
    error: modelError,
    refresh: refreshModel,
  } = useApiResource(getModelInfo, []);
  const {
    data: analysis,
    error: analysisError,
    refresh: refreshAnalysis,
  } = useApiResource(getAnalysisSummary, []);
  const {
    data: queue,
    error: queueError,
    refresh: refreshQueue,
  } = useApiResource(getReviewQueue, []);

  const refreshAll = () => {
    refreshStatus();
    refreshModel();
    refreshAnalysis();
    refreshQueue();
    refreshAppStatus();
    pushToast({ title: "Dashboard refreshed", tone: "info" });
  };

  const ask = (prompt: string) => {
    navigate(`/chat?prompt=${encodeURIComponent(prompt)}`);
  };

  const pendingReviews = (queue ?? []).filter(
    (record) => record.status === "pending",
  );
  const accuracy =
    analysis?.overall_accuracy ??
    (model ? metricNumber(model.metrics_summary, "accuracy") : null);
  const macroF1 = model
    ? metricNumber(model.metrics_summary, "macro_f1")
    : null;
  const assistantConfigured = Boolean(llmConfig?.configured);
  const allFailed =
    Boolean(statusError) &&
    Boolean(modelError) &&
    Boolean(analysisError) &&
    Boolean(queueError);

  const assistantValue = !apiReachable
    ? "Offline"
    : assistantConfigured
      ? "Ready"
      : "Not configured";

  return (
    <div className="overview">
      <PageHeader
        eyebrow="Workspace overview"
        title="Support operations at a glance"
        description={`${new Date().toLocaleDateString(undefined, {
          weekday: "long",
          month: "long",
          day: "numeric",
        })} · Ticket intelligence, review health, and the secure assistant in one place.`}
        actions={
          <>
            <Button
              variant="secondary"
              icon={<RefreshCw size={15} />}
              onClick={refreshAll}
            >
              Refresh
            </Button>
            <Link to="/chat" className="btn btn--primary btn--md">
              <Sparkles size={15} aria-hidden="true" />
              Ask assistant
            </Link>
          </>
        }
      />

      {allFailed ? (
        <ErrorState
          title="The workspace could not reach the API"
          message={
            statusError?.message ??
            "Check that the FastAPI server is running, then retry."
          }
          onRetry={refreshAll}
        />
      ) : null}

      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-card__top">
            <span className="stat-card__label">AI assistant</span>
            <span
              className={`stat-card__icon${
                assistantConfigured ? " stat-card__icon--success" : ""
              }`}
              aria-hidden="true"
            >
              <Sparkles size={15} />
            </span>
          </div>
          <p className="stat-card__value stat-card__value--text">
            {assistantValue}
          </p>
          <p className="stat-card__foot">
            {assistantConfigured ? (
              <>
                <StatusDot tone="success" />
                {llmConfig?.model} · streaming on
              </>
            ) : (
              <>
                <StatusDot tone={apiReachable ? "warning" : "danger"} />
                {apiReachable
                  ? "Set VJ_LLM_API_KEY on the server"
                  : "API is unreachable"}
              </>
            )}
          </p>
        </div>

        <div className="stat-card">
          <div className="stat-card__top">
            <span className="stat-card__label">Classifier accuracy</span>
            <span
              className="stat-card__icon stat-card__icon--success"
              aria-hidden="true"
            >
              <Target size={15} />
            </span>
          </div>
          <p className="stat-card__value">
            {modelLoading && !analysis ? (
              <span className="skeleton" style={{ width: 82, height: 24 }} />
            ) : (
              formatPercent(accuracy)
            )}
          </p>
          <p className="stat-card__foot">
            {analysis
              ? `${formatNumber(analysis.total_validation_samples)} validation samples`
              : "Held-out validation accuracy"}
          </p>
        </div>

        <div className="stat-card">
          <div className="stat-card__top">
            <span className="stat-card__label">Pending reviews</span>
            <span
              className="stat-card__icon stat-card__icon--warning"
              aria-hidden="true"
            >
              <Inbox size={15} />
            </span>
          </div>
          <p className="stat-card__value">
            {queue ? formatNumber(pendingReviews.length) : "—"}
          </p>
          <p className="stat-card__foot">
            {queue
              ? `${formatNumber(queue.length)} tickets in the local queue`
              : "Review queue unavailable"}
          </p>
        </div>

        <div className="stat-card">
          <div className="stat-card__top">
            <span className="stat-card__label">API uptime</span>
            <span
              className="stat-card__icon stat-card__icon--neutral"
              aria-hidden="true"
            >
              <Clock3 size={15} />
            </span>
          </div>
          <p className="stat-card__value">
            {status ? formatDuration(status.application.uptime_seconds) : "—"}
          </p>
          <p className="stat-card__foot">
            {status
              ? `v${status.application.version} · ${status.application.environment}`
              : statusLoading
                ? "Checking service health…"
                : "Service status unavailable"}
          </p>
        </div>
      </div>

      <div className="overview-grid">
        <div className="stack">
          <section className="assistant-banner">
            <p className="assistant-banner__eyebrow">Secure AI workspace</p>
            <h2>Ask the support assistant</h2>
            <p>
              Reason over ticket context, draft customer replies, and summarize
              issues. The provider key stays on the server; conversations stay
              in this browser.
            </p>
            <div className="assistant-banner__prompts">
              {PROMPTS.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  className="prompt-chip"
                  onClick={() => ask(prompt)}
                >
                  {prompt}
                </button>
              ))}
            </div>
            <div className="assistant-banner__footer">
              <Link to="/chat" className="btn btn--primary btn--md">
                Open assistant
                <ArrowRight size={15} aria-hidden="true" />
              </Link>
              <span className="assistant-banner__meta">
                <StatusDot
                  tone={assistantConfigured ? "success" : "warning"}
                  pulse={assistantConfigured}
                />
                {assistantConfigured
                  ? `${llmConfig?.model} · OpenAI-compatible`
                  : "Awaiting server-side API key"}
              </span>
            </div>
          </section>

          <Card>
            <CardHeader
              icon={<Target size={15} />}
              title="Ticket classifier"
              description="Active TF-IDF + Logistic Regression model from the version registry."
              action={
                <Link to="/models" className="card-link">
                  View models
                  <ArrowUpRight size={13} />
                </Link>
              }
            />
            <div className="metric-inline">
              <div className="metric-inline__item">
                <p className="metric-inline__label">Accuracy</p>
                <p className="metric-inline__value">{formatPercent(accuracy)}</p>
                <p className="metric-inline__note">Held-out validation</p>
              </div>
              <div className="metric-inline__item">
                <p className="metric-inline__label">Macro F1</p>
                <p className="metric-inline__value">{formatPercent(macroF1)}</p>
                <p className="metric-inline__note">Across all support classes</p>
              </div>
            </div>
            <div className="definition-list" style={{ marginTop: 14 }}>
              <div className="definition-row">
                <dt>Active version</dt>
                <dd>
                  {model ? (
                    <span className="mono">{model.active_version_id}</span>
                  ) : (
                    "—"
                  )}
                </dd>
              </div>
              <div className="definition-row">
                <dt>Classes</dt>
                <dd>
                  {model ? (
                    <span className="tag-list">
                      {model.classes.map((label) => (
                        <span className="class-chip" key={label}>
                          {label}
                        </span>
                      ))}
                    </span>
                  ) : (
                    "—"
                  )}
                </dd>
              </div>
              <div className="definition-row">
                <dt>Dataset</dt>
                <dd className="mono" style={{ fontSize: 11 }}>
                  {model?.dataset_version ?? "—"}
                </dd>
              </div>
            </div>
          </Card>

          <Card>
            <CardHeader
              icon={<Inbox size={15} />}
              title="Review queue"
              description="Tickets below the confidence threshold that need a human decision."
              action={
                queue ? (
                  <Badge tone={pendingReviews.length ? "warning" : "success"}>
                    {pendingReviews.length
                      ? `${pendingReviews.length} pending`
                      : "Clear"}
                  </Badge>
                ) : null
              }
            />
            {pendingReviews.length === 0 ? (
              <p className="muted" style={{ fontSize: 12.5 }}>
                {queue
                  ? "No tickets are waiting for review."
                  : "The review queue is not available right now."}
              </p>
            ) : (
              <div>
                {pendingReviews.slice(0, 4).map((record) => (
                  <div className="review-row" key={record.ticket_id}>
                    <div className="review-row__main">
                      <p className="review-row__text">
                        {truncate(record.text, 96)}
                      </p>
                      <div className="review-row__meta">
                        <span className="mono">{record.ticket_id}</span>
                        <span className="history-row__dot" />
                        <span
                          className="review-row__confidence"
                          title="Model confidence"
                        >
                          {formatPercent(record.confidence)} confidence
                        </span>
                      </div>
                    </div>
                    <Badge tone="outline">{record.predicted_category}</Badge>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </div>

        <div className="stack">
          <Card>
            <CardHeader
              icon={<Server size={15} />}
              title="System health"
              action={
                <Link to="/system" className="card-link">
                  Details
                  <ArrowUpRight size={13} />
                </Link>
              }
            />
            <div className="health-list">
              <div className="health-row">
                <span className="health-row__icon" aria-hidden="true">
                  <MessageSquareText size={14} />
                </span>
                <div className="health-row__body">
                  <div className="health-row__head">
                    <span className="health-row__title">API</span>
                    <Badge
                      tone={
                        !apiReachable
                          ? "danger"
                          : (STATUS_PRESENTATION.ok.tone ?? "success")
                      }
                      dot
                    >
                      {apiReachable ? "Operational" : "Unreachable"}
                    </Badge>
                  </div>
                  <p className="health-row__detail">
                    {status
                      ? `FastAPI · v${status.application.version}`
                      : "No response from /system/status"}
                  </p>
                </div>
              </div>

              <div className="health-row">
                <span className="health-row__icon" aria-hidden="true">
                  <Sparkles size={14} />
                </span>
                <div className="health-row__body">
                  <div className="health-row__head">
                    <span className="health-row__title">Assistant</span>
                    <Badge
                      tone={
                        status
                          ? STATUS_PRESENTATION[status.llm.status].tone
                          : "neutral"
                      }
                      dot
                    >
                      {status
                        ? STATUS_PRESENTATION[status.llm.status].label
                        : "Unknown"}
                    </Badge>
                  </div>
                  <p className="health-row__detail">
                    {status?.llm.model ?? llmConfig?.model ?? "No model"}
                    {status?.llm.detail ? ` · ${status.llm.detail}` : ""}
                  </p>
                </div>
              </div>

              <div className="health-row">
                <span className="health-row__icon" aria-hidden="true">
                  <Boxes size={14} />
                </span>
                <div className="health-row__body">
                  <div className="health-row__head">
                    <span className="health-row__title">Classifier</span>
                    <Badge
                      tone={
                        status
                          ? STATUS_PRESENTATION[status.classifier.status].tone
                          : "neutral"
                      }
                      dot
                    >
                      {status
                        ? STATUS_PRESENTATION[status.classifier.status].label
                        : "Unknown"}
                    </Badge>
                  </div>
                  <p className="health-row__detail">
                    {status?.classifier.active_version_id ??
                      "No active version registered"}
                  </p>
                </div>
              </div>

              <div className="health-row">
                <span className="health-row__icon" aria-hidden="true">
                  <Inbox size={14} />
                </span>
                <div className="health-row__body">
                  <div className="health-row__head">
                    <span className="health-row__title">Review queue</span>
                    <Badge
                      tone={
                        status
                          ? STATUS_PRESENTATION[status.review_queue.status].tone
                          : "neutral"
                      }
                      dot
                    >
                      {status
                        ? STATUS_PRESENTATION[status.review_queue.status].label
                        : "Unknown"}
                    </Badge>
                  </div>
                  <p className="health-row__detail">
                    {status
                      ? `${status.review_queue.pending_count ?? 0} pending of ${
                          status.review_queue.total_count ?? 0
                        }`
                      : "Queue status unavailable"}
                  </p>
                </div>
              </div>
            </div>
            {status ? (
              <p
                className="muted"
                style={{ fontSize: 10.5, marginTop: 12 }}
              >
                Checked {formatRelativeTime(status.checked_at)}
              </p>
            ) : null}
          </Card>

          <Card>
            <CardHeader
              icon={<MessageSquareText size={15} />}
              title="Recent conversations"
              action={
                <Link to="/history" className="card-link">
                  History
                  <ArrowUpRight size={13} />
                </Link>
              }
            />
            {conversations.length === 0 ? (
              <div>
                <p className="muted" style={{ fontSize: 12.5 }}>
                  Conversations you start appear here. Nothing leaves this
                  browser except the messages you send to the assistant.
                </p>
                <Link
                  to="/chat"
                  className="btn btn--secondary btn--sm"
                  style={{ marginTop: 12 }}
                >
                  Start a conversation
                </Link>
              </div>
            ) : (
              <div className="recent-list">
                {conversations.slice(0, 3).map((conversation) => {
                  const last = conversation.messages.at(-1);
                  return (
                    <Link
                      key={conversation.id}
                      to={`/chat/${conversation.id}`}
                      className="recent-row"
                    >
                      <span className="recent-row__icon" aria-hidden="true">
                        <MessageSquareText size={14} />
                      </span>
                      <span className="recent-row__body">
                        <span className="recent-row__title">
                          {conversation.title}
                        </span>
                        <span className="recent-row__snippet">
                          {last
                            ? truncate(last.content || "Empty response", 80)
                            : "No messages yet"}
                        </span>
                        <span className="recent-row__meta">
                          {conversation.messages.length} messages ·{" "}
                          {formatRelativeTime(conversation.updatedAt)}
                        </span>
                      </span>
                    </Link>
                  );
                })}
              </div>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
}
