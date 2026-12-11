import { Link } from "react-router-dom";
import {
  BookOpen,
  Boxes,
  Database,
  GitBranch,
  RefreshCw,
  Target,
} from "lucide-react";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card, CardHeader } from "../components/ui/Card";
import { ErrorState, InlineNotice, Skeleton } from "../components/ui/Feedback";
import { PageHeader } from "../components/ui/PageHeader";
import { useApiResource } from "../hooks/useApiResource";
import { getModelInfo, getModelVersions } from "../lib/api";
import {
  formatDateTime,
  formatNumber,
  formatPercent,
  metricNumber,
} from "../lib/format";

export function ModelsPage() {
  const {
    data: model,
    loading: modelLoading,
    error: modelError,
    refresh: refreshModel,
  } = useApiResource(getModelInfo, []);
  const {
    data: versions,
    loading: versionsLoading,
    error: versionsError,
    refresh: refreshVersions,
  } = useApiResource(getModelVersions, []);

  const refresh = () => {
    refreshModel();
    refreshVersions();
  };

  const versionList = versions ? [...versions.versions].reverse() : [];
  const accuracy = model
    ? metricNumber(model.metrics_summary, "accuracy")
    : null;
  const macroF1 = model
    ? metricNumber(model.metrics_summary, "macro_f1")
    : null;
  const testSamples = model
    ? metricNumber(model.metrics_summary, "test_samples")
    : null;

  return (
    <div className="models-page">
      <PageHeader
        eyebrow="Model registry"
        title="Classifier models"
        description="The active ticket classifier, its evaluation metrics, and every immutable version in the local registry."
        actions={
          <>
            <Button
              variant="secondary"
              icon={<RefreshCw size={15} />}
              onClick={refresh}
            >
              Refresh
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

      {modelError ? (
        <ErrorState
          title="Model information is unavailable"
          message={modelError.message}
          onRetry={refresh}
        />
      ) : null}

      <Card>
        {modelLoading && !model ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <Skeleton width="220px" height={20} />
            <Skeleton width="100%" height={44} />
            <Skeleton width="60%" height={14} />
          </div>
        ) : model ? (
          <>
            <div className="model-hero">
              <div className="model-identity">
                <span className="model-identity__icon" aria-hidden="true">
                  <Boxes size={21} />
                </span>
                <div>
                  <h2>Support ticket classifier</h2>
                  <div className="model-identity__meta">
                    <Badge tone="brand">{model.architecture}</Badge>
                    <Badge
                      tone={model.artifact_exists ? "success" : "danger"}
                      dot
                    >
                      {model.artifact_exists
                        ? "Artifact ready"
                        : "Artifact missing"}
                    </Badge>
                    <Badge tone="outline">
                      v{model.application_version}
                    </Badge>
                  </div>
                  <p className="model-identity__path">
                    {model.artifact_path} · updated{" "}
                    {formatDateTime(model.updated_at)}
                  </p>
                </div>
              </div>
              <div style={{ textAlign: "right" }}>
                <p className="eyebrow">Active version</p>
                <p
                  className="mono"
                  style={{
                    fontSize: 13,
                    fontWeight: 600,
                    color: "var(--text)",
                    marginTop: 4,
                  }}
                >
                  {model.active_version_id}
                </p>
                <p
                  className="muted"
                  style={{ fontSize: 11, marginTop: 3 }}
                >
                  {formatNumber(model.total_registered_versions)} registered
                  versions
                </p>
              </div>
            </div>

            <div className="metrics-grid" style={{ marginTop: 20 }}>
              <div className="metric-tile">
                <p className="metric-tile__label">Accuracy</p>
                <p className="metric-tile__value">
                  {formatPercent(accuracy)}
                </p>
                <p className="metric-tile__note">Held-out validation set</p>
              </div>
              <div className="metric-tile">
                <p className="metric-tile__label">Macro F1</p>
                <p className="metric-tile__value">{formatPercent(macroF1)}</p>
                <p className="metric-tile__note">
                  Balanced across support classes
                </p>
              </div>
              <div className="metric-tile">
                <p className="metric-tile__label">Test samples</p>
                <p className="metric-tile__value">
                  {testSamples !== null
                    ? formatNumber(testSamples)
                    : "—"}
                </p>
                <p className="metric-tile__note">Evaluation examples</p>
              </div>
              <div className="metric-tile">
                <p className="metric-tile__label">Support classes</p>
                <p className="metric-tile__value">
                  {formatNumber(model.classes.length)}
                </p>
                <p className="metric-tile__note">
                  Queue threshold {formatPercent(model.queue_threshold)}
                </p>
              </div>
            </div>
          </>
        ) : null}
      </Card>

      <div className="model-grid">
        <Card>
          <CardHeader
            icon={<Target size={15} />}
            title="Supported categories"
            description="Labels the active pipeline can predict."
          />
          <div className="tag-list">
            {model?.supported_labels.map((label) => (
              <span className="class-chip" key={label}>
                {label}
              </span>
            )) ?? <p className="muted">No labels loaded.</p>}
          </div>
          <div className="definition-list" style={{ marginTop: 16 }}>
            <div className="definition-row">
              <dt>Model version</dt>
              <dd className="mono">{model?.model_version ?? "—"}</dd>
            </div>
            <div className="definition-row">
              <dt>Latest registered</dt>
              <dd className="mono">
                {model?.latest_registered_version_id ?? "—"}
              </dd>
            </div>
            <div className="definition-row">
              <dt>Training data</dt>
              <dd className="mono">{model?.dataset_version ?? "—"}</dd>
            </div>
            <div className="definition-row">
              <dt>Trained</dt>
              <dd>
                {model ? formatDateTime(model.training_time) : "—"}
              </dd>
            </div>
          </div>
        </Card>

        <Card>
          <CardHeader
            icon={<Database size={15} />}
            title="Operational thresholds"
            description="Configuration used by prediction and review routing."
          />
          <div className="definition-list">
            <div className="definition-row">
              <dt>Review threshold</dt>
              <dd>{model ? formatPercent(model.review_threshold) : "—"}</dd>
            </div>
            <div className="definition-row">
              <dt>Confidence threshold</dt>
              <dd>
                {model ? formatPercent(model.confidence_threshold) : "—"}
              </dd>
            </div>
            <div className="definition-row">
              <dt>Queue threshold</dt>
              <dd>{model ? formatPercent(model.queue_threshold) : "—"}</dd>
            </div>
            <div className="definition-row">
              <dt>Metadata file</dt>
              <dd className="mono">{model?.model_metadata_path ?? "—"}</dd>
            </div>
          </div>
          <div style={{ marginTop: 16 }}>
            <InlineNotice
              tone="info"
              title="Read-only console"
              description="Retraining and activation stay behind explicit API calls, so this view cannot change the production model by accident."
            />
          </div>
        </Card>
      </div>

      <Card>
        <CardHeader
          icon={<GitBranch size={15} />}
          title="Version registry"
          description="Immutable model versions with their dataset lineage and evaluation summary."
          action={
            versions ? (
              <Badge tone="neutral">
                {formatNumber(versions.versions.length)} versions
              </Badge>
            ) : null
          }
        />
        {versionsError ? (
          <ErrorState
            title="Version registry unavailable"
            message={versionsError.message}
            onRetry={refreshVersions}
          />
        ) : versionsLoading && !versions ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <Skeleton width="100%" height={36} />
            <Skeleton width="100%" height={36} />
            <Skeleton width="100%" height={36} />
          </div>
        ) : versionList.length === 0 ? (
          <p className="muted" style={{ fontSize: 12.5 }}>
            No model versions are registered.
          </p>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Version</th>
                  <th>Trained</th>
                  <th>Dataset</th>
                  <th>Accuracy</th>
                  <th>Macro F1</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {versionList.map((version) => {
                  const active = version.active;
                  return (
                    <tr key={version.version_id} className={active ? "is-active" : ""}>
                      <td>
                        <span className="version-id">
                          {version.version_id}
                        </span>
                      </td>
                      <td>{formatDateTime(version.training_time)}</td>
                      <td>
                        <span className="mono">
                          {version.dataset_version}
                        </span>
                      </td>
                      <td>
                        {formatPercent(
                          metricNumber(version.metrics_summary, "accuracy"),
                        )}
                      </td>
                      <td>
                        {formatPercent(
                          metricNumber(version.metrics_summary, "macro_f1"),
                        )}
                      </td>
                      <td>
                        <Badge tone={active ? "success" : "outline"} dot>
                          {active ? "Active" : "Registered"}
                        </Badge>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <p className="muted" style={{ fontSize: 11 }}>
        Need to retrain or roll back? Use{" "}
        <Link to="/system">System</Link> to confirm health, then the{" "}
        <a href="/docs" target="_blank" rel="noreferrer">
          model APIs
        </a>{" "}
        for controlled activation.
      </p>
    </div>
  );
}
