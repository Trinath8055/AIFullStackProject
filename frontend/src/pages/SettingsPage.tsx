import { useState } from "react";
import {
  Database,
  Download,
  KeyRound,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Trash2,
} from "lucide-react";
import { Badge } from "../components/ui/Badge";
import { Button } from "../components/ui/Button";
import { Card, CardHeader } from "../components/ui/Card";
import { ConfirmDialog } from "../components/ui/ConfirmDialog";
import { InlineNotice } from "../components/ui/Feedback";
import { PageHeader } from "../components/ui/PageHeader";
import { Toggle } from "../components/ui/Toggle";
import { useAppStatus } from "../context/AppStatusContext";
import { useConversations } from "../context/ConversationsContext";
import { usePreferences } from "../context/PreferencesContext";
import { useToast } from "../context/ToastContext";
import { formatNumber } from "../lib/format";

export function SettingsPage() {
  const { status, llmConfig } = useAppStatus();
  const { conversations, clearAll } = useConversations();
  const { preferences, updatePreference, resetPreferences } = usePreferences();
  const { pushToast } = useToast();
  const [clearOpen, setClearOpen] = useState(false);

  const totalMessages = conversations.reduce(
    (total, conversation) => total + conversation.messages.length,
    0,
  );

  const exportHistory = () => {
    const payload = {
      exported_at: new Date().toISOString(),
      application_version: status?.application.version ?? "0.8.0",
      conversations,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `vj-assist-conversations-${new Date()
      .toISOString()
      .slice(0, 10)}.json`;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    pushToast({
      title: "History exported",
      description: `${conversations.length} conversations saved as JSON.`,
      tone: "success",
    });
  };

  const clearHistory = () => {
    clearAll();
    setClearOpen(false);
    pushToast({ title: "Chat history cleared", tone: "success" });
  };

  const resetChatPreferences = () => {
    resetPreferences();
    pushToast({ title: "Preferences reset to defaults", tone: "info" });
  };

  return (
    <div className="settings-page">
      <PageHeader
        eyebrow="Workspace configuration"
        title="Settings"
        description="Review the server-managed assistant configuration, tune chat behaviour, and manage browser-stored conversations."
      />

      <div className="settings-grid">
        <div className="settings-column">
          <Card>
            <CardHeader
              icon={<KeyRound size={15} />}
              title="AI provider"
              description="Server-side configuration from environment variables. Secrets are never sent to this page."
              action={
                llmConfig ? (
                  <Badge
                    tone={llmConfig.configured ? "success" : "warning"}
                    dot
                  >
                    {llmConfig.configured ? "Configured" : "Missing key"}
                  </Badge>
                ) : null
              }
            />

            {!llmConfig ? (
              <p className="muted" style={{ fontSize: 12.5 }}>
                Waiting for <span className="code-inline">/chat/config</span>.
              </p>
            ) : (
              <>
                {!llmConfig.configured ? (
                  <div style={{ marginBottom: 14 }}>
                    <InlineNotice
                      tone="warning"
                      title="No provider key on the server"
                      description="Set VJ_LLM_API_KEY in the backend environment and restart FastAPI. Chat requests return a safe 503 until then; every other feature keeps working."
                    />
                  </div>
                ) : null}
                <div className="definition-list">
                  <div className="definition-row">
                    <dt>Provider</dt>
                    <dd>OpenAI-compatible</dd>
                  </div>
                  <div className="definition-row">
                    <dt>Model</dt>
                    <dd className="mono">{llmConfig.model}</dd>
                  </div>
                  <div className="definition-row">
                    <dt>Endpoint host</dt>
                    <dd className="mono">{llmConfig.base_url_host}</dd>
                  </div>
                  <div className="definition-row">
                    <dt>Temperature</dt>
                    <dd>{llmConfig.temperature.toFixed(2)}</dd>
                  </div>
                  <div className="definition-row">
                    <dt>Max output tokens</dt>
                    <dd>{formatNumber(llmConfig.max_tokens)}</dd>
                  </div>
                  <div className="definition-row">
                    <dt>Request timeout</dt>
                    <dd>{llmConfig.timeout_seconds}s</dd>
                  </div>
                  <div className="definition-row">
                    <dt>Retries</dt>
                    <dd>{llmConfig.max_retries}</dd>
                  </div>
                  <div className="definition-row">
                    <dt>Streaming</dt>
                    <dd>{llmConfig.streaming ? "Enabled" : "Disabled"}</dd>
                  </div>
                  <div className="definition-row">
                    <dt>History limit</dt>
                    <dd>
                      {llmConfig.max_history_messages} messages ·{" "}
                      {formatNumber(llmConfig.max_total_characters)} characters
                    </dd>
                  </div>
                  <div className="definition-row">
                    <dt>System prompt</dt>
                    <dd>
                      {llmConfig.system_prompt_configured
                        ? "Configured server-side"
                        : "Not set"}
                    </dd>
                  </div>
                </div>
                <div className="settings-note">
                  <strong>Key handling:</strong> credentials are read only from{" "}
                  <span className="code-inline">VJ_LLM_API_KEY</span> by the
                  backend process. They are not stored in config.json, returned
                  by the API, or written to logs. To point at OpenRouter, Groq,
                  or a local server, set{" "}
                  <span className="code-inline">VJ_LLM_BASE_URL</span>.
                </div>
              </>
            )}
          </Card>

          <Card>
            <CardHeader
              icon={<SlidersHorizontal size={15} />}
              title="Chat preferences"
              description="Stored in this browser and applied immediately."
              action={
                <Button
                  variant="ghost"
                  size="sm"
                  icon={<RotateCcw size={14} />}
                  onClick={resetChatPreferences}
                >
                  Reset
                </Button>
              }
            />
            <Toggle
              label="Stream responses"
              description="Render assistant text incrementally over SSE instead of waiting for the complete reply."
              checked={preferences.streamResponses}
              onChange={(value) => updatePreference("streamResponses", value)}
            />
            <Toggle
              label="Auto-scroll"
              description="Follow new output while you stay at the bottom of the conversation."
              checked={preferences.autoScroll}
              onChange={(value) => updatePreference("autoScroll", value)}
            />
            <Toggle
              label="Send with Enter"
              description="Press Enter to send and Shift + Enter for a new line. When off, use Ctrl or Cmd + Enter."
              checked={preferences.enterToSend}
              onChange={(value) => updatePreference("enterToSend", value)}
            />
          </Card>
        </div>

        <div className="settings-column">
          <Card>
            <CardHeader
              icon={<Database size={15} />}
              title="Browser data"
              description="Conversations are local-only and never synced to the server."
            />
            <div className="definition-list">
              <div className="definition-row">
                <dt>Conversations</dt>
                <dd>{formatNumber(conversations.length)}</dd>
              </div>
              <div className="definition-row">
                <dt>Messages</dt>
                <dd>{formatNumber(totalMessages)}</dd>
              </div>
              <div className="definition-row">
                <dt>Storage</dt>
                <dd>localStorage (this browser)</dd>
              </div>
              <div className="definition-row">
                <dt>Retention</dt>
                <dd>Until you delete it</dd>
              </div>
            </div>
            <div
              style={{
                display: "flex",
                gap: 8,
                marginTop: 16,
                flexWrap: "wrap",
              }}
            >
              <Button
                variant="secondary"
                icon={<Download size={15} />}
                onClick={exportHistory}
                disabled={conversations.length === 0}
              >
                Export JSON
              </Button>
              <Button
                variant="secondary"
                icon={<Trash2 size={15} />}
                onClick={() => setClearOpen(true)}
                disabled={conversations.length === 0}
              >
                Clear history
              </Button>
            </div>
            <div className="settings-note">
              Clearing history removes transcripts from this browser only. It
              does not affect the classifier, review queue, or model registry.
            </div>
          </Card>

          <Card className="danger-zone">
            <CardHeader
              icon={<ShieldCheck size={15} />}
              title="Data controls"
              description="Irreversible actions affecting this browser."
            />
            <div className="danger-row">
              <div className="danger-row__copy">
                <p>
                  Export a copy first if you need to keep a record of past
                  support conversations.
                </p>
              </div>
              <Button
                variant="danger"
                size="sm"
                icon={<Trash2 size={14} />}
                onClick={() => setClearOpen(true)}
                disabled={conversations.length === 0}
              >
                Delete all chats
              </Button>
            </div>
            <div className="settings-note">
              The review queue and model registry are not affected. Chat
              history is not part of the support-ticket dataset.
            </div>
          </Card>

          <Card>
            <CardHeader
              icon={<ShieldCheck size={15} />}
              title="About this workspace"
              description="Runtime identity and Day 8 capabilities."
            />
            <div className="about-list">
              <div className="about-item">
                <ShieldCheck size={14} />
                <span>
                  Application version{" "}
                  <strong>
                    {status?.application.version ?? "0.8.0"}
                  </strong>{" "}
                  · {status?.application.environment ?? "local"} environment.
                </span>
              </div>
              <div className="about-item">
                <ShieldCheck size={14} />
                <span>
                  Secure LLM gateway with synchronous and SSE streaming chat,
                  retries only for transient failures, and structured errors.
                </span>
              </div>
              <div className="about-item">
                <ShieldCheck size={14} />
                <span>
                  Ticket classifier, review queue, validation analytics, and the
                  version registry remain available alongside the assistant.
                </span>
              </div>
              <div className="about-item">
                <ShieldCheck size={14} />
                <span>
                  This console is read-only for model operations. Retraining and
                  activation require explicit API calls.
                </span>
              </div>
            </div>
          </Card>
        </div>
      </div>

      <ConfirmDialog
        open={clearOpen}
        title="Clear all browser chat history?"
        description={`All ${conversations.length} conversations and ${totalMessages} messages will be permanently removed from this browser. Export a copy first if you need one.`}
        confirmLabel="Clear everything"
        onConfirm={clearHistory}
        onCancel={() => setClearOpen(false)}
      />
    </div>
  );
}
