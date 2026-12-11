import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowUpRight,
  History,
  MessageSquareText,
  Plus,
  Search,
  Trash2,
} from "lucide-react";
import { Badge } from "../components/ui/Badge";
import { Button, IconButton } from "../components/ui/Button";
import { ConfirmDialog } from "../components/ui/ConfirmDialog";
import { EmptyState } from "../components/ui/Feedback";
import { PageHeader } from "../components/ui/PageHeader";
import { useConversations } from "../context/ConversationsContext";
import { useToast } from "../context/ToastContext";
import {
  formatDateTime,
  formatNumber,
  formatRelativeTime,
  truncate,
} from "../lib/format";
import type { Conversation } from "../types/api";

export function HistoryPage() {
  const { conversations, deleteConversation, clearAll } = useConversations();
  const { pushToast } = useToast();
  const [query, setQuery] = useState("");
  const [deleteTarget, setDeleteTarget] = useState<Conversation | null>(null);
  const [clearOpen, setClearOpen] = useState(false);

  const filtered = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) {
      return conversations;
    }
    return conversations.filter((conversation) => {
      if (conversation.title.toLowerCase().includes(needle)) {
        return true;
      }
      return conversation.messages.some((message) =>
        message.content.toLowerCase().includes(needle),
      );
    });
  }, [conversations, query]);

  const totalMessages = conversations.reduce(
    (total, conversation) => total + conversation.messages.length,
    0,
  );

  const confirmDelete = () => {
    if (!deleteTarget) {
      return;
    }
    deleteConversation(deleteTarget.id);
    setDeleteTarget(null);
    pushToast({ title: "Conversation deleted", tone: "success" });
  };

  const confirmClear = () => {
    clearAll();
    setClearOpen(false);
    pushToast({ title: "Chat history cleared", tone: "success" });
  };

  return (
    <div className="history-page">
      <PageHeader
        eyebrow="Local workspace"
        title="Conversation history"
        description="Every chat is stored only in this browser. Search past threads, reopen them, or remove what you no longer need."
        actions={
          <>
            {conversations.length > 0 ? (
              <Button
                variant="secondary"
                icon={<Trash2 size={15} />}
                onClick={() => setClearOpen(true)}
              >
                Clear all
              </Button>
            ) : null}
            <Link to="/chat" className="btn btn--primary btn--md">
              <Plus size={15} aria-hidden="true" />
              New chat
            </Link>
          </>
        }
      />

      <div className="history-toolbar">
        <div className="search-field">
          <Search size={15} aria-hidden="true" />
          <input
            className="input"
            type="search"
            placeholder="Search titles and messages…"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            aria-label="Search conversations"
          />
        </div>
        <span className="history-count">
          {formatNumber(filtered.length)} of{" "}
          {formatNumber(conversations.length)} conversations ·{" "}
          {formatNumber(totalMessages)} messages
        </span>
      </div>

      {conversations.length === 0 ? (
        <div className="card card--padded">
          <EmptyState
            icon={<History size={22} />}
            title="No conversations yet"
            description="Start a chat with the assistant and it will appear here. History never leaves this browser."
            action={
              <Link to="/chat" className="btn btn--primary btn--md">
                <MessageSquareText size={15} aria-hidden="true" />
                Ask the assistant
              </Link>
            }
          />
        </div>
      ) : filtered.length === 0 ? (
        <div className="card card--padded">
          <EmptyState
            icon={<Search size={22} />}
            title="No matching conversations"
            description={`Nothing matches “${query.trim()}”. Try a different phrase or clear the search.`}
            action={
              <Button variant="secondary" onClick={() => setQuery("")}>
                Clear search
              </Button>
            }
          />
        </div>
      ) : (
        <div className="card history-card">
          {filtered.map((conversation) => {
            const lastMessage = conversation.messages.at(-1);
            return (
              <div className="history-row" key={conversation.id}>
                <span className="history-row__icon" aria-hidden="true">
                  <MessageSquareText size={16} />
                </span>
                <Link
                  to={`/chat/${conversation.id}`}
                  className="history-row__body"
                  style={{ color: "inherit" }}
                >
                  <p className="history-row__title">{conversation.title}</p>
                  <p className="history-row__snippet">
                    {lastMessage
                      ? truncate(lastMessage.content || "Empty response", 130)
                      : "No messages yet"}
                  </p>
                  <div className="history-row__meta">
                    <span>{formatRelativeTime(conversation.updatedAt)}</span>
                    <span className="history-row__dot" />
                    <span>
                      {formatNumber(conversation.messages.length)} messages
                    </span>
                    <span className="history-row__dot" />
                    <span>{formatDateTime(conversation.createdAt)}</span>
                    {conversation.messages.some(
                      (message) => message.status === "error",
                    ) ? (
                      <Badge tone="danger">Has errors</Badge>
                    ) : null}
                  </div>
                </Link>
                <div className="history-row__actions">
                  <Link
                    to={`/chat/${conversation.id}`}
                    className="icon-btn"
                    aria-label={`Open ${conversation.title}`}
                    title="Open conversation"
                  >
                    <ArrowUpRight size={16} />
                  </Link>
                  <IconButton
                    label={`Delete ${conversation.title}`}
                    onClick={() => setDeleteTarget(conversation)}
                  >
                    <Trash2 size={15} />
                  </IconButton>
                </div>
              </div>
            );
          })}
        </div>
      )}

      <ConfirmDialog
        open={Boolean(deleteTarget)}
        title="Delete this conversation?"
        description={
          deleteTarget
            ? `“${deleteTarget.title}” and its ${deleteTarget.messages.length} messages will be removed from this browser.`
            : ""
        }
        confirmLabel="Delete conversation"
        onConfirm={confirmDelete}
        onCancel={() => setDeleteTarget(null)}
      />

      <ConfirmDialog
        open={clearOpen}
        title="Clear all chat history?"
        description={`All ${conversations.length} conversations will be removed from this browser. This cannot be undone.`}
        confirmLabel="Clear everything"
        onConfirm={confirmClear}
        onCancel={() => setClearOpen(false)}
      />
    </div>
  );
}
