import { useState } from "react";
import {
  AlertCircle,
  Check,
  Copy,
  RotateCcw,
  Sparkles,
} from "lucide-react";
import type { UIMessage } from "../../types/api";
import { MarkdownMessage } from "./MarkdownMessage";

function messageTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "";
  }
  return date.toLocaleTimeString(undefined, {
    hour: "numeric",
    minute: "2-digit",
  });
}

interface ChatMessageProps {
  message: UIMessage;
  model?: string;
  isLatest: boolean;
  onRetry?: () => void;
  onCopy: (text: string) => void;
}

export function ChatMessage({
  message,
  model,
  isLatest,
  onRetry,
  onCopy,
}: ChatMessageProps) {
  const [copied, setCopied] = useState(false);
  const isUser = message.role === "user";
  const isAssistant = !isUser;
  const isStreaming = message.status === "streaming";
  const isError = message.status === "error";
  const isStopped = message.status === "stopped";
  const showRetry =
    isAssistant && isLatest && (isError || isStopped) && Boolean(onRetry);
  const hasContent = message.content.trim().length > 0;

  const copy = (text: string) => {
    onCopy(text);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1600);
  };

  if (isUser) {
    return (
      <article className="message message--user">
        <div className="message__body">
          <div className="message__meta">
            <span className="message__author">You</span>
            <span className="message__time">
              {messageTime(message.createdAt)}
            </span>
            {hasContent ? (
              <span className="message__actions">
                <button
                  type="button"
                  className="message__action"
                  aria-label="Copy message"
                  title="Copy message"
                  onClick={() => copy(message.content)}
                >
                  {copied ? <Check size={13} /> : <Copy size={13} />}
                </button>
              </span>
            ) : null}
          </div>
          <div className="message__bubble">{message.content}</div>
          {isStopped && !hasContent ? (
            <p className="message__status-note">Generation stopped.</p>
          ) : null}
        </div>
      </article>
    );
  }

  return (
    <article className="message">
      <span className="message__avatar" aria-hidden="true">
        <Sparkles size={15} />
      </span>
      <div className="message__body">
        <div className="message__meta">
          <span className="message__author">VJ Assist</span>
          {model ? <span className="message__model">{model}</span> : null}
          <span className="message__time">
            {messageTime(message.createdAt)}
          </span>
          {hasContent ? (
            <span className="message__actions">
              <button
                type="button"
                className="message__action"
                aria-label="Copy response"
                title="Copy response"
                onClick={() => copy(message.content)}
              >
                {copied ? <Check size={13} /> : <Copy size={13} />}
              </button>
            </span>
          ) : null}
        </div>

        {isStreaming && !hasContent ? (
          <span className="typing" aria-label="Assistant is responding">
            <span />
            <span />
            <span />
          </span>
        ) : (
          <div className="message__content">
            <MarkdownMessage content={message.content} />
            {isStreaming ? (
              <span className="stream-caret" aria-hidden="true" />
            ) : null}
          </div>
        )}

        {isStopped ? (
          <p className="message__status-note">
            {hasContent
              ? "Response stopped before it finished."
              : "Generation stopped before any text arrived."}
          </p>
        ) : null}

        {isError ? (
          <div className="message-error" role="alert">
            <AlertCircle size={16} aria-hidden="true" />
            <div className="message-error__body">
              <p className="message-error__title">The assistant hit an error</p>
              <p className="message-error__text">
                {message.error ?? "The response could not be completed."}
              </p>
              {showRetry ? (
                <div className="message-error__actions">
                  <button
                    type="button"
                    className="btn btn--secondary btn--sm"
                    onClick={onRetry}
                  >
                    <RotateCcw size={13} aria-hidden="true" />
                    Try again
                  </button>
                </div>
              ) : null}
            </div>
          </div>
        ) : null}

      </div>
    </article>
  );
}
