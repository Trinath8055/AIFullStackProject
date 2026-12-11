import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import {
  ArrowDown,
  FileText,
  ListChecks,
  MessageSquareText,
  Plus,
  Search,
  Sparkles,
  Tags,
  Trash2,
} from "lucide-react";
import { ChatComposer } from "../components/chat/ChatComposer";
import { ChatMessage } from "../components/chat/ChatMessage";
import { Badge } from "../components/ui/Badge";
import { IconButton } from "../components/ui/Button";
import { ConfirmDialog } from "../components/ui/ConfirmDialog";
import { EmptyState, InlineNotice } from "../components/ui/Feedback";
import { useAppStatus } from "../context/AppStatusContext";
import { useConversations } from "../context/ConversationsContext";
import { usePreferences } from "../context/PreferencesContext";
import { useToast } from "../context/ToastContext";
import { ApiError, sendChat } from "../lib/api";
import { streamChat, type ChatStreamEvent } from "../lib/sse";
import { createId } from "../lib/storage";
import type {
  ApiChatMessage,
  MessageRole,
  UIMessage,
  UIMessageStatus,
} from "../types/api";

const MAX_HISTORY_MESSAGES = 30;
const MAX_MESSAGE_CHARACTERS = 8000;

const SUGGESTIONS = [
  {
    icon: FileText,
    label: "Draft a professional reply to an angry billing customer.",
  },
  {
    icon: Tags,
    label: "Suggest the best category for a customer who cannot sign in.",
  },
  {
    icon: ListChecks,
    label: "Summarize the most common account-access problems.",
  },
  {
    icon: Search,
    label: "What details should I collect before escalating a ticket?",
  },
];

function newMessage(
  role: MessageRole,
  content: string,
  status: UIMessageStatus = "complete",
): UIMessage {
  return {
    id: createId(),
    role,
    content,
    status,
    createdAt: new Date().toISOString(),
  };
}

function toApiMessages(messages: UIMessage[]): ApiChatMessage[] {
  return messages
    .filter((message) => message.content.trim().length > 0)
    .slice(-MAX_HISTORY_MESSAGES)
    .map(({ role, content }) => ({ role, content }));
}

export function ChatPage() {
  const { conversationId } = useParams<{ conversationId?: string }>();
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();
  const { preferences } = usePreferences();
  const { pushToast } = useToast();
  const { llmConfig } = useAppStatus();
  const {
    createConversation,
    updateConversation,
    deleteConversation,
    getConversation,
  } = useConversations();

  const conversation = conversationId
    ? getConversation(conversationId)
    : undefined;

  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [clearOpen, setClearOpen] = useState(false);
  const [showScrollButton, setShowScrollButton] = useState(false);

  const scrollRef = useRef<HTMLDivElement>(null);
  const stickToBottom = useRef(true);
  const activeRef = useRef<{
    conversationId: string;
    messageId: string;
    controller: AbortController;
  } | null>(null);

  const lastMessage = conversation?.messages.at(-1);
  const lastContentLength = lastMessage?.content.length ?? 0;
  const messageCount = conversation?.messages.length ?? 0;

  const patchMessage = useCallback(
    (
      targetConversationId: string,
      messageId: string,
      patch: Partial<UIMessage>,
    ) => {
      updateConversation(targetConversationId, (current) => ({
        ...current,
        updatedAt: new Date().toISOString(),
        messages: current.messages.map((message) =>
          message.id === messageId ? { ...message, ...patch } : message,
        ),
      }));
    },
    [updateConversation],
  );

  const stop = useCallback(() => {
    const active = activeRef.current;
    if (active) {
      active.controller.abort();
      patchMessage(active.conversationId, active.messageId, {
        status: "stopped",
      });
      activeRef.current = null;
    }
    setBusy(false);
  }, [patchMessage]);

  // Stop a response when the user opens another conversation or leaves chat.
  useEffect(() => {
    const active = activeRef.current;
    if (active && active.conversationId !== conversationId) {
      active.controller.abort();
      patchMessage(active.conversationId, active.messageId, {
        status: "stopped",
      });
      activeRef.current = null;
      setBusy(false);
    }
  }, [conversationId, patchMessage]);

  useEffect(
    () => () => {
      const active = activeRef.current;
      if (active) {
        active.controller.abort();
        activeRef.current = null;
      }
    },
    [],
  );

  // Pick up prompt suggestions from the overview page.
  useEffect(() => {
    const prompt = searchParams.get("prompt");
    if (prompt) {
      setDraft(prompt);
      setSearchParams({}, { replace: true });
    }
  }, [searchParams, setSearchParams]);

  const runAssistant = useCallback(
    async (targetConversationId: string, history: UIMessage[]) => {
      if (activeRef.current) {
        return;
      }
      const assistant = newMessage("assistant", "", "streaming");
      const controller = new AbortController();
      activeRef.current = {
        conversationId: targetConversationId,
        messageId: assistant.id,
        controller,
      };
      updateConversation(targetConversationId, (current) => ({
        ...current,
        updatedAt: new Date().toISOString(),
        messages: [...current.messages, assistant],
      }));
      setBusy(true);

      const apiMessages = toApiMessages(history);
      const streamState: { error: string | null } = { error: null };

      const onEvent = (event: ChatStreamEvent) => {
        if (event.type === "delta") {
          const delta = event.delta;
          updateConversation(targetConversationId, (current) => ({
            ...current,
            updatedAt: new Date().toISOString(),
            messages: current.messages.map((message) =>
              message.id === assistant.id
                ? { ...message, content: message.content + delta }
                : message,
            ),
          }));
          return;
        }
        if (event.type === "done") {
          const content = event.content;
          updateConversation(targetConversationId, (current) => ({
            ...current,
            updatedAt: new Date().toISOString(),
            messages: current.messages.map((message) =>
              message.id === assistant.id
                ? { ...message, content, status: "complete" }
                : message,
            ),
          }));
          return;
        }
        if (event.type === "error") {
          streamState.error = event.message;
          patchMessage(targetConversationId, assistant.id, {
            status: "error",
            error: event.message,
          });
        }
      };

      try {
        if (preferences.streamResponses) {
          await streamChat({
            messages: apiMessages,
            conversationId: targetConversationId,
            signal: controller.signal,
            onEvent,
          });
        } else {
          const response = await sendChat(
            apiMessages,
            targetConversationId,
            controller.signal,
          );
          updateConversation(targetConversationId, (current) => ({
            ...current,
            updatedAt: new Date().toISOString(),
            messages: current.messages.map((message) =>
              message.id === assistant.id
                ? {
                    ...message,
                    content: response.message.content,
                    status: "complete",
                  }
                : message,
            ),
          }));
        }

        if (streamState.error) {
          pushToast({
            title: "The assistant stopped",
            description: streamState.error,
            tone: "error",
          });
        }
      } catch (error) {
        if (controller.signal.aborted) {
          patchMessage(targetConversationId, assistant.id, {
            status: "stopped",
          });
        } else {
          const message =
            error instanceof ApiError
              ? error.message
              : "The assistant could not complete this response.";
          patchMessage(targetConversationId, assistant.id, {
            status: "error",
            error: message,
          });
          pushToast({
            title: "Message failed",
            description: message,
            tone: "error",
          });
        }
      } finally {
        if (activeRef.current?.controller === controller) {
          activeRef.current = null;
        }
        setBusy(false);
      }
    },
    [patchMessage, preferences.streamResponses, pushToast, updateConversation],
  );

  const send = useCallback(
    (override?: string) => {
      const text = (override ?? draft).trim();
      if (!text || activeRef.current) {
        return;
      }
      setDraft("");

      if (!conversation) {
        const userMessage = newMessage("user", text);
        const created = createConversation(userMessage);
        navigate(`/chat/${created.id}`, { replace: true });
        void runAssistant(created.id, [userMessage]);
        return;
      }

      const userMessage = newMessage("user", text);
      const history = [...conversation.messages, userMessage];
      updateConversation(conversation.id, (current) => ({
        ...current,
        updatedAt: new Date().toISOString(),
        messages: [...current.messages, userMessage],
      }));
      void runAssistant(conversation.id, history);
    },
    [
      conversation,
      createConversation,
      draft,
      navigate,
      runAssistant,
      updateConversation,
    ],
  );

  const retry = useCallback(() => {
    if (!conversation || activeRef.current) {
      return;
    }
    let lastUserIndex = -1;
    for (let index = conversation.messages.length - 1; index >= 0; index -= 1) {
      if (conversation.messages[index].role === "user") {
        lastUserIndex = index;
        break;
      }
    }
    if (lastUserIndex < 0) {
      return;
    }
    const history = conversation.messages.slice(0, lastUserIndex + 1);
    updateConversation(conversation.id, (current) => ({
      ...current,
      messages: history,
    }));
    void runAssistant(conversation.id, history);
  }, [conversation, runAssistant, updateConversation]);

  const clearConversation = () => {
    if (!conversationId) {
      return;
    }
    if (activeRef.current) {
      stop();
    }
    deleteConversation(conversationId);
    setClearOpen(false);
    navigate("/chat", { replace: true });
    pushToast({ title: "Conversation cleared", tone: "success" });
  };

  const copyMessage = (text: string) => {
    navigator.clipboard
      .writeText(text)
      .then(() =>
        pushToast({ title: "Copied to clipboard", tone: "success" }),
      )
      .catch(() =>
        pushToast({
          title: "Copy failed",
          description: "Your browser blocked clipboard access.",
          tone: "error",
        }),
      );
  };

  const scrollToBottom = (behavior: ScrollBehavior = "smooth") => {
    const element = scrollRef.current;
    if (!element) {
      return;
    }
    element.scrollTo({ top: element.scrollHeight, behavior });
    stickToBottom.current = true;
    setShowScrollButton(false);
  };

  const onScroll = () => {
    const element = scrollRef.current;
    if (!element) {
      return;
    }
    const distance =
      element.scrollHeight - element.scrollTop - element.clientHeight;
    stickToBottom.current = distance < 90;
    setShowScrollButton(distance > 180);
  };

  useEffect(() => {
    if (!preferences.autoScroll) {
      return;
    }
    if (stickToBottom.current) {
      const element = scrollRef.current;
      if (element) {
        element.scrollTop = element.scrollHeight;
      }
    }
  }, [
    lastContentLength,
    messageCount,
    conversationId,
    preferences.autoScroll,
  ]);

  useEffect(() => {
    stickToBottom.current = true;
    setShowScrollButton(false);
  }, [conversationId]);

  if (conversationId && !conversation) {
    return (
      <div className="chat-page">
        <div className="chat-panel">
          <EmptyState
            icon={<MessageSquareText size={22} />}
            title="Conversation not found"
            description="This conversation may have been cleared from this browser. Start a new chat to continue."
            action={
              <Link to="/chat" className="btn btn--primary btn--md">
                <Plus size={15} aria-hidden="true" />
                Start a conversation
              </Link>
            }
          />
        </div>
      </div>
    );
  }

  const assistantConfigured = Boolean(llmConfig?.configured);

  return (
    <div className="chat-page">
      <header className="chat-head">
        <div className="chat-head__copy">
          <div className="chat-head__title-row">
            <h1>{conversation?.title ?? "New conversation"}</h1>
            {conversation && conversation.messages.length > 0 ? (
              <Badge tone="neutral">
                {conversation.messages.length} messages
              </Badge>
            ) : null}
          </div>
          <p className="chat-head__subtitle">
            <Sparkles size={12} aria-hidden="true" />
            {assistantConfigured
              ? `${llmConfig?.model} · ${
                  preferences.streamResponses
                    ? "streaming responses"
                    : "complete responses"
                }`
              : "AI provider key not configured on the server"}
          </p>
        </div>
        <div className="chat-head__actions">
          {conversation ? (
            <IconButton
              label="Clear conversation"
              onClick={() => setClearOpen(true)}
            >
              <Trash2 size={16} />
            </IconButton>
          ) : null}
          <Link to="/chat" className="btn btn--secondary btn--sm">
            <Plus size={14} aria-hidden="true" />
            New chat
          </Link>
        </div>
      </header>

      <div className="chat-panel">
        <div className="chat-body">
          <div
            className="chat-transcript"
            ref={scrollRef}
            onScroll={onScroll}
          >
            <div className="chat-thread">
              {!conversation || conversation.messages.length === 0 ? (
                <div className="chat-welcome">
                  <span className="chat-welcome__icon" aria-hidden="true">
                    <Sparkles size={22} />
                  </span>
                  <h2>How can I help today?</h2>
                  <p>
                    Ask about a ticket, draft a customer reply, or think through
                    an escalation. The assistant uses this conversation as
                    context and never receives provider credentials.
                  </p>
                  <div className="suggestions">
                    {SUGGESTIONS.map(({ icon: Icon, label }) => (
                      <button
                        key={label}
                        type="button"
                        className="suggestion"
                        onClick={() => send(label)}
                        disabled={busy}
                      >
                        <Icon size={15} aria-hidden="true" />
                        {label}
                      </button>
                    ))}
                  </div>
                </div>
              ) : (
                conversation.messages.map((message, index) => (
                  <ChatMessage
                    key={message.id}
                    message={message}
                    model={llmConfig?.model}
                    isLatest={index === conversation.messages.length - 1}
                    onRetry={retry}
                    onCopy={copyMessage}
                  />
                ))
              )}
            </div>
          </div>

          {showScrollButton ? (
            <button
              type="button"
              className="chat-scroll-btn"
              onClick={() => scrollToBottom()}
              aria-label="Scroll to latest message"
              title="Scroll to latest message"
            >
              <ArrowDown size={16} />
            </button>
          ) : null}
        </div>

        <div className="chat-composer-wrap">
          <div className="chat-composer">
            {llmConfig && !llmConfig.configured ? (
              <div className="composer-notice">
                <InlineNotice
                  tone="warning"
                  title="Assistant not configured"
                  description="Set VJ_LLM_API_KEY on the server and restart the API. Messages fail with a safe error until then."
                />
              </div>
            ) : null}
            <ChatComposer
              value={draft}
              onChange={setDraft}
              onSubmit={() => send()}
              onStop={stop}
              busy={busy}
              streaming={preferences.streamResponses}
              enterToSend={preferences.enterToSend}
              maxLength={MAX_MESSAGE_CHARACTERS}
            />
          </div>
        </div>
      </div>

      <ConfirmDialog
        open={clearOpen}
        title="Clear this conversation?"
        description="The full transcript will be removed from this browser. This cannot be undone."
        confirmLabel="Clear conversation"
        onConfirm={clearConversation}
        onCancel={() => setClearOpen(false)}
      />
    </div>
  );
}
