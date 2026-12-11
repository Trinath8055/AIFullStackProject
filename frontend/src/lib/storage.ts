import type {
  ChatPreferences,
  Conversation,
  UIMessage,
  UIMessageStatus,
} from "../types/api";

export const CONVERSATIONS_KEY = "vj-assist-conversations-v1";
export const PREFERENCES_KEY = "vj-assist-preferences-v1";
export const MAX_CONVERSATIONS = 50;
export const MAX_MESSAGES_PER_CONVERSATION = 200;

export const DEFAULT_PREFERENCES: ChatPreferences = {
  streamResponses: true,
  autoScroll: true,
  enterToSend: true,
};

const MESSAGE_STATUSES: UIMessageStatus[] = [
  "complete",
  "streaming",
  "error",
  "stopped",
];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function sanitizeMessage(value: unknown): UIMessage | null {
  if (!isRecord(value)) {
    return null;
  }
  const role = value.role;
  const content = value.content;
  const id = value.id;
  const createdAt = value.createdAt;
  const status = value.status;
  if (
    (role !== "user" && role !== "assistant") ||
    typeof content !== "string" ||
    typeof id !== "string" ||
    typeof createdAt !== "string" ||
    typeof status !== "string" ||
    !MESSAGE_STATUSES.includes(status as UIMessageStatus)
  ) {
    return null;
  }
  return {
    id,
    role,
    content,
    createdAt,
    status:
      status === "streaming" ? ("stopped" as UIMessageStatus) : status,
    ...(typeof value.error === "string" ? { error: value.error } : {}),
  } as UIMessage;
}

function sanitizeConversation(value: unknown): Conversation | null {
  if (!isRecord(value)) {
    return null;
  }
  if (
    typeof value.id !== "string" ||
    typeof value.title !== "string" ||
    typeof value.createdAt !== "string" ||
    typeof value.updatedAt !== "string" ||
    !Array.isArray(value.messages)
  ) {
    return null;
  }
  const messages = value.messages
    .map(sanitizeMessage)
    .filter((message): message is UIMessage => message !== null)
    .slice(-MAX_MESSAGES_PER_CONVERSATION);
  return {
    id: value.id,
    title: value.title,
    createdAt: value.createdAt,
    updatedAt: value.updatedAt,
    messages,
  };
}

export function loadConversations(): Conversation[] {
  try {
    const raw = window.localStorage.getItem(CONVERSATIONS_KEY);
    if (!raw) {
      return [];
    }
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) {
      return [];
    }
    return parsed
      .map(sanitizeConversation)
      .filter((conversation): conversation is Conversation => Boolean(conversation))
      .sort(
        (left, right) =>
          new Date(right.updatedAt).getTime() -
          new Date(left.updatedAt).getTime(),
      )
      .slice(0, MAX_CONVERSATIONS);
  } catch {
    return [];
  }
}

export function saveConversations(conversations: Conversation[]): void {
  try {
    window.localStorage.setItem(
      CONVERSATIONS_KEY,
      JSON.stringify(conversations.slice(0, MAX_CONVERSATIONS)),
    );
  } catch {
    // Storage can be unavailable in private or quota-limited contexts.
  }
}

export function loadPreferences(): ChatPreferences {
  try {
    const raw = window.localStorage.getItem(PREFERENCES_KEY);
    if (!raw) {
      return { ...DEFAULT_PREFERENCES };
    }
    const parsed: unknown = JSON.parse(raw);
    if (!isRecord(parsed)) {
      return { ...DEFAULT_PREFERENCES };
    }
    return {
      streamResponses:
        typeof parsed.streamResponses === "boolean"
          ? parsed.streamResponses
          : DEFAULT_PREFERENCES.streamResponses,
      autoScroll:
        typeof parsed.autoScroll === "boolean"
          ? parsed.autoScroll
          : DEFAULT_PREFERENCES.autoScroll,
      enterToSend:
        typeof parsed.enterToSend === "boolean"
          ? parsed.enterToSend
          : DEFAULT_PREFERENCES.enterToSend,
    };
  } catch {
    return { ...DEFAULT_PREFERENCES };
  }
}

export function savePreferences(preferences: ChatPreferences): void {
  try {
    window.localStorage.setItem(
      PREFERENCES_KEY,
      JSON.stringify(preferences),
    );
  } catch {
    // Preferences remain in memory for this session.
  }
}

export function createId(): string {
  if (
    typeof crypto !== "undefined" &&
    typeof crypto.randomUUID === "function"
  ) {
    return crypto.randomUUID();
  }
  return `id-${Date.now().toString(36)}-${Math.random()
    .toString(36)
    .slice(2, 10)}`;
}
