import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import {
  MAX_CONVERSATIONS,
  MAX_MESSAGES_PER_CONVERSATION,
  createId,
  loadConversations,
  saveConversations,
} from "../lib/storage";
import { titleFromMessage } from "../lib/format";
import type { Conversation, UIMessage } from "../types/api";

interface ConversationsContextValue {
  conversations: Conversation[];
  createConversation: (
    firstMessage: UIMessage,
    title?: string,
  ) => Conversation;
  updateConversation: (
    id: string,
    update: (conversation: Conversation) => Conversation,
  ) => void;
  deleteConversation: (id: string) => void;
  clearAll: () => void;
  getConversation: (id: string) => Conversation | undefined;
}

const ConversationsContext =
  createContext<ConversationsContextValue | null>(null);

function sortConversations(conversations: Conversation[]): Conversation[] {
  return [...conversations].sort(
    (left, right) =>
      new Date(right.updatedAt).getTime() -
      new Date(left.updatedAt).getTime(),
  );
}

export function ConversationsProvider({ children }: { children: ReactNode }) {
  const [conversations, setConversations] = useState<Conversation[]>(() =>
    loadConversations(),
  );

  useEffect(() => {
    const timer = window.setTimeout(() => {
      saveConversations(conversations);
    }, 300);
    return () => window.clearTimeout(timer);
  }, [conversations]);

  const createConversation = useCallback(
    (firstMessage: UIMessage, title?: string): Conversation => {
      const now = new Date().toISOString();
      const conversation: Conversation = {
        id: createId(),
        title: title || titleFromMessage(firstMessage.content),
        createdAt: now,
        updatedAt: now,
        messages: [firstMessage],
      };
      setConversations((current) =>
        [conversation, ...current].slice(0, MAX_CONVERSATIONS),
      );
      return conversation;
    },
    [],
  );

  const updateConversation = useCallback(
    (id: string, update: (conversation: Conversation) => Conversation) => {
      setConversations((current) => {
        let changed = false;
        const next = current.map((conversation) => {
          if (conversation.id !== id) {
            return conversation;
          }
          changed = true;
          const updated = update(conversation);
          return {
            ...updated,
            messages: updated.messages.slice(
              -MAX_MESSAGES_PER_CONVERSATION,
            ),
          };
        });
        return changed ? sortConversations(next) : current;
      });
    },
    [],
  );

  const deleteConversation = useCallback((id: string) => {
    setConversations((current) =>
      current.filter((conversation) => conversation.id !== id),
    );
  }, []);

  const clearAll = useCallback(() => {
    setConversations([]);
  }, []);

  const getConversation = useCallback(
    (id: string) =>
      conversations.find((conversation) => conversation.id === id),
    [conversations],
  );

  const value = useMemo(
    () => ({
      conversations,
      createConversation,
      updateConversation,
      deleteConversation,
      clearAll,
      getConversation,
    }),
    [
      conversations,
      createConversation,
      updateConversation,
      deleteConversation,
      clearAll,
      getConversation,
    ],
  );

  return (
    <ConversationsContext.Provider value={value}>
      {children}
    </ConversationsContext.Provider>
  );
}

export function useConversations(): ConversationsContextValue {
  const value = useContext(ConversationsContext);
  if (!value) {
    throw new Error(
      "useConversations must be used inside ConversationsProvider",
    );
  }
  return value;
}
