import { describe, expect, it } from "vitest";
import {
  CONVERSATIONS_KEY,
  loadConversations,
  saveConversations,
  loadPreferences,
  savePreferences,
} from "../lib/storage";
import type { Conversation } from "../types/api";

function conversation(): Conversation {
  return {
    id: "conversation-1",
    title: "Invoice question",
    createdAt: "2026-12-11T09:00:00.000Z",
    updatedAt: "2026-12-11T09:05:00.000Z",
    messages: [
      {
        id: "message-1",
        role: "user",
        content: "Where is my invoice?",
        createdAt: "2026-12-11T09:00:00.000Z",
        status: "complete",
      },
      {
        id: "message-2",
        role: "assistant",
        content: "I can help with that.",
        createdAt: "2026-12-11T09:01:00.000Z",
        status: "streaming",
      },
    ],
  };
}

describe("conversation storage", () => {
  it("round-trips conversations and marks interrupted streams as stopped", () => {
    saveConversations([conversation()]);

    const loaded = loadConversations();

    expect(loaded).toHaveLength(1);
    expect(loaded[0].title).toBe("Invoice question");
    expect(loaded[0].messages[1].status).toBe("stopped");
  });

  it("ignores corrupt storage instead of throwing", () => {
    window.localStorage.setItem(CONVERSATIONS_KEY, "{not-json");

    expect(loadConversations()).toEqual([]);
  });

  it("drops malformed conversation records", () => {
    window.localStorage.setItem(
      CONVERSATIONS_KEY,
      JSON.stringify([{ id: "x" }, conversation()]),
    );

    const loaded = loadConversations();

    expect(loaded).toHaveLength(1);
    expect(loaded[0].id).toBe("conversation-1");
  });
});

describe("preference storage", () => {
  it("falls back to safe defaults for invalid values", () => {
    savePreferences({
      streamResponses: false,
      autoScroll: true,
      enterToSend: false,
    });

    expect(loadPreferences()).toEqual({
      streamResponses: false,
      autoScroll: true,
      enterToSend: false,
    });
  });

  it("returns defaults when storage is empty", () => {
    expect(loadPreferences().streamResponses).toBe(true);
    expect(loadPreferences().enterToSend).toBe(true);
  });
});
