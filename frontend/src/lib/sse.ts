import { ApiError, apiUrl, readApiError } from "./api";
import type { ApiChatMessage, ChatUsage } from "../types/api";

export interface SSEFrame {
  event: string;
  data: string;
  id?: string;
}

export interface SSEParser {
  push(chunk: string): void;
  flush(): void;
}

export function createSSEParser(onFrame: (frame: SSEFrame) => void): SSEParser {
  let buffer = "";

  const parseBlock = (block: string): void => {
    if (!block.trim()) {
      return;
    }
    let event = "message";
    let id: string | undefined;
    const dataLines: string[] = [];

    for (const line of block.split("\n")) {
      if (line.startsWith(":")) {
        continue;
      }
      const colon = line.indexOf(":");
      const field = colon === -1 ? line : line.slice(0, colon);
      let value = colon === -1 ? "" : line.slice(colon + 1);
      if (value.startsWith(" ")) {
        value = value.slice(1);
      }
      if (field === "event") {
        event = value || "message";
      } else if (field === "data") {
        dataLines.push(value);
      } else if (field === "id") {
        id = value;
      }
    }

    if (dataLines.length > 0) {
      onFrame({ event, data: dataLines.join("\n"), ...(id ? { id } : {}) });
    }
  };

  return {
    push(chunk: string) {
      buffer += chunk;
      buffer = buffer.replace(/\r\n/g, "\n");
      let boundary = buffer.indexOf("\n\n");
      while (boundary !== -1) {
        const block = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        parseBlock(block);
        boundary = buffer.indexOf("\n\n");
      }
    },
    flush() {
      const remaining = buffer.replace(/\r/g, "\n");
      buffer = "";
      if (remaining.trim()) {
        parseBlock(remaining);
      }
    },
  };
}

export type ChatStreamEvent =
  | {
      type: "meta";
      model: string;
      created_at: string;
      request_id?: string;
    }
  | { type: "delta"; index: number; delta: string }
  | {
      type: "done";
      id: string;
      model: string;
      content: string;
      finish_reason: string;
      usage?: ChatUsage | null;
      created_at: string;
      request_id?: string;
    }
  | {
      type: "error";
      code: string;
      message: string;
      retryable: boolean;
      retry_after_seconds?: number;
      partial_content?: boolean;
      request_id?: string;
    };

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null
    ? (value as Record<string, unknown>)
    : null;
}

function parseFrame(frame: SSEFrame): ChatStreamEvent | null {
  let payload: Record<string, unknown>;
  try {
    const parsed = JSON.parse(frame.data) as unknown;
    const record = asRecord(parsed);
    if (!record) {
      throw new Error("not an object");
    }
    payload = record;
  } catch {
    throw new ApiError(
      "The assistant stream sent an invalid message.",
      0,
      "stream_protocol_error",
      { retryable: true },
    );
  }

  if (frame.event === "delta") {
    if (typeof payload.delta !== "string") {
      throw new ApiError(
        "The assistant stream sent an invalid delta.",
        0,
        "stream_protocol_error",
        { retryable: true },
      );
    }
    return {
      type: "delta",
      index: typeof payload.index === "number" ? payload.index : 0,
      delta: payload.delta,
    };
  }

  if (frame.event === "meta") {
    return {
      type: "meta",
      model: typeof payload.model === "string" ? payload.model : "assistant",
      created_at:
        typeof payload.created_at === "string" ? payload.created_at : "",
      request_id:
        typeof payload.request_id === "string" ? payload.request_id : undefined,
    };
  }

  if (frame.event === "done") {
    if (typeof payload.content !== "string") {
      throw new ApiError(
        "The assistant stream ended without a usable response.",
        0,
        "stream_protocol_error",
        { retryable: true },
      );
    }
    return {
      type: "done",
      id: typeof payload.id === "string" ? payload.id : "stream",
      model: typeof payload.model === "string" ? payload.model : "assistant",
      content: payload.content,
      finish_reason:
        typeof payload.finish_reason === "string"
          ? payload.finish_reason
          : "stop",
      usage: asRecord(payload.usage) as ChatUsage | null,
      created_at:
        typeof payload.created_at === "string" ? payload.created_at : "",
      request_id:
        typeof payload.request_id === "string" ? payload.request_id : undefined,
    };
  }

  if (frame.event === "error") {
    const retryAfter = Number(payload.retry_after_seconds);
    return {
      type: "error",
      code:
        typeof payload.code === "string" ? payload.code : "llm_stream_error",
      message:
        typeof payload.message === "string"
          ? payload.message
          : "The assistant stream stopped unexpectedly.",
      retryable: Boolean(payload.retryable),
      retry_after_seconds: Number.isFinite(retryAfter)
        ? retryAfter
        : undefined,
      partial_content: Boolean(payload.partial_content),
      request_id:
        typeof payload.request_id === "string" ? payload.request_id : undefined,
    };
  }

  return null;
}

export interface StreamChatOptions {
  messages: ApiChatMessage[];
  conversationId?: string;
  signal: AbortSignal;
  onEvent: (event: ChatStreamEvent) => void;
}

export async function streamChat({
  messages,
  conversationId,
  signal,
  onEvent,
}: StreamChatOptions): Promise<void> {
  let response: Response;
  try {
    response = await fetch(apiUrl("/chat/stream"), {
      method: "POST",
      headers: {
        Accept: "text/event-stream",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        messages,
        ...(conversationId ? { conversation_id: conversationId } : {}),
      }),
      signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw error;
    }
    throw new ApiError(
      "Unable to reach the AI stream. Check that the API is running.",
      0,
      "network_error",
      { retryable: true },
    );
  }

  if (!response.ok) {
    throw await readApiError(response);
  }
  if (!response.body) {
    throw new ApiError(
      "This browser could not read the streaming response.",
      0,
      "stream_unsupported",
      { retryable: false },
    );
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let completed = false;
  let failed = false;

  const parser = createSSEParser((frame) => {
    const event = parseFrame(frame);
    if (!event) {
      return;
    }
    if (event.type === "done") {
      completed = true;
    }
    if (event.type === "error") {
      failed = true;
    }
    onEvent(event);
  });

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      parser.push(decoder.decode(value, { stream: true }));
    }
    parser.push(decoder.decode());
    parser.flush();
  } catch (error) {
    await reader.cancel().catch(() => undefined);
    throw error;
  } finally {
    reader.releaseLock();
  }

  if (!completed && !failed && !signal.aborted) {
    throw new ApiError(
      "The AI stream ended before the response was complete. Please retry.",
      0,
      "stream_incomplete",
      { retryable: true },
    );
  }
}
