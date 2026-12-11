import { describe, expect, it, vi } from "vitest";
import { createSSEParser, type SSEFrame } from "../lib/sse";

describe("createSSEParser", () => {
  it("parses complete events with names, ids, and multi-line data", () => {
    const frames: SSEFrame[] = [];
    const parser = createSSEParser((frame) => frames.push(frame));

    parser.push("event: meta\nid: 7\ndata: {\"ok\":true}\n\n");
    parser.push("event: delta\ndata: line one\ndata: line two\n\n");
    parser.flush();

    expect(frames).toEqual([
      { event: "meta", id: "7", data: '{"ok":true}' },
      { event: "delta", data: "line one\nline two" },
    ]);
  });

  it("buffers events split across transport chunks and normalizes CRLF", () => {
    const frames: SSEFrame[] = [];
    const parser = createSSEParser((frame) => frames.push(frame));

    parser.push('event: del');
    parser.push('ta\r\ndata: {"delta":"Hel');
    parser.push('lo"}\r\n\r\nevent: done\r\ndata: {"content":"Hello"}\r\n\r\n');
    parser.flush();

    expect(frames).toHaveLength(2);
    expect(frames[0].event).toBe("delta");
    expect(JSON.parse(frames[0].data)).toEqual({ delta: "Hello" });
    expect(frames[1].event).toBe("done");
  });

  it("ignores comments and flushes a final unterminated block", () => {
    const onFrame = vi.fn();
    const parser = createSSEParser(onFrame);

    parser.push(": keep-alive\n\n");
    parser.push('event: done\ndata: {"content":"ok"}');
    parser.flush();

    expect(onFrame).toHaveBeenCalledTimes(1);
    expect(onFrame).toHaveBeenCalledWith({
      event: "done",
      data: '{"content":"ok"}',
    });
  });

  it("defaults the event name to message", () => {
    const frames: SSEFrame[] = [];
    const parser = createSSEParser((frame) => frames.push(frame));

    parser.push('data: {"delta":"hi"}\n\n');
    parser.flush();

    expect(frames[0].event).toBe("message");
  });
});
