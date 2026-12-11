import {
  useEffect,
  useRef,
  type FormEvent,
  type KeyboardEvent,
} from "react";
import { ArrowUp, Square } from "lucide-react";

interface ChatComposerProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  busy: boolean;
  streaming: boolean;
  enterToSend: boolean;
  maxLength: number;
  placeholder?: string;
}

export function ChatComposer({
  value,
  onChange,
  onSubmit,
  onStop,
  busy,
  streaming,
  enterToSend,
  maxLength,
  placeholder = "Ask about a ticket, policy, or customer reply…",
}: ChatComposerProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const trimmed = value.trim();
  const tooLong = value.length > maxLength;
  const canSend = trimmed.length > 0 && !tooLong && !busy;
  const countVisible = value.length > maxLength * 0.75;

  useEffect(() => {
    const element = textareaRef.current;
    if (!element) {
      return;
    }
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, 168)}px`;
  }, [value]);

  const submit = () => {
    if (!canSend) {
      return;
    }
    onSubmit();
    window.requestAnimationFrame(() => textareaRef.current?.focus());
  };

  const onFormSubmit = (event: FormEvent) => {
    event.preventDefault();
    submit();
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key !== "Enter" || event.nativeEvent.isComposing) {
      return;
    }
    if (event.metaKey || event.ctrlKey) {
      event.preventDefault();
      submit();
      return;
    }
    if (enterToSend && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  };

  const hint = enterToSend
    ? "Enter to send · Shift + Enter for a new line"
    : "Ctrl + Enter to send · Enter for a new line";

  return (
    <form className="chat-composer" onSubmit={onFormSubmit}>
      <div className="composer-box">
        <textarea
          ref={textareaRef}
          rows={1}
          value={value}
          onChange={(event) => onChange(event.target.value)}
          onKeyDown={onKeyDown}
          placeholder={placeholder}
          aria-label="Message the assistant"
          maxLength={maxLength}
          disabled={busy && !streaming}
        />
        <div className="composer__footer">
          <span className="composer__hint">{hint}</span>
          <div className="composer__tools">
            {countVisible ? (
              <span
                className={`composer__count${
                  tooLong ? " composer__count--warn" : ""
                }`}
              >
                {value.length.toLocaleString()} / {maxLength.toLocaleString()}
              </span>
            ) : null}
            {busy ? (
              <button
                type="button"
                className="stop-btn"
                onClick={onStop}
                title="Stop generating"
              >
                <Square size={11} fill="currentColor" aria-hidden="true" />
                Stop
              </button>
            ) : (
              <button
                type="submit"
                className="send-btn"
                disabled={!canSend}
                aria-label="Send message"
                title="Send message"
              >
                <ArrowUp size={17} />
              </button>
            )}
          </div>
        </div>
      </div>
    </form>
  );
}
