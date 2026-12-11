import type { ReactNode } from "react";

type BadgeTone =
  | "neutral"
  | "brand"
  | "success"
  | "warning"
  | "danger"
  | "outline";

interface BadgeProps {
  tone?: BadgeTone;
  dot?: boolean;
  children: ReactNode;
  className?: string;
}

export function Badge({
  tone = "neutral",
  dot = false,
  children,
  className = "",
}: BadgeProps) {
  return (
    <span className={`badge badge--${tone}${className ? ` ${className}` : ""}`}>
      {dot ? <span className="badge__dot" aria-hidden="true" /> : null}
      {children}
    </span>
  );
}

export function StatusDot({
  tone = "success",
  pulse = false,
}: {
  tone?: "success" | "warning" | "danger" | "neutral";
  pulse?: boolean;
}) {
  return (
    <span
      className={`status-dot status-dot--${tone}${
        pulse ? " status-dot--pulse" : ""
      }`}
      aria-hidden="true"
    />
  );
}
