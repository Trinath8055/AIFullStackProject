export function formatRelativeTime(value: string): string {
  const timestamp = new Date(value).getTime();
  if (!Number.isFinite(timestamp)) {
    return "Unknown";
  }
  const diffSeconds = Math.round((Date.now() - timestamp) / 1000);
  if (diffSeconds < 45) {
    return "Just now";
  }
  if (diffSeconds < 3600) {
    return `${Math.max(1, Math.round(diffSeconds / 60))}m ago`;
  }
  if (diffSeconds < 86400) {
    return `${Math.round(diffSeconds / 3600)}h ago`;
  }
  if (diffSeconds < 172800) {
    return "Yesterday";
  }
  if (diffSeconds < 604800) {
    return `${Math.round(diffSeconds / 86400)}d ago`;
  }
  return new Date(timestamp).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    year:
      new Date(timestamp).getFullYear() === new Date().getFullYear()
        ? undefined
        : "numeric",
  });
}

export function formatDateTime(value: string): string {
  const timestamp = new Date(value);
  if (Number.isNaN(timestamp.getTime())) {
    return "Unknown";
  }
  return timestamp.toLocaleString(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

export function formatPercent(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "—";
  }
  return `${(value * 100).toFixed(1)}%`;
}

export function formatDuration(seconds: number | null | undefined): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds)) {
    return "—";
  }
  if (seconds < 60) {
    return `${Math.max(0, Math.floor(seconds))}s`;
  }
  if (seconds < 3600) {
    return `${Math.floor(seconds / 60)}m ${Math.floor(seconds % 60)}s`;
  }
  if (seconds < 86400) {
    return `${Math.floor(seconds / 3600)}h ${Math.floor(
      (seconds % 3600) / 60,
    )}m`;
  }
  return `${Math.floor(seconds / 86400)}d ${Math.floor(
    (seconds % 86400) / 3600,
  )}h`;
}

export function formatNumber(value: number | null | undefined): string {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return "—";
  }
  return new Intl.NumberFormat().format(value);
}

export function truncate(value: string, length = 120): string {
  const compact = value.replace(/\s+/g, " ").trim();
  if (compact.length <= length) {
    return compact;
  }
  return `${compact.slice(0, length - 1).trimEnd()}…`;
}

export function titleFromMessage(value: string): string {
  const compact = value
    .replace(/[#*_`>]/g, "")
    .replace(/\s+/g, " ")
    .trim();
  if (!compact) {
    return "New conversation";
  }
  return compact.length > 56 ? `${compact.slice(0, 55).trimEnd()}…` : compact;
}

export function readableLabel(value: string): string {
  return value
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (character) => character.toUpperCase());
}

export function metricNumber(
  metrics: Record<string, unknown>,
  key: string,
): number | null {
  const value = metrics[key];
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}
