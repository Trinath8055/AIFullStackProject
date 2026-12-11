import type {
  AnalysisSummary,
  ApiChatMessage,
  ChatCompletionResponse,
  HealthResponse,
  LLMConfig,
  ModelInfo,
  ModelVersionsResponse,
  ReviewQueueRecord,
  SystemConfig,
  SystemStatus,
} from "../types/api";

const RAW_API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";
export const API_BASE = RAW_API_BASE.replace(/\/+$/, "");

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly retryable: boolean;
  readonly retryAfterSeconds?: number;
  readonly requestId?: string;

  constructor(
    message: string,
    status = 0,
    code = "api_error",
    options: {
      retryable?: boolean;
      retryAfterSeconds?: number;
      requestId?: string;
    } = {},
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.retryable = options.retryable ?? (status === 0 || status >= 500);
    this.retryAfterSeconds = options.retryAfterSeconds;
    this.requestId = options.requestId;
  }
}

export function apiUrl(path: string): string {
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null
    ? (value as Record<string, unknown>)
    : null;
}

function validationMessage(detail: unknown): string | null {
  if (typeof detail === "string") {
    return detail;
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const first = asRecord(detail[0]);
    if (first && typeof first.msg === "string") {
      return first.msg;
    }
    return "Please check the request and try again.";
  }
  return null;
}

export async function readApiError(response: Response): Promise<ApiError> {
  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  const record = asRecord(payload);
  const error = record ? asRecord(record.error) : null;
  if (error) {
    const retryAfter = Number(error.retry_after_seconds);
    return new ApiError(
      typeof error.message === "string"
        ? error.message
        : "The request could not be completed.",
      response.status,
      typeof error.code === "string" ? error.code : "api_error",
      {
        retryable: Boolean(error.retryable),
        retryAfterSeconds: Number.isFinite(retryAfter)
          ? retryAfter
          : undefined,
        requestId:
          typeof error.request_id === "string" ? error.request_id : undefined,
      },
    );
  }
  const detail = record?.detail;
  return new ApiError(
    validationMessage(detail) ??
      `The request failed with status ${response.status}.`,
    response.status,
    response.status === 422 ? "validation_error" : "api_error",
  );
}

async function request<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  let response: Response;
  try {
    response = await fetch(apiUrl(path), {
      ...init,
      headers: {
        Accept: "application/json",
        ...(init.body ? { "Content-Type": "application/json" } : {}),
        ...init.headers,
      },
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw error;
    }
    throw new ApiError(
      "Unable to reach the API. Check that the FastAPI server is running.",
      0,
      "network_error",
      { retryable: true },
    );
  }
  if (!response.ok) {
    throw await readApiError(response);
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export function sendChat(
  messages: ApiChatMessage[],
  conversationId: string | undefined,
  signal: AbortSignal,
): Promise<ChatCompletionResponse> {
  return request<ChatCompletionResponse>("/chat", {
    method: "POST",
    body: JSON.stringify({
      messages,
      ...(conversationId ? { conversation_id: conversationId } : {}),
    }),
    signal,
  });
}

export function getLLMConfig(signal?: AbortSignal): Promise<LLMConfig> {
  return request<LLMConfig>("/chat/config", { signal });
}

export function getSystemStatus(signal?: AbortSignal): Promise<SystemStatus> {
  return request<SystemStatus>("/system/status", { signal });
}

export function getSystemConfig(signal?: AbortSignal): Promise<SystemConfig> {
  return request<SystemConfig>("/system/config", { signal });
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return request<HealthResponse>("/health", { signal });
}

export function getModelInfo(signal?: AbortSignal): Promise<ModelInfo> {
  return request<ModelInfo>("/model-info", { signal });
}

export function getModelVersions(
  signal?: AbortSignal,
): Promise<ModelVersionsResponse> {
  return request<ModelVersionsResponse>("/models/versions", { signal });
}

export function getReviewQueue(
  signal?: AbortSignal,
): Promise<ReviewQueueRecord[]> {
  return request<ReviewQueueRecord[]>("/review-queue", { signal });
}

export function getAnalysisSummary(
  signal?: AbortSignal,
): Promise<AnalysisSummary> {
  return request<AnalysisSummary>("/analysis/summary", { signal });
}
