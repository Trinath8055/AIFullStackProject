export type MessageRole = "user" | "assistant";

export interface ApiChatMessage {
  role: MessageRole;
  content: string;
}

export interface ChatUsage {
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  total_tokens?: number | null;
}

export interface ChatCompletionResponse {
  id: string;
  model: string;
  message: {
    role: "assistant";
    content: string;
  };
  finish_reason: string;
  usage?: ChatUsage | null;
  created_at: string;
  request_id?: string | null;
}

export interface LLMConfig {
  provider: "openai-compatible";
  configured: boolean;
  model: string;
  base_url_host: string;
  temperature: number;
  max_tokens: number;
  timeout_seconds: number;
  max_retries: number;
  streaming: boolean;
  max_history_messages: number;
  max_message_characters: number;
  max_total_characters: number;
  system_prompt_configured: boolean;
}

export interface HealthResponse {
  status: string;
  message: string;
  total_tickets: number;
}

export interface ModelInfo {
  model_version: string;
  active_version_id: string;
  latest_registered_version_id: string;
  artifact_path: string;
  artifact_exists: boolean;
  architecture: string;
  classes: string[];
  dataset_version: string;
  training_time: string;
  metrics_summary: Record<string, unknown>;
  review_threshold: number;
  confidence_threshold: number;
  queue_threshold: number;
  supported_labels: string[];
  total_registered_versions: number;
  model_metadata_path: string;
  application_version: string;
  updated_at: string;
}

export interface ModelVersion {
  version_id: string;
  training_time: string;
  dataset_version: string;
  metrics_summary: Record<string, unknown>;
  artifact_path: string;
  active: boolean;
}

export interface ModelVersionsResponse {
  active_version_id: string | null;
  versions: ModelVersion[];
}

export interface ReviewQueueRecord {
  ticket_id: string;
  text: string;
  predicted_category: string;
  confidence: number;
  source: string;
  suggested_label: string | null;
  status: "pending" | "approved" | "rejected" | "deferred";
  reviewer: string | null;
  review_comment: string | null;
  created_at: string;
  reviewed_at: string | null;
}

export interface ClassAccuracy {
  total: number;
  correct: number;
  accuracy: number | null;
}

export interface AnalysisSummary {
  total_validation_samples: number;
  correct_predictions: number;
  incorrect_predictions: number;
  overall_accuracy: number | null;
  class_wise_accuracy: Record<string, ClassAccuracy>;
  common_misclassification_pairs: Array<{
    actual: string;
    predicted: string;
    count: number;
  }>;
  low_confidence_count: number;
  low_confidence_examples: unknown[];
  review_threshold: number;
  validation_source: string;
  model: string;
}

export interface SystemStatus {
  status: "ok" | "degraded";
  application: {
    version: string;
    environment: string;
    uptime_seconds: number;
  };
  llm: {
    status: "ready" | "not_configured" | "misconfigured";
    configured: boolean;
    model?: string | null;
    provider_host?: string | null;
    streaming: boolean;
    detail?: string | null;
  };
  classifier: {
    status: "ready" | "unavailable" | "uninitialized";
    active_version_id?: string | null;
    architecture?: string | null;
    artifact_exists?: boolean | null;
    detail?: string | null;
  };
  review_queue: {
    status: "ready" | "unavailable";
    pending_count?: number | null;
    total_count?: number | null;
    detail?: string | null;
  };
  checked_at: string;
}

export interface SystemConfig {
  application_version: string;
  config_source: string;
  review_threshold: number;
  queue_threshold: number;
  max_batch_size: number;
  log_level: string;
  cors_origin_count: number;
}

export type UIMessageStatus = "complete" | "streaming" | "error" | "stopped";

export interface UIMessage extends ApiChatMessage {
  id: string;
  createdAt: string;
  status: UIMessageStatus;
  error?: string;
}

export interface Conversation {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  messages: UIMessage[];
}

export interface ChatPreferences {
  streamResponses: boolean;
  autoScroll: boolean;
  enterToSend: boolean;
}
