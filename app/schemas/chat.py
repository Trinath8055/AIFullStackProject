"""Request and response models for the Day 8 chat and status APIs."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

MAX_HISTORY_MESSAGES = 40
MAX_MESSAGE_CHARACTERS = 8000
MAX_TOTAL_CHARACTERS = 32000
MAX_CONVERSATION_ID_LENGTH = 100

_CONVERSATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,99}$")


class ChatMessage(BaseModel):
    """One message supplied by the client.

    Only ``user`` and ``assistant`` roles are accepted. The server owns the
    system prompt so a caller cannot override safety instructions.
    """

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARACTERS)

    @field_validator("content", mode="before")
    @classmethod
    def content_must_not_be_blank(cls, value: object) -> str:
        """Trim outer whitespace and reject empty messages."""
        if not isinstance(value, str):
            raise ValueError("content must be a string")
        text = value.strip()
        if not text:
            raise ValueError("content must not be blank")
        if len(text) > MAX_MESSAGE_CHARACTERS:
            raise ValueError(
                f"content must be at most {MAX_MESSAGE_CHARACTERS} characters"
            )
        return text


class ChatRequest(BaseModel):
    """A bounded conversation; the final message must come from the user."""

    messages: list[ChatMessage] = Field(
        min_length=1,
        description="Conversation history ending with a user message.",
    )
    conversation_id: str | None = Field(
        default=None,
        max_length=MAX_CONVERSATION_ID_LENGTH,
        description="Optional client conversation identifier for logs.",
    )

    @field_validator("conversation_id", mode="before")
    @classmethod
    def conversation_id_must_be_safe(cls, value: object) -> str | None:
        """Accept a bounded identifier or null."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("conversation_id must be a string or null")
        text = value.strip()
        if not text:
            return None
        if not _CONVERSATION_ID_PATTERN.fullmatch(text):
            raise ValueError(
                "conversation_id must start with a letter or digit and contain "
                "only letters, digits, '.', '_', ':', or '-'"
            )
        return text

    @model_validator(mode="after")
    def conversation_must_be_bounded(self) -> "ChatRequest":
        """Enforce history limits and require a final user turn."""
        if len(self.messages) > MAX_HISTORY_MESSAGES:
            raise ValueError(
                "messages must contain at most "
                f"{MAX_HISTORY_MESSAGES} messages"
            )
        if self.messages[-1].role != "user":
            raise ValueError("the final message must have role 'user'")
        total_characters = sum(
            len(message.content) for message in self.messages
        )
        if total_characters > MAX_TOTAL_CHARACTERS:
            raise ValueError(
                "conversation is too large; submit at most "
                f"{MAX_TOTAL_CHARACTERS} characters"
            )
        return self


class ChatUsage(BaseModel):
    """Provider token usage when it is available."""

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class AssistantMessage(BaseModel):
    """The assistant message returned by the synchronous endpoint."""

    role: Literal["assistant"] = "assistant"
    content: str


class ChatResponse(BaseModel):
    """Structured response for ``POST /chat``."""

    id: str
    model: str
    message: AssistantMessage
    finish_reason: str
    usage: ChatUsage | None = None
    created_at: str
    request_id: str | None = None


class LLMConfigResponse(BaseModel):
    """Non-secret LLM configuration for status displays and settings."""

    provider: Literal["openai-compatible"] = "openai-compatible"
    configured: bool
    model: str
    base_url_host: str
    temperature: float
    max_tokens: int
    timeout_seconds: float
    max_retries: int
    streaming: bool = True
    max_history_messages: int
    max_message_characters: int
    max_total_characters: int
    system_prompt_configured: bool


class ApplicationStatus(BaseModel):
    """Application identity and process uptime."""

    version: str
    environment: Literal["local"] = "local"
    uptime_seconds: int = Field(ge=0)


class LLMStatus(BaseModel):
    """LLM provider status without credentials."""

    status: Literal["ready", "not_configured", "misconfigured"]
    configured: bool
    model: str | None = None
    provider_host: str | None = None
    streaming: bool = True
    detail: str | None = None


class ClassifierStatus(BaseModel):
    """Active ticket-classifier status."""

    status: Literal["ready", "unavailable", "uninitialized"]
    active_version_id: str | None = None
    architecture: str | None = None
    artifact_exists: bool | None = None
    detail: str | None = None


class ReviewQueueStatus(BaseModel):
    """Local human review queue status."""

    status: Literal["ready", "unavailable"]
    pending_count: int | None = Field(default=None, ge=0)
    total_count: int | None = Field(default=None, ge=0)
    detail: str | None = None


class SystemStatusResponse(BaseModel):
    """Consolidated, non-secret system health for the dashboard."""

    status: Literal["ok", "degraded"]
    application: ApplicationStatus
    llm: LLMStatus
    classifier: ClassifierStatus
    review_queue: ReviewQueueStatus
    checked_at: str
