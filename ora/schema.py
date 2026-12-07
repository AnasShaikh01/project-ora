from typing import Literal
from pydantic import AwareDatetime, BaseModel, Field, field_validator

ClosingEventType = Literal["done", "cancelled", "rescheduled"]
PromiseStatus = Literal["pending", "rescheduled", "done", "cancelled"]


class Message(BaseModel):
    id: str
    scenario_id: str
    source: Literal["whatsapp_group", "whatsapp_1on1", "email", "call"]
    thread: str
    sender: str
    recipients: list[str] = Field(default_factory=list)
    timestamp: AwareDatetime
    text: str
    attachments: list[str] = Field(default_factory=list)


class RawPromise(BaseModel):
    owner: str
    counterparty: str | None
    action: str
    due_raw: str | None
    source_span: str
    hedged: bool
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("owner", "action")
    @classmethod
    def strip_and_require_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must be a non-empty string.")
        return cleaned

    @field_validator("source_span")
    @classmethod
    def require_verbatim_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("source_span must be a non-empty string.")
        return value

    @field_validator("counterparty")
    @classmethod
    def normalize_counterparty(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None

    @field_validator("due_raw")
    @classmethod
    def preserve_verbatim_due_raw(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            return None
        return value


class ExtractionResponse(BaseModel):
    promises: list[RawPromise]


class NormalizedPromise(BaseModel):
    message_id: str
    owner: str
    counterparty: str | None
    action: str
    due_raw: str | None
    due: str | None
    source_span: str
    hedged: bool
    confidence: float = Field(ge=0.0, le=1.0)


class LLMResult(BaseModel):
    content: str | None = None
    provider: str
    model: str
    latency_seconds: float = Field(ge=0.0)
    rate_limit_wait_seconds: float = Field(default=0.0, ge=0.0)
    request_count: int = Field(default=1, ge=1)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    success: bool
    error: str | None = None
    cache_hit: bool = False
    cache_lookup_seconds: float = Field(default=0.0, ge=0.0)


class RawClosingEvent(BaseModel):
    promise_id: str
    event: ClosingEventType
    source_span: str
    new_due_raw: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("promise_id")
    @classmethod
    def require_non_blank_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("promise_id must be a non-empty string.")
        return cleaned

    @field_validator("source_span")
    @classmethod
    def require_non_blank_span(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("source_span must be a non-empty string.")
        return value

    @field_validator("new_due_raw")
    @classmethod
    def clean_new_due_raw(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return value


class ClosingResponse(BaseModel):
    events: list[RawClosingEvent]


class NormalizedClosingEvent(BaseModel):
    message_id: str
    promise_id: str
    event: ClosingEventType
    new_due_iso: str | None = None
    source_span: str
    new_due_raw: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)


class LifecycleRecord(BaseModel):
    message_id: str
    timestamp: AwareDatetime
    event: Literal["created", "done", "cancelled", "rescheduled"]
    status_after: PromiseStatus
    due_iso: str | None = None
    source_span: str | None = None


class RegisteredPromise(NormalizedPromise):
    promise_id: str
    scenario_id: str
    source: Literal["whatsapp_group", "whatsapp_1on1", "email", "call"]
    thread: str
    created_at: AwareDatetime
    sequence_index: int = 0
    original_due: str | None = None
    original_due_raw: str | None = None
    status: PromiseStatus = "pending"
    history: list[LifecycleRecord] = Field(default_factory=list)