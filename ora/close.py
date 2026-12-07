import json
import re
import time
from typing import Any
from pydantic import BaseModel, Field, ValidationError
from ora import config
from ora.extract import (
    _accumulate_tokens,
    _compute_benchmark_total_latency,
    _strip_markdown_fences,
)
from ora.llm import call_llm
from ora.prompts import build_closing_prompts
from ora.registry import ACTIVE_STATUSES, PromiseRegistry
from ora.schema import (
    LLMResult,
    Message,
    NormalizedClosingEvent,
    RawClosingEvent,
    RegisteredPromise,
)
from ora.temporal import normalize_deadline

_FUTURE_ONLY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\babhi\s+\d+\s*(?:mins?|minutes?)\s*(?:mein|me)\b", re.IGNORECASE),
    re.compile(r"\bin\s+\d+\s*(?:mins?|minutes?|hrs?|hours?)\b", re.IGNORECASE),
    re.compile(
        r"\b(?:"
        r"kar\s+raha\s+hu|kar\s+rahi\s+hu|bhej\s+dunga|bhej\s+dungi|share\s+karunga|"
        r"(?:i\s+will|i'll|will)\s+(?:send|share|upload|push|email|update|deploy|merge|fix|complete|check|do)"
        r")\b",
        re.IGNORECASE,
    ),
)

class ClosingResult(BaseModel):
    message_id: str
    success: bool
    skipped_llm: bool = False
    candidate_count: int = 0
    events: list[NormalizedClosingEvent] = Field(default_factory=list)
    rejected_predictions: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    raw_responses: list[str] = Field(default_factory=list)
    provider: str
    model: str
    total_latency_seconds: float = Field(ge=0.0)
    execution_latency_seconds: float = Field(default=0.0, ge=0.0)
    llm_latency_seconds: float = Field(ge=0.0)
    rate_limit_wait_seconds: float = Field(default=0.0, ge=0.0)
    request_count: int = Field(default=0, ge=0)
    live_request_count: int = Field(default=0, ge=0)
    retry_count: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    cache_misses: int = Field(default=0, ge=0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)


def retrieve_candidate_promises(
    message: Message,
    registry: PromiseRegistry,
    context_messages: list[Message] | None = None,
) -> list[RegisteredPromise]:
    participants: set[str] = {message.sender}
    participants.update(message.recipients)
    if context_messages:
        for ctx in context_messages:
            participants.add(ctx.sender)
            participants.update(ctx.recipients)

    return registry.retrieve_active(
        scenario_id=message.scenario_id,
        before_timestamp=message.timestamp,
        participants=participants,
    )

def _parse_closing_payload(
    raw_content: str,
) -> tuple[list[RawClosingEvent], list[dict[str, Any]]]:
    cleaned = _strip_markdown_fences(raw_content)
    parsed_json = json.loads(cleaned)
    if not isinstance(parsed_json, dict):
        raise ValueError("Top-level JSON response must be a JSON object.")
    if "events" not in parsed_json or not isinstance(parsed_json["events"], list):
        raise ValueError("Top-level JSON object must contain an 'events' list.")

    raw_items = parsed_json["events"]
    valid_raw: list[RawClosingEvent] = []
    schema_rejected: list[dict[str, Any]] = []

    for item in raw_items:
        try:
            valid_raw.append(RawClosingEvent.model_validate(item))
        except ValidationError as exc:
            schema_rejected.append(
                {
                    "prediction": item,
                    "reason": f"Schema ValidationError: {exc}",
                })

    if raw_items and not valid_raw:
        raise ValueError(schema_rejected[0]["reason"])
    return valid_raw, schema_rejected


def _is_evidence_grounded(
    raw_event: RawClosingEvent,
    message: Message,
) -> bool:
    span = raw_event.source_span
    if not span.strip():
        return False
    if span in message.text:
        return True
    if message.attachments and span in message.attachments:
        return True
    return False


def _contradicts_event(
    raw_event: RawClosingEvent,
    message: Message,
) -> str | None:
    if raw_event.event in {"done", "cancelled"} and raw_event.new_due_raw is not None:
        return f"Event '{raw_event.event}' must not include 'new_due_raw'."

    if raw_event.event == "done":
        span_lower = raw_event.source_span.lower()
        if any(pat.search(span_lower) for pat in _FUTURE_ONLY_PATTERNS):
            return (
                f"Contradiction: source_span '{raw_event.source_span}' expresses future intent "
                "rather than a completed action."
            )

    if raw_event.event == "rescheduled":
        if raw_event.new_due_raw is None:
            return "Rescheduled event requires a non-empty 'new_due_raw'."
        if (
            raw_event.new_due_raw not in message.text
            and raw_event.new_due_raw not in raw_event.source_span
        ):
            return (
                f"new_due_raw '{raw_event.new_due_raw}' is not an exact substring of "
                "message text or source_span.")

    return None


def _validate_single_event(
    raw_event: RawClosingEvent,
    message: Message,
    candidate_map: dict[str, RegisteredPromise],
    registry: PromiseRegistry,
) -> tuple[bool, str | None, str | None]:
    target = candidate_map.get(raw_event.promise_id)
    if target is None:
        existing = registry.get(raw_event.promise_id)
        if existing is not None and existing.status not in ACTIVE_STATUSES:
            return (
                False,
                f"Promise '{raw_event.promise_id}' is already closed ('{existing.status}').",
                None,)
        return (
            False,
            f"Invalid or out-of-scope promise_id '{raw_event.promise_id}'.",
            None,)

    if target.status not in ACTIVE_STATUSES:
        return (
            False,
            f"Promise '{raw_event.promise_id}' is no longer active ('{target.status}').",
            None,)

    if not _is_evidence_grounded(raw_event, message):
        return (
            False,
            f"Unsupported evidence: source_span '{raw_event.source_span}' is not an exact text substring or attachment filename.",
            None,)

    contradiction = _contradicts_event(raw_event, message)
    if contradiction is not None:
        return False, contradiction, None

    if raw_event.event == "rescheduled":
        new_due_iso, temporal_warning = normalize_deadline(
            raw_event.new_due_raw,
            message.timestamp,)
        if new_due_iso is None:
            return (
                False,
                f"Could not normalize rescheduled deadline '{raw_event.new_due_raw}' relative to {message.timestamp.isoformat()}.",
                None,)
        return True, None, f"{new_due_iso}||{temporal_warning or ''}"

    return True, None, None


def _apply_event_to_registry(
    event: NormalizedClosingEvent,
    message: Message,
    registry: PromiseRegistry,
) -> None:
    if event.event == "done":
        registry.complete(
            promise_id=event.promise_id,
            message_id=message.id,
            timestamp=message.timestamp,
            source_span=event.source_span,
        )
    elif event.event == "cancelled":
        registry.cancel(
            promise_id=event.promise_id,
            message_id=message.id,
            timestamp=message.timestamp,
            source_span=event.source_span,
        )
    elif event.event == "rescheduled":
        assert event.new_due_iso is not None
        registry.reschedule(
            promise_id=event.promise_id,
            message_id=message.id,
            timestamp=message.timestamp,
            new_due_iso=event.new_due_iso,
            new_due_raw=event.new_due_raw,
            source_span=event.source_span,
        )


def detect_closing_events(
    message: Message,
    registry: PromiseRegistry,
    context_messages: list[Message] | None = None,
    provider: str | None = None,
    model: str | None = None,
    max_schema_retries: int | None = None,
    use_cache: bool | None = None,
    apply_updates: bool = True,
) -> ClosingResult:
    overall_start = time.perf_counter()

    selected_provider = (provider or config.DEFAULT_PROVIDER).strip().lower()
    selected_model = model or config.get_default_model(selected_provider)
    schema_retries = config.MAX_RETRIES if max_schema_retries is None else max_schema_retries
    ctx_list = context_messages or []

    candidates = retrieve_candidate_promises(
        message=message,
        registry=registry,
        context_messages=ctx_list,
    )

    if not candidates:
        exec_elapsed = round(time.perf_counter() - overall_start, 6)
        return ClosingResult(
            message_id=message.id,
            success=True,
            skipped_llm=True,
            candidate_count=0,
            events=[],
            provider=selected_provider,
            model=selected_model,
            total_latency_seconds=exec_elapsed,
            execution_latency_seconds=exec_elapsed,
            llm_latency_seconds=0.0,
        )

    candidate_map = {p.promise_id: p for p in candidates}
    system_prompt, base_user_prompt = build_closing_prompts(
        current_message=message,
        candidate_promises=candidates,
        context_messages=ctx_list,
    )

    current_user_prompt = base_user_prompt
    raw_responses: list[str] = []
    llm_latency_total = 0.0
    cached_llm_latency = 0.0
    cached_lookup_seconds = 0.0
    rate_limit_wait_total = 0.0
    total_requests = 0
    live_requests = 0
    retry_count = 0
    cache_hits = 0
    cache_misses = 0
    total_input_tokens: int | None = None
    total_output_tokens: int | None = None

    parsed_events: list[RawClosingEvent] | None = None
    schema_rejected: list[dict[str, Any]] = []
    last_parse_error: str | None = None

    for attempt in range(schema_retries + 1):
        if attempt > 0:
            retry_count += 1

        llm_res: LLMResult = call_llm(
            system_prompt=system_prompt,
            user_prompt=current_user_prompt,
            provider=selected_provider,
            model=selected_model,
            use_cache=use_cache,
        )

        llm_latency_total += llm_res.latency_seconds
        rate_limit_wait_total += llm_res.rate_limit_wait_seconds
        total_requests += llm_res.request_count
        total_input_tokens = _accumulate_tokens(total_input_tokens, llm_res.input_tokens)
        total_output_tokens = _accumulate_tokens(total_output_tokens, llm_res.output_tokens)

        if llm_res.cache_hit:
            cache_hits += 1
            cached_llm_latency += llm_res.latency_seconds
            cached_lookup_seconds += llm_res.cache_lookup_seconds
        else:
            cache_misses += 1
            live_requests += llm_res.request_count

        if llm_res.content is not None:
            raw_responses.append(llm_res.content)

        if not llm_res.success or llm_res.content is None:
            exec_elapsed = time.perf_counter() - overall_start
            return ClosingResult(
                message_id=message.id,
                success=False,
                skipped_llm=False,
                candidate_count=len(candidates),
                events=[],
                error=llm_res.error or "LLM invocation failed.",
                raw_responses=raw_responses,
                provider=selected_provider,
                model=selected_model,
                total_latency_seconds=_compute_benchmark_total_latency(
                    exec_elapsed,
                    llm_latency_total,
                    cache_hits,
                    cache_misses,
                    cached_llm_latency,
                    cached_lookup_seconds,
                ),
                execution_latency_seconds=round(exec_elapsed, 6),
                llm_latency_seconds=round(llm_latency_total, 6),
                rate_limit_wait_seconds=round(rate_limit_wait_total, 6),
                request_count=total_requests,
                live_request_count=live_requests,
                retry_count=retry_count,
                cache_hits=cache_hits,
                cache_misses=cache_misses,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
            )

        try:
            parsed_events, schema_rejected = _parse_closing_payload(llm_res.content)
            last_parse_error = None
            break
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_parse_error = f"{type(exc).__name__}: {exc}"
            if attempt < schema_retries:
                current_user_prompt = (
                    f"{base_user_prompt}\n\n"
                    "### SCHEMA CORRECTION REQUIRED\n"
                    "Your previous output failed JSON/schema validation with the following error:\n"
                    f"{last_parse_error}\n"
                    "Return ONLY a single valid JSON object matching the exact schema."
                )

    if parsed_events is None:
        exec_elapsed = time.perf_counter() - overall_start
        return ClosingResult(
            message_id=message.id,
            success=False,
            skipped_llm=False,
            candidate_count=len(candidates),
            events=[],
            error=f"Invalid structured output after {retry_count} retry(ies): {last_parse_error}",
            raw_responses=raw_responses,
            provider=selected_provider,
            model=selected_model,
            total_latency_seconds=_compute_benchmark_total_latency(
                exec_elapsed,
                llm_latency_total,
                cache_hits,
                cache_misses,
                cached_llm_latency,
                cached_lookup_seconds,
            ),
            execution_latency_seconds=round(exec_elapsed, 6),
            llm_latency_seconds=round(llm_latency_total, 6),
            rate_limit_wait_seconds=round(rate_limit_wait_total, 6),
            request_count=total_requests,
            live_request_count=live_requests,
            retry_count=retry_count,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
        )

    valid_events: list[NormalizedClosingEvent] = []
    rejected_predictions: list[dict[str, Any]] = list(schema_rejected)
    warnings: list[str] = []
    seen_promise_ids: set[str] = set()

    for raw_item in parsed_events:
        if raw_item.promise_id in seen_promise_ids:
            rejected_predictions.append(
                {
                    "prediction": raw_item.model_dump(),
                    "reason": f"Duplicate event for promise_id '{raw_item.promise_id}' in the same message.",
                }
            )
            continue

        is_valid, reject_reason, due_outcome = _validate_single_event(
            raw_item,
            message,
            candidate_map,
            registry,
        )
        if not is_valid:
            rejected_predictions.append(
                {
                    "prediction": raw_item.model_dump(),
                    "reason": reject_reason,
                }
            )
            continue

        new_due_iso: str | None = None
        if due_outcome is not None:
            iso_part, warn_part = due_outcome.split("||", 1)
            new_due_iso = iso_part or None
            if warn_part:
                warnings.append(warn_part)

        normalized_event = NormalizedClosingEvent(
            message_id=message.id,
            promise_id=raw_item.promise_id,
            event=raw_item.event,
            new_due_iso=new_due_iso,
            source_span=raw_item.source_span,
            new_due_raw=raw_item.new_due_raw,
            confidence=raw_item.confidence,
        )

        if apply_updates:
            _apply_event_to_registry(normalized_event, message, registry)

        seen_promise_ids.add(raw_item.promise_id)
        valid_events.append(normalized_event)

    exec_elapsed = time.perf_counter() - overall_start
    return ClosingResult(
        message_id=message.id,
        success=True,
        skipped_llm=False,
        candidate_count=len(candidates),
        events=valid_events,
        rejected_predictions=rejected_predictions,
        warnings=warnings,
        error=None,
        raw_responses=raw_responses,
        provider=selected_provider,
        model=selected_model,
        total_latency_seconds=_compute_benchmark_total_latency(
            exec_elapsed,
            llm_latency_total,
            cache_hits,
            cache_misses,
            cached_llm_latency,
            cached_lookup_seconds,
        ),
        execution_latency_seconds=round(exec_elapsed, 6),
        llm_latency_seconds=round(llm_latency_total, 6),
        rate_limit_wait_seconds=round(rate_limit_wait_total, 6),
        request_count=total_requests,
        live_request_count=live_requests,
        retry_count=retry_count,
        cache_hits=cache_hits,
        cache_misses=cache_misses,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
    )