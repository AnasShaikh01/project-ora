import json
import time
from typing import Any
from pydantic import BaseModel, Field, ValidationError
from ora import config
from ora.context import ConversationHistory
from ora.llm import call_llm
from ora.prompts import build_prompts
from ora.schema import LLMResult, Message, NormalizedPromise, RawPromise
from ora.temporal import normalize_deadline

class ExtractionResult(BaseModel):
    message_id: str
    success: bool
    promises: list[NormalizedPromise] = Field(default_factory=list)
    rejected_predictions: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    raw_responses: list[str] = Field(default_factory=list)
    provider: str
    model: str
    prompt_version: str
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

def _strip_markdown_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned

def _parse_extraction_payload(
    raw_content: str,
) -> tuple[list[RawPromise], list[dict[str, Any]]]:
    cleaned = _strip_markdown_fences(raw_content)
    parsed_json = json.loads(cleaned)
    if not isinstance(parsed_json, dict):
        raise ValueError("Top-level JSON response must be a JSON object.")
    if "promises" not in parsed_json or not isinstance(parsed_json["promises"], list):
        raise ValueError("Top-level JSON object must contain a 'promises' list.")

    raw_items = parsed_json["promises"]
    valid_raw: list[RawPromise] = []
    schema_rejected: list[dict[str, Any]] = []

    for item in raw_items:
        try:
            valid_raw.append(RawPromise.model_validate(item))
        except ValidationError as exc:
            schema_rejected.append(
                {
                    "prediction": item,
                    "reason": f"Schema ValidationError: {exc}",
                })

    if raw_items and not valid_raw:
        raise ValueError(schema_rejected[0]["reason"])
    return valid_raw, schema_rejected

def _is_counterparty_supported(
    counterparty: str,
    message: Message,
    context_messages: list[Message],
) -> bool:
    cp_lower = counterparty.strip().lower()
    if not cp_lower:
        return False

    known_participants: set[str] = {message.sender.lower()}
    known_participants.update(r.lower() for r in message.recipients)

    corpus_parts = [message.text.lower()]
    for ctx in context_messages:
        known_participants.add(ctx.sender.lower())
        known_participants.update(r.lower() for r in ctx.recipients)
        corpus_parts.append(ctx.text.lower())

    if cp_lower in known_participants:
        return True

    combined_text = "\n".join(corpus_parts)
    return cp_lower in combined_text

def _validate_single_promise(
    raw_promise: RawPromise,
    message: Message,
    context_messages: list[Message],
) -> tuple[bool, str | None, str | None]:
    if raw_promise.owner.strip().lower() != message.sender.strip().lower():
        return (
            False,
            f"Owner '{raw_promise.owner}' does not match message sender '{message.sender}'.",
            None,)

    if raw_promise.source_span not in message.text:
        return (
            False,
            f"source_span '{raw_promise.source_span}' is not an exact substring of message text.",
            None,)

    if raw_promise.due_raw is not None and raw_promise.due_raw not in raw_promise.source_span:
        return (
            False,
            f"due_raw '{raw_promise.due_raw}' is not an exact substring of source_span '{raw_promise.source_span}'.",
            None,)

    resolved_counterparty = raw_promise.counterparty
    warning: str | None = None
    if resolved_counterparty is not None and not _is_counterparty_supported(
        resolved_counterparty, message, context_messages
    ):
        warning = (
            f"Unsupported counterparty '{resolved_counterparty}' not found in conversation context; "
            "coerced to null.")
        resolved_counterparty = None

    return True, None, resolved_counterparty if warning is None else f"__NULL_CP__:{warning}"

def _accumulate_tokens(
    current: int | None,
    addition: int | None,
) -> int | None:
    if addition is None:
        return current
    return (current or 0) + addition

def _compute_benchmark_total_latency(
    execution_elapsed: float,
    llm_latency_total: float,
    cache_hits: int,
    cache_misses: int,
    cached_llm_latency: float,
    cached_lookup_seconds: float,
) -> float:
    if cache_hits == 0:
        return round(execution_elapsed, 6)
    if cache_misses == 0:
        local_overhead = max(0.0, execution_elapsed - cached_lookup_seconds)
        return round(llm_latency_total + local_overhead, 6)
    reconstructed = max(0.0, execution_elapsed - cached_lookup_seconds) + cached_llm_latency
    return round(reconstructed, 6)

def extract_promises_from_message(
    message: Message,
    context_messages: list[Message] | None = None,
    provider: str | None = None,
    model: str | None = None,
    prompt_version: str | None = None,
    max_schema_retries: int | None = None,
    use_cache: bool | None = None,
) -> ExtractionResult:
    overall_start = time.perf_counter()

    selected_provider = (provider or config.DEFAULT_PROVIDER).strip().lower()
    selected_model = model or config.get_default_model(selected_provider)
    selected_prompt_version = (prompt_version or config.DEFAULT_PROMPT_VERSION).strip().lower()
    schema_retries = config.MAX_RETRIES if max_schema_retries is None else max_schema_retries
    ctx_list = context_messages or []

    system_prompt, base_user_prompt = build_prompts(
        current_message=message,
        context_messages=ctx_list,
        prompt_version=selected_prompt_version,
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

    parsed_promises: list[RawPromise] | None = None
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
            return ExtractionResult(
                message_id=message.id,
                success=False,
                promises=[],
                error=llm_res.error or "LLM invocation failed.",
                raw_responses=raw_responses,
                provider=selected_provider,
                model=selected_model,
                prompt_version=selected_prompt_version,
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
            parsed_promises, schema_rejected = _parse_extraction_payload(llm_res.content)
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

    if parsed_promises is None:
        exec_elapsed = time.perf_counter() - overall_start
        return ExtractionResult(
            message_id=message.id,
            success=False,
            promises=[],
            error=f"Invalid structured output after {retry_count} retry(ies): {last_parse_error}",
            raw_responses=raw_responses,
            provider=selected_provider,
            model=selected_model,
            prompt_version=selected_prompt_version,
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

    valid_promises: list[NormalizedPromise] = []
    rejected_predictions: list[dict[str, Any]] = list(schema_rejected)
    warnings: list[str] = []
    seen_keys: set[tuple[str, str | None, str, str | None, str, bool]] = set()

    for raw_item in parsed_promises:
        is_valid, reject_reason, cp_outcome = _validate_single_promise(
            raw_item, message, ctx_list
        )
        if not is_valid:
            rejected_predictions.append(
                {
                    "prediction": raw_item.model_dump(),
                    "reason": reject_reason,
                }
            )
            continue

        resolved_cp: str | None = cp_outcome
        if cp_outcome is not None and cp_outcome.startswith("__NULL_CP__:"):
            warnings.append(cp_outcome.removeprefix("__NULL_CP__:"))
            resolved_cp = None

        dedup_key = (
            message.sender.strip().lower(),
            resolved_cp.strip().lower() if resolved_cp is not None else None,
            raw_item.action.strip().lower(),
            raw_item.due_raw,
            raw_item.source_span,
            raw_item.hedged,
        )
        if dedup_key in seen_keys:
            warnings.append(f"Deduplicated identical promise prediction: '{raw_item.action}'.")
            continue
        seen_keys.add(dedup_key)

        due_iso, temporal_warning = normalize_deadline(raw_item.due_raw, message.timestamp)
        if temporal_warning:
            warnings.append(temporal_warning)

        valid_promises.append(
            NormalizedPromise(
                message_id=message.id,
                owner=message.sender.strip(),
                counterparty=resolved_cp,
                action=raw_item.action,
                due_raw=raw_item.due_raw,
                due=due_iso,
                source_span=raw_item.source_span,
                hedged=raw_item.hedged,
                confidence=raw_item.confidence,
            )
        )

    exec_elapsed = time.perf_counter() - overall_start
    return ExtractionResult(
        message_id=message.id,
        success=True,
        promises=valid_promises,
        rejected_predictions=rejected_predictions,
        warnings=warnings,
        error=None,
        raw_responses=raw_responses,
        provider=selected_provider,
        model=selected_model,
        prompt_version=selected_prompt_version,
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

def extract_dataset_split(
    messages: list[Message],
    provider: str | None = None,
    model: str | None = None,
    prompt_version: str | None = None,
    window_size: int | None = None,
    use_cache: bool | None = None,
) -> list[ExtractionResult]:
    ordered_messages = sorted(messages, key=lambda m: m.timestamp)
    history = ConversationHistory(window_size=window_size)
    results: list[ExtractionResult] = []

    for msg in ordered_messages:
        ctx = history.get_context(msg)
        result = extract_promises_from_message(
            message=msg,
            context_messages=ctx,
            provider=provider,
            model=model,
            prompt_version=prompt_version,
            use_cache=use_cache,
        )
        results.append(result)
        history.record(msg)

    return results