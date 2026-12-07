import re
import time
from typing import Any
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    Groq,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
)
import httpx
from ora import config
from ora.schema import LLMResult
from ora.cache import generate_cache_key, load_cached_response, save_cached_response

_RETRY_AFTER_MSG_RE = re.compile(
    r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s|m)\b",
    re.IGNORECASE,
)
_HEADER_DURATION_RE = re.compile(
    r"^(?:(\d+(?:\.\d+)?)m)?(\d+(?:\.\d+)?)s$",
    re.IGNORECASE,
)
_RATE_LIMIT_SAFETY_MARGIN_SECONDS: float = 0.5
_TRANSIENT_OLLAMA_STATUS_CODES: set[int] = {408, 429, 500, 502, 503, 504}


def _parse_header_seconds(raw_header: str | None) -> float | None:
    if not raw_header:
        return None
    val = raw_header.strip()
    try:
        parsed = float(val)
        return parsed if parsed > 0 else None
    except ValueError:
        pass

    match = _HEADER_DURATION_RE.match(val)
    if match:
        minutes = float(match.group(1) or 0.0)
        seconds = float(match.group(2) or 0.0)
        total = minutes * 60.0 + seconds
        return total if total > 0 else None
    return None


def _extract_rate_limit_wait(exc: RateLimitError, rate_limit_attempt: int) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)

    header_wait: float | None = None
    if headers is not None:
        header_wait = _parse_header_seconds(headers.get("retry-after"))
        if header_wait is None:
            header_wait = _parse_header_seconds(headers.get("x-ratelimit-reset-tokens"))

    if header_wait is not None:
        return header_wait + _RATE_LIMIT_SAFETY_MARGIN_SECONDS

    msg_match = _RETRY_AFTER_MSG_RE.search(str(exc))
    if msg_match:
        amount = float(msg_match.group(1))
        unit = msg_match.group(2).lower()
        if unit == "ms":
            seconds = amount / 1000.0
        elif unit == "m":
            seconds = amount * 60.0
        else:
            seconds = amount
        if seconds > 0:
            return seconds + _RATE_LIMIT_SAFETY_MARGIN_SECONDS

    return 2.0 * (2**rate_limit_attempt)

def _is_daily_quota_exhausted(exc: RateLimitError) -> bool:
    msg = str(exc).lower()
    if (
        "tokens per day" in msg
        or "(tpd)" in msg
        or "daily token limit" in msg
        or "quota exceeded" in msg
    ):
        return True

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        rem_tokens = headers.get("x-ratelimit-remaining-tokens")
        if rem_tokens is not None and str(rem_tokens).strip() == "0":
            reset_tokens = _parse_header_seconds(headers.get("x-ratelimit-reset-tokens"))
            if reset_tokens is not None and reset_tokens > 300:
                return True
    return False

def _extract_ollama_error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                return str(err.get("message") or err)
            if err:
                return str(err)
    except Exception:
        pass
    text = response.text.strip()
    return text[:300] if text else f"HTTP {response.status_code}"


def _invoke_groq(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
) -> LLMResult:
    config.validate_provider_config("groq")

    target_model = model or config.HOSTED_MODEL
    target_temp = config.TEMPERATURE if temperature is None else temperature
    target_max_tokens = config.MAX_OUTPUT_TOKENS if max_tokens is None else max_tokens
    target_timeout = config.REQUEST_TIMEOUT if timeout is None else timeout
    transient_retry_limit = config.MAX_RETRIES if max_retries is None else max_retries
    rate_limit_retry_limit = config.RATE_LIMIT_MAX_RETRIES
    max_total_wait = config.MAX_TOTAL_RATE_LIMIT_WAIT_SECONDS

    client = Groq(api_key=config.GROQ_API_KEY, timeout=target_timeout, max_retries=0)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    use_json_mode = True
    json_fallback_used = False
    transient_attempts = 0
    rate_limit_attempts = 0
    total_requests = 0
    rate_limit_wait_total = 0.0
    total_input_tokens: int | None = None
    total_output_tokens: int | None = None
    last_error: str | None = None

    overall_start = time.perf_counter()

    while True:
        request_kwargs: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": target_temp,
            "max_tokens": target_max_tokens,
        }
        if use_json_mode:
            request_kwargs["response_format"] = {"type": "json_object"}

        total_requests += 1
        response = None
        try:
            response = client.chat.completions.create(**request_kwargs)
        except BadRequestError as exc:
            err_msg = str(exc)
            if (
                use_json_mode
                and not json_fallback_used
                and ("response_format" in err_msg or "json_object" in err_msg)
            ):
                use_json_mode = False
                json_fallback_used = True
                continue
            return LLMResult(
                content=None,
                provider="groq",
                model=target_model,
                latency_seconds=round(time.perf_counter() - overall_start, 6),
                rate_limit_wait_seconds=round(rate_limit_wait_total, 6),
                request_count=total_requests,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                success=False,
                error=f"BadRequestError after {total_requests} request(s): {err_msg}",
            )
        except (AuthenticationError, PermissionDeniedError, NotFoundError) as exc:
            return LLMResult(
                content=None,
                provider="groq",
                model=target_model,
                latency_seconds=round(time.perf_counter() - overall_start, 6),
                rate_limit_wait_seconds=round(rate_limit_wait_total, 6),
                request_count=total_requests,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                success=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        except RateLimitError as exc:
            if _is_daily_quota_exhausted(exc):
                return LLMResult(
                    content=None,
                    provider="groq",
                    model=target_model,
                    latency_seconds=round(time.perf_counter() - overall_start, 6),
                    rate_limit_wait_seconds=round(rate_limit_wait_total, 6),
                    request_count=total_requests,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    success=False,
                    error=f"QuotaExhaustedError (TPD): {exc}",
                )
            last_error = f"RateLimitError: {exc}"
            if rate_limit_attempts >= rate_limit_retry_limit:
                break
            wait_seconds = _extract_rate_limit_wait(exc, rate_limit_attempts)
            remaining_wait_budget = max_total_wait - rate_limit_wait_total
            if remaining_wait_budget <= 0 or wait_seconds > remaining_wait_budget:
                last_error = (
                    f"{last_error} (required wait {wait_seconds:.2f}s exceeds remaining "
                    f"rate-limit wait cap of {max_total_wait:.2f}s)"
                )
                break
            sleep_start = time.perf_counter()
            time.sleep(wait_seconds)
            rate_limit_wait_total += time.perf_counter() - sleep_start
            rate_limit_attempts += 1
            continue
        except (APITimeoutError, APIConnectionError, APIStatusError) as exc:
            if isinstance(exc, APIStatusError) and exc.status_code < 500:
                return LLMResult(
                    content=None,
                    provider="groq",
                    model=target_model,
                    latency_seconds=round(time.perf_counter() - overall_start, 6),
                    rate_limit_wait_seconds=round(rate_limit_wait_total, 6),
                    request_count=total_requests,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    success=False,
                    error=f"APIStatusError ({exc.status_code}): {exc}",
                )
            last_error = f"{type(exc).__name__}: {exc}"
            if transient_attempts >= transient_retry_limit:
                break
            time.sleep(0.5 * (2**transient_attempts))
            transient_attempts += 1
            continue
        except Exception as exc:
            return LLMResult(
                content=None,
                provider="groq",
                model=target_model,
                latency_seconds=round(time.perf_counter() - overall_start, 6),
                rate_limit_wait_seconds=round(rate_limit_wait_total, 6),
                request_count=total_requests,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                success=False,
                error=f"UnexpectedError ({type(exc).__name__}): {exc}",
            )

        usage = getattr(response, "usage", None)
        if usage is not None:
            prompt_tok = getattr(usage, "prompt_tokens", None)
            comp_tok = getattr(usage, "completion_tokens", None)
            if prompt_tok is not None:
                total_input_tokens = (total_input_tokens or 0) + int(prompt_tok)
            if comp_tok is not None:
                total_output_tokens = (total_output_tokens or 0) + int(comp_tok)

        choice = response.choices[0] if response.choices else None
        finish_reason = getattr(choice, "finish_reason", None)
        content = choice.message.content if (choice and choice.message) else None

        if finish_reason == "length":
            return LLMResult(
                content=content,
                provider="groq",
                model=target_model,
                latency_seconds=round(time.perf_counter() - overall_start, 6),
                rate_limit_wait_seconds=round(rate_limit_wait_total, 6),
                request_count=total_requests,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                success=False,
                error=f"Response truncated (finish_reason='length') after {total_requests} request(s).",
            )

        if content is None or not content.strip():
            last_error = "Model returned an empty response."
            if transient_attempts >= transient_retry_limit:
                break
            time.sleep(0.5 * (2**transient_attempts))
            transient_attempts += 1
            continue

        return LLMResult(
            content=content,
            provider="groq",
            model=target_model,
            latency_seconds=round(time.perf_counter() - overall_start, 6),
            rate_limit_wait_seconds=round(rate_limit_wait_total, 6),
            request_count=total_requests,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
            success=True,
            error=None,
        )

    return LLMResult(
        content=None,
        provider="groq",
        model=target_model,
        latency_seconds=round(time.perf_counter() - overall_start, 6),
        rate_limit_wait_seconds=round(rate_limit_wait_total, 6),
        request_count=total_requests,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        success=False,
        error=f"{last_error or 'Groq inference failed'} (after {total_requests} request(s))",
    )


def _invoke_ollama(
    system_prompt: str,
    user_prompt: str,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    num_ctx: int = config.OLLAMA_NUM_CTX,
    num_gpu: int = config.OLLAMA_NUM_GPU,
) -> LLMResult:
    config.validate_provider_config("ollama")

    target_model = model or config.LOCAL_MODEL
    target_temp = config.TEMPERATURE if temperature is None else temperature
    target_max_tokens = config.MAX_OUTPUT_TOKENS if max_tokens is None else max_tokens
    target_timeout = config.OLLAMA_TIMEOUT_SECONDS if timeout is None else timeout
    retry_limit = config.OLLAMA_MAX_RETRIES if max_retries is None else max_retries

    base_url = config.OLLAMA_BASE_URL.rstrip("/")
    url = f"{base_url}/api/chat"
    payload: dict[str, Any] = {
        "model": target_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": target_temp,
            "num_predict": target_max_tokens,
            "num_ctx": num_ctx,
            "num_gpu": num_gpu,
        },
    }

    start_time = time.perf_counter()
    request_count = 0
    total_input_tokens: int | None = None
    total_output_tokens: int | None = None
    last_error: str | None = None

    for attempt in range(retry_limit + 1):
        request_count += 1
        try:
            with httpx.Client(timeout=target_timeout) as client:
                response = client.post(url, json=payload)

            if response.status_code == 404:
                err_detail = _extract_ollama_error_message(response)
                last_error = f"ModelNotFoundError: '{target_model}' is not available in Ollama ({err_detail})."
                break

            if response.status_code in _TRANSIENT_OLLAMA_STATUS_CODES:
                err_detail = _extract_ollama_error_message(response)
                last_error = f"TemporaryServerError ({response.status_code}): {err_detail}"
                if attempt < retry_limit:
                    continue
                break

            if response.status_code >= 400:
                err_detail = _extract_ollama_error_message(response)
                if "not found" in err_detail.lower():
                    last_error = f"ModelNotFoundError: '{target_model}' is not available in Ollama ({err_detail})."
                else:
                    last_error = f"OllamaHTTPError ({response.status_code}): {err_detail}"
                break

            data = response.json()
            if not isinstance(data, dict):
                last_error = "InvalidResponseStructure: expected JSON object from Ollama."
                break

            if "error" in data and data["error"]:
                err_detail = str(data["error"])
                if "not found" in err_detail.lower():
                    last_error = f"ModelNotFoundError: '{target_model}' is not available in Ollama ({err_detail})."
                else:
                    last_error = f"OllamaError: {err_detail}"
                break

            raw_prompt_tokens = data.get("prompt_eval_count")
            raw_eval_tokens = data.get("eval_count")
            if raw_prompt_tokens is not None:
                total_input_tokens = (total_input_tokens or 0) + int(raw_prompt_tokens)
            if raw_eval_tokens is not None:
                total_output_tokens = (total_output_tokens or 0) + int(raw_eval_tokens)

            message_obj = data.get("message")
            if not isinstance(message_obj, dict) or "content" not in message_obj:
                last_error = "InvalidResponseStructure: missing 'message.content' field."
                break

            content = message_obj.get("content")
            done = data.get("done")
            done_reason = data.get("done_reason")
            resolved_model = str(data.get("model") or target_model)

            if done is not True or done_reason == "length":
                reason_text = (
                    f"done_reason='{done_reason}'"
                    if done_reason == "length"
                    else f"done={done!r}, done_reason={done_reason!r}"
                )
                return LLMResult(
                    success=False,
                    content=content if isinstance(content, str) else None,
                    provider="ollama",
                    model=resolved_model,
                    latency_seconds=round(time.perf_counter() - start_time, 6),
                    rate_limit_wait_seconds=0.0,
                    request_count=request_count,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    error=f"TruncatedGeneration: incomplete Ollama response ({reason_text}).",
                )

            if not isinstance(content, str) or not content.strip():
                last_error = "EmptyResponse: Ollama returned empty message content."
                if attempt < retry_limit:
                    continue
                break

            return LLMResult(
                success=True,
                content=content,
                provider="ollama",
                model=resolved_model,
                latency_seconds=round(time.perf_counter() - start_time, 6),
                rate_limit_wait_seconds=0.0,
                request_count=request_count,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                error=None,
            )

        except httpx.TimeoutException as exc:
            last_error = f"TimeoutError: Ollama request timed out after {target_timeout}s ({exc})."
            if attempt < retry_limit:
                continue
        except httpx.ConnectError as exc:
            last_error = (
                f"ConnectionError: Could not connect to Ollama at {base_url}. "
                f"Ensure 'ollama serve' is running ({exc})."
            )
            break
        except httpx.RequestError as exc:
            last_error = f"RequestError: Failed communicating with Ollama ({exc})."
            break
        except ValueError as exc:
            last_error = f"InvalidResponseStructure: malformed JSON body from Ollama ({exc})."
            break

    return LLMResult(
        success=False,
        content=None,
        provider="ollama",
        model=target_model,
        latency_seconds=round(time.perf_counter() - start_time, 6),
        rate_limit_wait_seconds=0.0,
        request_count=request_count,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        error=last_error or "Unknown Ollama invocation failure.",
    )


def call_llm(
    system_prompt: str,
    user_prompt: str,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    use_cache: bool | None = None,
) -> LLMResult:
    selected_provider = (provider or config.DEFAULT_PROVIDER).strip().lower()
    if selected_provider not in {"groq", "ollama"}:
        raise ValueError(f"Unsupported provider '{selected_provider}'. Expected 'groq' or 'ollama'.")

    resolved_model = model or config.get_default_model(selected_provider)
    resolved_temp = config.TEMPERATURE if temperature is None else temperature
    resolved_max_tokens = config.MAX_OUTPUT_TOKENS if max_tokens is None else max_tokens
    cache_active = config.CACHE_ENABLED if use_cache is None else use_cache

    if selected_provider == "groq":
        generation_options: dict[str, Any] = {"response_format": "json_object"}
    else:
        generation_options = {
            "format": "json",
            "stream": False,
            "num_ctx": config.OLLAMA_NUM_CTX,
            "num_gpu": config.OLLAMA_NUM_GPU,
        }

    cache_key: str | None = None
    if cache_active:
        cache_key = generate_cache_key(
            provider=selected_provider,
            model=resolved_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=resolved_temp,
            max_tokens=resolved_max_tokens,
            options=generation_options,
        )
        lookup_start = time.perf_counter()
        cached_result = load_cached_response(provider=selected_provider, cache_key=cache_key)
        lookup_elapsed = round(time.perf_counter() - lookup_start, 6)
        if cached_result is not None:
            return cached_result.model_copy(
                update={
                    "cache_hit": True,
                    "cache_lookup_seconds": lookup_elapsed,
                }
            )

    config.validate_provider_config(selected_provider)

    if selected_provider == "groq":
        result = _invoke_groq(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=resolved_model,
            temperature=resolved_temp,
            max_tokens=resolved_max_tokens,
            timeout=timeout,
            max_retries=max_retries,
        )
    else:
        result = _invoke_ollama(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=resolved_model,
            temperature=resolved_temp,
            max_tokens=resolved_max_tokens,
            timeout=timeout,
            max_retries=max_retries,
        )

    if cache_active and cache_key is not None and result.success:
        save_cached_response(cache_key=cache_key, result=result)

    return result