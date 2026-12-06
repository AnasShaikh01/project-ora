from pathlib import Path
import pytest
from ora import config, llm
from ora.cache import (
    generate_cache_key,
    get_cache_path,
    load_cached_response,
    save_cached_response,
)
from ora.llm import call_llm
from ora.schema import LLMResult

def _sample_result(
    provider: str = "groq",
    model: str = "openai/gpt-oss-20b",
    content: str | None = '{"promises": [{"owner": "Rahul"}]}',
    success: bool = True,
    latency_seconds: float = 1.45,
    rate_limit_wait_seconds: float = 0.75,
    input_tokens: int | None = 510,
    output_tokens: int | None = 42,
    request_count: int = 1,
    error: str | None = None,
) -> LLMResult:
    return LLMResult(
        content=content,
        provider=provider,
        model=model,
        latency_seconds=latency_seconds,
        rate_limit_wait_seconds=rate_limit_wait_seconds,
        request_count=request_count,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        success=success,
        error=error,
    )

def test_identical_requests_generate_identical_cache_keys() -> None:
    key1 = generate_cache_key(
        provider="groq",
        model="openai/gpt-oss-20b",
        system_prompt="System v2",
        user_prompt="Target message: kal bhej dunga",
        temperature=0.0,
        max_tokens=1024,
        options={"response_format": "json_object"},
        cache_version=1,
    )
    key2 = generate_cache_key(
        provider="groq",
        model="openai/gpt-oss-20b",
        system_prompt="System v2",
        user_prompt="Target message: kal bhej dunga",
        temperature=0.0,
        max_tokens=1024,
        options={"response_format": "json_object"},
        cache_version=1,
    )
    assert key1 == key2
    assert len(key1) == 64

def test_different_providers_generate_different_keys() -> None:
    base = dict(
        model="shared-model",
        system_prompt="System v2",
        user_prompt="Target message",
        temperature=0.0,
        max_tokens=1024,
        options={},
    )
    assert generate_cache_key(provider="groq", **base) != generate_cache_key(
        provider="ollama", **base
    )

def test_different_models_generate_different_keys() -> None:
    base = dict(
        provider="groq",
        system_prompt="System v2",
        user_prompt="Target message",
        temperature=0.0,
        max_tokens=1024,
        options={},
    )
    assert generate_cache_key(model="openai/gpt-oss-20b", **base) != generate_cache_key(
        model="llama-3.3-70b-versatile", **base)

def test_different_prompts_generate_different_keys() -> None:
    base = dict(
        provider="groq",
        model="openai/gpt-oss-20b",
        temperature=0.0,
        max_tokens=1024,
        options={},
    )
    k_v1 = generate_cache_key(system_prompt="System v1", user_prompt="Msg A", **base)
    k_v2 = generate_cache_key(system_prompt="System v2", user_prompt="Msg A", **base)
    k_msg_b = generate_cache_key(system_prompt="System v2", user_prompt="Msg B", **base)
    assert k_v1 != k_v2
    assert k_v2 != k_msg_b

def test_different_generation_settings_generate_different_keys() -> None:
    base = dict(
        provider="ollama",
        model="qwen2.5:1.5b",
        system_prompt="System v2",
        user_prompt="Msg A",
    )
    k_default = generate_cache_key(
        temperature=0.0, max_tokens=1024, options={"num_ctx": 8192, "num_gpu": 0}, **base)
    k_temp = generate_cache_key(
        temperature=0.2, max_tokens=1024, options={"num_ctx": 8192, "num_gpu": 0}, **base)
    k_tokens = generate_cache_key(
        temperature=0.0, max_tokens=2048, options={"num_ctx": 8192, "num_gpu": 0}, **base)
    k_ctx = generate_cache_key(
        temperature=0.0, max_tokens=1024, options={"num_ctx": 4096, "num_gpu": 0}, **base)
    assert len({k_default, k_temp, k_tokens, k_ctx}) == 4


def test_successful_response_can_be_saved_and_retrieved(tmp_path: Path) -> None:
    key = generate_cache_key("groq", "openai/gpt-oss-20b", "sys", "usr", 0.0, 1024)
    original = _sample_result()

    saved_path = save_cached_response(key, original, cache_dir=tmp_path, cache_version=1)
    assert saved_path is not None
    assert saved_path == tmp_path / "groq" / f"{key}.json"
    assert saved_path.is_file()

    loaded = load_cached_response("groq", key, cache_dir=tmp_path, cache_version=1)
    assert loaded is not None
    assert loaded.success is True
    assert loaded.content == original.content
    assert loaded.cache_hit is True

def test_missing_cache_entry_returns_cache_miss(tmp_path: Path) -> None:
    missing_key = "0" * 64
    loaded = load_cached_response("ollama", missing_key, cache_dir=tmp_path, cache_version=1)
    assert loaded is None

def test_corrupted_cache_file_is_handled_safely(tmp_path: Path) -> None:
    key = generate_cache_key("ollama", "qwen2.5:1.5b", "sys", "usr", 0.0, 1024)
    path = get_cache_path("ollama", key, cache_dir=tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{corrupted json :::", encoding="utf-8")

    loaded = load_cached_response("ollama", key, cache_dir=tmp_path, cache_version=1)
    assert loaded is None

def test_failed_llm_responses_are_not_cached(tmp_path: Path) -> None:
    key = generate_cache_key("groq", "openai/gpt-oss-20b", "sys", "usr", 0.0, 1024)
    failed = _sample_result(
        content=None,
        success=False,
        error="RateLimitError: 429",)

    saved = save_cached_response(key, failed, cache_dir=tmp_path, cache_version=1)
    assert saved is None
    assert not get_cache_path("groq", key, cache_dir=tmp_path).exists()


def test_malformed_json_responses_are_rejected_and_fenced_valid_json_is_cached(
    tmp_path: Path,
) -> None:
    bad_key = generate_cache_key("ollama", "qwen2.5:1.5b", "sys", "bad_json", 0.0, 1024)
    malformed = _sample_result(
        provider="ollama",
        model="qwen2.5:1.5b",
        content='{"promises": [{"owner": "Rahul", broken',
        success=True,
    )
    assert save_cached_response(bad_key, malformed, cache_dir=tmp_path, cache_version=1) is None
    assert not get_cache_path("ollama", bad_key, cache_dir=tmp_path).exists()

    # Non-dict JSON (e.g., list) is also rejected
    list_key = generate_cache_key("ollama", "qwen2.5:1.5b", "sys", "list_json", 0.0, 1024)
    list_resp = _sample_result(
        provider="ollama",
        model="qwen2.5:1.5b",
        content='["not", "an", "object"]',
        success=True,
    )
    assert save_cached_response(list_key, list_resp, cache_dir=tmp_path, cache_version=1) is None

    # Valid JSON wrapped in Markdown fences (even with semantically wrong predictions) is cached
    fenced_key = generate_cache_key("ollama", "qwen2.5:1.5b", "sys", "fenced_json", 0.0, 1024)
    fenced_content = '```json\n{"promises": [{"owner": "WrongOwner", "source_span": "ungrounded"}]}\n```'
    fenced_resp = _sample_result(
        provider="ollama",
        model="qwen2.5:1.5b",
        content=fenced_content,
        success=True,
    )
    saved = save_cached_response(fenced_key, fenced_resp, cache_dir=tmp_path, cache_version=1)
    assert saved is not None

    loaded = load_cached_response("ollama", fenced_key, cache_dir=tmp_path, cache_version=1)
    assert loaded is not None
    assert loaded.content == fenced_content

def test_storage_failure_is_handled_safely_without_crashing(tmp_path: Path) -> None:
    # Create a regular file where the cache root directory is expected, forcing mkdir/write OSError
    blocked_cache_dir = tmp_path / "not_a_directory"
    blocked_cache_dir.write_text("blocker", encoding="utf-8")

    key = generate_cache_key("groq", "openai/gpt-oss-20b", "sys", "usr", 0.0, 1024)
    result = _sample_result()

    saved = save_cached_response(key, result, cache_dir=blocked_cache_dir, cache_version=1)
    assert saved is None

def test_empty_promises_list_is_cached_successfully(tmp_path: Path) -> None:
    key = generate_cache_key("ollama", "qwen2.5:1.5b", "sys", "usr", 0.0, 1024)
    valid_negative = _sample_result(
        provider="ollama",
        model="qwen2.5:1.5b",
        content='{"promises": []}',
        success=True,
    )

    saved = save_cached_response(key, valid_negative, cache_dir=tmp_path, cache_version=1)
    assert saved is not None

    loaded = load_cached_response("ollama", key, cache_dir=tmp_path, cache_version=1)
    assert loaded is not None
    assert loaded.success is True
    assert loaded.content == '{"promises": []}'


def test_original_latency_and_token_counts_are_preserved(tmp_path: Path) -> None:
    key = generate_cache_key("groq", "openai/gpt-oss-20b", "sys", "usr", 0.0, 1024)
    original = _sample_result(
        latency_seconds=5.4321,
        rate_limit_wait_seconds=3.21,
        input_tokens=1420,
        output_tokens=188,
        request_count=2,
    )

    save_cached_response(key, original, cache_dir=tmp_path, cache_version=1)
    loaded = load_cached_response("groq", key, cache_dir=tmp_path, cache_version=1)

    assert loaded is not None
    assert loaded.latency_seconds == 5.4321
    assert loaded.rate_limit_wait_seconds == 3.21
    assert loaded.input_tokens == 1420
    assert loaded.output_tokens == 188
    assert loaded.request_count == 2

def test_cache_hit_avoids_calling_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "CACHE_ENABLED", True)
    monkeypatch.setattr(config, "GROQ_API_KEY", "test-key")

    calls = {"count": 0}

    def fake_invoke_groq(**kwargs) -> LLMResult:
        calls["count"] += 1
        return _sample_result(
            content='{"promises": []}',
            latency_seconds=2.5,
            input_tokens=300,
            output_tokens=20,
        )

    monkeypatch.setattr(llm, "_invoke_groq", fake_invoke_groq)

    first = call_llm("sys prompt", "user prompt", provider="groq")
    assert first.success is True
    assert first.cache_hit is False
    assert calls["count"] == 1

    second = call_llm("sys prompt", "user prompt", provider="groq")
    assert second.success is True
    assert second.cache_hit is True
    assert second.latency_seconds == 2.5
    assert second.input_tokens == 300
    assert second.output_tokens == 20
    assert calls["count"] == 1

def test_disabled_caching_bypasses_reads_and_writes_even_when_populated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "CACHE_ENABLED", True)

    calls = {"count": 0}

    def fake_invoke_ollama(**kwargs) -> LLMResult:
        calls["count"] += 1
        return _sample_result(
            provider="ollama",
            model="qwen2.5:1.5b",
            content=f'{{"promises": [], "call": {calls["count"]}}}',
        )

    monkeypatch.setattr(llm, "_invoke_ollama", fake_invoke_ollama)

    # Populate cache first
    populated = call_llm("sys", "usr", provider="ollama", use_cache=True)
    assert populated.cache_hit is False
    assert calls["count"] == 1

    # Bypass already populated cache with use_cache=False
    bypassed = call_llm("sys", "usr", provider="ollama", use_cache=False)
    assert bypassed.cache_hit is False
    assert calls["count"] == 2
    assert bypassed.content == '{"promises": [], "call": 2}'

    # Subsequent cached read still returns the originally cached entry (not overwritten by bypassed call)
    cached_again = call_llm("sys", "usr", provider="ollama", use_cache=True)
    assert cached_again.cache_hit is True
    assert cached_again.content == '{"promises": [], "call": 1}'
    assert calls["count"] == 2

def test_incompatible_cache_version_is_ignored(tmp_path: Path) -> None:
    key = generate_cache_key(
        "groq", "openai/gpt-oss-20b", "sys", "usr", 0.0, 1024, cache_version=1)
    save_cached_response(key, _sample_result(), cache_dir=tmp_path, cache_version=1)

    loaded_v2 = load_cached_response("groq", key, cache_dir=tmp_path, cache_version=2)
    assert loaded_v2 is None