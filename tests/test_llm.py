from types import SimpleNamespace
from typing import Any
import httpx
import pytest
from ora import config, llm
from ora.llm import _invoke_ollama, call_llm

class _MockHttpxClient:
    def __init__(self, handler, captured_requests: list[dict[str, Any]], timeout: float = 0.0):
        self._handler = handler
        self._captured = captured_requests
        self._timeout = timeout

    def __enter__(self) -> "_MockHttpxClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None

    def post(
        self,
        url: str,
        json: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        self._captured.append(
            {"url": url, "json": json, "headers": headers, "timeout": self._timeout}
        )
        return self._handler(url, json or {})


def _ollama_ok_payload(
    content: str = '{"promises": []}',
    model: str = config.LOCAL_MODEL,
    prompt_eval_count: int = 412,
    eval_count: int = 38,
    done: bool = True,
    done_reason: str = "stop",
) -> dict[str, Any]:
    return {
        "model": model,
        "created_at": "2026-12-06T16:00:00Z",
        "message": {"role": "assistant", "content": content},
        "done": done,
        "done_reason": done_reason,
        "total_duration": 2_500_000_000,
        "load_duration": 500_000_000,
        "prompt_eval_count": prompt_eval_count,
        "eval_count": eval_count,
    }


def test_ollama_success_and_cpu_request_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    def handler(url: str, payload: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200,
            json=_ollama_ok_payload(
                content='{"promises": [{"owner": "Rahul"}]}',
                prompt_eval_count=620,
                eval_count=45,
            ),
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda timeout=0.0: _MockHttpxClient(handler, captured, timeout=timeout),
    )

    result = _invoke_ollama(
        system_prompt="Extract promises as JSON.",
        user_prompt="Target message: kal bhej dunga",
        model=config.LOCAL_MODEL,
    )

    assert result.success is True
    assert result.provider == "ollama"
    assert result.model == config.LOCAL_MODEL
    assert result.content == '{"promises": [{"owner": "Rahul"}]}'
    assert result.input_tokens == 620
    assert result.output_tokens == 45
    assert result.rate_limit_wait_seconds == 0.0
    assert result.request_count == 1
    assert result.error is None

    assert len(captured) == 1
    req = captured[0]
    assert req["url"] == f"{config.OLLAMA_BASE_URL.rstrip('/')}/api/chat"
    assert req["timeout"] == config.OLLAMA_TIMEOUT_SECONDS
    body = req["json"]
    assert body["model"] == config.LOCAL_MODEL
    assert body["stream"] is False
    assert body["format"] == "json"
    assert body["messages"] == [
        {"role": "system", "content": "Extract promises as JSON."},
        {"role": "user", "content": "Target message: kal bhej dunga"},
    ]
    assert body["options"]["temperature"] == 0.0
    assert body["options"]["num_predict"] == config.MAX_OUTPUT_TOKENS
    assert body["options"]["num_ctx"] == config.OLLAMA_NUM_CTX
    assert body["options"]["num_gpu"] == 0


def test_ollama_timeout_retries_once_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []
    attempts = {"count": 0}

    def handler(url: str, payload: dict[str, Any]) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise httpx.ReadTimeout("timed out", request=httpx.Request("POST", url))
        return httpx.Response(200, json=_ollama_ok_payload(), request=httpx.Request("POST", url))

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda timeout=0.0: _MockHttpxClient(handler, captured, timeout=timeout),
    )

    result = _invoke_ollama("sys", "usr", max_retries=1)

    assert result.success is True
    assert result.request_count == 2
    assert result.rate_limit_wait_seconds == 0.0


def test_ollama_timeout_exhausts_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    def handler(url: str, payload: dict[str, Any]) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=httpx.Request("POST", url))

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda timeout=0.0: _MockHttpxClient(handler, captured, timeout=timeout),
    )

    result = _invoke_ollama("sys", "usr", max_retries=1)

    assert result.success is False
    assert result.request_count == 2
    assert result.error is not None
    assert "TimeoutError" in result.error


def test_ollama_temporary_server_error_retries_once(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []
    attempts = {"count": 0}

    def handler(url: str, payload: dict[str, Any]) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(
                503,
                json={"error": "server busy"},
                request=httpx.Request("POST", url),
            )
        return httpx.Response(200, json=_ollama_ok_payload(), request=httpx.Request("POST", url))

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda timeout=0.0: _MockHttpxClient(handler, captured, timeout=timeout),
    )

    result = _invoke_ollama("sys", "usr", max_retries=1)

    assert result.success is True
    assert result.request_count == 2


def test_ollama_empty_response_retries_once_and_accumulates_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []
    attempts = {"count": 0}

    def handler(url: str, payload: dict[str, Any]) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(
                200,
                json=_ollama_ok_payload(
                    content="   ",
                    prompt_eval_count=300,
                    eval_count=5,
                ),
                request=httpx.Request("POST", url),
            )
        return httpx.Response(
            200,
            json=_ollama_ok_payload(
                content='{"promises": []}',
                prompt_eval_count=300,
                eval_count=15,
            ),
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda timeout=0.0: _MockHttpxClient(handler, captured, timeout=timeout),
    )

    result = _invoke_ollama("sys", "usr", max_retries=1)

    assert result.success is True
    assert result.request_count == 2
    assert result.content == '{"promises": []}'
    assert result.input_tokens == 600
    assert result.output_tokens == 20


def test_ollama_server_unavailable_returns_clear_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def handler(url: str, payload: dict[str, Any]) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=httpx.Request("POST", url))

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda timeout=0.0: _MockHttpxClient(handler, captured, timeout=timeout),
    )

    result = _invoke_ollama("sys", "usr", max_retries=1)

    assert result.success is False
    assert result.request_count == 1
    assert result.error is not None
    assert "ConnectionError" in result.error
    assert "ollama serve" in result.error


def test_ollama_model_unavailable_returns_model_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def handler(url: str, payload: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": "model 'qwen2.5:1.5b' not found, try pulling it first"},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda timeout=0.0: _MockHttpxClient(handler, captured, timeout=timeout),
    )

    result = _invoke_ollama("sys", "usr", model=config.LOCAL_MODEL, max_retries=1)

    assert result.success is False
    assert result.request_count == 1
    assert result.error is not None
    assert "ModelNotFoundError" in result.error


def test_ollama_invalid_response_structure_returns_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def handler(url: str, payload: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200,
            json={"model": config.LOCAL_MODEL, "done": True},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda timeout=0.0: _MockHttpxClient(handler, captured, timeout=timeout),
    )

    result = _invoke_ollama("sys", "usr", max_retries=1)

    assert result.success is False
    assert result.request_count == 1
    assert result.error is not None
    assert "InvalidResponseStructure" in result.error


def test_ollama_truncated_generation_and_done_false_return_explicit_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def handler_length(url: str, payload: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200,
            json=_ollama_ok_payload(
                content='{"promises": [{"owner": "Rahul"',
                done=True,
                done_reason="length",
            ),
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda timeout=0.0: _MockHttpxClient(handler_length, captured, timeout=timeout),
    )

    res_length = _invoke_ollama("sys", "usr", max_retries=1)
    assert res_length.success is False
    assert res_length.request_count == 1
    assert res_length.error is not None
    assert "TruncatedGeneration" in res_length.error

    def handler_done_false(url: str, payload: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200,
            json=_ollama_ok_payload(
                content='{"promises": []}',
                done=False,
                done_reason=None,
            ),
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda timeout=0.0: _MockHttpxClient(handler_done_false, captured, timeout=timeout),
    )

    res_done_false = _invoke_ollama("sys", "usr", max_retries=1)
    assert res_done_false.success is False
    assert res_done_false.error is not None
    assert "TruncatedGeneration" in res_done_false.error


def test_call_llm_routing_for_ollama_and_groq(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    def handler(url: str, payload: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200,
            json=_ollama_ok_payload(content='{"promises": []}'),
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda timeout=0.0: _MockHttpxClient(handler, captured, timeout=timeout),
    )

    ollama_res = call_llm("sys", "usr", provider="ollama")
    assert ollama_res.success is True
    assert ollama_res.provider == "ollama"
    assert ollama_res.model == config.LOCAL_MODEL

    class _FakeGroqCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                model=kwargs["model"],
                choices=[
                    SimpleNamespace(
                        finish_reason="stop",
                        message=SimpleNamespace(content='{"promises": []}'),
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=120, completion_tokens=12),
            )

    class _FakeGroqClient:
        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=_FakeGroqCompletions())

    monkeypatch.setattr(config, "GROQ_API_KEY", "test-groq-key")
    monkeypatch.setattr(llm, "Groq", _FakeGroqClient)

    groq_res = call_llm("sys", "usr", provider="groq")
    assert groq_res.success is True
    assert groq_res.provider == "groq"
    assert groq_res.model == config.HOSTED_MODEL
    assert groq_res.input_tokens == 120
    assert groq_res.output_tokens == 12

    with pytest.raises(ValueError, match="Unsupported provider"):
        call_llm("sys", "usr", provider="unknown_provider")