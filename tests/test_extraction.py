import json
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo
from ora.extract import extract_promises_from_message
from ora.schema import LLMResult, Message

IST = ZoneInfo("Asia/Kolkata")

def _make_message(
    msg_id: str = "wa_g_002",
    sender: str = "Rahul",
    recipients: list[str] | None = None,
    text: str = "Haan Priya, latency numbers aaj shaam tak nikal ke bhejta hoon.",
    ts: datetime | None = None,
) -> Message:
    return Message(
        id=msg_id,
        scenario_id="S01",
        source="whatsapp_group",
        thread="core_team",
        sender=sender,
        recipients=recipients if recipients is not None else ["Priya", "Amit"],
        timestamp=ts or datetime(2026, 12, 1, 10, 7, 0, tzinfo=IST),
        text=text,
        attachments=[],
    )

def _mock_llm_result(
    content: str | None,
    success: bool = True,
    error: str | None = None,
    latency: float = 0.25,
    in_tok: int | None = 120,
    out_tok: int | None = 45,
) -> LLMResult:
    return LLMResult(
        content=content,
        provider="groq",
        model="openai/gpt-oss-20b",
        latency_seconds=latency,
        request_count=1,
        input_tokens=in_tok,
        output_tokens=out_tok,
        success=success,
        error=error,
    )

def test_valid_single_promise() -> None:
    msg = _make_message()
    payload = json.dumps(
        {
            "promises": [
                {
                    "owner": "Rahul",
                    "counterparty": "Priya",
                    "action": "extract and send latency numbers",
                    "due_raw": "aaj shaam tak",
                    "source_span": "latency numbers aaj shaam tak nikal ke bhejta hoon",
                    "hedged": False,
                    "confidence": 0.95,
                }
            ]})

    with patch("ora.extract.call_llm", return_value=_mock_llm_result(payload)):
        res = extract_promises_from_message(msg)

    assert res.success is True
    assert res.error is None
    assert len(res.promises) == 1
    p = res.promises[0]
    assert p.message_id == "wa_g_002"
    assert p.owner == "Rahul"
    assert p.counterparty == "Priya"
    assert p.due_raw == "aaj shaam tak"
    assert p.due == "2026-12-01T18:00:00+05:30"
    assert p.hedged is False

def test_multiple_promises_returned() -> None:
    msg = _make_message(text="Main bhi aaunga, extra bibs le aaunga.")
    payload = json.dumps(
        {
            "promises": [
                {
                    "owner": "Rahul",
                    "counterparty": "Priya",
                    "action": "attend the session",
                    "due_raw": None,
                    "source_span": "Main bhi aaunga",
                    "hedged": False,
                    "confidence": 0.9,
                },
                {
                    "owner": "Rahul",
                    "counterparty": "Priya",
                    "action": "bring extra bibs",
                    "due_raw": None,
                    "source_span": "extra bibs le aaunga",
                    "hedged": False,
                    "confidence": 0.92,
                },
            ]})

    with patch("ora.extract.call_llm", return_value=_mock_llm_result(payload)):
        res = extract_promises_from_message(msg)

    assert res.success is True
    assert len(res.promises) == 2

def test_empty_promise_array_is_valid_negative() -> None:
    msg = _make_message(text="Someone should fix the build.")
    payload = json.dumps({"promises": []})

    with patch("ora.extract.call_llm", return_value=_mock_llm_result(payload)):
        res = extract_promises_from_message(msg)

    assert res.success is True
    assert res.promises == []
    assert res.error is None

def test_missing_top_level_promises_key_fails_validation() -> None:
    msg = _make_message()
    payload = json.dumps({})

    with patch("ora.extract.call_llm", return_value=_mock_llm_result(payload)):
        res = extract_promises_from_message(msg, max_schema_retries=1)

    assert res.success is False
    assert res.promises == []
    assert res.error is not None
    assert "promises" in res.error


def test_invalid_json_retries_once_and_recovers() -> None:
    msg = _make_message()
    bad_response = _mock_llm_result("{invalid json", latency=0.2, in_tok=100, out_tok=20)
    good_payload = json.dumps(
        {
            "promises": [
                {
                    "owner": "Rahul",
                    "counterparty": "Priya",
                    "action": "send latency numbers",
                    "due_raw": "aaj shaam tak",
                    "source_span": "latency numbers aaj shaam tak nikal ke bhejta hoon",
                    "hedged": False,
                    "confidence": 0.9,
                }
            ]
        }
    )
    good_response = _mock_llm_result(good_payload, latency=0.3, in_tok=140, out_tok=50)

    with patch("ora.extract.call_llm", side_effect=[bad_response, good_response]) as mock_call:
        res = extract_promises_from_message(msg, max_schema_retries=1)

    assert mock_call.call_count == 2
    assert res.success is True
    assert res.retry_count == 1
    assert res.request_count == 2
    assert res.input_tokens == 240
    assert res.output_tokens == 70
    assert len(res.promises) == 1


def test_missing_required_field_fails_validation() -> None:
    msg = _make_message()
    incomplete_payload = json.dumps(
        {
            "promises": [
                {
                    "owner": "Rahul",
                    "counterparty": "Priya",
                    "action": "send latency numbers",
                    "source_span": "latency numbers aaj shaam tak nikal ke bhejta hoon",
                    "confidence": 0.9,
                }
            ]
        }
    )

    with patch("ora.extract.call_llm", return_value=_mock_llm_result(incomplete_payload)):
        res = extract_promises_from_message(msg, max_schema_retries=1)

    assert res.success is False
    assert res.promises == []
    assert res.error is not None
    assert "ValidationError" in res.error


def test_hallucinated_source_span_rejected() -> None:
    msg = _make_message(text="Haan Priya, latency numbers aaj shaam tak nikal ke bhejta hoon.")
    payload = json.dumps(
        {
            "promises": [
                {
                    "owner": "Rahul",
                    "counterparty": "Priya",
                    "action": "send latency numbers",
                    "due_raw": "aaj shaam tak",
                    "source_span": "I will send the latency report by evening",
                    "hedged": False,
                    "confidence": 0.88,
                }
            ]
        }
    )

    with patch("ora.extract.call_llm", return_value=_mock_llm_result(payload)):
        res = extract_promises_from_message(msg)

    assert res.success is True
    assert res.promises == []
    assert len(res.rejected_predictions) == 1
    assert "exact substring" in res.rejected_predictions[0]["reason"]


def test_hallucinated_due_raw_rejected() -> None:
    msg = _make_message(text="Haan Priya, latency numbers aaj shaam tak nikal ke bhejta hoon.")
    payload = json.dumps(
        {
            "promises": [
                {
                    "owner": "Rahul",
                    "counterparty": "Priya",
                    "action": "send latency numbers",
                    "due_raw": "tomorrow 6 PM",
                    "source_span": "latency numbers aaj shaam tak nikal ke bhejta hoon",
                    "hedged": False,
                    "confidence": 0.9,
                }
            ]
        }
    )

    with patch("ora.extract.call_llm", return_value=_mock_llm_result(payload)):
        res = extract_promises_from_message(msg)

    assert res.success is True
    assert res.promises == []
    assert len(res.rejected_predictions) == 1
    assert "due_raw" in res.rejected_predictions[0]["reason"]


def test_duplicate_promise_predictions_are_deduplicated() -> None:
    msg = _make_message(text="Haan Priya, latency numbers aaj shaam tak nikal ke bhejta hoon.")
    item = {
        "owner": "Rahul",
        "counterparty": "Priya",
        "action": "extract and send latency numbers",
        "due_raw": "aaj shaam tak",
        "source_span": "latency numbers aaj shaam tak nikal ke bhejta hoon",
        "hedged": False,
        "confidence": 0.95,
    }
    payload = json.dumps({"promises": [item, item]})

    with patch("ora.extract.call_llm", return_value=_mock_llm_result(payload)):
        res = extract_promises_from_message(msg)

    assert res.success is True
    assert len(res.promises) == 1
    assert any("Deduplicated" in w for w in res.warnings)


def test_incorrect_owner_rejected() -> None:
    msg = _make_message(sender="Rahul", text="Haan Priya, latency numbers aaj shaam tak nikal ke bhejta hoon.")
    payload = json.dumps(
        {
            "promises": [
                {
                    "owner": "Priya",
                    "counterparty": "Rahul",
                    "action": "send latency numbers",
                    "due_raw": "aaj shaam tak",
                    "source_span": "latency numbers aaj shaam tak nikal ke bhejta hoon",
                    "hedged": False,
                    "confidence": 0.91,
                }
            ]
        }
    )

    with patch("ora.extract.call_llm", return_value=_mock_llm_result(payload)):
        res = extract_promises_from_message(msg)

    assert res.success is True
    assert res.promises == []
    assert len(res.rejected_predictions) == 1
    assert "does not match message sender" in res.rejected_predictions[0]["reason"]


def test_invalid_confidence_fails_validation() -> None:
    msg = _make_message()
    payload = json.dumps(
        {
            "promises": [
                {
                    "owner": "Rahul",
                    "counterparty": "Priya",
                    "action": "send latency numbers",
                    "due_raw": "aaj shaam tak",
                    "source_span": "latency numbers aaj shaam tak nikal ke bhejta hoon",
                    "hedged": False,
                    "confidence": 1.45,
                }
            ]
        }
    )

    with patch("ora.extract.call_llm", return_value=_mock_llm_result(payload)):
        res = extract_promises_from_message(msg, max_schema_retries=0)

    assert res.success is False
    assert res.error is not None
    assert "ValidationError" in res.error


def test_missing_deadline_returns_none() -> None:
    msg = _make_message(text="Haan pakka, ping kar dunga.")
    payload = json.dumps(
        {
            "promises": [
                {
                    "owner": "Rahul",
                    "counterparty": "Priya",
                    "action": "ping Priya",
                    "due_raw": None,
                    "source_span": "pakka, ping kar dunga",
                    "hedged": False,
                    "confidence": 0.93,
                }
            ]
        }
    )

    with patch("ora.extract.call_llm", return_value=_mock_llm_result(payload)):
        res = extract_promises_from_message(msg)

    assert res.success is True
    assert len(res.promises) == 1
    assert res.promises[0].due_raw is None
    assert res.promises[0].due is None


def test_relative_deadline_normalized_accurately() -> None:
    msg = _make_message(
        text="PR raise ho jayega in 2 hours.",
        ts=datetime(2026, 12, 2, 12, 3, 0, tzinfo=IST),
    )
    payload = json.dumps(
        {
            "promises": [
                {
                    "owner": "Rahul",
                    "counterparty": "Priya",
                    "action": "raise pull request",
                    "due_raw": "in 2 hours",
                    "source_span": "PR raise ho jayega in 2 hours",
                    "hedged": False,
                    "confidence": 0.94,
                }
            ]
        }
    )

    with patch("ora.extract.call_llm", return_value=_mock_llm_result(payload)):
        res = extract_promises_from_message(msg)

    assert res.success is True
    assert res.promises[0].due == "2026-12-02T14:03:00+05:30"


def test_api_failure_returns_explicit_failure_status() -> None:
    msg = _make_message()
    failed_llm = _mock_llm_result(
        content=None,
        success=False,
        error="RateLimitError: 429 Too Many Requests",
        in_tok=None,
        out_tok=None,
    )

    with patch("ora.extract.call_llm", return_value=failed_llm):
        res = extract_promises_from_message(msg)

    assert res.success is False
    assert res.promises == []
    assert res.error == "RateLimitError: 429 Too Many Requests"


def test_partially_invalid_response_preserves_valid_predictions() -> None:
    msg = _make_message(text="Haan Priya, latency numbers aaj shaam tak nikal ke bhejta hoon.")
    payload = json.dumps(
        {
            "promises": [
                {
                    "owner": "Rahul",
                    "counterparty": "Priya",
                    "action": "extract and send latency numbers",
                    "due_raw": "aaj shaam tak",
                    "source_span": "latency numbers aaj shaam tak nikal ke bhejta hoon",
                    "hedged": False,
                    "confidence": 0.95,
                },
                {
                    "owner": "Rahul",
                    "counterparty": "Priya",
                    "action": "hallucinated extra task",
                    "due_raw": None,
                    "source_span": "nonexistent substring in message",
                    "hedged": False,
                    "confidence": 0.70,
                },]})

    with patch("ora.extract.call_llm", return_value=_mock_llm_result(payload)):
        res = extract_promises_from_message(msg)

    assert res.success is True
    assert len(res.promises) == 1
    assert res.promises[0].action == "extract and send latency numbers"
    assert len(res.rejected_predictions) == 1

def test_partially_schema_invalid_response_preserves_valid_predictions() -> None:
    msg = _make_message(text="Haan Priya, latency numbers aaj shaam tak nikal ke bhejta hoon.")
    payload = json.dumps({
            "promises": [
                {
                    "owner": "Rahul",
                    "counterparty": "Priya",
                    "action": "extract and send latency numbers",
                    "due_raw": "aaj shaam tak",
                    "source_span": "latency numbers aaj shaam tak nikal ke bhejta hoon",
                    "hedged": False,
                    "confidence": 0.95,
                },
                {
                    "owner": "Rahul",
                    "counterparty": "Priya",
                    "action": "invalid schema item missing hedged",
                    "source_span": "latency numbers aaj shaam tak nikal ke bhejta hoon",
                    "confidence": 1.8,
                },
            ]})

    with patch("ora.extract.call_llm", return_value=_mock_llm_result(payload)):
        res = extract_promises_from_message(msg)

    assert res.success is True
    assert len(res.promises) == 1
    assert res.promises[0].action == "extract and send latency numbers"
    assert len(res.rejected_predictions) == 1
    assert "Schema ValidationError" in res.rejected_predictions[0]["reason"]