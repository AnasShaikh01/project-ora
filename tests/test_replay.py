from datetime import datetime
import json
from pathlib import Path
from unittest.mock import patch
import pytest
from ora.extract import ExtractionResult
from ora.pipeline import run_end_to_end_pipeline
from ora.replay import load_extraction_replay
from ora.schema import LLMResult, Message, NormalizedPromise


def _ts(iso_str: str) -> datetime:
    return datetime.fromisoformat(iso_str)


def _make_msg(
    msg_id: str,
    scenario_id: str = "S01",
    sender: str = "Rahul",
    recipients: list[str] | None = None,
    timestamp: str = "2026-12-01T10:00:00+05:30",
    text: str = "Sample text",
) -> Message:
    return Message(
        id=msg_id,
        scenario_id=scenario_id,
        source="whatsapp_group",
        thread="core_team",
        sender=sender,
        recipients=recipients if recipients is not None else ["Priya"],
        timestamp=_ts(timestamp),
        text=text,
    )


def _make_ext_result(
    msg_id: str,
    provider: str = "groq",
    model: str = "openai/gpt-oss-20b",
    prompt_version: str = "v2",
    success: bool = True,
    promises: list[NormalizedPromise] | None = None,
    error: str | None = None,
) -> dict:
    res = ExtractionResult(
        message_id=msg_id,
        success=success,
        promises=promises or [],
        error=error,
        provider=provider,
        model=model,
        prompt_version=prompt_version,
        total_latency_seconds=0.45,
        llm_latency_seconds=0.44,
        input_tokens=320,
        output_tokens=60,
    )
    return res.model_dump(mode="json")


def test_valid_replay_and_zero_extraction_api_calls(tmp_path: Path) -> None:
    m1 = _make_msg("m1", timestamp="2026-12-01T10:00:00+05:30", text="Latency numbers aaj shaam tak bhejta hoon.")
    m2 = _make_msg("m2", timestamp="2026-12-01T17:00:00+05:30", text="Latency numbers shared.")

    p1 = NormalizedPromise(
        message_id="m1",
        owner="Rahul",
        counterparty="Priya",
        action="send latency numbers",
        due_raw="aaj shaam tak",
        due="2026-12-01T18:00:00+05:30",
        source_span="Latency numbers aaj shaam tak bhejta hoon.",
        hedged=False,
        confidence=0.96,
    )

    replay_file = tmp_path / "dev_groq_v2.json"
    replay_file.write_text(
        json.dumps([_make_ext_result("m1", promises=[p1]), _make_ext_result("m2")]),
        encoding="utf-8",
    )

    replay_map = load_extraction_replay(
        replay_path=replay_file,
        messages=[m1, m2],
        expected_provider="groq",
        expected_model="openai/gpt-oss-20b",
        expected_prompt_version="v2",
    )

    mock_close = LLMResult(
        content=json.dumps(
            {
                "events": [
                    {
                        "promise_id": "placeholder",
                        "event": "done",
                        "source_span": "Latency numbers shared.",
                        "new_due_raw": None,
                        "confidence": 0.97,
                    }
                ]
            }
        ),
        provider="groq",
        model="openai/gpt-oss-20b",
        latency_seconds=0.12,
        input_tokens=210,
        output_tokens=45,
        success=True,
    )

    def _close_side_effect(*args, **kwargs):
        user_prompt = kwargs.get("user_prompt") or args[1]
        marker = "### CANDIDATE ACTIVE PROMISES\n- ["
        start = user_prompt.index(marker) + len(marker)
        pred_id = user_prompt[start : user_prompt.index("]", start)]
        payload = json.loads(mock_close.content or "{}")
        payload["events"][0]["promise_id"] = pred_id
        return mock_close.model_copy(update={"content": json.dumps(payload)})

    with (
        patch("ora.extract.call_llm") as mock_ext_call,
        patch("ora.close.call_llm", side_effect=_close_side_effect) as mock_close_call,
    ):
        run_res = run_end_to_end_pipeline(
            messages=[m1, m2],
            provider="groq",
            model="openai/gpt-oss-20b",
            prompt_version="v2",
            replay_results=replay_map,
        )

    mock_ext_call.assert_not_called()
    assert mock_close_call.call_count == 1
    assert run_res.extraction_mode == "replay"
    assert len(run_res.all_registered_promises) == 1
    assert len(run_res.all_closing_events) == 1
    assert run_res.all_final_promises[0].status == "done"


def test_replay_rejects_missing_and_unexpected_messages(tmp_path: Path) -> None:
    m1 = _make_msg("m1")
    m2 = _make_msg("m2")

    partial_file = tmp_path / "partial.json"
    partial_file.write_text(json.dumps([_make_ext_result("m1")]), encoding="utf-8")
    with pytest.raises(ValueError, match="missing 1 required message_id"):
        load_extraction_replay(partial_file, messages=[m1, m2])

    extra_file = tmp_path / "extra.json"
    extra_file.write_text(
        json.dumps([_make_ext_result("m1"), _make_ext_result("m_unexpected")]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unexpected replay record for message_id 'm_unexpected'"):
        load_extraction_replay(extra_file, messages=[m1])


def test_replay_rejects_mismatched_child_promise_message_id(tmp_path: Path) -> None:
    m1 = _make_msg("m1")
    bad_child = NormalizedPromise(
        message_id="m_other",
        owner="Rahul",
        counterparty="Priya",
        action="send latency numbers",
        due_raw=None,
        due=None,
        source_span="Sample text",
        hedged=False,
        confidence=0.95,
    )
    bad_file = tmp_path / "bad_child.json"
    bad_file.write_text(
        json.dumps([_make_ext_result("m1", promises=[bad_child])]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match parent record 'm1'"):
        load_extraction_replay(bad_file, messages=[m1])


def test_replay_rejects_model_and_prompt_mismatch(tmp_path: Path) -> None:
    m1 = _make_msg("m1")
    replay_file = tmp_path / "mismatch.json"
    replay_file.write_text(
        json.dumps([_make_ext_result("m1", model="llama-3.3-70b-versatile", prompt_version="v1")]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Model mismatch"):
        load_extraction_replay(
            replay_file,
            messages=[m1],
            expected_model="openai/gpt-oss-20b",
        )

    with pytest.raises(ValueError, match="Prompt version mismatch"):
        load_extraction_replay(
            replay_file,
            messages=[m1],
            expected_prompt_version="v2",
        )


def test_replay_rejects_duplicate_and_failed_records(tmp_path: Path) -> None:
    m1 = _make_msg("m1")
    dup_file = tmp_path / "dup.json"
    dup_file.write_text(
        json.dumps([_make_ext_result("m1"), _make_ext_result("m1")]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate replay record"):
        load_extraction_replay(dup_file, messages=[m1])

    failed_file = tmp_path / "failed.json"
    failed_file.write_text(
        json.dumps([_make_ext_result("m1", success=False, error="Rate limit exceeded")]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="failed during original extraction"):
        load_extraction_replay(failed_file, messages=[m1])


def test_quota_exhaustion_during_live_extraction_keeps_registry_atomic_and_resumes_from_cache() -> None:
    m1 = _make_msg(
        "m1",
        scenario_id="S01",
        timestamp="2026-12-01T10:00:00+05:30",
        text="Latency numbers aaj shaam tak bhejta hoon.",
    )
    m2 = _make_msg(
        "m2",
        scenario_id="S01",
        timestamp="2026-12-01T17:00:00+05:30",
        text="Latency numbers shared, aur tomorrow deck bhej dunga.",
    )

    ext_m1_ok = LLMResult(
        content=json.dumps(
            {
                "promises": [
                    {
                        "owner": "Rahul",
                        "counterparty": "Priya",
                        "action": "send latency numbers",
                        "due_raw": "aaj shaam tak",
                        "source_span": "Latency numbers aaj shaam tak bhejta hoon.",
                        "hedged": False,
                        "confidence": 0.96,
                    }
                ]
            }
        ),
        provider="groq",
        model="openai/gpt-oss-20b",
        latency_seconds=0.20,
        input_tokens=300,
        output_tokens=60,
        success=True,
    )

    quota_err = LLMResult(
        content=None,
        provider="groq",
        model="openai/gpt-oss-20b",
        latency_seconds=0.05,
        success=False,
        error="QuotaExhaustedError (TPD): Rate limit reached for tokens per day.",
    )

    def _close_m2_done(*args, **kwargs):
        user_prompt = kwargs.get("user_prompt") or args[1]
        marker = "### CANDIDATE ACTIVE PROMISES\n- ["
        start = user_prompt.index(marker) + len(marker)
        pred_id = user_prompt[start : user_prompt.index("]", start)]
        return LLMResult(
            content=json.dumps(
                {
                    "events": [
                        {
                            "promise_id": pred_id,
                            "event": "done",
                            "source_span": "Latency numbers shared",
                            "new_due_raw": None,
                            "confidence": 0.97,
                        }
                    ]
                }
            ),
            provider="groq",
            model="openai/gpt-oss-20b",
            latency_seconds=0.15,
            input_tokens=220,
            output_tokens=45,
            success=True,
        )

    # Run 1: m1 succeeds; on m2 closing succeeds but live extraction hits TPD quota.
    # Because m2 failed mid-message, m1's promise must NOT be mutated to 'done' in the saved partial registry.
    with (
        patch("ora.extract.call_llm", side_effect=[ext_m1_ok, quota_err]),
        patch("ora.close.call_llm", side_effect=_close_m2_done),
    ):
        partial_res = run_end_to_end_pipeline(
            messages=[m1, m2],
            provider="groq",
            model="openai/gpt-oss-20b",
            prompt_version="v2",
        )

    assert partial_res.completed is False
    assert partial_res.halted_scenario_id == "S01"
    assert partial_res.halted_message_id == "m2"
    assert len(partial_res.scenarios[0].message_results) == 1
    assert partial_res.all_closing_events == []
    assert len(partial_res.all_final_promises) == 1
    assert partial_res.all_final_promises[0].status == "pending"

    # Run 2: Resume scenario from start using cached responses for m1 & m2 closing, plus fresh m2 extraction
    ext_m1_cached = ext_m1_ok.model_copy(update={"cache_hit": True, "latency_seconds": 0.002})
    ext_m2_ok = LLMResult(
        content=json.dumps(
            {
                "promises": [
                    {
                        "owner": "Rahul",
                        "counterparty": "Priya",
                        "action": "send deck",
                        "due_raw": "tomorrow",
                        "source_span": "tomorrow deck bhej dunga",
                        "hedged": False,
                        "confidence": 0.94,
                    }
                ]
            }
        ),
        provider="groq",
        model="openai/gpt-oss-20b",
        latency_seconds=0.22,
        input_tokens=310,
        output_tokens=55,
        success=True,
    )

    def _close_m2_cached(*args, **kwargs):
        res = _close_m2_done(*args, **kwargs)
        return res.model_copy(update={"cache_hit": True, "latency_seconds": 0.002})

    with (
        patch("ora.extract.call_llm", side_effect=[ext_m1_cached, ext_m2_ok]),
        patch("ora.close.call_llm", side_effect=_close_m2_cached),
    ):
        resumed_res = run_end_to_end_pipeline(
            messages=[m1, m2],
            provider="groq",
            model="openai/gpt-oss-20b",
            prompt_version="v2",
        )

    assert resumed_res.completed is True
    assert resumed_res.halted_message_id is None
    assert len(resumed_res.all_closing_events) == 1
    assert len(resumed_res.all_final_promises) == 2
    assert resumed_res.all_final_promises[0].status == "done"
    assert resumed_res.all_final_promises[1].status == "pending"