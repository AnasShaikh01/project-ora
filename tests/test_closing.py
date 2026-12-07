from datetime import datetime
import json
from unittest.mock import patch
from ora.close import detect_closing_events
from ora.pipeline import run_end_to_end_pipeline
from ora.registry import PromiseRegistry
from ora.schema import LLMResult, Message, NormalizedPromise


def _ts(iso_str: str) -> datetime:
    return datetime.fromisoformat(iso_str)


def _make_msg(
    msg_id: str,
    scenario_id: str = "S01",
    source: str = "whatsapp_group",
    thread: str = "core_team",
    sender: str = "Rahul",
    recipients: list[str] | None = None,
    timestamp: str = "2026-12-01T10:00:00+05:30",
    text: str = "Sample text",
    attachments: list[str] | None = None,
) -> Message:
    return Message(
        id=msg_id,
        scenario_id=scenario_id,
        source=source,  # type: ignore[arg-type]
        thread=thread,
        sender=sender,
        recipients=recipients if recipients is not None else ["Priya"],
        timestamp=_ts(timestamp),
        text=text,
        attachments=attachments if attachments is not None else [],
    )


def _mock_llm_ok(payload: dict) -> LLMResult:
    return LLMResult(
        content=json.dumps(payload),
        provider="groq",
        model="mock-model",
        latency_seconds=0.05,
        success=True,
    )


def _seed_promise(
    registry: PromiseRegistry,
    msg: Message,
    owner: str = "Rahul",
    counterparty: str | None = "Priya",
    action: str = "send latency numbers",
    due_raw: str | None = "aaj shaam tak",
    due: str | None = "2026-12-01T18:00:00+05:30",
    source_span: str = "latency numbers aaj shaam tak bhejta hoon",
):
    norm = NormalizedPromise(
        message_id=msg.id,
        owner=owner,
        counterparty=counterparty,
        action=action,
        due_raw=due_raw,
        due=due,
        source_span=source_span,
        hedged=False,
        confidence=0.95,
    )
    return registry.register(norm, msg)


def test_same_app_completion() -> None:
    registry = PromiseRegistry()
    m1 = _make_msg("m1", timestamp="2026-12-01T10:00:00+05:30")
    reg = _seed_promise(registry, m1)

    m2 = _make_msg(
        "m2",
        timestamp="2026-12-01T16:00:00+05:30",
        text="Latency numbers shared on the group.",
    )
    mock_resp = _mock_llm_ok(
        {
            "events": [
                {
                    "promise_id": reg.promise_id,
                    "event": "done",
                    "source_span": "Latency numbers shared on the group.",
                    "new_due_raw": None,
                    "confidence": 0.96,
                }
            ]
        }
    )

    with patch("ora.close.call_llm", return_value=mock_resp):
        res = detect_closing_events(m2, registry)

    assert res.success is True
    assert len(res.events) == 1
    assert res.events[0].event == "done"
    assert registry.get(reg.promise_id).status == "done"  # type: ignore[union-attr]


def test_cross_app_completion_including_non_overlapping_participants() -> None:
    registry = PromiseRegistry()
    m1 = _make_msg(
        "m1",
        source="whatsapp_group",
        thread="core_team",
        sender="Rahul",
        recipients=["Priya"],
        timestamp="2026-12-01T10:00:00+05:30",
    )
    reg = _seed_promise(registry, m1)

    m2 = _make_msg(
        "m2",
        source="email",
        thread="latency_metrics",
        sender="Riya",
        recipients=["Amit"],
        timestamp="2026-12-01T17:58:00+05:30",
        text="Confirmed that the latency numbers arrived from Rahul.",
    )
    mock_resp = _mock_llm_ok(
        {
            "events": [
                {
                    "promise_id": reg.promise_id,
                    "event": "done",
                    "source_span": "Confirmed that the latency numbers arrived from Rahul.",
                    "new_due_raw": None,
                    "confidence": 0.94,
                }
            ]
        }
    )

    with patch("ora.close.call_llm", return_value=mock_resp):
        res = detect_closing_events(m2, registry)

    assert len(res.events) == 1
    assert registry.get(reg.promise_id).status == "done"  # type: ignore[union-attr]


def test_attachment_based_completion() -> None:
    registry = PromiseRegistry()
    m1 = _make_msg("m1", timestamp="2026-12-01T10:00:00+05:30")
    reg = _seed_promise(registry, m1)

    m2 = _make_msg(
        "m2",
        source="email",
        thread="latency_metrics",
        timestamp="2026-12-01T17:58:00+05:30",
        text="Please find attached.",
        attachments=["latency_numbers_dec1.csv"],
    )
    mock_resp = _mock_llm_ok(
        {
            "events": [
                {
                    "promise_id": reg.promise_id,
                    "event": "done",
                    "source_span": "latency_numbers_dec1.csv",
                    "new_due_raw": None,
                    "confidence": 0.97,
                }
            ]
        }
    )

    with patch("ora.close.call_llm", return_value=mock_resp):
        res = detect_closing_events(m2, registry)

    assert len(res.events) == 1
    assert res.events[0].event == "done"
    assert registry.get(reg.promise_id).status == "done"  # type: ignore[union-attr]


def test_hallucinated_span_and_partial_attachment_filename_rejected() -> None:
    registry = PromiseRegistry()
    m1 = _make_msg("m1", timestamp="2026-12-01T10:00:00+05:30")
    reg = _seed_promise(registry, m1)

    m2 = _make_msg(
        "m2",
        source="email",
        timestamp="2026-12-01T17:58:00+05:30",
        text="Please find attached.",
        attachments=["latency_numbers_dec1.csv"],
    )
    mock_partial = _mock_llm_ok(
        {
            "events": [
                {
                    "promise_id": reg.promise_id,
                    "event": "done",
                    "source_span": "latency_numbers",
                    "new_due_raw": None,
                    "confidence": 0.95,
                }
            ]
        }
    )

    with patch("ora.close.call_llm", return_value=mock_partial):
        res = detect_closing_events(m2, registry)

    assert res.events == []
    assert len(res.rejected_predictions) == 1
    assert "Unsupported evidence" in res.rejected_predictions[0]["reason"]
    assert registry.get(reg.promise_id).status == "pending"  # type: ignore[union-attr]


def test_future_intention_with_or_without_attachment_rejected_as_done() -> None:
    registry = PromiseRegistry()
    m1 = _make_msg("m1", timestamp="2026-12-01T10:00:00+05:30")
    reg = _seed_promise(registry, m1)

    m2 = _make_msg(
        "m2",
        timestamp="2026-12-01T17:50:00+05:30",
        text="Latency numbers ready hain, abhi 10 min mein mail kar raha hu.",
        attachments=["unrelated_agenda.pdf"],
    )
    mock_future_done = _mock_llm_ok(
        {
            "events": [
                {
                    "promise_id": reg.promise_id,
                    "event": "done",
                    "source_span": "abhi 10 min mein mail kar raha hu",
                    "new_due_raw": None,
                    "confidence": 0.90,
                }
            ]
        }
    )

    with patch("ora.close.call_llm", return_value=mock_future_done):
        res = detect_closing_events(m2, registry)

    assert res.events == []
    assert len(res.rejected_predictions) == 1
    assert "Contradiction" in res.rejected_predictions[0]["reason"]
    assert registry.get(reg.promise_id).status == "pending"  # type: ignore[union-attr]


def test_cancellation_and_non_null_new_due_raw_rejected() -> None:
    registry = PromiseRegistry()
    m1 = _make_msg("m1", timestamp="2026-12-02T14:00:00+05:30")
    reg = _seed_promise(
        registry,
        m1,
        action="share AWS cost sheet",
        due_raw="parso tak",
        due="2026-12-04T18:00:00+05:30",
    )

    m2 = _make_msg(
        "m2",
        source="whatsapp_1on1",
        thread="priya_rahul",
        sender="Priya",
        recipients=["Rahul"],
        timestamp="2026-12-03T11:00:00+05:30",
        text="Hey, AWS cost sheet skip kar de.",
    )
    mock_bad_cancel = _mock_llm_ok(
        {
            "events": [
                {
                    "promise_id": reg.promise_id,
                    "event": "cancelled",
                    "source_span": "AWS cost sheet skip kar de",
                    "new_due_raw": "tomorrow",
                    "confidence": 0.95,
                }
            ]
        }
    )
    with patch("ora.close.call_llm", return_value=mock_bad_cancel):
        bad_res = detect_closing_events(m2, registry)
    assert bad_res.events == []
    assert len(bad_res.rejected_predictions) == 1

    mock_valid_cancel = _mock_llm_ok(
        {
            "events": [
                {
                    "promise_id": reg.promise_id,
                    "event": "cancelled",
                    "source_span": "AWS cost sheet skip kar de",
                    "new_due_raw": None,
                    "confidence": 0.98,
                }
            ]
        }
    )
    with patch("ora.close.call_llm", return_value=mock_valid_cancel):
        ok_res = detect_closing_events(m2, registry)

    assert len(ok_res.events) == 1
    assert ok_res.events[0].event == "cancelled"
    assert registry.get(reg.promise_id).status == "cancelled"  # type: ignore[union-attr]


def test_rescheduling_preserves_original_fields_and_completes_later() -> None:
    registry = PromiseRegistry()
    m1 = _make_msg(
        "m1",
        sender="Amit",
        recipients=["Priya"],
        timestamp="2026-12-02T11:00:00+05:30",
    )
    reg = _seed_promise(
        registry,
        m1,
        owner="Amit",
        counterparty="Priya",
        action="share case study slide draft",
        due_raw="aaj EOD tak",
        due="2026-12-02T18:00:00+05:30",
    )

    m2 = _make_msg(
        "m2",
        sender="Amit",
        recipients=["Priya"],
        timestamp="2026-12-02T17:30:00+05:30",
        text="Sorry Priya, aaj nahi ho payega, kal subah tak pakka bhej dunga case study slide.",
    )
    mock_resched = _mock_llm_ok(
        {
            "events": [
                {
                    "promise_id": reg.promise_id,
                    "event": "rescheduled",
                    "source_span": "kal subah tak pakka bhej dunga case study slide",
                    "new_due_raw": "kal subah tak",
                    "confidence": 0.96,
                }
            ]
        }
    )

    with patch("ora.close.call_llm", return_value=mock_resched):
        res1 = detect_closing_events(m2, registry)

    updated = registry.get(reg.promise_id)
    assert updated is not None
    assert len(res1.events) == 1
    assert res1.events[0].new_due_iso == "2026-12-03T09:00:00+05:30"
    assert updated.status == "rescheduled"
    assert updated.due == "2026-12-03T09:00:00+05:30"
    assert updated.due_raw == "kal subah tak"
    assert updated.original_due == "2026-12-02T18:00:00+05:30"
    assert updated.original_due_raw == "aaj EOD tak"

    m3 = _make_msg(
        "m3",
        source="whatsapp_1on1",
        thread="priya_amit",
        sender="Amit",
        recipients=["Priya"],
        timestamp="2026-12-03T08:50:00+05:30",
        text="Case study slide uploaded to shared folder.",
    )
    mock_done = _mock_llm_ok(
        {
            "events": [
                {
                    "promise_id": reg.promise_id,
                    "event": "done",
                    "source_span": "Case study slide uploaded to shared folder.",
                    "new_due_raw": None,
                    "confidence": 0.97,
                }
            ]
        }
    )

    with patch("ora.close.call_llm", return_value=mock_done):
        res2 = detect_closing_events(m3, registry)

    assert len(res2.events) == 1
    assert registry.get(reg.promise_id).status == "done"  # type: ignore[union-attr]
    assert len(registry.get(reg.promise_id).history) == 3  # type: ignore[union-attr]


def test_invalid_rescheduling_deadline_rejected() -> None:
    registry = PromiseRegistry()
    m1 = _make_msg("m1", timestamp="2026-12-02T11:00:00+05:30")
    reg = _seed_promise(registry, m1)

    m2 = _make_msg(
        "m2",
        timestamp="2026-12-02T17:30:00+05:30",
        text="Will send latency numbers whenever possible.",
    )
    mock_invalid_resched = _mock_llm_ok(
        {
            "events": [
                {
                    "promise_id": reg.promise_id,
                    "event": "rescheduled",
                    "source_span": "Will send latency numbers whenever possible.",
                    "new_due_raw": "whenever possible",
                    "confidence": 0.90,
                }
            ]
        }
    )

    with patch("ora.close.call_llm", return_value=mock_invalid_resched):
        res = detect_closing_events(m2, registry)

    assert res.events == []
    assert len(res.rejected_predictions) == 1
    assert "Could not normalize rescheduled deadline" in res.rejected_predictions[0]["reason"]
    assert registry.get(reg.promise_id).status == "pending"  # type: ignore[union-attr]


def test_duplicate_lifecycle_events_in_same_message_rejected() -> None:
    registry = PromiseRegistry()
    m1 = _make_msg("m1", timestamp="2026-12-01T10:00:00+05:30")
    reg = _seed_promise(registry, m1)

    m2 = _make_msg(
        "m2",
        timestamp="2026-12-01T16:00:00+05:30",
        text="Latency numbers sent and confirmed.",
    )
    mock_dup = _mock_llm_ok(
        {
            "events": [
                {
                    "promise_id": reg.promise_id,
                    "event": "done",
                    "source_span": "Latency numbers sent",
                    "new_due_raw": None,
                    "confidence": 0.96,
                },
                {
                    "promise_id": reg.promise_id,
                    "event": "done",
                    "source_span": "confirmed",
                    "new_due_raw": None,
                    "confidence": 0.92,
                },
            ]
        }
    )

    with patch("ora.close.call_llm", return_value=mock_dup):
        res = detect_closing_events(m2, registry)

    assert len(res.events) == 1
    assert len(res.rejected_predictions) == 1
    assert "Duplicate event" in res.rejected_predictions[0]["reason"]


def test_ambiguous_confirmation_and_unrelated_message_no_update() -> None:
    registry = PromiseRegistry()
    m1 = _make_msg("m1", timestamp="2026-12-01T10:00:00+05:30")
    reg = _seed_promise(registry, m1)

    m2 = _make_msg(
        "m2",
        sender="Priya",
        recipients=["Rahul"],
        timestamp="2026-12-01T12:00:00+05:30",
        text="Sounds good, thanks!",
    )
    with patch("ora.close.call_llm", return_value=_mock_llm_ok({"events": []})):
        res = detect_closing_events(m2, registry)

    assert res.events == []
    assert registry.get(reg.promise_id).status == "pending"  # type: ignore[union-attr]


def test_multiple_active_promises_links_correct_one() -> None:
    registry = PromiseRegistry()
    m1 = _make_msg("m1", timestamp="2026-12-01T10:00:00+05:30")
    p1 = _seed_promise(
        registry,
        m1,
        action="send latency numbers",
        source_span="latency numbers aaj shaam tak bhejta hoon",
    )
    p2 = _seed_promise(
        registry,
        m1,
        action="compile final client deck",
        source_span="final deck compile karunga",
    )

    m2 = _make_msg(
        "m2",
        timestamp="2026-12-01T17:00:00+05:30",
        text="Latency numbers CSV uploaded.",
    )
    mock_resp = _mock_llm_ok(
        {
            "events": [
                {
                    "promise_id": p1.promise_id,
                    "event": "done",
                    "source_span": "Latency numbers CSV uploaded.",
                    "new_due_raw": None,
                    "confidence": 0.96,
                }
            ]
        }
    )

    with patch("ora.close.call_llm", return_value=mock_resp):
        res = detect_closing_events(m2, registry)

    assert len(res.events) == 1
    assert res.events[0].promise_id == p1.promise_id
    assert registry.get(p1.promise_id).status == "done"  # type: ignore[union-attr]
    assert registry.get(p2.promise_id).status == "pending"  # type: ignore[union-attr]


def test_duplicate_completion_across_messages_rejected() -> None:
    registry = PromiseRegistry()
    m1 = _make_msg("m1", timestamp="2026-12-01T10:00:00+05:30")
    reg = _seed_promise(registry, m1)

    m2 = _make_msg(
        "m2",
        timestamp="2026-12-01T15:00:00+05:30",
        text="Latency numbers sent.",
    )
    mock_done = _mock_llm_ok(
        {
            "events": [
                {
                    "promise_id": reg.promise_id,
                    "event": "done",
                    "source_span": "Latency numbers sent.",
                    "new_due_raw": None,
                    "confidence": 0.96,
                }
            ]
        }
    )

    with patch("ora.close.call_llm", return_value=mock_done):
        first = detect_closing_events(m2, registry)
    assert len(first.events) == 1

    m3 = _make_msg(
        "m3",
        timestamp="2026-12-01T16:00:00+05:30",
        text="Confirmed latency numbers sent earlier.",
    )
    with patch("ora.close.call_llm", return_value=mock_done) as mock_call:
        second = detect_closing_events(m3, registry)

    assert second.skipped_llm is True
    assert second.events == []
    mock_call.assert_not_called()


def test_invalid_promise_id_rejected() -> None:
    registry = PromiseRegistry()
    m1 = _make_msg("m1", timestamp="2026-12-01T10:00:00+05:30")
    reg = _seed_promise(registry, m1)

    m2 = _make_msg(
        "m2",
        timestamp="2026-12-01T15:00:00+05:30",
        text="Latency numbers sent.",
    )
    mock_bad_id = _mock_llm_ok(
        {
            "events": [
                {
                    "promise_id": "P001",
                    "event": "done",
                    "source_span": "Latency numbers sent.",
                    "new_due_raw": None,
                    "confidence": 0.95,
                }
            ]
        }
    )

    with patch("ora.close.call_llm", return_value=mock_bad_id):
        res = detect_closing_events(m2, registry)

    assert res.events == []
    assert len(res.rejected_predictions) == 1
    assert "Invalid or out-of-scope promise_id" in res.rejected_predictions[0]["reason"]
    assert registry.get(reg.promise_id).status == "pending"  # type: ignore[union-attr]


def test_different_scenario_and_no_active_promises_skip_llm() -> None:
    registry = PromiseRegistry()
    m1 = _make_msg("m1", scenario_id="S01", timestamp="2026-12-01T10:00:00+05:30")
    _seed_promise(registry, m1)

    m_other = _make_msg(
        "m_other",
        scenario_id="S02",
        timestamp="2026-12-01T12:00:00+05:30",
        text="Latency numbers sent.",
    )

    with patch("ora.close.call_llm") as mock_call:
        res = detect_closing_events(m_other, registry)

    assert res.skipped_llm is True
    assert res.candidate_count == 0
    mock_call.assert_not_called()


def test_rescheduling_alongside_new_promise_and_snapshot_integrity() -> None:
    m1 = _make_msg(
        "m1",
        scenario_id="S01",
        sender="Amit",
        recipients=["Priya"],
        timestamp="2026-12-02T11:00:00+05:30",
        text="Priya, case study slide aaj EOD tak bhej dunga.",
    )
    m2 = _make_msg(
        "m2",
        scenario_id="S01",
        sender="Amit",
        recipients=["Priya"],
        timestamp="2026-12-02T17:30:00+05:30",
        text="Case study slide kal subah tak bhej dunga, aur release notes aaj raat tak share karunga.",
    )

    ext_m1 = _mock_llm_ok(
        {
            "promises": [
                {
                    "owner": "Amit",
                    "counterparty": "Priya",
                    "action": "send case study slide",
                    "due_raw": "aaj EOD tak",
                    "source_span": "case study slide aaj EOD tak bhej dunga",
                    "hedged": False,
                    "confidence": 0.96,
                }
            ]
        }
    )
    ext_m2 = _mock_llm_ok(
        {
            "promises": [
                {
                    "owner": "Amit",
                    "counterparty": "Priya",
                    "action": "send case study slide",
                    "due_raw": "kal subah tak",
                    "source_span": "Case study slide kal subah tak bhej dunga",
                    "hedged": False,
                    "confidence": 0.93,
                },
                {
                    "owner": "Amit",
                    "counterparty": "Priya",
                    "action": "share release notes",
                    "due_raw": "aaj raat tak",
                    "source_span": "release notes aaj raat tak share karunga",
                    "hedged": False,
                    "confidence": 0.95,
                },
            ]
        }
    )

    def _close_side_effect(*args, **kwargs):
        user_prompt = kwargs.get("user_prompt") or args[1]
        marker = "### CANDIDATE ACTIVE PROMISES\n- ["
        start = user_prompt.index(marker) + len(marker)
        pred_id = user_prompt[start : user_prompt.index("]", start)]
        return _mock_llm_ok(
            {
                "events": [
                    {
                        "promise_id": pred_id,
                        "event": "rescheduled",
                        "source_span": "Case study slide kal subah tak bhej dunga",
                        "new_due_raw": "kal subah tak",
                        "confidence": 0.96,
                    }
                ]
            }
        )

    with (
        patch("ora.extract.call_llm", side_effect=[ext_m1, ext_m2]),
        patch("ora.close.call_llm", side_effect=_close_side_effect),
    ):
        run_res = run_end_to_end_pipeline([m1, m2], provider="groq", prompt_version="v2")

    scen = run_res.scenarios[0]
    # Raw extraction keeps all 3 raw predictions for benchmark comparability
    assert len(scen.raw_extracted_promises) == 3
    # Duplicate rescheduled promise is suppressed; new promise is registered -> 2 total registered
    assert len(scen.registered_promises) == 2
    assert len(scen.final_registry) == 2

    # Historical snapshot on message 1 must remain 'pending' even after message 2 rescheduled it
    m1_snapshot = scen.message_results[0].newly_registered[0]
    assert m1_snapshot.status == "pending"
    assert m1_snapshot.due == "2026-12-02T18:00:00+05:30"

    final_case_study = next(
        p for p in scen.final_registry if p.promise_id == m1_snapshot.promise_id
    )
    assert final_case_study.status == "rescheduled"
    assert final_case_study.due == "2026-12-03T09:00:00+05:30"