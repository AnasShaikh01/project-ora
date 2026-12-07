import pytest
from ora.metrics import (
    calculate_field_accuracy,
    calculate_performance,
    calculate_prf,
    calculate_span_iou,
    evaluate_closing,
    evaluate_extraction,
    evaluate_unified,
    is_action_equivalent,
    map_predicted_to_gold_promises,
    match_promises,
)

def _gold_item(
    msg_id: str = "wa_g_002",
    owner: str = "Rahul",
    counterparty: str | None = "Priya",
    action: str = "extract and send latency numbers",
    due_raw: str | None = "aaj shaam tak",
    due_iso: str | None = "2026-12-01T18:00:00+05:30",
    source_span: str = "latency numbers aaj shaam tak nikal ke bhejta hoon",
    hedged: bool = False,
) -> dict:
    return {
        "message_id": msg_id,
        "owner": owner,
        "counterparty": counterparty,
        "action": action,
        "due_raw": due_raw,
        "due_iso": due_iso,
        "source_span": source_span,
        "hedged": hedged,
    }

def _pred_item(
    msg_id: str = "wa_g_002",
    owner: str = "Rahul",
    counterparty: str | None = "Priya",
    action: str = "extract and send latency numbers",
    due_raw: str | None = "aaj shaam tak",
    due: str | None = "2026-12-01T18:00:00+05:30",
    source_span: str = "latency numbers aaj shaam tak nikal ke bhejta hoon",
    hedged: bool = False,
    confidence: float = 0.96,
) -> dict:
    return {
        "message_id": msg_id,
        "owner": owner,
        "counterparty": counterparty,
        "action": action,
        "due_raw": due_raw,
        "due": due,
        "source_span": source_span,
        "hedged": hedged,
        "confidence": confidence,
    }


def _result_item(
    msg_id: str,
    promises: list[dict] | None = None,
    success: bool = True,
    error: str | None = None,
    total_latency: float = 1.0,
    wait_latency: float = 0.0,
    in_tok: int | None = 500,
    out_tok: int | None = 100,
    model: str = "openai/gpt-oss-20b",
    provider: str = "groq",
) -> dict:
    return {
        "message_id": msg_id,
        "success": success,
        "promises": promises or [],
        "rejected_predictions": [],
        "warnings": [],
        "error": error,
        "raw_responses": [],
        "provider": provider,
        "model": model,
        "prompt_version": "v2",
        "total_latency_seconds": total_latency,
        "llm_latency_seconds": total_latency,
        "rate_limit_wait_seconds": wait_latency,
        "request_count": 1,
        "retry_count": 0,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
    }


def test_span_iou_calculation() -> None:
    assert calculate_span_iou("aaj shaam tak bhejta hoon", "aaj shaam tak bhejta hoon") == 1.0
    assert calculate_span_iou("completely different", "aaj shaam tak") == 0.0
    assert (
        calculate_span_iou("latency numbers aaj shaam tak", "latency numbers aaj shaam") == 0.8
    )


def test_perfect_predictions() -> None:
    gold = [_gold_item()]
    pred = _pred_item()
    results = [_result_item("wa_g_002", promises=[pred])]

    report = evaluate_extraction(gold, results, message_ids=["wa_g_002"])

    assert report["lenient"]["precision"] == 1.0
    assert report["lenient"]["recall"] == 1.0
    assert report["lenient"]["f1"] == 1.0
    assert report["strict"]["f1"] == 1.0
    assert report["field_accuracy"]["owner_accuracy"] == 1.0
    assert report["field_accuracy"]["counterparty_accuracy"] == 1.0
    assert report["field_accuracy"]["action_accuracy"] == 1.0
    assert report["field_accuracy"]["deadline_accuracy"] == 1.0
    assert report["field_accuracy"]["hedged_accuracy"] == 1.0
    assert report["error_analysis"]["unmatched_predictions"] == []
    assert report["error_analysis"]["missed_gold_promises"] == []
    assert report["error_analysis"]["incorrect_fields"] == []


def test_false_positives_and_missed_promises() -> None:
    gold = [_gold_item(msg_id="m1"), _gold_item(msg_id="m2")]
    results = [
        _result_item("m1", promises=[]),
        _result_item("m2", promises=[_pred_item(msg_id="m2")]),
        _result_item("m3", promises=[_pred_item(msg_id="m3")]),
    ]

    report = evaluate_extraction(gold, results, message_ids=["m1", "m2", "m3"])

    assert report["lenient"]["tp"] == 1
    assert report["lenient"]["fp"] == 1
    assert report["lenient"]["fn"] == 1
    assert report["lenient"]["precision"] == 0.5
    assert report["lenient"]["recall"] == 0.5
    assert report["lenient"]["f1"] == 0.5
    assert len(report["error_analysis"]["missed_gold_promises"]) == 1
    assert report["error_analysis"]["missed_gold_promises"][0]["message_id"] == "m1"
    assert len(report["error_analysis"]["unmatched_predictions"]) == 1
    assert report["error_analysis"]["unmatched_predictions"][0]["message_id"] == "m3"


def test_duplicate_predictions_prevent_double_counting() -> None:
    gold = [_gold_item(msg_id="m1")]
    dup_pred = _pred_item(msg_id="m1")
    results = [_result_item("m1", promises=[dup_pred, dup_pred])]

    report = evaluate_extraction(gold, results, message_ids=["m1"])

    assert report["lenient"]["tp"] == 1
    assert report["lenient"]["fp"] == 1
    assert report["lenient"]["fn"] == 0
    assert report["lenient"]["precision"] == 0.5
    assert report["lenient"]["recall"] == 1.0


def test_partial_span_match_and_field_mismatch() -> None:
    gold = [
        _gold_item(
            msg_id="m1",
            counterparty="Riya",
            due_iso="2026-12-03T18:00:00+05:30",
            source_span="I will make sure Rahul adds the Q4 SLA table before Thursday EOD",
            hedged=False,
        )
    ]
    pred = _pred_item(
        msg_id="m1",
        counterparty="Rahul",
        due="2026-12-03T18:00:00+05:30",
        source_span="make sure Rahul adds the Q4 SLA table before Thursday EOD",
        hedged=True,
    )
    results = [_result_item("m1", promises=[pred])]

    report = evaluate_extraction(gold, results, message_ids=["m1"])

    assert report["lenient"]["tp"] == 1
    assert report["strict"]["tp"] == 0
    assert report["strict"]["fp"] == 1
    assert report["strict"]["fn"] == 1
    assert report["field_accuracy"]["owner_accuracy"] == 1.0
    assert report["field_accuracy"]["counterparty_accuracy"] == 0.0
    assert report["field_accuracy"]["deadline_accuracy"] == 1.0
    assert report["field_accuracy"]["hedged_accuracy"] == 0.0
    assert len(report["error_analysis"]["incorrect_fields"]) == 1
    assert "counterparty" in report["error_analysis"]["incorrect_fields"][0]["incorrect_fields"]


def test_incompatible_action_verbs_rejected() -> None:
    assert is_action_equivalent("send the report", "delete the report") is False
    assert is_action_equivalent("send the report", "share the report") is True

    gold = [
        _gold_item(
            msg_id="m1",
            action="send the Q4 latency report",
            source_span="Q4 latency report aaj shaam tak bhej dunga",
        )
    ]
    pred = _pred_item(
        msg_id="m1",
        action="delete the Q4 latency report",
        source_span="Q4 latency report aaj shaam tak bhej dunga",
    )
    report = evaluate_extraction(gold, [_result_item("m1", promises=[pred])], message_ids=["m1"])

    assert report["lenient"]["tp"] == 1
    assert report["strict"]["tp"] == 0
    assert report["field_accuracy"]["action_accuracy"] == 0.0


def test_overlapping_multi_promise_maximum_cardinality_matching() -> None:
    gold_1 = _gold_item(
        msg_id="m1",
        action="send the release checklist",
        due_iso="2026-12-04T18:00:00+05:30",
        source_span="release checklist aaj shaam tak bhej",
    )
    gold_2 = _gold_item(
        msg_id="m1",
        action="share the changelog",
        due_iso="2026-12-05T09:00:00+05:30",
        source_span="changelog kal subah share karunga",
    )

    pred_1 = _pred_item(
        msg_id="m1",
        action="share the changelog",
        due="2026-12-05T09:00:00+05:30",
        source_span="release checklist aaj shaam tak changelog kal subah share karunga",
    )
    pred_2 = _pred_item(
        msg_id="m1",
        action="send the release checklist",
        due="2026-12-04T18:00:00+05:30",
        source_span="release checklist aaj shaam",
    )

    matched = match_promises([pred_1, pred_2], [gold_1, gold_2], iou_threshold=0.5)
    assert len(matched["lenient_matches"]) == 2
    assert len(matched["strict_matches"]) == 2
    assert matched["unmatched_predictions"] == []
    assert matched["missed_gold_promises"] == []


def test_empty_predictions_and_zero_denominators() -> None:
    gold = [_gold_item(msg_id="m1")]
    results = [_result_item("m1", promises=[])]

    report = evaluate_extraction(gold, results, message_ids=["m1"])
    assert report["lenient"]["tp"] == 0
    assert report["lenient"]["fp"] == 0
    assert report["lenient"]["fn"] == 1
    assert report["lenient"]["precision"] == 0.0
    assert report["lenient"]["recall"] == 0.0
    assert report["lenient"]["f1"] == 0.0
    assert report["field_accuracy"]["matched_count"] == 0

    empty_prf = calculate_prf(0, 0, 0)
    assert empty_prf["f1"] == 0.0
    assert calculate_field_accuracy([])["owner_accuracy"] == 0.0


def test_missing_extraction_results_counted_in_denominator() -> None:
    gold = [_gold_item(msg_id="m1"), _gold_item(msg_id="m2")]
    results = [_result_item("m1", promises=[_pred_item(msg_id="m1")], success=True)]

    report = evaluate_extraction(
        gold,
        results,
        message_ids=["m1", "m2"],
        allow_incomplete=True,
    )

    assert report["lenient"]["tp"] == 1
    assert report["lenient"]["fn"] == 1
    assert report["performance"]["total_messages"] == 2
    assert report["performance"]["evaluated_results_count"] == 1
    assert report["performance"]["missing_messages"] == 1
    assert report["performance"]["successful_messages"] == 1
    assert report["performance"]["failed_messages"] == 1
    assert report["performance"]["execution_success_rate"] == 0.5
    assert report["performance"]["estimated_usage_cost_usd"] is None
    assert report["performance"]["estimated_cost_per_1k_messages_usd"] is None
    assert len(report["error_analysis"]["failed_api_calls"]) == 1
    assert report["error_analysis"]["failed_api_calls"][0]["message_id"] == "m2"


def test_unknown_tokens_and_unpriced_model_do_not_report_zero_cost() -> None:
    res_missing_tokens = [_result_item("m1", in_tok=None, out_tok=None)]
    perf_missing = calculate_performance(res_missing_tokens, is_free_tier_or_local=False)
    assert perf_missing["missing_token_count_messages"] == 1
    assert perf_missing["estimated_usage_cost_usd"] is None
    assert perf_missing["estimated_cost_per_1k_messages_usd"] is None
    assert perf_missing["actual_expenditure_usd"] is None

    res_unpriced_model = [_result_item("m1", model="custom/unlisted-hosted-model")]
    perf_unpriced = calculate_performance(res_unpriced_model, is_free_tier_or_local=False)
    assert perf_unpriced["unpriced_hosted_messages"] == 1
    assert perf_unpriced["estimated_usage_cost_usd"] is None
    assert perf_unpriced["estimated_cost_per_1k_messages_usd"] is None


def test_failed_api_calls_recorded_and_counted_as_fn() -> None:
    gold = [_gold_item(msg_id="m1"), _gold_item(msg_id="m2")]
    results = [
        _result_item(
            "m1",
            success=False,
            error="RateLimitError: 429",
            total_latency=25.0,
            wait_latency=24.0,
        ),
        _result_item(
            "m2",
            promises=[_pred_item(msg_id="m2")],
            success=True,
            total_latency=2.0,
            wait_latency=1.0,
        ),
    ]

    report = evaluate_extraction(gold, results, message_ids=["m1", "m2"])

    assert report["lenient"]["tp"] == 1
    assert report["lenient"]["fn"] == 1
    assert report["lenient"]["recall"] == 0.5
    assert len(report["error_analysis"]["failed_api_calls"]) == 1
    assert report["error_analysis"]["failed_api_calls"][0]["message_id"] == "m1"
    assert report["performance"]["execution_success_rate"] == 0.5
    assert report["performance"]["median_latency_seconds"] == 13.5
    assert report["performance"]["median_unthrottled_latency_seconds"] == 1.0
    assert report["performance"]["actual_expenditure_usd"] == 0.0
    assert report["performance"]["estimated_cost_per_1k_messages_usd"] > 0.0


def _sample_closing_messages() -> list[dict]:
    return [
        {
            "id": "m1",
            "scenario_id": "S01",
            "source": "whatsapp_group",
            "thread": "core_team",
            "sender": "Rahul",
            "recipients": ["Priya"],
            "timestamp": "2026-12-01T10:00:00+05:30",
            "text": "Latency numbers aaj shaam tak bhejta hoon.",
        },
        {
            "id": "m2",
            "scenario_id": "S01",
            "source": "whatsapp_1on1",
            "thread": "priya_rahul",
            "sender": "Rahul",
            "recipients": ["Priya"],
            "timestamp": "2026-12-01T12:00:00+05:30",
            "text": "Case study slide kal subah tak bhej dunga.",
        },
        {
            "id": "m3",
            "scenario_id": "S01",
            "source": "email",
            "thread": "latency_metrics",
            "sender": "Rahul",
            "recipients": ["Priya"],
            "timestamp": "2026-12-01T17:55:00+05:30",
            "text": "Attached latency numbers.",
        },
        {
            "id": "m4",
            "scenario_id": "S01",
            "source": "whatsapp_group",
            "thread": "core_team",
            "sender": "Rahul",
            "recipients": ["Priya"],
            "timestamp": "2026-12-02T08:30:00+05:30",
            "text": "Case study slide aaj EOD tak bhejunga.",
        },
    ]


def _sample_closing_gold_promises() -> list[dict]:
    return [
        {
            "promise_id": "P001",
            "message_id": "m1",
            "owner": "Rahul",
            "counterparty": "Priya",
            "action": "send latency numbers",
            "due_iso": "2026-12-01T18:00:00+05:30",
            "source_span": "Latency numbers aaj shaam tak bhejta hoon.",
            "hedged": False,
            "status_final": "done",
        },
        {
            "promise_id": "P002",
            "message_id": "m2",
            "owner": "Rahul",
            "counterparty": "Priya",
            "action": "send case study slide",
            "due_iso": "2026-12-02T09:00:00+05:30",
            "source_span": "Case study slide kal subah tak bhej dunga.",
            "hedged": False,
            "status_final": "rescheduled",
        },
    ]


def _sample_closing_gold_events() -> list[dict]:
    return [
        {
            "message_id": "m3",
            "promise_id": "P001",
            "event": "done",
            "new_due_iso": None,
        },
        {
            "message_id": "m4",
            "promise_id": "P002",
            "event": "rescheduled",
            "new_due_iso": "2026-12-02T18:00:00+05:30",
        },
    ]


def test_promise_id_mapping_uses_original_due_and_closing_metrics_perfect_run() -> None:
    messages = _sample_closing_messages()
    gold_promises = _sample_closing_gold_promises()
    gold_events = _sample_closing_gold_events()

    reg_promises = [
        {
            "promise_id": "pred_S01_1111111111",
            "message_id": "m1",
            "owner": "Rahul",
            "counterparty": "Priya",
            "action": "send latency numbers",
            "original_due": "2026-12-01T18:00:00+05:30",
            "due": "2026-12-01T18:00:00+05:30",
            "source_span": "Latency numbers aaj shaam tak bhejta hoon.",
            "hedged": False,
            "status": "done",
        },
        {
            "promise_id": "pred_S01_2222222222",
            "message_id": "m2",
            "owner": "Rahul",
            "counterparty": "Priya",
            "action": "send case study slide",
            "original_due": "2026-12-02T09:00:00+05:30",
            "due": "2026-12-02T18:00:00+05:30",
            "source_span": "Case study slide kal subah tak bhej dunga.",
            "hedged": False,
            "status": "rescheduled",
        },
    ]

    mapping = map_predicted_to_gold_promises(reg_promises, gold_promises)
    assert mapping["pred_to_gold"] == {
        "pred_S01_1111111111": "P001",
        "pred_S01_2222222222": "P002",
    }
    assert all(rec["strict_match"] for rec in mapping["alignments"])

    closing_payload = {
        "metadata": {
            "provider": "groq",
            "model": "openai/gpt-oss-20b",
            "extraction_prompt_version": "v2",
            "extraction_mode": "replay",
            "split": "dev",
            "completed": True,
            "confirmed_free_tier_or_local": True,
        },
        "summary": {
            "actual_expenditure_usd": 0.0,
            "failed_extraction_inferences": 0,
            "failed_closing_inferences": 0,
            "estimated_full_end_to_end_uncached": {
                "total_latency_seconds": 1.2,
                "median_latency_per_message_seconds": 0.3,
                "median_closing_latency_per_active_message_seconds": 0.25,
                "estimated_total_cost_usd": 0.0005,
                "estimated_cost_per_1k_messages_usd": 0.125,
            },
        },
        "registered_promises": reg_promises,
        "predicted_events": [
            {
                "message_id": "m3",
                "promise_id": "pred_S01_1111111111",
                "event": "done",
                "new_due_iso": None,
                "source_span": "Attached latency numbers.",
                "confidence": 0.97,
            },
            {
                "message_id": "m4",
                "promise_id": "pred_S01_2222222222",
                "event": "rescheduled",
                "new_due_iso": "2026-12-02T18:00:00+05:30",
                "source_span": "Case study slide aaj EOD tak bhejunga.",
                "confidence": 0.95,
            },
        ],
        "final_registry": reg_promises,
        "message_results": [
            {
                "message_id": mid,
                "closing": {"success": True},
                "extraction": {
                    "message_id": mid,
                    "success": True,
                    "provider": "groq",
                    "model": "openai/gpt-oss-20b",
                    "prompt_version": "v2",
                    "total_latency_seconds": 0.2,
                    "rate_limit_wait_seconds": 0.0,
                    "input_tokens": 200,
                    "output_tokens": 40,
                    "promises": [p for p in reg_promises if p["message_id"] == mid],
                },
            }
            for mid in ["m1", "m2", "m3", "m4"]
        ],
    }

    report = evaluate_closing(
        gold_events=gold_events,
        gold_promises=gold_promises,
        closing_results=closing_payload,
        messages=messages,
        expected_split="dev",
    )

    assert report["overall"] == {
        "tp": 2,
        "fp": 0,
        "fn": 0,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
    }
    assert report["per_event_type"]["done"]["f1"] == 1.0
    assert report["per_event_type"]["rescheduled"]["f1"] == 1.0
    assert report["promise_linking"]["accuracy"] == 1.0
    assert report["cross_app_completion"]["tp"] == 1
    assert report["cross_app_completion"]["f1"] == 1.0
    assert report["cross_app_overall"]["tp"] == 1
    assert report["rescheduled_deadline_accuracy"]["accuracy"] == 1.0
    assert report["final_promise_status"]["accuracy"] == 1.0

    unified = evaluate_unified(
        gold_promises=gold_promises,
        gold_events=gold_events,
        closing_results=closing_payload,
        messages=messages,
        expected_split="dev",
    )
    assert unified["extraction"]["lenient"]["f1"] == 1.0
    assert unified["closing"]["overall"]["f1"] == 1.0
    assert unified["end_to_end_performance"]["median_latency_per_message_seconds"] == 0.3


def test_unmapped_cross_app_false_positives_and_duplicate_predictions() -> None:
    messages = _sample_closing_messages()
    gold_promises = _sample_closing_gold_promises()
    gold_events = [
        {
            "message_id": "m3",
            "promise_id": "P001",
            "event": "done",
            "new_due_iso": None,
        }
    ]

    reg_promises = [
        {
            "promise_id": "pred_S01_111",
            "message_id": "m1",
            "owner": "Rahul",
            "counterparty": "Priya",
            "action": "send latency numbers",
            "original_due": "2026-12-01T18:00:00+05:30",
            "due": "2026-12-01T18:00:00+05:30",
            "source_span": "Latency numbers aaj shaam tak bhejta hoon.",
            "hedged": False,
            "status": "done",
        },
        {
            "promise_id": "pred_S01_hallucinated",
            "message_id": "m2",
            "owner": "Priya",
            "counterparty": "Rahul",
            "action": "approve budget",
            "original_due": None,
            "due": None,
            "source_span": "unrelated span",
            "hedged": False,
            "status": "done",
        },
    ]

    closing_payload = {
        "metadata": {
            "provider": "ollama",
            "model": "qwen2.5:7b",
            "extraction_prompt_version": "v2",
            "completed": True,
        },
        "registered_promises": reg_promises,
        "predicted_events": [
            {
                "message_id": "m3",
                "promise_id": "pred_S01_111",
                "event": "done",
                "new_due_iso": None,
                "source_span": "Attached latency numbers.",
                "confidence": 0.96,
            },
            {
                "message_id": "m3",
                "promise_id": "pred_S01_111",
                "event": "done",
                "new_due_iso": None,
                "source_span": "Attached latency numbers.",
                "confidence": 0.90,
            },
            {
                "message_id": "m3",
                "promise_id": "pred_S01_hallucinated",
                "event": "done",
                "new_due_iso": None,
                "source_span": "Attached latency numbers.",
                "confidence": 0.85,
            },
        ],
        "final_registry": reg_promises,
        "message_results": [
            {"message_id": mid, "closing": {"success": True}} for mid in ["m1", "m2", "m3", "m4"]
        ],
    }

    report = evaluate_closing(
        gold_events=gold_events,
        gold_promises=gold_promises,
        closing_results=closing_payload,
        messages=messages,
    )

    assert report["overall"]["tp"] == 1
    assert report["overall"]["fp"] == 2
    assert report["overall"]["fn"] == 0
    assert report["cross_app_completion"]["tp"] == 1
    assert report["cross_app_completion"]["fp"] == 2
    assert report["cross_app_completion"]["precision"] == round(1 / 3, 6)
    assert report["promise_linking"]["correct_links"] == 1
    assert report["promise_linking"]["wrong_links"] == 2
    assert report["promise_linking"]["accuracy"] == round(1 / 3, 6)


def test_cancellation_reschedule_deadline_mismatch_and_extraction_miss_fn() -> None:
    messages = [
        {
            "id": "m1",
            "scenario_id": "S02",
            "source": "whatsapp_group",
            "thread": "ops",
            "sender": "Amit",
            "recipients": ["Neha"],
            "timestamp": "2026-12-01T10:00:00+05:30",
            "text": "Vendor call schedule kar dunga.",
        },
        {
            "id": "m2",
            "scenario_id": "S02",
            "source": "whatsapp_group",
            "thread": "ops",
            "sender": "Amit",
            "recipients": ["Neha"],
            "timestamp": "2026-12-01T11:00:00+05:30",
            "text": "Invoice bhej dunga.",
        },
        {
            "id": "m3",
            "scenario_id": "S02",
            "source": "whatsapp_group",
            "thread": "ops",
            "sender": "Amit",
            "recipients": ["Neha"],
            "timestamp": "2026-12-01T12:00:00+05:30",
            "text": "Report kal bhej dunga.",
        },
        {
            "id": "m4",
            "scenario_id": "S02",
            "source": "whatsapp_group",
            "thread": "ops",
            "sender": "Amit",
            "recipients": ["Neha"],
            "timestamp": "2026-12-01T15:00:00+05:30",
            "text": "Vendor call cancel kar do, report parso bhejunga.",
        },
    ]
    gold_promises = [
        {
            "promise_id": "P010",
            "message_id": "m1",
            "owner": "Amit",
            "counterparty": "Neha",
            "action": "schedule vendor call",
            "due_iso": None,
            "source_span": "Vendor call schedule kar dunga.",
            "hedged": False,
            "status_final": "cancelled",
        },
        {
            "promise_id": "P011",
            "message_id": "m2",
            "owner": "Amit",
            "counterparty": "Neha",
            "action": "send invoice",
            "due_iso": None,
            "source_span": "Invoice bhej dunga.",
            "hedged": False,
            "status_final": "done",
        },
        {
            "promise_id": "P012",
            "message_id": "m3",
            "owner": "Amit",
            "counterparty": "Neha",
            "action": "send report",
            "due_iso": "2026-12-02T18:00:00+05:30",
            "source_span": "Report kal bhej dunga.",
            "hedged": False,
            "status_final": "rescheduled",
        },
    ]
    gold_events = [
        {"message_id": "m4", "promise_id": "P010", "event": "cancelled", "new_due_iso": None},
        {"message_id": "m4", "promise_id": "P011", "event": "done", "new_due_iso": None},
        {
            "message_id": "m4",
            "promise_id": "P012",
            "event": "rescheduled",
            "new_due_iso": "2026-12-03T18:00:00+05:30",
        },
    ]

    reg_promises = [
        {
            "promise_id": "pred_S02_10",
            "message_id": "m1",
            "owner": "Amit",
            "counterparty": "Neha",
            "action": "schedule vendor call",
            "original_due": None,
            "due": None,
            "source_span": "Vendor call schedule kar dunga.",
            "hedged": False,
            "status": "cancelled",
        },
        {
            "promise_id": "pred_S02_12",
            "message_id": "m3",
            "owner": "Amit",
            "counterparty": "Neha",
            "action": "send report",
            "original_due": "2026-12-02T18:00:00+05:30",
            "due": "2026-12-04T18:00:00+05:30",
            "source_span": "Report kal bhej dunga.",
            "hedged": False,
            "status": "rescheduled",
        },
    ]

    closing_payload = {
        "metadata": {
            "provider": "groq",
            "model": "openai/gpt-oss-20b",
            "extraction_prompt_version": "v2",
            "completed": True,
        },
        "registered_promises": reg_promises,
        "predicted_events": [
            {
                "message_id": "m4",
                "promise_id": "pred_S02_10",
                "event": "cancelled",
                "new_due_iso": None,
                "source_span": "Vendor call cancel kar do",
                "confidence": 0.95,
            },
            {
                "message_id": "m4",
                "promise_id": "pred_S02_12",
                "event": "rescheduled",
                "new_due_iso": "2026-12-04T18:00:00+05:30",
                "source_span": "report parso bhejunga",
                "confidence": 0.91,
            },
        ],
        "final_registry": reg_promises,
        "message_results": [
            {"message_id": mid, "closing": {"success": True}} for mid in ["m1", "m2", "m3", "m4"]
        ],
    }

    report = evaluate_closing(
        gold_events=gold_events,
        gold_promises=gold_promises,
        closing_results=closing_payload,
        messages=messages,
    )

    assert report["per_event_type"]["cancelled"] == {
        "tp": 1,
        "fp": 0,
        "fn": 0,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
    }
    assert report["overall"]["tp"] == 2
    assert report["overall"]["fn"] == 1
    missed_reasons = [m["reason"] for m in report["error_analysis"]["missed_gold_events"]]
    assert missed_reasons == ["promise_not_extracted"]
    assert report["rescheduled_deadline_accuracy"]["accuracy"] == 0.0
    assert len(report["error_analysis"]["reschedule_deadline_mismatches"]) == 1
    assert report["final_promise_status"]["correct_final_status"] == 2
    assert report["final_promise_status"]["evaluated_gold_promises"] == 3


def test_incomplete_evaluation_protection() -> None:
    messages = _sample_closing_messages()
    gold_promises = _sample_closing_gold_promises()
    gold_events = _sample_closing_gold_events()

    incomplete_payload = {
        "metadata": {
            "provider": "groq",
            "model": "openai/gpt-oss-20b",
            "extraction_prompt_version": "v2",
            "split": "dev",
            "completed": False,
            "halted_scenario_id": "S01",
            "halted_message_id": "m3",
            "halted_reason": "QuotaExhaustedError (TPD)",
        },
        "registered_promises": [],
        "predicted_events": [],
        "final_registry": [],
        "message_results": [{"message_id": "m1", "closing": {"success": True}}],
    }

    with pytest.raises(ValueError, match="Split mismatch"):
        evaluate_closing(
            gold_events=gold_events,
            gold_promises=gold_promises,
            closing_results=incomplete_payload,
            messages=messages,
            expected_split="test",
        )

    with pytest.raises(ValueError, match="allow_incomplete=True"):
        evaluate_closing(
            gold_events=gold_events,
            gold_promises=gold_promises,
            closing_results=incomplete_payload,
            messages=messages,
            message_ids=["m1", "m2", "m3", "m4"],
            expected_split="dev",
        )

    partial_report = evaluate_closing(
        gold_events=gold_events,
        gold_promises=gold_promises,
        closing_results=incomplete_payload,
        messages=messages,
        message_ids=["m1", "m2", "m3", "m4"],
        expected_split="dev",
        allow_incomplete=True,
    )
    assert partial_report["metadata"]["complete"] is False
    assert len(partial_report["metadata"]["warnings"]) == 2
    
def test_registered_promises_without_ids_falls_back_to_final_registry() -> None:
    messages = _sample_closing_messages()
    gold_promises = _sample_closing_gold_promises()
    gold_events = _sample_closing_gold_events()

    # Matches actual saved run_closing.py schema: registered_promises stores NormalizedPromise
    # (no promise_id), while final_registry stores RegisteredPromise (with promise_id and original_due).
    registered_without_ids = [
        {
            "message_id": "m1",
            "owner": "Rahul",
            "counterparty": "Priya",
            "action": "send latency numbers",
            "due_raw": "aaj shaam tak",
            "due": "2026-12-01T18:00:00+05:30",
            "source_span": "Latency numbers aaj shaam tak bhejta hoon.",
            "hedged": False,
            "confidence": 0.96,
        },
        {
            "message_id": "m2",
            "owner": "Rahul",
            "counterparty": "Priya",
            "action": "send case study slide",
            "due_raw": "kal subah tak",
            "due": "2026-12-02T09:00:00+05:30",
            "source_span": "Case study slide kal subah tak bhej dunga.",
            "hedged": False,
            "confidence": 0.94,
        },
    ]

    final_registry_with_ids = [
        {
            "promise_id": "pred_S01_1111111111",
            "message_id": "m1",
            "owner": "Rahul",
            "counterparty": "Priya",
            "action": "send latency numbers",
            "original_due": "2026-12-01T18:00:00+05:30",
            "due": "2026-12-01T18:00:00+05:30",
            "source_span": "Latency numbers aaj shaam tak bhejta hoon.",
            "hedged": False,
            "status": "done",
        },
        {
            "promise_id": "pred_S01_2222222222",
            "message_id": "m2",
            "owner": "Rahul",
            "counterparty": "Priya",
            "action": "send case study slide",
            "original_due": "2026-12-02T09:00:00+05:30",
            "due": "2026-12-02T18:00:00+05:30",
            "source_span": "Case study slide kal subah tak bhej dunga.",
            "hedged": False,
            "status": "rescheduled",
        },
    ]

    closing_payload = {
        "metadata": {
            "provider": "groq",
            "model": "openai/gpt-oss-20b",
            "extraction_prompt_version": "v2",
            "extraction_mode": "replay",
            "split": "dev",
            "completed": True,
        },
        "registered_promises": registered_without_ids,
        "predicted_events": [
            {
                "message_id": "m3",
                "promise_id": "pred_S01_1111111111",
                "event": "done",
                "new_due_iso": None,
                "source_span": "Attached latency numbers.",
                "confidence": 0.97,
            },
            {
                "message_id": "m4",
                "promise_id": "pred_S01_2222222222",
                "event": "rescheduled",
                "new_due_iso": "2026-12-02T18:00:00+05:30",
                "source_span": "Case study slide aaj EOD tak bhejunga.",
                "confidence": 0.95,
            },
        ],
        "final_registry": final_registry_with_ids,
        "message_results": [
            {"message_id": mid, "closing": {"success": True}} for mid in ["m1", "m2", "m3", "m4"]
        ],
    }

    report = evaluate_closing(
        gold_events=gold_events,
        gold_promises=gold_promises,
        closing_results=closing_payload,
        messages=messages,
        expected_split="dev",
    )

    assert report["metadata"]["aligned_promise_count"] == 2
    assert report["overall"] == {
        "tp": 2,
        "fp": 0,
        "fn": 0,
        "precision": 1.0,
        "recall": 1.0,
        "f1": 1.0,
    }
    assert report["final_promise_status"]["accuracy"] == 1.0