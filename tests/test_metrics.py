from ora.metrics import (
    calculate_field_accuracy,
    calculate_performance,
    calculate_prf,
    calculate_span_iou,
    evaluate_extraction,
    is_action_equivalent,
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
    # 4 shared tokens out of 5 unique union tokens = 0.8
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
    # m1 is missed (FN), m3 is hallucinated (FP)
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
    # Overlapping span (IoU >= 0.5), same owner, but wrong counterparty and hedged=True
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

    # Both gold and predictions empty -> safe zero handling
    empty_prf = calculate_prf(0, 0, 0)
    assert empty_prf["f1"] == 0.0
    assert calculate_field_accuracy([])["owner_accuracy"] == 0.0


def test_missing_extraction_results_counted_in_denominator() -> None:
    gold = [_gold_item(msg_id="m1"), _gold_item(msg_id="m2")]
    # Only m1 was saved; m2 is completely missing from extraction_results
    results = [_result_item("m1", promises=[_pred_item(msg_id="m1")], success=True)]

    report = evaluate_extraction(gold, results, message_ids=["m1", "m2"])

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