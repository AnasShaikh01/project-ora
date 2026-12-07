import json
from pathlib import Path
from unittest.mock import patch
from ora.metrics import evaluate_extraction, evaluate_unified
from scripts.run_eval import render_consolidated_tables, run_all_evaluations


def _build_fixture_dataset(tmp_path: Path) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    results_dir = tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()

    messages = [
        {
            "id": "dev_m1",
            "scenario_id": "S_DEV",
            "source": "whatsapp_group",
            "thread": "core",
            "sender": "Rahul",
            "recipients": ["Priya"],
            "timestamp": "2026-12-01T10:00:00+05:30",
            "text": "Latency numbers aaj shaam tak bhejta hoon.",
        },
        {
            "id": "dev_m2",
            "scenario_id": "S_DEV",
            "source": "email",
            "thread": "metrics",
            "sender": "Rahul",
            "recipients": ["Priya"],
            "timestamp": "2026-12-01T17:30:00+05:30",
            "text": "Attached latency numbers.",
        },
        {
            "id": "test_m1",
            "scenario_id": "S_TEST",
            "source": "whatsapp_group",
            "thread": "ops",
            "sender": "Amit",
            "recipients": ["Neha"],
            "timestamp": "2026-12-02T10:00:00+05:30",
            "text": "Release notes kal subah bhej dunga.",
        },
        {
            "id": "test_m2",
            "scenario_id": "S_TEST",
            "source": "whatsapp_group",
            "thread": "ops",
            "sender": "Amit",
            "recipients": ["Neha"],
            "timestamp": "2026-12-03T08:45:00+05:30",
            "text": "Release notes shared.",
        },
    ]

    split_data = {
        "dev": {"scenario_ids": ["S_DEV"]},
        "test": {"scenario_ids": ["S_TEST"]},
    }

    gold_promises = [
        {
            "promise_id": "P001",
            "message_id": "dev_m1",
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
            "message_id": "test_m1",
            "owner": "Amit",
            "counterparty": "Neha",
            "action": "send release notes",
            "due_iso": "2026-12-03T09:00:00+05:30",
            "source_span": "Release notes kal subah bhej dunga.",
            "hedged": False,
            "status_final": "done",
        },
    ]

    gold_events = [
        {
            "message_id": "dev_m2",
            "promise_id": "P001",
            "event": "done",
            "new_due_iso": None,
        },
        {
            "message_id": "test_m2",
            "promise_id": "P002",
            "event": "done",
            "new_due_iso": None,
        },
    ]

    messages_path = data_dir / "messages.json"
    splits_path = data_dir / "splits.json"
    gold_promises_path = data_dir / "gold_promises.json"
    gold_events_path = data_dir / "gold_events.json"

    messages_path.write_text(json.dumps(messages), encoding="utf-8")
    splits_path.write_text(json.dumps(split_data), encoding="utf-8")
    gold_promises_path.write_text(json.dumps(gold_promises), encoding="utf-8")
    gold_events_path.write_text(json.dumps(gold_events), encoding="utf-8")

    return {
        "results_dir": results_dir,
        "messages_path": messages_path,
        "splits_path": splits_path,
        "gold_promises_path": gold_promises_path,
        "gold_events_path": gold_events_path,
    }


def _make_ext_records(
    split_prefix: str,
    provider: str,
    model: str,
    prompt_version: str,
    promise_obj: dict,
) -> list[dict]:
    return [
        {
            "message_id": f"{split_prefix}_m1",
            "success": True,
            "promises": [promise_obj],
            "rejected_predictions": [],
            "warnings": [],
            "error": None,
            "raw_responses": [],
            "provider": provider,
            "model": model,
            "prompt_version": prompt_version,
            "total_latency_seconds": 0.4,
            "llm_latency_seconds": 0.39,
            "rate_limit_wait_seconds": 0.0,
            "request_count": 1,
            "retry_count": 0,
            "input_tokens": 300,
            "output_tokens": 60,
        },
        {
            "message_id": f"{split_prefix}_m2",
            "success": True,
            "promises": [],
            "rejected_predictions": [],
            "warnings": [],
            "error": None,
            "raw_responses": [],
            "provider": provider,
            "model": model,
            "prompt_version": prompt_version,
            "total_latency_seconds": 0.3,
            "llm_latency_seconds": 0.29,
            "rate_limit_wait_seconds": 0.0,
            "request_count": 1,
            "retry_count": 0,
            "input_tokens": 250,
            "output_tokens": 20,
        },
    ]


def _make_closing_payload(
    split: str,
    provider: str,
    model: str,
    prompt_version: str,
    ext_mode: str,
    completed: bool,
    ext_records: list[dict],
    reg_promise_with_id: dict | None,
    pred_event: dict | None,
    halted_reason: str | None = None,
    cache_hits: int = 0,
) -> dict:
    msg_ids = [r["message_id"] for r in ext_records]
    return {
        "metadata": {
            "split": split,
            "extraction_mode": ext_mode,
            "completed": completed,
            "halted_scenario_id": f"S_{split.upper()}" if not completed else None,
            "halted_message_id": f"{split}_m2" if not completed else None,
            "halted_reason": halted_reason,
            "provider": provider,
            "model": model,
            "extraction_prompt_version": prompt_version,
            "confirmed_free_tier_or_local": True,
            "cache_hits": cache_hits,
        },
        "summary": {
            "actual_expenditure_usd": 0.0,
            "failed_extraction_inferences": 0,
            "failed_closing_inferences": 0 if completed else 1,
            "cache_hits": cache_hits,
            "estimated_full_end_to_end_uncached": {
                "total_latency_seconds": 1.1,
                "median_latency_per_message_seconds": 0.55,
                "median_closing_latency_per_active_message_seconds": 0.4,
                "estimated_total_cost_usd": 0.0004 if provider == "groq" else 0.0,
                "estimated_cost_per_1k_messages_usd": 0.2 if provider == "groq" else 0.0,
            },
        },
        "registered_promises": [
            {
                k: v
                for k, v in reg_promise_with_id.items()
                if k not in {"promise_id", "original_due", "status"}
            }
        ]
        if reg_promise_with_id
        else [],
        "predicted_events": [pred_event] if pred_event else [],
        "final_registry": [reg_promise_with_id] if reg_promise_with_id else [],
        "message_results": [
            {
                "message_id": mid,
                "closing": {"message_id": mid, "success": True},
                "extraction": rec,
            }
            for mid, rec in zip(msg_ids, ext_records)
        ],
    }


def _populate_complete_results(results_dir: Path) -> None:
    dev_prom = {
        "message_id": "dev_m1",
        "owner": "Rahul",
        "counterparty": "Priya",
        "action": "send latency numbers",
        "due_raw": "aaj shaam tak",
        "due": "2026-12-01T18:00:00+05:30",
        "source_span": "Latency numbers aaj shaam tak bhejta hoon.",
        "hedged": False,
        "confidence": 0.96,
    }
    test_prom = {
        "message_id": "test_m1",
        "owner": "Amit",
        "counterparty": "Neha",
        "action": "send release notes",
        "due_raw": "kal subah",
        "due": "2026-12-03T09:00:00+05:30",
        "source_span": "Release notes kal subah bhej dunga.",
        "hedged": False,
        "confidence": 0.95,
    }

    for fname, prov, model, pv in [
        ("dev_groq_v1.json", "groq", "openai/gpt-oss-20b", "v1"),
        ("dev_groq_v2.json", "groq", "openai/gpt-oss-20b", "v2"),
        ("dev_ollama_v1.json", "ollama", "qwen2.5:1.5b", "v1"),
        ("dev_ollama_v2.json", "ollama", "qwen2.5:1.5b", "v2"),
    ]:
        recs = _make_ext_records("dev", prov, model, pv, dev_prom)
        (results_dir / fname).write_text(json.dumps(recs), encoding="utf-8")

    for fname, split, prov, model, ext_mode, prom, pid, close_mid in [
        (
            "closing_dev_groq_v2.json",
            "dev",
            "groq",
            "openai/gpt-oss-20b",
            "replay",
            dev_prom,
            "pred_S_DEV_111",
            "dev_m2",
        ),
        (
            "closing_dev_ollama_v2.json",
            "dev",
            "ollama",
            "qwen2.5:1.5b",
            "replay",
            dev_prom,
            "pred_S_DEV_222",
            "dev_m2",
        ),
        (
            "closing_test_groq_v2.json",
            "test",
            "groq",
            "openai/gpt-oss-20b",
            "live",
            test_prom,
            "pred_S_TEST_111",
            "test_m2",
        ),
        (
            "closing_test_ollama_v2.json",
            "test",
            "ollama",
            "qwen2.5:1.5b",
            "live",
            test_prom,
            "pred_S_TEST_222",
            "test_m2",
        ),
    ]:
        recs = _make_ext_records(split, prov, model, "v2", prom)
        reg = {
            **prom,
            "promise_id": pid,
            "original_due": prom["due"],
            "status": "done",
        }
        ev = {
            "message_id": close_mid,
            "promise_id": pid,
            "event": "done",
            "new_due_iso": None,
            "source_span": "shared",
            "confidence": 0.97,
        }
        payload = _make_closing_payload(
            split=split,
            provider=prov,
            model=model,
            prompt_version="v2",
            ext_mode=ext_mode,
            completed=True,
            ext_records=recs,
            reg_promise_with_id=reg,
            pred_event=ev,
        )
        (results_dir / fname).write_text(json.dumps(payload), encoding="utf-8")


def test_all_complete_zero_llm_calls_and_exact_metric_reproduction(tmp_path: Path) -> None:
    paths = _build_fixture_dataset(tmp_path)
    _populate_complete_results(paths["results_dir"])
    summary_path = paths["results_dir"] / "evaluation_summary.json"

    with patch("ora.llm.call_llm", side_effect=AssertionError("LLM must not be called")):
        summary = run_all_evaluations(
            results_dir=paths["results_dir"],
            gold_promises_path=paths["gold_promises_path"],
            gold_events_path=paths["gold_events_path"],
            messages_path=paths["messages_path"],
            splits_path=paths["splits_path"],
            summary_output_path=summary_path,
        )

    assert summary_path.exists()
    assert summary["experiments_evaluated"] == 8
    assert summary["incomplete_experiment_count"] == 0
    assert all(exp["complete"] for exp in summary["experiments"].values())

    # Assert against known exact fixture values (perfect 1.0 extraction, closing, and cross-app F1)
    groq_v2 = summary["experiments"]["groq_dev_v2"]["metrics"]
    assert groq_v2["precision"] == 1.0
    assert groq_v2["recall"] == 1.0
    assert groq_v2["lenient_f1"] == 1.0
    assert groq_v2["strict_f1"] == 1.0

    ollama_test = summary["experiments"]["ollama_test_e2e"]["metrics"]
    assert ollama_test["extraction_lenient_f1"] == 1.0
    assert ollama_test["closing_precision"] == 1.0
    assert ollama_test["closing_recall"] == 1.0
    assert ollama_test["closing_f1"] == 1.0
    # test_m1 and test_m2 are both whatsapp_group -> no cross-app completion exists in test fixture
    assert ollama_test["cross_app_completion_f1"] == 0.0
    # dev_m1 (whatsapp_group) -> dev_m2 (email) has a valid cross-app completion
    groq_dev_e2e = summary["experiments"]["groq_dev_e2e"]["metrics"]
    assert groq_dev_e2e["cross_app_completion_f1"] == 1.0
    # Zero rescheduling events in fixture -> rescheduled_deadline_accuracy must be None (N/A)
    assert ollama_test["rescheduled_deadline_accuracy"] is None

    # Cross-check wrapper matches direct calls to underlying evaluators
    direct_ext = evaluate_extraction(
        gold_promises=paths["gold_promises_path"],
        extraction_results=paths["results_dir"] / "dev_groq_v2.json",
        message_ids={"dev_m1", "dev_m2"},
    )
    assert groq_v2["lenient_f1"] == direct_ext["lenient"]["f1"]
    assert groq_v2["strict_f1"] == direct_ext["strict"]["f1"]

    direct_unified = evaluate_unified(
        gold_promises=paths["gold_promises_path"],
        gold_events=paths["gold_events_path"],
        closing_results=paths["results_dir"] / "closing_test_ollama_v2.json",
        messages=paths["messages_path"],
        message_ids={"test_m1", "test_m2"},
        expected_split="test",
    )
    assert ollama_test["closing_f1"] == direct_unified["closing"]["overall"]["f1"]
    assert (
        ollama_test["cross_app_completion_f1"]
        == direct_unified["closing"]["cross_app_completion"]["f1"]
    )


def test_validation_rejections_and_incomplete_handling(tmp_path: Path) -> None:
    paths = _build_fixture_dataset(tmp_path)
    _populate_complete_results(paths["results_dir"])
    res_dir = paths["results_dir"]

    # 1. Missing file
    (res_dir / "dev_ollama_v1.json").unlink()

    # 2. Invalid JSON
    (res_dir / "dev_groq_v1.json").write_text("{corrupted json", encoding="utf-8")

    # 3. Incorrect model in extraction file (qwen2.5:7b instead of expected qwen2.5:1.5b)
    wrong_model_recs = json.loads((res_dir / "dev_ollama_v2.json").read_text(encoding="utf-8"))
    wrong_model_recs[0]["model"] = "qwen2.5:7b"
    (res_dir / "dev_ollama_v2.json").write_text(json.dumps(wrong_model_recs), encoding="utf-8")

    # 4. Missing provider metadata in extraction file
    missing_prov_recs = json.loads((res_dir / "dev_groq_v2.json").read_text(encoding="utf-8"))
    del missing_prov_recs[0]["provider"]
    (res_dir / "dev_groq_v2.json").write_text(json.dumps(missing_prov_recs), encoding="utf-8")

    # 5. Incorrect split metadata in unified file
    wrong_split_payload = json.loads(
        (res_dir / "closing_dev_groq_v2.json").read_text(encoding="utf-8")
    )
    wrong_split_payload["metadata"]["split"] = "test"
    (res_dir / "closing_dev_groq_v2.json").write_text(
        json.dumps(wrong_split_payload), encoding="utf-8"
    )

    # 6. Full coverage (2/2) but failed closing inference in unified file
    failed_inf_payload = json.loads(
        (res_dir / "closing_dev_ollama_v2.json").read_text(encoding="utf-8")
    )
    failed_inf_payload["message_results"][1]["closing"]["success"] = False
    failed_inf_payload["message_results"][1]["closing"]["error"] = "Ollama read timeout"
    (res_dir / "closing_dev_ollama_v2.json").write_text(
        json.dumps(failed_inf_payload), encoding="utf-8"
    )

    # 7. Incomplete Groq Test (1/2)
    incomplete_groq = json.loads(
        (res_dir / "closing_test_groq_v2.json").read_text(encoding="utf-8")
    )
    incomplete_groq["metadata"]["completed"] = False
    incomplete_groq["metadata"]["halted_reason"] = "QuotaExhaustedError (TPD)"
    incomplete_groq["message_results"] = incomplete_groq["message_results"][:1]
    (res_dir / "closing_test_groq_v2.json").write_text(
        json.dumps(incomplete_groq), encoding="utf-8"
    )

    summary = run_all_evaluations(
        results_dir=res_dir,
        gold_promises_path=paths["gold_promises_path"],
        gold_events_path=paths["gold_events_path"],
        messages_path=paths["messages_path"],
        splits_path=paths["splits_path"],
    )

    exps = summary["experiments"]

    assert exps["ollama_dev_v1"]["complete"] is False
    assert "not found" in exps["ollama_dev_v1"]["reason"]

    assert exps["groq_dev_v1"]["complete"] is False
    assert "Invalid JSON" in exps["groq_dev_v1"]["reason"]

    assert exps["ollama_dev_v2"]["complete"] is False
    assert "Model mismatch" in exps["ollama_dev_v2"]["reason"]

    assert exps["groq_dev_v2"]["complete"] is False
    assert "Missing provider metadata" in exps["groq_dev_v2"]["reason"]

    assert exps["groq_dev_e2e"]["complete"] is False
    assert "Split mismatch" in exps["groq_dev_e2e"]["reason"]

    assert exps["ollama_dev_e2e"]["complete"] is False
    assert exps["ollama_dev_e2e"]["coverage"] == "2/2"
    assert "Incomplete inference" in exps["ollama_dev_e2e"]["reason"]

    assert exps["groq_test_e2e"]["complete"] is False
    assert exps["groq_test_e2e"]["coverage"] == "1/2"
    assert "QuotaExhaustedError" in exps["groq_test_e2e"]["reason"]

    # Ollama Test remains valid and unaffected
    assert exps["ollama_test_e2e"]["complete"] is True


def test_duplicate_unexpected_nested_mismatch_and_missing_completed_flag(tmp_path: Path) -> None:
    paths = _build_fixture_dataset(tmp_path)
    _populate_complete_results(paths["results_dir"])
    res_dir = paths["results_dir"]

    # 1. Duplicate message IDs in extraction file
    dup_recs = json.loads((res_dir / "dev_groq_v1.json").read_text(encoding="utf-8"))
    dup_recs.append(dict(dup_recs[0]))
    (res_dir / "dev_groq_v1.json").write_text(json.dumps(dup_recs), encoding="utf-8")

    # 2. Unexpected message ID belonging to another split
    unexp_recs = json.loads((res_dir / "dev_groq_v2.json").read_text(encoding="utf-8"))
    unexp_recs.append({**unexp_recs[0], "message_id": "test_m1"})
    (res_dir / "dev_groq_v2.json").write_text(json.dumps(unexp_recs), encoding="utf-8")

    # 3. Missing completed flag in unified metadata
    missing_flag = json.loads((res_dir / "closing_dev_groq_v2.json").read_text(encoding="utf-8"))
    del missing_flag["metadata"]["completed"]
    (res_dir / "closing_dev_groq_v2.json").write_text(json.dumps(missing_flag), encoding="utf-8")

    # 4. Nested message ID mismatch in unified message_results
    nested_mismatch = json.loads(
        (res_dir / "closing_dev_ollama_v2.json").read_text(encoding="utf-8")
    )
    nested_mismatch["message_results"][0]["extraction"]["message_id"] = "dev_m2"
    (res_dir / "closing_dev_ollama_v2.json").write_text(
        json.dumps(nested_mismatch), encoding="utf-8"
    )

    summary = run_all_evaluations(
        results_dir=res_dir,
        gold_promises_path=paths["gold_promises_path"],
        gold_events_path=paths["gold_events_path"],
        messages_path=paths["messages_path"],
        splits_path=paths["splits_path"],
    )

    exps = summary["experiments"]
    assert "Duplicate message_id" in exps["groq_dev_v1"]["reason"]
    assert "Split mismatch" in exps["groq_dev_v2"]["reason"]
    assert "metadata.completed" in exps["groq_dev_e2e"]["reason"]
    assert "Nested extraction message_id mismatch" in exps["ollama_dev_e2e"]["reason"]


def test_evaluation_exception_handled_and_groq_automatic_recovery(tmp_path: Path) -> None:
    paths = _build_fixture_dataset(tmp_path)
    _populate_complete_results(paths["results_dir"])
    res_dir = paths["results_dir"]

    # Start with Groq Test incomplete
    complete_groq_bytes = (res_dir / "closing_test_groq_v2.json").read_text(encoding="utf-8")
    incomplete_groq = json.loads(complete_groq_bytes)
    incomplete_groq["metadata"]["completed"] = False
    incomplete_groq["metadata"]["halted_reason"] = "QuotaExhaustedError (TPD)"
    incomplete_groq["message_results"] = incomplete_groq["message_results"][:1]
    (res_dir / "closing_test_groq_v2.json").write_text(
        json.dumps(incomplete_groq), encoding="utf-8"
    )

    # Simulate evaluate_extraction crashing on one experiment while others proceed
    # Simulate evaluate_extraction crashing on ONLY dev_groq_v1.json while other experiments proceed
    real_eval_ext = evaluate_extraction

    def _fail_only_v1(*args, **kwargs):
        records = kwargs["extraction_results"]
        if (
            records
            and records[0].get("provider") == "groq"
            and records[0].get("prompt_version") == "v1"
        ):
            raise RuntimeError("Corrupt span structure")
        return real_eval_ext(*args, **kwargs)

    with patch("scripts.run_eval.evaluate_extraction", side_effect=_fail_only_v1):
        summary_partial = run_all_evaluations(
            results_dir=res_dir,
            gold_promises_path=paths["gold_promises_path"],
            gold_events_path=paths["gold_events_path"],
            messages_path=paths["messages_path"],
            splits_path=paths["splits_path"],
        )

    assert summary_partial["experiments"]["groq_dev_v1"]["complete"] is False
    assert "Evaluation exception (RuntimeError): Corrupt span structure" in summary_partial["experiments"]["groq_dev_v1"]["reason"]
    assert summary_partial["experiments"]["groq_dev_v2"]["complete"] is True
    assert summary_partial["experiments"]["groq_test_e2e"]["complete"] is False
    assert summary_partial["experiments"]["ollama_test_e2e"]["complete"] is True

    # Now replace Groq Test file with completed cached results matching actual saved schema
    completed_cached_groq = json.loads(complete_groq_bytes)
    completed_cached_groq["metadata"].pop("cache_hits", None)
    completed_cached_groq["summary"].pop("cache_hits", None)
    completed_cached_groq["summary"]["cached_inference"] = {
        "extraction_cache_hits": 1,
        "closing_cache_hits": 1,
    }
    completed_cached_groq["message_results"][0]["extraction"]["cache_hits"] = 1
    completed_cached_groq["message_results"][1]["closing"]["cache_hits"] = 1
    (res_dir / "closing_test_groq_v2.json").write_text(
        json.dumps(completed_cached_groq), encoding="utf-8"
    )

    summary_recovered = run_all_evaluations(
        results_dir=res_dir,
        gold_promises_path=paths["gold_promises_path"],
        gold_events_path=paths["gold_events_path"],
        messages_path=paths["messages_path"],
        splits_path=paths["splits_path"],
    )

    groq_test_exp = summary_recovered["experiments"]["groq_test_e2e"]
    assert groq_test_exp["complete"] is True
    assert groq_test_exp["coverage"] == "2/2"
    assert groq_test_exp["execution_type"] == "cached"
    assert (
        groq_test_exp["latency_measurement_note"]
        == "Reconstructed from original inference measurements"
    )
    assert groq_test_exp["metrics"]["closing_f1"] == 1.0
    assert groq_test_exp["metrics"]["rescheduled_deadline_accuracy"] is None

    # Verify Rich rendering executes cleanly with N/A for undefined rescheduled accuracy
    render_consolidated_tables(summary_recovered, res_dir / "evaluation_summary.json")
    
def test_missing_prompt_version_nested_records_and_invalid_execution_mode(tmp_path: Path) -> None:
    paths = _build_fixture_dataset(tmp_path)
    _populate_complete_results(paths["results_dir"])
    res_dir = paths["results_dir"]

    # 1. Missing prompt_version metadata in extraction file
    missing_pv = json.loads((res_dir / "dev_groq_v1.json").read_text(encoding="utf-8"))
    del missing_pv[0]["prompt_version"]
    (res_dir / "dev_groq_v1.json").write_text(json.dumps(missing_pv), encoding="utf-8")

    # 2. Missing nested extraction record in unified file
    missing_nested_ext = json.loads(
        (res_dir / "closing_dev_groq_v2.json").read_text(encoding="utf-8")
    )
    del missing_nested_ext["message_results"][0]["extraction"]
    (res_dir / "closing_dev_groq_v2.json").write_text(
        json.dumps(missing_nested_ext), encoding="utf-8"
    )

    # 3. Missing nested closing record in unified file
    missing_nested_close = json.loads(
        (res_dir / "closing_dev_ollama_v2.json").read_text(encoding="utf-8")
    )
    del missing_nested_close["message_results"][1]["closing"]
    (res_dir / "closing_dev_ollama_v2.json").write_text(
        json.dumps(missing_nested_close), encoding="utf-8"
    )

    # 4. Forbidden 'replay' extraction_mode on held-out test split
    replay_on_test = json.loads(
        (res_dir / "closing_test_groq_v2.json").read_text(encoding="utf-8")
    )
    replay_on_test["metadata"]["extraction_mode"] = "replay"
    (res_dir / "closing_test_groq_v2.json").write_text(
        json.dumps(replay_on_test), encoding="utf-8"
    )

    # 5. Unsupported extraction_mode value
    invalid_mode = json.loads(
        (res_dir / "closing_test_ollama_v2.json").read_text(encoding="utf-8")
    )
    invalid_mode["metadata"]["extraction_mode"] = "hybrid_guess"
    (res_dir / "closing_test_ollama_v2.json").write_text(
        json.dumps(invalid_mode), encoding="utf-8"
    )

    summary = run_all_evaluations(
        results_dir=res_dir,
        gold_promises_path=paths["gold_promises_path"],
        gold_events_path=paths["gold_events_path"],
        messages_path=paths["messages_path"],
        splits_path=paths["splits_path"],
    )

    exps = summary["experiments"]
    assert "Missing prompt_version metadata" in exps["groq_dev_v1"]["reason"]
    assert "Missing or invalid nested extraction record" in exps["groq_dev_e2e"]["reason"]
    assert "Missing or invalid nested closing record" in exps["ollama_dev_e2e"]["reason"]
    assert "Replay extraction_mode is forbidden" in exps["groq_test_e2e"]["reason"]
    assert "Missing or invalid extraction_mode" in exps["ollama_test_e2e"]["reason"]