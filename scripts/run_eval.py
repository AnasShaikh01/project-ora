import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
from rich.console import Console
from rich.table import Table
from ora import config
from ora.context import load_split_messages
from ora.metrics import evaluate_extraction, evaluate_unified

console = Console()

@dataclass(frozen=True)
class ExperimentSpec:
    key: str
    label: str
    mode: str
    filename: str
    provider: str
    expected_model: str
    split: str
    prompt_version: str
    is_free_tier_or_local: bool

EXPERIMENTS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        key="groq_dev_v1",
        label="Groq Dev V1",
        mode="extraction",
        filename="dev_groq_v1.json",
        provider="groq",
        expected_model="openai/gpt-oss-20b",
        split="dev",
        prompt_version="v1",
        is_free_tier_or_local=True,
    ),
    ExperimentSpec(
        key="groq_dev_v2",
        label="Groq Dev V2",
        mode="extraction",
        filename="dev_groq_v2.json",
        provider="groq",
        expected_model="openai/gpt-oss-20b",
        split="dev",
        prompt_version="v2",
        is_free_tier_or_local=True,
    ),
    ExperimentSpec(
        key="ollama_dev_v1",
        label="Ollama Dev V1",
        mode="extraction",
        filename="dev_ollama_v1.json",
        provider="ollama",
        expected_model="qwen2.5:1.5b",
        split="dev",
        prompt_version="v1",
        is_free_tier_or_local=True,
    ),
    ExperimentSpec(
        key="ollama_dev_v2",
        label="Ollama Dev V2",
        mode="extraction",
        filename="dev_ollama_v2.json",
        provider="ollama",
        expected_model="qwen2.5:1.5b",
        split="dev",
        prompt_version="v2",
        is_free_tier_or_local=True,
    ),
    ExperimentSpec(
        key="groq_dev_e2e",
        label="Groq Dev E2E",
        mode="unified",
        filename="closing_dev_groq_v2.json",
        provider="groq",
        expected_model="openai/gpt-oss-20b",
        split="dev",
        prompt_version="v2",
        is_free_tier_or_local=True,
    ),
    ExperimentSpec(
        key="ollama_dev_e2e",
        label="Ollama Dev E2E",
        mode="unified",
        filename="closing_dev_ollama_v2.json",
        provider="ollama",
        expected_model="qwen2.5:1.5b",
        split="dev",
        prompt_version="v2",
        is_free_tier_or_local=True,
    ),
    ExperimentSpec(
        key="groq_test_e2e",
        label="Groq Test E2E",
        mode="unified",
        filename="closing_test_groq_v2.json",
        provider="groq",
        expected_model="openai/gpt-oss-20b",
        split="test",
        prompt_version="v2",
        is_free_tier_or_local=True,
    ),
    ExperimentSpec(
        key="ollama_test_e2e",
        label="Ollama Test E2E",
        mode="unified",
        filename="closing_test_ollama_v2.json",
        provider="ollama",
        expected_model="qwen2.5:1.5b",
        split="test",
        prompt_version="v2",
        is_free_tier_or_local=True,
    ),
)

def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    pct = val * 100.0
    if abs(pct - round(pct)) < 1e-6:
        return f"{int(round(pct))}%"
    return f"{pct:.2f}%"

def _fmt_latency(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val:.3f}s"

def _fmt_cost_1k(val: float | None) -> str:
    if val is None:
        return "N/A"
    if val == 0.0:
        return "$0"
    return f"${val:.3f}"

def _fmt_usd(val: float | None) -> str:
    if val is None:
        return "N/A"
    if val == 0.0:
        return "$0"
    return f"${val:.4f}"

def _provider_display(provider: str) -> str:
    return "Groq" if provider == "groq" else "Ollama"

def _status_display(complete: bool) -> str:
    return "[green]COMPLETE[/green]" if complete else "[yellow]INCOMPLETE[/yellow]"

def _build_base_entry(spec: ExperimentSpec, total_expected: int) -> dict[str, Any]:
    return {
        "experiment": spec.label,
        "mode": spec.mode,
        "file": spec.filename,
        "provider": spec.provider,
        "expected_model": spec.expected_model,
        "model": None,
        "prompt_version": spec.prompt_version,
        "split": spec.split,
        "coverage": f"0/{total_expected}",
        "processed_messages": 0,
        "expected_messages": total_expected,
        "complete": False,
        "reason": None,
        "metrics": None,
    }

def _determine_latency_description(
    ext_mode: str,
    meta: dict[str, Any],
    summary_obj: dict[str, Any],
    msg_results: list[dict[str, Any]],
) -> tuple[str, str]:
    cache_hits = 0
    nested_cached = (
        summary_obj.get("cached_inference") if isinstance(summary_obj, dict) else None
    )
    for source_dict in (meta, summary_obj, nested_cached):
        if not isinstance(source_dict, dict):
            continue
        for k, v in source_dict.items():
            if (str(k).lower() in {
                    "cache_hits",
                    "extraction_cache_hits",
                    "closing_cache_hits",
                }
                and isinstance(v, (int, float)) and v > 0):
                cache_hits += int(v)

    for mr in msg_results:
        if not isinstance(mr, dict):
            continue
        if mr.get("cache_hit") is True or mr.get("from_cache") is True:
            cache_hits += 1
        cache_hits += int(mr.get("cache_hits") or 0)
        for sub_key in ("extraction", "closing"):
            sub = mr.get(sub_key)
            if isinstance(sub, dict):
                if sub.get("cache_hit") is True or sub.get("from_cache") is True:
                    cache_hits += 1
                cache_hits += int(sub.get("cache_hits") or 0)

    if ext_mode == "replay":
        return "replay", "Reconstructed end-to-end latency"
    if cache_hits > 0:
        return "cached", "Reconstructed from original inference measurements"
    return "fresh", "Measured end-to-end latency"

def _validate_and_evaluate_extraction(
    spec: ExperimentSpec,
    file_path: Path,
    split_ids: set[str],
    gold_promises_path: Path,
) -> dict[str, Any]:
    total_expected = len(split_ids)
    base_entry = _build_base_entry(spec, total_expected)

    if not file_path.exists():
        base_entry["reason"] = f"Results file not found: {file_path.name}"
        return base_entry

    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except Exception as exc:
        base_entry["reason"] = f"Invalid JSON in {file_path.name}: {exc}"
        return base_entry

    if not isinstance(raw, list):
        base_entry["reason"] = f"Expected a JSON list of message results in {file_path.name}."
        return base_entry

    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    unexpected_ids: list[str] = []
    records_by_id: dict[str, dict[str, Any]] = {}
    detected_models: set[str] = set()

    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            base_entry["reason"] = f"Malformed non-object record at index {idx} in {file_path.name}."
            return base_entry

        mid = str(item.get("message_id") or "").strip()
        if not mid:
            base_entry["reason"] = f"Missing message_id at index {idx} in {file_path.name}."
            return base_entry

        rec_provider = str(item.get("provider") or "").strip().lower()
        rec_prompt = str(item.get("prompt_version") or "").strip().lower()
        rec_model = str(item.get("model") or "").strip()

        if not rec_provider:
            base_entry["reason"] = f"Missing provider metadata on '{mid}' in {file_path.name}."
            return base_entry
        if rec_provider != spec.provider:
            base_entry["reason"] = (
                f"Provider mismatch in {file_path.name}: expected '{spec.provider}', found '{rec_provider}'."
            )
            return base_entry

        if not rec_prompt:
            base_entry["reason"] = f"Missing prompt_version metadata on '{mid}' in {file_path.name}."
            return base_entry
        if rec_prompt != spec.prompt_version:
            base_entry["reason"] = (
                f"Prompt version mismatch in {file_path.name}: expected '{spec.prompt_version}', found '{rec_prompt}'."
            )
            return base_entry

        if not rec_model:
            base_entry["reason"] = f"Missing model metadata on '{mid}' in {file_path.name}."
            return base_entry
        if rec_model != spec.expected_model:
            base_entry["reason"] = (
                f"Model mismatch in {file_path.name}: expected '{spec.expected_model}', found '{rec_model}'."
            )
            return base_entry

        detected_models.add(rec_model)

        if mid in seen_ids:
            duplicate_ids.append(mid)
        else:
            seen_ids.add(mid)
            records_by_id[mid] = item

        if mid not in split_ids:
            unexpected_ids.append(mid)

    base_entry["model"] = next(iter(detected_models), None)
    covered_count = len(seen_ids & split_ids)
    base_entry["processed_messages"] = covered_count
    base_entry["coverage"] = f"{covered_count}/{total_expected}"

    if duplicate_ids:
        base_entry["reason"] = (
            f"Duplicate message_id(s) in {file_path.name}: {sorted(set(duplicate_ids))[:5]}."
        )
        return base_entry

    if unexpected_ids:
        base_entry["reason"] = (
            f"Split mismatch in {file_path.name}: found {len(unexpected_ids)} message_id(s) "
            f"outside '{spec.split}' split (e.g. {unexpected_ids[:3]})."
        )
        return base_entry

    if seen_ids != split_ids:
        missing = sorted(split_ids - seen_ids)
        base_entry["reason"] = (
            f"Incomplete split coverage ({covered_count}/{total_expected}); "
            f"missing {len(missing)} message(s) (e.g. {missing[:3]})."
        )
        return base_entry

    failed_msgs = [
        mid for mid, rec in sorted(records_by_id.items()) if rec.get("success") is not True
    ]
    if failed_msgs:
        first_err = records_by_id[failed_msgs[0]].get("error") or "Unknown inference failure"
        base_entry["reason"] = (
            f"Incomplete inference: {len(failed_msgs)}/{total_expected} message(s) failed "
            f"(first error on '{failed_msgs[0]}': {first_err})."
        )
        return base_entry

    report = evaluate_extraction(
        gold_promises=gold_promises_path,
        extraction_results=raw,
        message_ids=split_ids,
        is_free_tier_or_local=spec.is_free_tier_or_local,
        allow_incomplete=False,
    )

    perf = report["performance"]
    if perf.get("missing_messages", 0) > 0 or perf.get("failed_messages", 0) > 0:
        base_entry["reason"] = (
            f"Extraction evaluation reported incomplete/failed messages "
            f"(missing={perf.get('missing_messages')}, failed={perf.get('failed_messages')})."
        )
        return base_entry

    base_entry["complete"] = True
    base_entry["metrics"] = {
        "precision": report["lenient"]["precision"],
        "recall": report["lenient"]["recall"],
        "lenient_f1": report["lenient"]["f1"],
        "strict_f1": report["strict"]["f1"],
        "field_accuracy": report["field_accuracy"],
        "median_latency_seconds": perf["median_latency_seconds"],
        "median_unthrottled_latency_seconds": perf["median_unthrottled_latency_seconds"],
        "estimated_cost_per_1k_messages_usd": perf["estimated_cost_per_1k_messages_usd"],
        "actual_expenditure_usd": perf["actual_expenditure_usd"],
        "full_report": report,
    }
    return base_entry

def _validate_and_evaluate_unified(
    spec: ExperimentSpec,
    file_path: Path,
    split_ids: set[str],
    gold_promises_path: Path,
    gold_events_path: Path,
    messages_path: Path,
) -> dict[str, Any]:
    total_expected = len(split_ids)
    base_entry = _build_base_entry(spec, total_expected)
    base_entry["execution_type"] = None
    base_entry["latency_measurement_note"] = None

    if not file_path.exists():
        base_entry["reason"] = f"Results file not found: {file_path.name}"
        return base_entry

    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except Exception as exc:
        base_entry["reason"] = f"Invalid JSON in {file_path.name}: {exc}"
        return base_entry

    if not isinstance(raw, dict):
        base_entry["reason"] = f"Expected a JSON object in {file_path.name}."
        return base_entry

    meta = raw.get("metadata")
    if not isinstance(meta, dict):
        base_entry["reason"] = f"Missing or invalid 'metadata' object in {file_path.name}."
        return base_entry

    rec_provider = str(meta.get("provider") or "").strip().lower()
    rec_split = str(meta.get("split") or "").strip().lower()
    rec_prompt = str(meta.get("extraction_prompt_version") or "").strip().lower()
    rec_model = str(meta.get("model") or "").strip()
    ext_mode = str(meta.get("extraction_mode") or "").strip().lower()

    base_entry["model"] = rec_model or None

    if ext_mode not in {"live", "replay"}:
        base_entry["reason"] = (
            f"Missing or invalid extraction_mode '{ext_mode}' in {file_path.name} "
            f"(expected 'live' or 'replay')."
        )
        return base_entry

    if spec.split == "test" and ext_mode == "replay":
        base_entry["reason"] = (
            f"Replay extraction_mode is forbidden for held-out '{spec.split}' split in {file_path.name}."
        )
        return base_entry

    if not rec_provider:
        base_entry["reason"] = f"Missing provider metadata in {file_path.name}."
        return base_entry
    if rec_provider != spec.provider:
        base_entry["reason"] = (
            f"Provider mismatch in {file_path.name}: expected '{spec.provider}', found '{rec_provider}'."
        )
        return base_entry

    if not rec_model:
        base_entry["reason"] = f"Missing model metadata in {file_path.name}."
        return base_entry
    if rec_model != spec.expected_model:
        base_entry["reason"] = (
            f"Model mismatch in {file_path.name}: expected '{spec.expected_model}', found '{rec_model}'."
        )
        return base_entry

    if not rec_split:
        base_entry["reason"] = f"Missing split metadata in {file_path.name}."
        return base_entry
    if rec_split != spec.split:
        base_entry["reason"] = (
            f"Split mismatch in {file_path.name}: expected '{spec.split}', found '{rec_split}'."
        )
        return base_entry

    if not rec_prompt:
        base_entry["reason"] = f"Missing extraction_prompt_version metadata in {file_path.name}."
        return base_entry
    if rec_prompt != spec.prompt_version:
        base_entry["reason"] = (
            f"Prompt version mismatch in {file_path.name}: expected '{spec.prompt_version}', found '{rec_prompt}'."
        )
        return base_entry

    msg_results = raw.get("message_results")
    if not isinstance(msg_results, list):
        base_entry["reason"] = f"Missing or invalid 'message_results' list in {file_path.name}."
        return base_entry

    exec_type, latency_note = _determine_latency_description(
        ext_mode=ext_mode,
        meta=meta,
        summary_obj=raw.get("summary") or {},
        msg_results=msg_results,
    )
    base_entry["execution_type"] = exec_type
    base_entry["latency_measurement_note"] = latency_note

    seen_ids: set[str] = set()
    duplicate_ids: list[str] = []
    unexpected_ids: list[str] = []
    failed_inferences: list[str] = []

    for idx, mr in enumerate(msg_results):
        if not isinstance(mr, dict):
            base_entry["reason"] = (
                f"Malformed non-object record in message_results[{idx}] of {file_path.name}."
            )
            return base_entry

        mid = str(mr.get("message_id") or "").strip()
        if not mid:
            base_entry["reason"] = (
                f"Missing message_id in message_results[{idx}] of {file_path.name}."
            )
            return base_entry

        if mid in seen_ids:
            duplicate_ids.append(mid)
        else:
            seen_ids.add(mid)

        if mid not in split_ids:
            unexpected_ids.append(mid)

        ext_obj = mr.get("extraction")
        if isinstance(ext_obj, dict):
            nested_ext_mid = str(ext_obj.get("message_id") or "").strip()
            if nested_ext_mid != mid:
                base_entry["reason"] = (
                    f"Nested extraction message_id mismatch in {file_path.name}: "
                    f"parent '{mid}' vs nested '{nested_ext_mid}'."
                )
                return base_entry

            ext_prov = str(ext_obj.get("provider") or "").strip().lower()
            ext_model = str(ext_obj.get("model") or "").strip()
            ext_pv = str(ext_obj.get("prompt_version") or "").strip().lower()
            if ext_prov != spec.provider or ext_model != spec.expected_model or ext_pv != spec.prompt_version:
                base_entry["reason"] = (
                    f"Nested extraction metadata mismatch on '{mid}' in {file_path.name}: "
                    f"got ({ext_prov}, {ext_model}, {ext_pv}), expected "
                    f"({spec.provider}, {spec.expected_model}, {spec.prompt_version})."
                )
                return base_entry

            for prom in ext_obj.get("promises") or []:
                if isinstance(prom, dict):
                    prom_mid = str(prom.get("message_id") or "").strip()
                    if prom_mid != mid:
                        base_entry["reason"] = (
                            f"Nested extracted promise message_id mismatch in {file_path.name}: "
                            f"parent '{mid}' vs promise '{prom_mid}'."
                        )
                        return base_entry

            if ext_obj.get("success") is not True:
                err_msg = ext_obj.get("error") or "extraction success is not True"
                failed_inferences.append(f"{mid} (extraction: {err_msg})")
        else:
            base_entry["reason"] = (
                f"Missing or invalid nested extraction record for '{mid}' in {file_path.name}."
            )
            return base_entry

        close_obj = mr.get("closing")
        if isinstance(close_obj, dict):
            nested_close_mid = str(close_obj.get("message_id") or "").strip()
            if nested_close_mid != mid:
                base_entry["reason"] = (
                    f"Nested closing message_id mismatch in {file_path.name}: "
                    f"parent '{mid}' vs nested '{nested_close_mid}'."
                )
                return base_entry
            if close_obj.get("success") is not True:
                err_msg = close_obj.get("error") or "closing success is not True"
                failed_inferences.append(f"{mid} (closing: {err_msg})")
        else:
            base_entry["reason"] = (
                f"Missing or invalid nested closing record for '{mid}' in {file_path.name}."
            )
            return base_entry

    covered_count = len(seen_ids & split_ids)
    base_entry["processed_messages"] = covered_count
    base_entry["coverage"] = f"{covered_count}/{total_expected}"

    if "completed" not in meta or not isinstance(meta.get("completed"), bool):
        base_entry["reason"] = (
            f"Missing or non-boolean 'metadata.completed' flag in {file_path.name}."
        )
        return base_entry

    if meta["completed"] is not True:
        halted_scen = meta.get("halted_scenario_id")
        halted_msg = meta.get("halted_message_id")
        halted_reason = meta.get("halted_reason") or "Pipeline halted before completion"
        loc = f" at {halted_scen}/{halted_msg}" if (halted_scen or halted_msg) else ""
        base_entry["reason"] = (
            f"Incomplete run ({covered_count}/{total_expected}){loc}: {halted_reason}"
        )
        return base_entry

    if duplicate_ids:
        base_entry["reason"] = (
            f"Duplicate message_id(s) in {file_path.name}: {sorted(set(duplicate_ids))[:5]}."
        )
        return base_entry

    if unexpected_ids:
        base_entry["reason"] = (
            f"Split mismatch in {file_path.name}: found {len(unexpected_ids)} message_id(s) "
            f"outside '{spec.split}' split (e.g. {unexpected_ids[:3]})."
        )
        return base_entry

    if seen_ids != split_ids:
        missing = sorted(split_ids - seen_ids)
        base_entry["reason"] = (
            f"Incomplete message coverage ({covered_count}/{total_expected}); "
            f"missing {len(missing)} message(s) (e.g. {missing[:3]})."
        )
        return base_entry

    if failed_inferences:
        failed_msg_ids = {entry.split(" ", 1)[0] for entry in failed_inferences}
        base_entry["reason"] = (
            f"Incomplete inference: {len(failed_inferences)} failed inference operation(s) "
            f"across {len(failed_msg_ids)}/{total_expected} message(s) "
            f"(first: {failed_inferences[0]})."
        )
        return base_entry

    report = evaluate_unified(
        gold_promises=gold_promises_path,
        gold_events=gold_events_path,
        closing_results=raw,
        messages=messages_path,
        message_ids=split_ids,
        expected_split=spec.split,
        allow_incomplete=False,
        is_free_tier_or_local=spec.is_free_tier_or_local,
    )

    if report.get("metadata", {}).get("complete") is not True:
        warnings = report.get("metadata", {}).get("warnings") or ["Unified report marked incomplete"]
        base_entry["reason"] = "; ".join(str(w) for w in warnings)
        return base_entry

    ext_perf = report["extraction"]["performance"]
    if ext_perf.get("missing_messages", 0) > 0 or ext_perf.get("failed_messages", 0) > 0:
        base_entry["reason"] = (
            f"Extraction component reported incomplete/failed messages "
            f"(missing={ext_perf.get('missing_messages')}, failed={ext_perf.get('failed_messages')})."
        )
        return base_entry

    reschedule = report["closing"]["rescheduled_deadline_accuracy"]
    reschedule_accuracy = (
        reschedule["accuracy"]
        if reschedule["matched_rescheduled_count"] > 0
        else None
    )

    e2e_perf = report["end_to_end_performance"]
    base_entry["complete"] = True
    base_entry["metrics"] = {
        "extraction_lenient_f1": report["extraction"]["lenient"]["f1"],
        "extraction_strict_f1": report["extraction"]["strict"]["f1"],
        "closing_precision": report["closing"]["overall"]["precision"],
        "closing_recall": report["closing"]["overall"]["recall"],
        "closing_f1": report["closing"]["overall"]["f1"],
        "cross_app_completion_f1": report["closing"]["cross_app_completion"]["f1"],
        "cross_app_overall_f1": report["closing"]["cross_app_overall"]["f1"],
        "promise_linking_accuracy": report["closing"]["promise_linking"]["accuracy"],
        "rescheduled_deadline_accuracy": reschedule_accuracy,
        "final_promise_status_accuracy": report["closing"]["final_promise_status"]["accuracy"],
        "median_e2e_latency_seconds": e2e_perf.get("median_latency_per_message_seconds"),
        "estimated_cost_per_1k_messages_usd": e2e_perf.get("estimated_cost_per_1k_messages_usd"),
        "actual_expenditure_usd": e2e_perf.get("actual_expenditure_usd"),
        "full_report": report,
    }
    return base_entry

def run_all_evaluations(
    results_dir: Path | None = None,
    gold_promises_path: Path | None = None,
    gold_events_path: Path | None = None,
    messages_path: Path | None = None,
    splits_path: Path | None = None,
    summary_output_path: Path | None = None,
) -> dict[str, Any]:
    res_dir = results_dir or config.RESULTS_DIR
    promises_file = gold_promises_path or config.GOLD_PROMISES_PATH
    events_file = gold_events_path or config.GOLD_EVENTS_PATH
    msgs_file = messages_path or config.MESSAGES_PATH
    splits_file = splits_path or config.SPLITS_PATH
    out_summary = summary_output_path or (res_dir / "evaluation_summary.json")

    dev_messages = load_split_messages(
        split="dev",
        messages_path=msgs_file,
        splits_path=splits_file,
    )
    test_messages = load_split_messages(
        split="test",
        messages_path=msgs_file,
        splits_path=splits_file,
    )
    split_id_map: dict[str, set[str]] = {
        "dev": {m.id for m in dev_messages},
        "test": {m.id for m in test_messages},
    }

    evaluated_entries: dict[str, dict[str, Any]] = {}
    incomplete_notices: list[dict[str, Any]] = []

    for spec in EXPERIMENTS:
        target_file = res_dir / spec.filename
        expected_ids = split_id_map[spec.split]

        try:
            if spec.mode == "extraction":
                entry = _validate_and_evaluate_extraction(
                    spec=spec,
                    file_path=target_file,
                    split_ids=expected_ids,
                    gold_promises_path=promises_file,
                )
            else:
                entry = _validate_and_evaluate_unified(
                    spec=spec,
                    file_path=target_file,
                    split_ids=expected_ids,
                    gold_promises_path=promises_file,
                    gold_events_path=events_file,
                    messages_path=msgs_file,
                )
        except Exception as exc:
            entry = _build_base_entry(spec, len(expected_ids))
            entry["reason"] = f"Evaluation exception ({type(exc).__name__}): {exc}"

        evaluated_entries[spec.key] = entry
        if not entry["complete"]:
            incomplete_notices.append(
                {
                    "experiment": spec.label,
                    "file": spec.filename,
                    "coverage": entry["coverage"],
                    "reason": entry["reason"],
                }
            )

    complete_count = sum(1 for e in evaluated_entries.values() if e["complete"])
    total_experiments = len(evaluated_entries)

    summary_payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "offline_reproduction": True,
        "llm_api_calls_required": 0,
        "experiments_evaluated": complete_count,
        "total_experiments": total_experiments,
        "incomplete_experiment_count": len(incomplete_notices),
        "dataset_splits": {
            "dev_messages": len(split_id_map["dev"]),
            "test_messages": len(split_id_map["test"]),
        },
        "notes": [
            "All metrics are reproduced offline from saved prediction artifacts and gold labels with zero LLM API calls.",
            "Development E2E latency is reconstructed from replayed extraction and closing inference (including cached closing hits where applicable) rather than a single fresh execution.",
        ],
        "incomplete_experiments": incomplete_notices,
        "experiments": evaluated_entries,
    }

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary_payload

def render_consolidated_tables(summary: dict[str, Any], out_path: Path) -> None:
    experiments = summary["experiments"]
    incomplete = summary.get("incomplete_experiments") or []
    evaluated_count = summary.get("experiments_evaluated", 0)
    total_count = summary.get("total_experiments", len(experiments))
    incomplete_count = summary.get("incomplete_experiment_count", len(incomplete))

    console.print("\n[bold]Evaluation completed[/bold]")
    console.print(f"Experiments evaluated: [bold cyan]{evaluated_count}/{total_count}[/bold cyan]")
    console.print(f"Incomplete experiments: [bold yellow]{incomplete_count}[/bold yellow]")
    console.print("LLM API calls required: [bold green]0[/bold green]")

    if incomplete:
        for item in incomplete:
            console.print(f"\n[bold]{item['experiment']}:[/bold]")
            console.print("  Status: [bold yellow]INCOMPLETE[/bold yellow]")
            console.print(f"  Coverage: [cyan]{item['coverage']}[/cyan]")
            console.print(f"  Reason: {item['reason']}")

    # Table 1: Extraction prompt comparison — development
    t1 = Table(
        title="Table 1: Extraction prompt comparison — development",
        show_header=True,
        header_style="bold",
    )
    t1.add_column("Model")
    t1.add_column("Prompt")
    t1.add_column("Status")
    t1.add_column("Precision", justify="right")
    t1.add_column("Recall", justify="right")
    t1.add_column("Lenient F1", justify="right")
    t1.add_column("Strict F1", justify="right")
    t1.add_column("Median latency", justify="right")
    t1.add_column("Est. API cost/1K", justify="right")

    for key in ("groq_dev_v1", "groq_dev_v2", "ollama_dev_v1", "ollama_dev_v2"):
        exp = experiments[key]
        m = exp["metrics"] if exp["complete"] and exp["metrics"] else None
        t1.add_row(
            _provider_display(exp["provider"]),
            exp["prompt_version"].upper(),
            _status_display(exp["complete"]),
            _fmt_pct(m["precision"] if m else None),
            _fmt_pct(m["recall"] if m else None),
            _fmt_pct(m["lenient_f1"] if m else None),
            _fmt_pct(m["strict_f1"] if m else None),
            _fmt_latency(m["median_latency_seconds"] if m else None),
            _fmt_cost_1k(m["estimated_cost_per_1k_messages_usd"] if m else None),
        )
    console.print()
    console.print(t1)

    # Table 2: End-to-end evaluation
    t2 = Table(
        title="Table 2: End-to-end evaluation",
        show_header=True,
        header_style="bold",
    )
    t2.add_column("Model")
    t2.add_column("Split")
    t2.add_column("Status")
    t2.add_column("Coverage", justify="right")
    t2.add_column("Ext. Lenient F1", justify="right")
    t2.add_column("Ext. Strict F1", justify="right")
    t2.add_column("Closing P", justify="right")
    t2.add_column("Closing R", justify="right")
    t2.add_column("Closing F1", justify="right")
    t2.add_column("Cross-app Completion F1", justify="right")
    t2.add_column("Resched. Acc", justify="right")

    for key in ("groq_dev_e2e", "ollama_dev_e2e", "groq_test_e2e", "ollama_test_e2e"):
        exp = experiments[key]
        m = exp["metrics"] if exp["complete"] and exp["metrics"] else None
        t2.add_row(
            _provider_display(exp["provider"]),
            exp["split"].capitalize(),
            _status_display(exp["complete"]),
            exp["coverage"],
            _fmt_pct(m["extraction_lenient_f1"] if m else None),
            _fmt_pct(m["extraction_strict_f1"] if m else None),
            _fmt_pct(m["closing_precision"] if m else None),
            _fmt_pct(m["closing_recall"] if m else None),
            _fmt_pct(m["closing_f1"] if m else None),
            _fmt_pct(m["cross_app_completion_f1"] if m else None),
            _fmt_pct(m["rescheduled_deadline_accuracy"] if m else None),
        )
    console.print()
    console.print(t2)

    # Table 3: Performance and cost
    t3 = Table(
        title="Table 3: Performance and cost",
        show_header=True,
        header_style="bold",
    )
    t3.add_column("Model")
    t3.add_column("Split")
    t3.add_column("Status")
    t3.add_column("Latency basis")
    t3.add_column("Median E2E latency", justify="right")
    t3.add_column("Est. API cost/1K", justify="right")
    t3.add_column("Actual expenditure", justify="right")

    for key in ("groq_dev_e2e", "ollama_dev_e2e", "groq_test_e2e", "ollama_test_e2e"):
        exp = experiments[key]
        m = exp["metrics"] if exp["complete"] and exp["metrics"] else None
        t3.add_row(
            _provider_display(exp["provider"]),
            exp["split"].capitalize(),
            _status_display(exp["complete"]),
            exp.get("latency_measurement_note") or "N/A",
            _fmt_latency(m["median_e2e_latency_seconds"] if m else None),
            _fmt_cost_1k(m["estimated_cost_per_1k_messages_usd"] if m else None),
            _fmt_usd(m["actual_expenditure_usd"] if m else None),
        )
    console.print()
    console.print(t3)
    console.print(f"\n[bold green]Saved consolidated evaluation summary to:[/bold green] {out_path}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Project Ora — One-command offline evaluation across all saved experiments."
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=config.RESULTS_DIR,
        help="Directory containing saved prediction JSON files (default: results/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output summary JSON path (default: results/evaluation_summary.json).",
    )
    args = parser.parse_args()

    out_path = args.output or (args.results_dir / "evaluation_summary.json")
    summary = run_all_evaluations(
        results_dir=args.results_dir,
        summary_output_path=out_path,
    )
    render_consolidated_tables(summary, out_path)


if __name__ == "__main__":
    main()