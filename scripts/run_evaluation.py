import argparse
import json
from pathlib import Path
from rich.console import Console
from rich.table import Table
from ora import config
from ora.context import load_split_messages
from ora.metrics import evaluate_closing, evaluate_extraction, evaluate_unified

console = Console()


def _format_usd(value: float | None) -> str:
    return f"${value:.4f}" if value is not None else "N/A (missing token/pricing data)"


def _print_warnings(warnings: list[str]) -> None:
    for warning in warnings:
        console.print(f"[bold yellow]WARNING:[/bold yellow] {warning}")


def _print_extraction_summary(report: dict) -> None:
    meta = report["metadata"]
    lenient = report["lenient"]
    strict = report["strict"]
    fields = report["field_accuracy"]
    perf = report["performance"]
    errors = report["error_analysis"]

    _print_warnings(meta.get("warnings") or [])
    console.print(
        f"\n[bold]Extraction Evaluation Report[/bold] | Provider: [cyan]{meta['provider']}[/cyan] | "
        f"Model: [cyan]{meta['model']}[/cyan] | Prompt: [cyan]{meta['prompt_version']}[/cyan] | "
        f"Messages: {meta['evaluated_message_count']} | Gold: {meta['gold_promise_count']} | "
        f"Predicted: {meta['predicted_promise_count']}"
    )

    prf_table = Table(title="Extraction Quality (PRF)", show_header=True, header_style="bold")
    prf_table.add_column("Level")
    prf_table.add_column("TP", justify="right")
    prf_table.add_column("FP", justify="right")
    prf_table.add_column("FN", justify="right")
    prf_table.add_column("Precision", justify="right")
    prf_table.add_column("Recall", justify="right")
    prf_table.add_column("F1", justify="right")

    prf_table.add_row(
        f"Lenient (IoU >= {meta['span_iou_threshold']})",
        str(lenient["tp"]),
        str(lenient["fp"]),
        str(lenient["fn"]),
        f"{lenient['precision']:.4f}",
        f"{lenient['recall']:.4f}",
        f"{lenient['f1']:.4f}",
    )
    prf_table.add_row(
        "Strict",
        str(strict["tp"]),
        str(strict["fp"]),
        str(strict["fn"]),
        f"{strict['precision']:.4f}",
        f"{strict['recall']:.4f}",
        f"{strict['f1']:.4f}",
    )
    console.print(prf_table)

    field_table = Table(
        title=f"Field-Level Accuracy (on {fields['matched_count']} Leniently Matched Promises)",
        show_header=True,
        header_style="bold",
    )
    field_table.add_column("Owner", justify="right")
    field_table.add_column("Counterparty", justify="right")
    field_table.add_column("Action", justify="right")
    field_table.add_column("Deadline", justify="right")
    field_table.add_column("Hedged", justify="right")
    field_table.add_row(
        f"{fields['owner_accuracy']:.4f}",
        f"{fields['counterparty_accuracy']:.4f}",
        f"{fields['action_accuracy']:.4f}",
        f"{fields['deadline_accuracy']:.4f}",
        f"{fields['hedged_accuracy']:.4f}",
    )
    console.print(field_table)

    perf_table = Table(title="Extraction Performance & Cost", show_header=True, header_style="bold")
    perf_table.add_column("Metric")
    perf_table.add_column("Value", justify="right")
    perf_table.add_row(
        "Execution Success Rate",
        f"{perf['execution_success_rate']:.4f} ({perf['successful_messages']}/{perf['total_messages']})",
    )
    perf_table.add_row("Median Total Latency / Msg", f"{perf['median_latency_seconds']:.3f}s")
    perf_table.add_row(
        "Median Unthrottled Latency / Msg", f"{perf['median_unthrottled_latency_seconds']:.3f}s"
    )
    perf_table.add_row(
        "Rate-Limit Overhead",
        f"{perf['rate_limit_overhead_ratio'] * 100:.1f}% "
        f"({perf['total_rate_limit_wait_seconds']:.2f}s / {perf['total_processing_time_seconds']:.2f}s)",
    )
    perf_table.add_row(
        "Input / Output Tokens", f"{perf['total_input_tokens']:,} / {perf['total_output_tokens']:,}"
    )
    perf_table.add_row("Actual Spend", _format_usd(perf["actual_expenditure_usd"]))
    perf_table.add_row(
        "Est. Usage Cost / 1k Msgs", _format_usd(perf["estimated_cost_per_1k_messages_usd"])
    )
    console.print(perf_table)

    console.print(
        f"[bold]Extraction Error Counts:[/bold] Unmatched FP={len(errors['unmatched_predictions'])} | "
        f"Missed FN={len(errors['missed_gold_promises'])} | "
        f"Field Mismatches={len(errors['incorrect_fields'])} | "
        f"Failed/Missing API Calls={len(errors['failed_api_calls'])}\n"
    )


def _print_closing_summary(report: dict) -> None:
    meta = report["metadata"]
    overall = report["overall"]
    per_type = report["per_event_type"]
    linking = report["promise_linking"]
    ca_comp = report["cross_app_completion"]
    ca_all = report["cross_app_overall"]
    resched = report["rescheduled_deadline_accuracy"]
    status_acc = report["final_promise_status"]
    errors = report["error_analysis"]

    _print_warnings(meta.get("warnings") or [])
    console.print(
        f"\n[bold]Closing Evaluation Report[/bold] | Provider: [cyan]{meta['provider']}[/cyan] | "
        f"Model: [cyan]{meta['model']}[/cyan] | Prompt: [cyan]{meta['extraction_prompt_version']}[/cyan] | "
        f"Mode: [cyan]{meta['extraction_mode']}[/cyan] | "
        f"Aligned Promises: {meta['aligned_promise_count']}/{meta['gold_promise_count']} | "
        f"Gold Events: {meta['gold_closing_event_count']} | Pred Events: {meta['predicted_closing_event_count']}"
    )

    prf_table = Table(title="Closing Event Detection (PRF)", show_header=True, header_style="bold")
    prf_table.add_column("Slice")
    prf_table.add_column("TP", justify="right")
    prf_table.add_column("FP", justify="right")
    prf_table.add_column("FN", justify="right")
    prf_table.add_column("Precision", justify="right")
    prf_table.add_column("Recall", justify="right")
    prf_table.add_column("F1", justify="right")

    slices = [
        ("Overall Closing", overall),
        ("Event: done", per_type["done"]),
        ("Event: cancelled", per_type["cancelled"]),
        ("Event: rescheduled", per_type["rescheduled"]),
        ("Cross-App Completion (done)", ca_comp),
        ("Cross-App Overall", ca_all),
    ]
    for label, stats in slices:
        prf_table.add_row(
            label,
            str(stats["tp"]),
            str(stats["fp"]),
            str(stats["fn"]),
            f"{stats['precision']:.4f}",
            f"{stats['recall']:.4f}",
            f"{stats['f1']:.4f}",
        )
    console.print(prf_table)

    aux_table = Table(title="Linking, Deadline & Final Status Accuracy", show_header=True, header_style="bold")
    aux_table.add_column("Metric")
    aux_table.add_column("Score", justify="right")
    aux_table.add_column("Counts", justify="right")
    aux_table.add_row(
        "Promise Linking Accuracy",
        f"{linking['accuracy']:.4f}",
        f"{linking['correct_links']}/{linking['evaluated_predictions_on_gold_event_messages']}",
    )
    aux_table.add_row(
        "Rescheduled Deadline Accuracy",
        f"{resched['accuracy']:.4f}",
        f"{resched['correct_deadlines']}/{resched['matched_rescheduled_count']}",
    )
    aux_table.add_row(
        "Final Promise Status Accuracy",
        f"{status_acc['accuracy']:.4f}",
        f"{status_acc['correct_final_status']}/{status_acc['evaluated_gold_promises']}",
    )
    console.print(aux_table)

    console.print(
        f"[bold]Closing Error Counts:[/bold] Unmatched Pred={len(errors['unmatched_predicted_events'])} | "
        f"Missed Gold={len(errors['missed_gold_events'])} | "
        f"Wrong Promise Links={len(errors['wrong_promise_links'])} | "
        f"Reschedule Deadline Mismatches={len(errors['reschedule_deadline_mismatches'])} | "
        f"Final Status Mismatches={len(errors['final_status_mismatches'])} | "
        f"Failed Closing Calls={len(errors['failed_closing_calls'])}\n"
    )


def _print_unified_summary(report: dict) -> None:
    _print_extraction_summary(report["extraction"])
    _print_closing_summary(report["closing"])

    e2e = report["end_to_end_performance"]
    e2e_table = Table(title="End-to-End Pipeline Latency & Cost", show_header=True, header_style="bold")
    e2e_table.add_column("Metric")
    e2e_table.add_column("Value", justify="right")
    med_lat = e2e.get("median_latency_per_message_seconds")
    med_close = e2e.get("median_closing_latency_per_active_message_seconds")
    e2e_table.add_row(
        "Median End-to-End Latency / Msg",
        f"{med_lat:.3f}s" if med_lat is not None else "N/A",
    )
    e2e_table.add_row(
        "Median Closing Latency / Active Msg",
        f"{med_close:.3f}s" if med_close is not None else "N/A",
    )
    e2e_table.add_row("Actual Expenditure", _format_usd(e2e.get("actual_expenditure_usd")))
    e2e_table.add_row(
        "Est. Full E2E Cost / 1k Msgs",
        _format_usd(e2e.get("estimated_cost_per_1k_messages_usd")),
    )
    console.print(e2e_table)


def _resolve_input_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    return candidate if candidate.exists() else (config.RESULTS_DIR / raw_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Ora — Extraction & Closing Evaluation Runner")
    parser.add_argument(
        "--mode",
        choices=["extraction", "closing", "unified"],
        default="extraction",
        help="Evaluation mode: extraction (default), closing, or unified.",
    )
    parser.add_argument(
        "--predictions",
        type=str,
        default=None,
        help="Extraction predictions filename in results/ or full path (required for extraction mode; optional override in unified mode).",
    )
    parser.add_argument(
        "--closing-results",
        type=str,
        default=None,
        help="Closing pipeline results filename in results/ or full path (required for closing and unified modes).",
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default="dev",
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Allow scoring partial or incomplete runs with an explicit warning.",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Optional override path for gold_promises.json.",
    )
    parser.add_argument(
        "--event-labels",
        type=str,
        default=None,
        help="Optional override path for gold_events.json.",
    )
    parser.add_argument(
        "--messages",
        type=str,
        default=None,
        help="Optional override path for messages.json.",
    )
    parser.add_argument(
        "--save",
        type=str,
        default=None,
        help="Optional report filename in results/.",
    )
    args = parser.parse_args()

    labels_path = Path(args.labels) if args.labels else config.GOLD_PROMISES_PATH
    event_labels_path = Path(args.event_labels) if args.event_labels else config.GOLD_EVENTS_PATH
    messages_path = Path(args.messages) if args.messages else config.MESSAGES_PATH

    split_messages = load_split_messages(split=args.split)
    message_ids = [m.id for m in split_messages]

    if args.mode == "extraction":
        if not args.predictions:
            raise SystemExit("--predictions is required when --mode extraction is selected.")
        pred_path = _resolve_input_path(args.predictions)
        report = evaluate_extraction(
            gold_promises=labels_path,
            extraction_results=pred_path,
            message_ids=message_ids,
            allow_incomplete=args.allow_incomplete,
        )
        _print_extraction_summary(report)

    elif args.mode == "closing":
        if not args.closing_results:
            raise SystemExit("--closing-results is required when --mode closing is selected.")
        closing_path = _resolve_input_path(args.closing_results)
        report = evaluate_closing(
            gold_events=event_labels_path,
            gold_promises=labels_path,
            closing_results=closing_path,
            messages=messages_path,
            message_ids=message_ids,
            expected_split=args.split,
            allow_incomplete=args.allow_incomplete,
        )
        _print_closing_summary(report)

    else:
        if not args.closing_results:
            raise SystemExit("--closing-results is required when --mode unified is selected.")
        closing_path = _resolve_input_path(args.closing_results)
        pred_path = _resolve_input_path(args.predictions) if args.predictions else None
        report = evaluate_unified(
            gold_promises=labels_path,
            gold_events=event_labels_path,
            closing_results=closing_path,
            extraction_results=pred_path,
            messages=messages_path,
            message_ids=message_ids,
            expected_split=args.split,
            allow_incomplete=args.allow_incomplete,
        )
        _print_unified_summary(report)

    if args.save:
        out_path = config.RESULTS_DIR / args.save
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        console.print(f"[bold green]Saved evaluation report to {out_path}[/bold green]")


if __name__ == "__main__":
    main()