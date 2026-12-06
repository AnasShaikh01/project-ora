import argparse
import json
from pathlib import Path
from rich.console import Console
from rich.table import Table
from ora import config
from ora.context import load_split_messages
from ora.metrics import evaluate_extraction

console = Console()

def _format_usd(value: float | None) -> str:
    return f"${value:.4f}" if value is not None else "N/A (missing token/pricing data)"


def _print_summary(report: dict) -> None:
    meta = report["metadata"]
    lenient = report["lenient"]
    strict = report["strict"]
    fields = report["field_accuracy"]
    perf = report["performance"]
    errors = report["error_analysis"]

    console.print(
        f"\n[bold]Evaluation Report[/bold] | Provider: [cyan]{meta['provider']}[/cyan] | "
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

    perf_table = Table(title="Performance & Cost", show_header=True, header_style="bold")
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
    perf_table.add_row("Actual Free-Tier / Local Spend", _format_usd(perf["actual_expenditure_usd"]))
    perf_table.add_row(
        "Est. Usage Cost / 1k Msgs", _format_usd(perf["estimated_cost_per_1k_messages_usd"])
    )
    console.print(perf_table)

    console.print(
        f"[bold]Error Counts:[/bold] Unmatched FP={len(errors['unmatched_predictions'])} | "
        f"Missed FN={len(errors['missed_gold_promises'])} | "
        f"Field Mismatches={len(errors['incorrect_fields'])} | "
        f"Failed/Missing API Calls={len(errors['failed_api_calls'])}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Ora — Extraction Evaluation Runner")
    parser.add_argument(
        "--predictions", type=str, required=True, help="Filename in results/ or full path."
    )
    parser.add_argument(
        "--split", choices=["dev", "test"], default="dev", help="Dataset split to evaluate."
    )
    parser.add_argument(
        "--labels", type=str, default=None, help="Optional override path for gold labels JSON."
    )
    parser.add_argument(
        "--save", type=str, default=None, help="Optional report filename in results/."
    )
    args = parser.parse_args()

    pred_path = Path(args.predictions)
    if not pred_path.exists():
        pred_path = config.RESULTS_DIR / args.predictions

    default_labels = config.GOLD_PROMISES_PATH
    labels_path = Path(args.labels) if args.labels else default_labels

    split_messages = load_split_messages(split=args.split)
    message_ids = [m.id for m in split_messages]

    report = evaluate_extraction(
        gold_promises=labels_path,
        extraction_results=pred_path,
        message_ids=message_ids,
    )
    _print_summary(report)

    if args.save:
        out_path = config.RESULTS_DIR / args.save
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        console.print(f"[bold green]Saved evaluation report to {out_path}[/bold green]")


if __name__ == "__main__":
    main()