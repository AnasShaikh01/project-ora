import argparse
import json
from pathlib import Path
import time
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from ora import config
from ora.context import ConversationHistory, build_context_for_message, load_split_messages
from ora.extract import ExtractionResult, extract_dataset_split, extract_promises_from_message
from ora.schema import Message

REPRESENTATIVE_DEV_IDS: list[str] = [
    "wa_g_002",
    "wa_g_003",
    "wa_g_006",
    "wa_g_008b",
    "wa_g_010",
    "wa_g_011",
    "em_003",
    "wa_g_016",
    "wa_g_017",
    "wa_g_020",
    "wa_1_011",
    "em_010",
    "call_dev_08",
]

console = Console()


def _render_result(message: Message, result: ExtractionResult) -> None:
    status_tag = "[bold green]SUCCESS[/bold green]" if result.success else "[bold red]FAILED[/bold red]"
    cache_tag = (
        "[cyan]CACHE HIT[/cyan]"
        if result.cache_hits > 0 and result.cache_misses == 0
        else ("[yellow]PARTIAL CACHE[/yellow]" if result.cache_hits > 0 else "[dim]LIVE[/dim]")
    )
    tokens_str = f"in={result.input_tokens}, out={result.output_tokens}"
    header = (
        f"{status_tag} ({cache_tag}) | ID: [bold]{message.id}[/bold] ({message.scenario_id} / {message.source}) | "
        f"Sender: [cyan]{message.sender}[/cyan] | OrigLat: {result.total_latency_seconds:.3f}s | "
        f"ExecLat: {result.execution_latency_seconds:.3f}s | LiveReqs: {result.live_request_count} | Tokens: {tokens_str}"
    )
    body_lines = [f"[bold]Text:[/bold] {message.text}"]

    if result.error:
        body_lines.append(f"[bold red]Error:[/bold red] {result.error}")
    if result.warnings:
        for warn in result.warnings:
            body_lines.append(f"[yellow]Warning:[/yellow] {warn}")
    if result.rejected_predictions:
        for rej in result.rejected_predictions:
            body_lines.append(f"[magenta]Rejected:[/magenta] {rej['reason']} -> {rej['prediction']}")

    console.print(Panel("\n".join(body_lines), title=header, border_style="blue" if result.success else "red"))

    if result.promises:
        table = Table(show_header=True, header_style="bold")
        table.add_column("Owner")
        table.add_column("Counterparty")
        table.add_column("Action")
        table.add_column("Due Raw")
        table.add_column("Due ISO")
        table.add_column("Hedged")
        table.add_column("Conf")
        table.add_column("Source Span")

        for p in result.promises:
            table.add_row(
                p.owner,
                str(p.counterparty),
                p.action,
                str(p.due_raw),
                str(p.due),
                str(p.hedged),
                f"{p.confidence:.2f}",
                p.source_span,
            )
        console.print(table)
    elif result.success and result.rejected_predictions:
        console.print(
            f"  [yellow]-> All {len(result.rejected_predictions)} prediction(s) rejected during validation.[/yellow]\n"
        )
    elif result.success:
        console.print("  [dim]-> No promises extracted (valid negative).[/dim]\n")


def _save_results(results: list[ExtractionResult], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [r.model_dump() for r in results]
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    console.print(f"\n[bold green]Saved {len(results)} result(s) to {output_path}[/bold green]")

def main() -> None:
    parser = argparse.ArgumentParser(description="Project Ora — Extraction Pipeline Smoke & Dev Runner")
    parser.add_argument(
        "--mode",
        choices=["single", "sample", "dev"],
        default="sample",
        help="Execution mode: single message, representative dev sample, or full dev split.",
    )
    parser.add_argument("--message-id", type=str, help="Message ID required when --mode single.")
    parser.add_argument("--provider", type=str, default=config.DEFAULT_PROVIDER, help="Model provider.")
    parser.add_argument("--model", type=str, default=None, help="Override model name.")
    parser.add_argument(
        "--prompt-version",
        choices=["v1", "v2"],
        default=config.DEFAULT_PROMPT_VERSION,
        help="Prompt version.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass cache reads and writes and force fresh LLM inference.",
    )
    parser.add_argument("--save", type=str, default=None, help="Optional output JSON filename inside results/.")
    args = parser.parse_args()

    use_cache = False if args.no_cache else config.CACHE_ENABLED
    run_start = time.perf_counter()
    results: list[ExtractionResult] = []

    if args.mode == "single":
        if not args.message_id:
            raise SystemExit("--message-id is required when --mode single is selected.")
        target_msg, ctx = build_context_for_message(args.message_id, split="dev")
        res = extract_promises_from_message(
            message=target_msg,
            context_messages=ctx,
            provider=args.provider,
            model=args.model,
            prompt_version=args.prompt_version,
            use_cache=use_cache,
        )
        _render_result(target_msg, res)
        results.append(res)

    elif args.mode == "sample":
        dev_messages = load_split_messages(split="dev")
        msg_lookup = {m.id: m for m in dev_messages}
        missing_ids = [mid for mid in REPRESENTATIVE_DEV_IDS if mid not in msg_lookup]
        if missing_ids:
            raise KeyError(f"Missing sample message ID(s) in dev split: {missing_ids}")

        target_set = set(REPRESENTATIVE_DEV_IDS)
        history = ConversationHistory()
        for msg in dev_messages:
            ctx = history.get_context(msg)
            if msg.id in target_set:
                res = extract_promises_from_message(
                    message=msg,
                    context_messages=ctx,
                    provider=args.provider,
                    model=args.model,
                    prompt_version=args.prompt_version,
                    use_cache=use_cache,
                )
                _render_result(msg_lookup[msg.id], res)
                results.append(res)
            history.record(msg)

    elif args.mode == "dev":
        dev_messages = load_split_messages(split="dev")
        msg_lookup = {m.id: m for m in dev_messages}
        results = extract_dataset_split(
            messages=dev_messages,
            provider=args.provider,
            model=args.model,
            prompt_version=args.prompt_version,
            use_cache=use_cache,
        )
        for res in results:
            _render_result(msg_lookup[res.message_id], res)

    actual_run_time = time.perf_counter() - run_start
    succeeded = sum(1 for r in results if r.success)
    total_promises = sum(len(r.promises) for r in results)
    total_orig_lat = sum(r.total_latency_seconds for r in results)
    total_hits = sum(r.cache_hits for r in results)
    total_misses = sum(r.cache_misses for r in results)
    total_lookups = total_hits + total_misses
    hit_rate = (total_hits / total_lookups * 100.0) if total_lookups > 0 else 0.0
    total_live_reqs = sum(r.live_request_count for r in results)

    console.print(
        f"\n[bold]Run Summary:[/bold] {succeeded}/{len(results)} succeeded | "
        f"Extracted promises: {total_promises} | "
        f"Cache: {total_hits} hits / {total_misses} misses ({hit_rate:.1f}% hit rate) | "
        f"Live API calls: {total_live_reqs} | "
        f"Actual execution time: {actual_run_time:.2f}s | "
        f"Original benchmark latency: {total_orig_lat:.2f}s"
    )

    if args.save:
        _save_results(results, config.RESULTS_DIR / args.save)

if __name__ == "__main__":
    main()