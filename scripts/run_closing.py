import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time
from ora import config
from ora.context import load_split_messages
from ora.metrics import DEFAULT_PRICING_USD_PER_1M
from ora.pipeline import run_end_to_end_pipeline
from ora.replay import load_extraction_replay


def _estimate_token_cost_usd(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float | None:
    if provider == "ollama":
        return 0.0
    rates = DEFAULT_PRICING_USD_PER_1M.get(model)
    if rates is None:
        return None
    in_rate, out_rate = rates
    total = ((input_tokens / 1_000_000.0) * in_rate) + (
        (output_tokens / 1_000_000.0) * out_rate
    )
    return round(total, 6)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 4 end-to-end promise extraction and closing pipeline."
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default="dev",
        help="Dataset split to run (default: dev).",
    )
    parser.add_argument(
        "--provider",
        choices=["groq", "ollama"],
        default="groq",
        help="LLM provider to use (default: groq).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Optional model override.",
    )
    parser.add_argument(
        "--prompt-version",
        choices=["v1", "v2"],
        default="v2",
        help="Extraction prompt version (default: v2).",
    )
    parser.add_argument(
        "--replay-extraction",
        type=Path,
        default=None,
        help="Path to saved extraction results JSON to replay instead of live extraction.",
    )
    parser.add_argument(
        "--free-tier",
        action="store_true",
        help="Confirm hosted API calls executed on a $0 free tier.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable disk response caching.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional custom output JSON path.",
    )
    args = parser.parse_args()

    if args.replay_extraction is not None and args.split == "test":
        raise SystemExit(
            "Refusing to replay extraction results on the held-out 'test' split. "
            "Test evaluation must run fresh inference."
        )

    selected_provider = args.provider.strip().lower()
    selected_model = args.model or config.get_default_model(selected_provider)
    selected_prompt = args.prompt_version.strip().lower()

    messages = load_split_messages(split=args.split)
    replay_map = None
    if args.replay_extraction is not None:
        replay_map = load_extraction_replay(
            replay_path=args.replay_extraction,
            messages=messages,
            expected_provider=selected_provider,
            expected_model=selected_model,
            expected_prompt_version=selected_prompt,
        )

    wall_start = time.perf_counter()
    run_res = run_end_to_end_pipeline(
        messages=messages,
        provider=selected_provider,
        model=selected_model,
        prompt_version=selected_prompt,
        use_cache=not args.no_cache,
        replay_results=replay_map,
    )
    wall_elapsed = round(time.perf_counter() - wall_start, 6)

    replayed_message_count = 0
    orig_ext_bench_lat = 0.0
    orig_ext_llm_lat = 0.0
    orig_ext_in_tokens = 0
    orig_ext_out_tokens = 0

    cached_ext_calls = 0
    cached_ext_bench_lat = 0.0
    cached_ext_in_tokens = 0
    cached_ext_out_tokens = 0

    fresh_ext_calls = 0
    fresh_ext_exec_lat = 0.0
    fresh_ext_llm_lat = 0.0
    fresh_ext_in_tokens = 0
    fresh_ext_out_tokens = 0
    ext_failed = 0
    ext_rejected: list[dict] = []

    cached_close_calls = 0
    cached_close_bench_lat = 0.0
    cached_close_in_tokens = 0
    cached_close_out_tokens = 0

    fresh_close_calls = 0
    fresh_close_exec_lat = 0.0
    fresh_close_llm_lat = 0.0
    fresh_close_in_tokens = 0
    fresh_close_out_tokens = 0
    close_skipped = 0
    close_failed = 0
    close_rejected: list[dict] = []

    per_message_full_uncached_latencies: list[float] = []
    per_message_active_closing_latencies: list[float] = []
    message_results_dump: list[dict] = []

    for scen in run_res.scenarios:
        for mr in scen.message_results:
            ext = mr.extraction
            if mr.extraction_replayed:
                replayed_message_count += 1
                orig_ext_bench_lat += ext.total_latency_seconds
                orig_ext_llm_lat += ext.llm_latency_seconds
                orig_ext_in_tokens += ext.input_tokens or 0
                orig_ext_out_tokens += ext.output_tokens or 0
            elif ext.cache_hits > 0 and ext.live_request_count == 0:
                cached_ext_calls += ext.cache_hits
                cached_ext_bench_lat += ext.total_latency_seconds
                cached_ext_in_tokens += ext.input_tokens or 0
                cached_ext_out_tokens += ext.output_tokens or 0
            else:
                fresh_ext_calls += ext.live_request_count
                fresh_ext_exec_lat += ext.execution_latency_seconds
                fresh_ext_llm_lat += ext.llm_latency_seconds
                fresh_ext_in_tokens += ext.input_tokens or 0
                fresh_ext_out_tokens += ext.output_tokens or 0

            if not ext.success:
                ext_failed += 1
            for rej in ext.rejected_predictions:
                ext_rejected.append({"message_id": mr.message_id, **rej})

            cl = mr.closing
            if cl.skipped_llm:
                close_skipped += 1
            elif cl.cache_hits > 0 and cl.live_request_count == 0:
                cached_close_calls += cl.cache_hits
                cached_close_bench_lat += cl.total_latency_seconds
                cached_close_in_tokens += cl.input_tokens or 0
                cached_close_out_tokens += cl.output_tokens or 0
                per_message_active_closing_latencies.append(cl.total_latency_seconds)
            else:
                fresh_close_calls += cl.live_request_count
                fresh_close_exec_lat += cl.execution_latency_seconds
                fresh_close_llm_lat += cl.llm_latency_seconds
                fresh_close_in_tokens += cl.input_tokens or 0
                fresh_close_out_tokens += cl.output_tokens or 0
                per_message_active_closing_latencies.append(cl.total_latency_seconds)

            if not cl.success:
                close_failed += 1
            for rej in cl.rejected_predictions:
                close_rejected.append({"message_id": mr.message_id, **rej})

            per_message_full_uncached_latencies.append(
                ext.total_latency_seconds + cl.total_latency_seconds
            )
            message_results_dump.append(mr.model_dump(mode="json"))

    processed_count = len(message_results_dump)
    is_confirmed_free = run_res.provider == "ollama" or args.free_tier

    actual_fresh_in = fresh_ext_in_tokens + fresh_close_in_tokens
    actual_fresh_out = fresh_ext_out_tokens + fresh_close_out_tokens
    cached_total_in = cached_ext_in_tokens + cached_close_in_tokens
    cached_total_out = cached_ext_out_tokens + cached_close_out_tokens
    full_uncached_in = orig_ext_in_tokens + cached_total_in + actual_fresh_in
    full_uncached_out = orig_ext_out_tokens + cached_total_out + actual_fresh_out

    full_uncached_lat = round(
        orig_ext_bench_lat
        + cached_ext_bench_lat
        + fresh_ext_exec_lat
        + cached_close_bench_lat
        + fresh_close_exec_lat,
        6,
    )
    median_full_uncached_lat = (
        round(statistics.median(per_message_full_uncached_latencies), 6)
        if per_message_full_uncached_latencies
        else 0.0
    )
    median_active_close_lat = (
        round(statistics.median(per_message_active_closing_latencies), 6)
        if per_message_active_closing_latencies
        else 0.0
    )

    est_actual_fresh_api_cost = _estimate_token_cost_usd(
        provider=run_res.provider,
        model=run_res.model,
        input_tokens=actual_fresh_in,
        output_tokens=actual_fresh_out,
    )
    est_full_e2e_uncached_cost = _estimate_token_cost_usd(
        provider=run_res.provider,
        model=run_res.model,
        input_tokens=full_uncached_in,
        output_tokens=full_uncached_out,
    )
    est_full_e2e_per_1k = (
        round((est_full_e2e_uncached_cost / processed_count) * 1000.0, 6)
        if (est_full_e2e_uncached_cost is not None and processed_count > 0)
        else None
    )

    actual_expenditure_usd: float | None = 0.0 if is_confirmed_free else None

    output_payload = {
        "metadata": {
            "run_at": datetime.now(timezone.utc).isoformat(),
            "split": args.split,
            "extraction_mode": run_res.extraction_mode,
            "replay_source": str(args.replay_extraction) if args.replay_extraction else None,
            "completed": run_res.completed,
            "halted_scenario_id": run_res.halted_scenario_id,
            "halted_message_id": run_res.halted_message_id,
            "halted_reason": run_res.halted_reason,
            "total_split_messages": len(messages),
            "processed_message_count": processed_count,
            "replayed_message_count": replayed_message_count,
            "scenario_count": len(run_res.scenarios),
            "provider": run_res.provider,
            "model": run_res.model,
            "extraction_prompt_version": run_res.prompt_version,
            "confirmed_free_tier_or_local": is_confirmed_free,
        },
        "summary": {
            "total_raw_extracted_promises": len(run_res.all_raw_extracted_promises),
            "total_registered_promises": len(run_res.all_registered_promises),
            "total_closing_events": len(run_res.all_closing_events),
            "closing_llm_calls_skipped": close_skipped,
            "failed_extraction_inferences": ext_failed,
            "failed_closing_inferences": close_failed,
            "actual_execution_wall_clock_seconds": wall_elapsed,
            "original_replayed_extraction": {
                "replayed_messages": replayed_message_count,
                "benchmark_latency_seconds": round(orig_ext_bench_lat, 6),
                "llm_latency_seconds": round(orig_ext_llm_lat, 6),
                "input_tokens": orig_ext_in_tokens,
                "output_tokens": orig_ext_out_tokens,
            },
            "cached_inference": {
                "extraction_cache_hits": cached_ext_calls,
                "closing_cache_hits": cached_close_calls,
                "benchmark_latency_seconds": round(cached_ext_bench_lat + cached_close_bench_lat, 6),
                "input_tokens": cached_total_in,
                "output_tokens": cached_total_out,
            },
            "actual_fresh_api_inference": {
                "extraction_live_requests": fresh_ext_calls,
                "closing_live_requests": fresh_close_calls,
                "execution_latency_seconds": round(fresh_ext_exec_lat + fresh_close_exec_lat, 6),
                "llm_latency_seconds": round(fresh_ext_llm_lat + fresh_close_llm_lat, 6),
                "input_tokens": actual_fresh_in,
                "output_tokens": actual_fresh_out,
                "estimated_metered_cost_usd": est_actual_fresh_api_cost,
            },
            "estimated_full_end_to_end_uncached": {
                "total_latency_seconds": full_uncached_lat,
                "median_latency_per_message_seconds": median_full_uncached_lat,
                "median_closing_latency_per_active_message_seconds": median_active_close_lat,
                "input_tokens": full_uncached_in,
                "output_tokens": full_uncached_out,
                "estimated_total_cost_usd": est_full_e2e_uncached_cost,
                "estimated_cost_per_1k_messages_usd": est_full_e2e_per_1k,
            },
            "actual_expenditure_usd": actual_expenditure_usd,
        },
        "raw_extracted_promises": [
            p.model_dump(mode="json") for p in run_res.all_raw_extracted_promises
        ],
        "registered_promises": [
            p.model_dump(mode="json") for p in run_res.all_registered_promises
        ],
        "predicted_events": [
            ev.model_dump(mode="json") for ev in run_res.all_closing_events
        ],
        "final_registry": [
            reg.model_dump(mode="json") for reg in run_res.all_final_promises
        ],
        "message_results": message_results_dump,
        "rejected_closing_predictions": close_rejected,
        "rejected_extraction_predictions": ext_rejected,
    }

    out_path = args.output or (
        config.RESULTS_DIR
        / f"closing_{args.split}_{run_res.provider}_{run_res.prompt_version}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(output_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    actual_str = f"${actual_expenditure_usd:.6f}" if actual_expenditure_usd is not None else "Unknown (unconfirmed tier)"
    e2e_cost_str = (
        f"${est_full_e2e_uncached_cost:.6f} (${est_full_e2e_per_1k:.4f}/1k msgs)"
        if est_full_e2e_uncached_cost is not None and est_full_e2e_per_1k is not None
        else "N/A"
    )
    status_str = (
        "COMPLETE"
        if run_res.completed
        else f"INCOMPLETE (halted at {run_res.halted_scenario_id}/{run_res.halted_message_id})"
    )

    print(f"Saved closing pipeline results ({status_str}) to: {out_path}")
    print(
        f"Mode: {run_res.extraction_mode} ({replayed_message_count}/{processed_count} replayed) | "
        f"Raw extracted: {len(run_res.all_raw_extracted_promises)} | "
        f"Registered: {len(run_res.all_registered_promises)} | "
        f"Closing events: {len(run_res.all_closing_events)}"
    )
    print(
        f"Wall clock: {wall_elapsed:.2f}s | "
        f"Fresh API tokens (in/out): {actual_fresh_in}/{actual_fresh_out} | "
        f"Cached tokens (in/out): {cached_total_in}/{cached_total_out} | "
        f"Orig replay tokens (in/out): {orig_ext_in_tokens}/{orig_ext_out_tokens}"
    )
    print(
        f"Actual spend: {actual_str} | "
        f"Est. full E2E uncached latency: {full_uncached_lat:.2f}s (median {median_full_uncached_lat:.3f}s/msg) | "
        f"Est. full E2E uncached cost: {e2e_cost_str}"
    )


if __name__ == "__main__":
    main()