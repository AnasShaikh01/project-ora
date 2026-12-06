from collections import Counter
import json
from pathlib import Path
import re
import statistics
from typing import Any

# Chosen evaluation convention for lenient span alignment (documented prior to held-out test runs).
DEFAULT_SPAN_IOU_THRESHOLD: float = 0.5
DEFAULT_ACTION_OVERLAP_THRESHOLD: float = 0.5

# Reference usage-based pricing (USD per 1M tokens) for estimating theoretical API cost
# separately from actual $0.00 free-tier / local execution expenditure.
DEFAULT_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.10, 0.50),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
}

_TOKEN_RE = re.compile(r"[a-z0-9\u0900-\u097f]+", re.IGNORECASE)

_ACTION_STOPWORDS: set[str] = {
    "a",
    "an",
    "the",
    "to",
    "for",
    "of",
    "in",
    "on",
    "and",
    "with",
    "by",
    "via",
    "into",
    "that",
    "will",
    "be",
    "ensure",
    "make",
    "sure",
}

_VERB_CANONICAL_MAP: dict[str, str] = {
    "share": "send",
    "sharing": "send",
    "shared": "send",
    "shares": "send",
    "send": "send",
    "sending": "send",
    "sent": "send",
    "sends": "send",
    "deliver": "send",
    "delivering": "send",
    "delivered": "send",
    "forward": "send",
    "forwarding": "send",
    "forwarded": "send",
    "mail": "send",
    "email": "send",
    "emailed": "send",
    "emailing": "send",
    "ping": "send",
    "pinging": "send",
    "upload": "upload",
    "uploading": "upload",
    "uploaded": "upload",
    "create": "create",
    "creating": "create",
    "created": "create",
    "making": "create",
    "made": "create",
    "build": "create",
    "building": "create",
    "built": "create",
    "draft": "create",
    "drafting": "create",
    "drafted": "create",
    "compile": "create",
    "compiling": "create",
    "compiled": "create",
    "extract": "create",
    "extracting": "create",
    "extracted": "create",
    "prepare": "create",
    "preparing": "create",
    "prepared": "create",
    "update": "update",
    "updating": "update",
    "updated": "update",
    "updates": "update",
    "fix": "fix",
    "fixing": "fix",
    "fixed": "fix",
    "resolve": "fix",
    "resolving": "fix",
    "resolved": "fix",
    "add": "add",
    "adding": "add",
    "added": "add",
    "adds": "add",
    "include": "add",
    "including": "add",
    "included": "add",
    "merge": "merge",
    "merging": "merge",
    "merged": "merge",
    "push": "push",
    "pushing": "push",
    "pushed": "push",
    "raise": "raise",
    "raising": "raise",
    "raised": "raise",
    "audit": "audit",
    "auditing": "audit",
    "audited": "audit",
    "review": "review",
    "reviewing": "review",
    "reviewed": "review",
    "check": "review",
    "checking": "review",
    "checked": "review",
    "integrate": "integrate",
    "integrating": "integrate",
    "integrated": "integrate",
    "delete": "delete",
    "deleting": "delete",
    "deleted": "delete",
    "remove": "delete",
    "removing": "delete",
    "removed": "delete",
    "cancel": "cancel",
    "cancelling": "cancel",
    "canceled": "cancel",
    "cancelled": "cancel",
    "revert": "revert",
    "reverting": "revert",
    "reverted": "revert",
    "rollback": "revert",
}

_KNOWN_ACTION_VERBS: set[str] = set(_VERB_CANONICAL_MAP.keys()) | set(_VERB_CANONICAL_MAP.values())

def _tokenize_span(text: str | None) -> list[str]:
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())

def calculate_span_iou(pred_span: str | None, gold_span: str | None) -> float:
    """Measure multiset token Intersection-over-Union (IoU) between two source spans."""
    pred_tokens = _tokenize_span(pred_span)
    gold_tokens = _tokenize_span(gold_span)

    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    gold_counts = Counter(gold_tokens)

    intersection = sum((pred_counts & gold_counts).values())
    union = sum((pred_counts | gold_counts).values())
    if union == 0:
        return 0.0
    return round(intersection / union, 6)

def _normalize_person(name: str | None) -> str | None:
    if name is None:
        return None
    cleaned = name.strip().lower()
    return cleaned if cleaned else None

def _normalize_deadline_value(due: str | None) -> str | None:
    if due is None:
        return None
    cleaned = due.strip()
    return cleaned if cleaned else None

def _extract_action_parts(action: str | None) -> tuple[set[str], list[str]]:
    raw_tokens = _tokenize_span(action)
    verbs: set[str] = set()
    content_tokens: list[str] = []

    for tok in raw_tokens:
        if tok in _KNOWN_ACTION_VERBS:
            verbs.add(_VERB_CANONICAL_MAP.get(tok, tok))
        if tok in _ACTION_STOPWORDS:
            continue
        content_tokens.append(_VERB_CANONICAL_MAP.get(tok, tok))
    if not verbs and content_tokens:
        verbs.add(content_tokens[0])
    return verbs, content_tokens

def is_action_equivalent(
    pred_action: str | None,
    gold_action: str | None,
    message_id: str | None = None,
    overlap_threshold: float = DEFAULT_ACTION_OVERLAP_THRESHOLD,
    manual_overrides: dict[tuple[str, str, str], bool] | None = None,
) -> bool:
    """Deterministic action equivalence requiring compatible action verbs and object overlap."""
    if pred_action is None or gold_action is None:
        return pred_action == gold_action

    pred_clean = pred_action.strip().lower()
    gold_clean = gold_action.strip().lower()

    if manual_overrides and message_id is not None:
        override_key = (message_id, pred_clean, gold_clean)
        if override_key in manual_overrides:
            return manual_overrides[override_key]

    if pred_clean == gold_clean:
        return True

    pred_verbs, pred_tokens = _extract_action_parts(pred_clean)
    gold_verbs, gold_tokens = _extract_action_parts(gold_clean)

    if not pred_tokens or not gold_tokens:
        return pred_clean == gold_clean

    # Require compatible primary action verbs so opposite operations (e.g., send vs. delete) never match.
    if pred_verbs and gold_verbs and not (pred_verbs & gold_verbs):
        return False

    pred_set = set(pred_tokens)
    gold_set = set(gold_tokens)

    if pred_set == gold_set:
        return True

    intersection = len(pred_set & gold_set)
    union = len(pred_set | gold_set)
    jaccard = intersection / union if union > 0 else 0.0
    gold_coverage = intersection / len(gold_set)

    return jaccard >= overlap_threshold or (
        gold_coverage >= 0.75 and len(pred_set) <= len(gold_set) + 2
    )

def _evaluate_field_alignment(
    pred: dict[str, Any],
    gold: dict[str, Any],
    message_id: str,
    action_overlap_threshold: float = DEFAULT_ACTION_OVERLAP_THRESHOLD,
    manual_action_overrides: dict[tuple[str, str, str], bool] | None = None,
) -> dict[str, bool]:
    owner_match = _normalize_person(pred.get("owner")) == _normalize_person(gold.get("owner"))
    counterparty_match = _normalize_person(pred.get("counterparty")) == _normalize_person(
        gold.get("counterparty")
    )
    action_match = is_action_equivalent(
        pred.get("action"),
        gold.get("action"),
        message_id=message_id,
        overlap_threshold=action_overlap_threshold,
        manual_overrides=manual_action_overrides,
    )
    gold_deadline = gold.get("due_iso") if "due_iso" in gold else gold.get("due")
    deadline_match = _normalize_deadline_value(pred.get("due")) == _normalize_deadline_value(
        gold_deadline
    )
    hedged_match = bool(pred.get("hedged")) == bool(gold.get("hedged"))

    return {
        "owner": owner_match,
        "counterparty": counterparty_match,
        "action": action_match,
        "deadline": deadline_match,
        "hedged": hedged_match,
    }

def _solve_max_cardinality_matching(
    num_preds: int,
    adjacency: dict[int, list[tuple[int, bool, float, dict[str, bool]]]],
) -> list[tuple[int, int, bool, float, dict[str, bool]]]:
    """Find a one-to-one bipartite matching maximizing (cardinality, strict_count, total_iou)."""
    best_score: tuple[int, int, float] = (-1, -1, -1.0)
    best_pairs: list[tuple[int, int, bool, float, dict[str, bool]]] = []

    # Order predictions with fewer edges first to prune search quickly.
    pred_order = sorted(range(num_preds), key=lambda idx: len(adjacency.get(idx, [])))

    def backtrack(
        pos: int,
        used_golds: set[int],
        current_pairs: list[tuple[int, int, bool, float, dict[str, bool]]],
        strict_count: int,
        iou_sum: float,
    ) -> None:
        nonlocal best_score, best_pairs

        remaining_preds = len(pred_order) - pos
        if len(current_pairs) + remaining_preds < best_score[0]:
            return

        if pos == len(pred_order):
            score = (len(current_pairs), strict_count, round(iou_sum, 6))
            if score > best_score:
                best_score = score
                best_pairs = list(current_pairs)
            return

        p_idx = pred_order[pos]
        edges = sorted(
            adjacency.get(p_idx, []),
            key=lambda e: (-int(e[1]), -e[2], e[0]),
        )

        for g_idx, is_strict, iou, fields in edges:
            if g_idx in used_golds:
                continue
            used_golds.add(g_idx)
            current_pairs.append((p_idx, g_idx, is_strict, iou, fields))
            backtrack(
                pos + 1,
                used_golds,
                current_pairs,
                strict_count + int(is_strict),
                iou_sum + iou,
            )
            current_pairs.pop()
            used_golds.remove(g_idx)

        # Also consider leaving p_idx unmatched.
        backtrack(pos + 1, used_golds, current_pairs, strict_count, iou_sum)

    backtrack(0, set(), [], 0, 0.0)
    best_pairs.sort(key=lambda item: (item[0], item[1]))
    return best_pairs


def match_promises(
    predictions: list[dict[str, Any]],
    gold_promises: list[dict[str, Any]],
    iou_threshold: float = DEFAULT_SPAN_IOU_THRESHOLD,
    action_overlap_threshold: float = DEFAULT_ACTION_OVERLAP_THRESHOLD,
    manual_action_overrides: dict[tuple[str, str, str], bool] | None = None,
) -> dict[str, Any]:
    """Perform maximum-cardinality one-to-one matching between predicted and gold promises."""
    preds_by_msg: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, pred in enumerate(predictions):
        mid = str(pred.get("message_id", ""))
        preds_by_msg.setdefault(mid, []).append((idx, pred))

    golds_by_msg: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, gold in enumerate(gold_promises):
        mid = str(gold.get("message_id", ""))
        golds_by_msg.setdefault(mid, []).append((idx, gold))

    all_message_ids = sorted(set(preds_by_msg.keys()) | set(golds_by_msg.keys()))

    lenient_matches: list[dict[str, Any]] = []
    strict_matches: list[dict[str, Any]] = []
    unmatched_predictions: list[dict[str, Any]] = []
    missed_gold_promises: list[dict[str, Any]] = []

    for mid in all_message_ids:
        msg_preds = preds_by_msg.get(mid, [])
        msg_golds = golds_by_msg.get(mid, [])

        adjacency: dict[int, list[tuple[int, bool, float, dict[str, bool]]]] = {}
        for p_local_idx, (_, pred) in enumerate(msg_preds):
            for g_local_idx, (_, gold) in enumerate(msg_golds):
                if _normalize_person(pred.get("owner")) != _normalize_person(gold.get("owner")):
                    continue

                iou = calculate_span_iou(pred.get("source_span"), gold.get("source_span"))
                if iou < iou_threshold:
                    continue

                fields = _evaluate_field_alignment(
                    pred=pred,
                    gold=gold,
                    message_id=mid,
                    action_overlap_threshold=action_overlap_threshold,
                    manual_action_overrides=manual_action_overrides,
                )
                is_strict = (
                    fields["counterparty"]
                    and fields["action"]
                    and fields["deadline"]
                )
                adjacency.setdefault(p_local_idx, []).append((g_local_idx, is_strict, iou, fields))

        matched_pairs = _solve_max_cardinality_matching(len(msg_preds), adjacency)

        used_preds: set[int] = set()
        used_golds: set[int] = set()

        for p_local_idx, g_local_idx, is_strict, iou, fields in matched_pairs:
            used_preds.add(p_local_idx)
            used_golds.add(g_local_idx)

            pred_obj = msg_preds[p_local_idx][1]
            gold_obj = msg_golds[g_local_idx][1]

            incorrect_fields = [k for k, ok in fields.items() if not ok]
            match_record = {
                "message_id": mid,
                "span_iou": iou,
                "strict_match": is_strict,
                "field_alignment": fields,
                "incorrect_fields": incorrect_fields,
                "prediction": pred_obj,
                "gold": gold_obj,
            }
            lenient_matches.append(match_record)
            if is_strict:
                strict_matches.append(match_record)

        for p_local_idx, (_, pred_obj) in enumerate(msg_preds):
            if p_local_idx not in used_preds:
                unmatched_predictions.append(
                    {
                        "message_id": mid,
                        "prediction": pred_obj,
                    }
                )

        for g_local_idx, (_, gold_obj) in enumerate(msg_golds):
            if g_local_idx not in used_golds:
                missed_gold_promises.append(
                    {
                        "message_id": mid,
                        "gold": gold_obj,
                    }
                )

    return {
        "lenient_matches": lenient_matches,
        "strict_matches": strict_matches,
        "unmatched_predictions": unmatched_predictions,
        "missed_gold_promises": missed_gold_promises,
    }


def calculate_prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    """Calculate Precision, Recall, and F1 with safe zero-denominator handling."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def calculate_field_accuracy(lenient_matches: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate individual field accuracy across leniently matched promises."""
    total_matched = len(lenient_matches)
    fields = ("owner", "counterparty", "action", "deadline", "hedged")

    if total_matched == 0:
        return {
            "matched_count": 0,
            "owner_accuracy": 0.0,
            "counterparty_accuracy": 0.0,
            "action_accuracy": 0.0,
            "deadline_accuracy": 0.0,
            "hedged_accuracy": 0.0,
            "counts": {f: {"correct": 0, "total": 0} for f in fields},
        }

    counts: dict[str, dict[str, int]] = {}
    accuracies: dict[str, float] = {}
    for f in fields:
        correct = sum(1 for m in lenient_matches if m["field_alignment"].get(f, False))
        counts[f] = {"correct": correct, "total": total_matched}
        accuracies[f"{f}_accuracy"] = round(correct / total_matched, 6)

    return {
        "matched_count": total_matched,
        **accuracies,
        "counts": counts,
    }


def calculate_performance(
    extraction_results: list[dict[str, Any]],
    expected_message_count: int | None = None,
    pricing_per_1m_tokens: dict[str, tuple[float, float]] | None = None,
    is_free_tier_or_local: bool = True,
) -> dict[str, Any]:
    """Measure execution success rate, latency (total & unthrottled), tokens, overhead, and cost."""
    total_messages = (
        expected_message_count if expected_message_count is not None else len(extraction_results)
    )
    missing_messages = max(0, total_messages - len(extraction_results))

    if total_messages == 0:
        return {
            "total_messages": 0,
            "evaluated_results_count": 0,
            "missing_messages": 0,
            "successful_messages": 0,
            "failed_messages": 0,
            "execution_success_rate": 0.0,
            "total_requests": 0,
            "total_retries": 0,
            "total_processing_time_seconds": 0.0,
            "total_rate_limit_wait_seconds": 0.0,
            "total_unthrottled_time_seconds": 0.0,
            "rate_limit_overhead_ratio": 0.0,
            "median_latency_seconds": 0.0,
            "mean_latency_seconds": 0.0,
            "median_unthrottled_latency_seconds": 0.0,
            "mean_unthrottled_latency_seconds": 0.0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_tokens": 0,
            "missing_token_count_messages": 0,
            "unpriced_hosted_messages": 0,
            "actual_expenditure_usd": 0.0,
            "estimated_usage_cost_usd": 0.0,
            "estimated_cost_per_1k_messages_usd": 0.0,
        }

    pricing_table = pricing_per_1m_tokens or DEFAULT_PRICING_USD_PER_1M

    successful_messages = sum(1 for r in extraction_results if r.get("success") is True)
    failed_messages = total_messages - successful_messages
    total_requests = sum(int(r.get("request_count") or 0) for r in extraction_results)
    total_retries = sum(int(r.get("retry_count") or 0) for r in extraction_results)

    total_latencies: list[float] = []
    unthrottled_latencies: list[float] = []
    total_wait = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    missing_token_count_messages = 0
    unpriced_hosted_messages = 0
    known_usage_cost_usd = 0.0

    for r in extraction_results:
        tot_lat = float(r.get("total_latency_seconds") or 0.0)
        wait_lat = float(r.get("rate_limit_wait_seconds") or 0.0)
        unthrottled_lat = max(0.0, tot_lat - wait_lat)

        total_latencies.append(tot_lat)
        unthrottled_latencies.append(unthrottled_lat)
        total_wait += wait_lat

        raw_in = r.get("input_tokens")
        raw_out = r.get("output_tokens")
        provider = str(r.get("provider") or "").strip().lower()
        model = str(r.get("model") or "").strip()

        if raw_in is None or raw_out is None:
            missing_token_count_messages += 1
            if provider != "ollama":
                unpriced_hosted_messages += 1
            continue

        in_tok = int(raw_in)
        out_tok = int(raw_out)
        total_input_tokens += in_tok
        total_output_tokens += out_tok

        if provider != "ollama":
            if model in pricing_table:
                in_rate, out_rate = pricing_table[model]
                known_usage_cost_usd += (in_tok / 1_000_000.0) * in_rate + (
                    out_tok / 1_000_000.0
                ) * out_rate
            else:
                unpriced_hosted_messages += 1

    total_processing_time = sum(total_latencies)
    total_unthrottled_time = sum(unthrottled_latencies)
    rate_limit_overhead = (
        total_wait / total_processing_time if total_processing_time > 0 else 0.0
    )

    cost_is_complete = (
        missing_messages == 0
        and missing_token_count_messages == 0
        and unpriced_hosted_messages == 0
    )
    estimated_usage_cost: float | None = (
        round(known_usage_cost_usd, 6) if cost_is_complete else None
    )
    estimated_cost_per_1k: float | None = (
        round((known_usage_cost_usd / total_messages) * 1000.0, 6)
        if cost_is_complete
        else None
    )
    actual_expenditure: float | None = (
        0.0 if is_free_tier_or_local else estimated_usage_cost
    )

    return {
        "total_messages": total_messages,
        "evaluated_results_count": len(extraction_results),
        "missing_messages": missing_messages,
        "successful_messages": successful_messages,
        "failed_messages": failed_messages,
        "execution_success_rate": round(successful_messages / total_messages, 6),
        "total_requests": total_requests,
        "total_retries": total_retries,
        "total_processing_time_seconds": round(total_processing_time, 6),
        "total_rate_limit_wait_seconds": round(total_wait, 6),
        "total_unthrottled_time_seconds": round(total_unthrottled_time, 6),
        "rate_limit_overhead_ratio": round(rate_limit_overhead, 6),
        "median_latency_seconds": round(statistics.median(total_latencies), 6)
        if total_latencies
        else 0.0,
        "mean_latency_seconds": round(statistics.mean(total_latencies), 6)
        if total_latencies
        else 0.0,
        "median_unthrottled_latency_seconds": round(statistics.median(unthrottled_latencies), 6)
        if unthrottled_latencies
        else 0.0,
        "mean_unthrottled_latency_seconds": round(statistics.mean(unthrottled_latencies), 6)
        if unthrottled_latencies
        else 0.0,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": total_input_tokens + total_output_tokens,
        "missing_token_count_messages": missing_token_count_messages,
        "unpriced_hosted_messages": unpriced_hosted_messages,
        "actual_expenditure_usd": actual_expenditure,
        "estimated_usage_cost_usd": estimated_usage_cost,
        "estimated_cost_per_1k_messages_usd": estimated_cost_per_1k,
    }


def _load_gold_list(
    gold_data: list[dict[str, Any]] | dict[str, Any] | str | Path,
) -> list[dict[str, Any]]:
    raw = gold_data
    if isinstance(gold_data, (str, Path)):
        raw = json.loads(Path(gold_data).read_text(encoding="utf-8"))

    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        if "promises" in raw and isinstance(raw["promises"], list):
            return raw["promises"]
        if "labels" in raw and isinstance(raw["labels"], list):
            return raw["labels"]
    raise ValueError("Unsupported gold promises structure; expected a list or dict with 'promises'.")


def _load_results_list(
    extraction_results: list[dict[str, Any]] | str | Path,
) -> list[dict[str, Any]]:
    if isinstance(extraction_results, (str, Path)):
        raw = json.loads(Path(extraction_results).read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("Extraction results JSON must be a list of per-message result objects.")
        return raw
    return extraction_results


def evaluate_extraction(
    gold_promises: list[dict[str, Any]] | dict[str, Any] | str | Path,
    extraction_results: list[dict[str, Any]] | str | Path,
    message_ids: list[str] | set[str] | None = None,
    iou_threshold: float = DEFAULT_SPAN_IOU_THRESHOLD,
    action_overlap_threshold: float = DEFAULT_ACTION_OVERLAP_THRESHOLD,
    manual_action_overrides: dict[tuple[str, str, str], bool] | None = None,
    pricing_per_1m_tokens: dict[str, tuple[float, float]] | None = None,
    is_free_tier_or_local: bool = True,
) -> dict[str, Any]:
    """Combine lenient/strict matching, PRF metrics, field accuracy, performance, and error records."""
    gold_list = _load_gold_list(gold_promises)
    results_list = _load_results_list(extraction_results)

    if message_ids is not None:
        allowed_ids = {str(mid) for mid in message_ids}
    else:
        allowed_ids = {str(r.get("message_id", "")) for r in results_list}

    results_by_id: dict[str, dict[str, Any]] = {}
    for r in results_list:
        mid = str(r.get("message_id", ""))
        if mid in allowed_ids:
            results_by_id[mid] = r

    scoped_results = [results_by_id[mid] for mid in sorted(allowed_ids) if mid in results_by_id]
    scoped_gold = [g for g in gold_list if str(g.get("message_id", "")) in allowed_ids]

    failed_api_calls: list[dict[str, Any]] = []
    flattened_predictions: list[dict[str, Any]] = []

    for mid in sorted(allowed_ids):
        res = results_by_id.get(mid)
        if res is None:
            failed_api_calls.append(
                {
                    "message_id": mid,
                    "error": "Missing extraction result for evaluated message_id.",
                }
            )
            continue

        if not res.get("success", False):
            failed_api_calls.append(
                {
                    "message_id": mid,
                    "error": res.get("error") or "Unknown extraction failure.",
                    "request_count": res.get("request_count", 0),
                    "retry_count": res.get("retry_count", 0),
                }
            )
            continue

        for pred in res.get("promises") or []:
            pred_copy = dict(pred)
            pred_copy.setdefault("message_id", mid)
            flattened_predictions.append(pred_copy)

    match_output = match_promises(
        predictions=flattened_predictions,
        gold_promises=scoped_gold,
        iou_threshold=iou_threshold,
        action_overlap_threshold=action_overlap_threshold,
        manual_action_overrides=manual_action_overrides,
    )

    lenient_matches = match_output["lenient_matches"]
    strict_matches = match_output["strict_matches"]
    unmatched_predictions = match_output["unmatched_predictions"]
    missed_gold_promises = match_output["missed_gold_promises"]

    lenient_tp = len(lenient_matches)
    lenient_fp = len(unmatched_predictions)
    lenient_fn = len(missed_gold_promises)
    lenient_prf = calculate_prf(tp=lenient_tp, fp=lenient_fp, fn=lenient_fn)

    strict_tp = len(strict_matches)
    strict_fp = len(flattened_predictions) - strict_tp
    strict_fn = len(scoped_gold) - strict_tp
    strict_prf = calculate_prf(tp=strict_tp, fp=strict_fp, fn=strict_fn)

    field_accuracy = calculate_field_accuracy(lenient_matches)
    performance = calculate_performance(
        extraction_results=scoped_results,
        expected_message_count=len(allowed_ids),
        pricing_per_1m_tokens=pricing_per_1m_tokens,
        is_free_tier_or_local=is_free_tier_or_local,
    )

    incorrect_fields_records = [
        {
            "message_id": m["message_id"],
            "span_iou": m["span_iou"],
            "incorrect_fields": m["incorrect_fields"],
            "prediction": m["prediction"],
            "gold": m["gold"],
        }
        for m in lenient_matches
        if m["incorrect_fields"]
    ]

    sample_meta = scoped_results[0] if scoped_results else {}

    return {
        "metadata": {
            "provider": sample_meta.get("provider"),
            "model": sample_meta.get("model"),
            "prompt_version": sample_meta.get("prompt_version"),
            "evaluated_message_count": len(allowed_ids),
            "gold_promise_count": len(scoped_gold),
            "predicted_promise_count": len(flattened_predictions),
            "span_iou_threshold": iou_threshold,
            "action_overlap_threshold": action_overlap_threshold,
        },
        "lenient": lenient_prf,
        "strict": strict_prf,
        "field_accuracy": field_accuracy,
        "performance": performance,
        "error_analysis": {
            "unmatched_predictions": unmatched_predictions,
            "missed_gold_promises": missed_gold_promises,
            "incorrect_fields": incorrect_fields_records,
            "failed_api_calls": failed_api_calls,
        },
    }