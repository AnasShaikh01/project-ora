from collections import Counter
import json
from pathlib import Path
import re
import statistics
from typing import Any

DEFAULT_SPAN_IOU_THRESHOLD: float = 0.5
DEFAULT_ACTION_OVERLAP_THRESHOLD: float = 0.5

DEFAULT_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.10, 0.50),
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
}

CLOSING_EVENT_TYPES: tuple[str, ...] = ("done", "cancelled", "rescheduled")

_APP_FAMILY_MAP: dict[str, str] = {
    "whatsapp_group": "whatsapp",
    "whatsapp_1on1": "whatsapp",
    "email": "email",
    "call": "call",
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


def _source_to_app(source: str | None) -> str | None:
    if not source:
        return None
    cleaned = source.strip().lower()
    return _APP_FAMILY_MAP.get(cleaned, cleaned)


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
    pred_deadline = pred.get("original_due") if "original_due" in pred else pred.get("due")
    gold_deadline = gold.get("due_iso") if "due_iso" in gold else gold.get("due")
    deadline_match = _normalize_deadline_value(pred_deadline) == _normalize_deadline_value(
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
    best_score: tuple[int, int, float] = (-1, -1, -1.0)
    best_pairs: list[tuple[int, int, bool, float, dict[str, bool]]] = []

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


def _load_gold_events_list(
    gold_events: list[dict[str, Any]] | dict[str, Any] | str | Path,
) -> list[dict[str, Any]]:
    raw = gold_events
    if isinstance(gold_events, (str, Path)):
        raw = json.loads(Path(gold_events).read_text(encoding="utf-8"))

    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        if "events" in raw and isinstance(raw["events"], list):
            return raw["events"]
        if "labels" in raw and isinstance(raw["labels"], list):
            return raw["labels"]
    raise ValueError("Unsupported gold events structure; expected a list or dict with 'events'.")


def _load_messages_lookup(
    messages: list[dict[str, Any]] | dict[str, dict[str, Any]] | str | Path | None,
) -> dict[str, dict[str, Any]]:
    if messages is None:
        return {}
    raw = messages
    if isinstance(messages, (str, Path)):
        raw = json.loads(Path(messages).read_text(encoding="utf-8"))

    if isinstance(raw, dict):
        if "messages" in raw and isinstance(raw["messages"], list):
            return {str(m["id"]): m for m in raw["messages"] if "id" in m}
        return {str(k): v for k, v in raw.items() if isinstance(v, dict)}
    if isinstance(raw, list):
        return {str(m["id"]): m for m in raw if isinstance(m, dict) and "id" in m}
    raise ValueError("Unsupported messages structure; expected a list of messages or id-indexed dict.")


def _load_results_list(
    extraction_results: list[dict[str, Any]] | str | Path,
) -> list[dict[str, Any]]:
    if isinstance(extraction_results, (str, Path)):
        raw = json.loads(Path(extraction_results).read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise ValueError("Extraction results JSON must be a list of per-message result objects.")
        return raw
    return extraction_results


def _load_closing_payload(
    closing_results: dict[str, Any] | str | Path,
) -> dict[str, Any]:
    raw = closing_results
    if isinstance(closing_results, (str, Path)):
        raw = json.loads(Path(closing_results).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Closing results JSON must be a top-level dictionary.")
    return raw


def evaluate_extraction(
    gold_promises: list[dict[str, Any]] | dict[str, Any] | str | Path,
    extraction_results: list[dict[str, Any]] | str | Path,
    message_ids: list[str] | set[str] | None = None,
    iou_threshold: float = DEFAULT_SPAN_IOU_THRESHOLD,
    action_overlap_threshold: float = DEFAULT_ACTION_OVERLAP_THRESHOLD,
    manual_action_overrides: dict[tuple[str, str, str], bool] | None = None,
    pricing_per_1m_tokens: dict[str, tuple[float, float]] | None = None,
    is_free_tier_or_local: bool = True,
    allow_incomplete: bool = False,
) -> dict[str, Any]:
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

    warnings: list[str] = []
    missing_ids = sorted(allowed_ids - set(results_by_id.keys()))
    if missing_ids:
        msg = (
            f"Extraction results cover {len(results_by_id)}/{len(allowed_ids)} split messages "
            f"(missing {len(missing_ids)}: {missing_ids[:5]})."
        )
        if not allow_incomplete:
            raise ValueError(f"{msg} Pass allow_incomplete=True to evaluate partial results.")
        warnings.append(msg)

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
            "complete": len(missing_ids) == 0 and len(failed_api_calls) == 0,
            "warnings": warnings,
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


def map_predicted_to_gold_promises(
    predicted_promises: list[dict[str, Any]],
    gold_promises: list[dict[str, Any]],
    iou_threshold: float = DEFAULT_SPAN_IOU_THRESHOLD,
    action_overlap_threshold: float = DEFAULT_ACTION_OVERLAP_THRESHOLD,
    manual_action_overrides: dict[tuple[str, str, str], bool] | None = None,
) -> dict[str, Any]:
    match_output = match_promises(
        predictions=predicted_promises,
        gold_promises=gold_promises,
        iou_threshold=iou_threshold,
        action_overlap_threshold=action_overlap_threshold,
        manual_action_overrides=manual_action_overrides,
    )

    pred_to_gold: dict[str, str] = {}
    gold_to_pred: dict[str, str] = {}
    alignment_records: list[dict[str, Any]] = []

    for m in match_output["lenient_matches"]:
        pred_obj = m["prediction"]
        gold_obj = m["gold"]
        pred_id = str(pred_obj.get("promise_id") or "").strip()
        gold_id = str(gold_obj.get("promise_id") or gold_obj.get("id") or "").strip()
        if not pred_id or not gold_id:
            continue
        if pred_id in pred_to_gold or gold_id in gold_to_pred:
            continue

        pred_to_gold[pred_id] = gold_id
        gold_to_pred[gold_id] = pred_id
        alignment_records.append(
            {
                "pred_promise_id": pred_id,
                "gold_promise_id": gold_id,
                "message_id": m["message_id"],
                "span_iou": m["span_iou"],
                "strict_match": m["strict_match"],
            }
        )

    return {
        "pred_to_gold": pred_to_gold,
        "gold_to_pred": gold_to_pred,
        "alignments": alignment_records,
        "unmatched_predicted_promises": match_output["unmatched_predictions"],
        "missed_gold_promises": match_output["missed_gold_promises"],
    }


def _is_cross_app_between_messages(
    origin_message_id: str | None,
    closing_message_id: str | None,
    messages_lookup: dict[str, dict[str, Any]],
) -> bool | None:
    if not origin_message_id or not closing_message_id:
        return None
    origin_msg = messages_lookup.get(origin_message_id)
    close_msg = messages_lookup.get(closing_message_id)
    if origin_msg is None or close_msg is None:
        return None
    origin_app = _source_to_app(origin_msg.get("source"))
    close_app = _source_to_app(close_msg.get("source"))
    if origin_app is None or close_app is None:
        return None
    return origin_app != close_app


def _is_gold_cross_app_event(
    gold_promise_id: str,
    closing_message_id: str,
    gold_promise_lookup: dict[str, dict[str, Any]],
    messages_lookup: dict[str, dict[str, Any]],
) -> bool | None:
    gold_prom = gold_promise_lookup.get(gold_promise_id)
    if gold_prom is None:
        return None
    return _is_cross_app_between_messages(
        origin_message_id=str(gold_prom.get("message_id") or ""),
        closing_message_id=closing_message_id,
        messages_lookup=messages_lookup,
    )


def _is_predicted_cross_app_event(
    pred_promise_id: str,
    closing_message_id: str,
    pred_promise_lookup: dict[str, dict[str, Any]],
    messages_lookup: dict[str, dict[str, Any]],
) -> bool | None:
    pred_prom = pred_promise_lookup.get(pred_promise_id)
    if pred_prom is None:
        return None
    return _is_cross_app_between_messages(
        origin_message_id=str(pred_prom.get("message_id") or ""),
        closing_message_id=closing_message_id,
        messages_lookup=messages_lookup,
    )


def evaluate_closing(
    gold_events: list[dict[str, Any]] | dict[str, Any] | str | Path,
    gold_promises: list[dict[str, Any]] | dict[str, Any] | str | Path,
    closing_results: dict[str, Any] | str | Path,
    messages: list[dict[str, Any]] | dict[str, dict[str, Any]] | str | Path | None = None,
    message_ids: list[str] | set[str] | None = None,
    expected_split: str | None = None,
    allow_incomplete: bool = False,
    iou_threshold: float = DEFAULT_SPAN_IOU_THRESHOLD,
    action_overlap_threshold: float = DEFAULT_ACTION_OVERLAP_THRESHOLD,
    manual_action_overrides: dict[tuple[str, str, str], bool] | None = None,
) -> dict[str, Any]:
    gold_events_list = _load_gold_events_list(gold_events)
    gold_promises_list = _load_gold_list(gold_promises)
    closing_payload = _load_closing_payload(closing_results)
    messages_lookup = _load_messages_lookup(messages)

    meta = closing_payload.get("metadata") or {}
    warnings: list[str] = []

    recorded_split = meta.get("split")
    if expected_split and recorded_split and str(recorded_split).strip().lower() != expected_split.strip().lower():
        raise ValueError(
            f"Split mismatch: expected '{expected_split}', but closing results belong to '{recorded_split}'."
        )

    msg_results = closing_payload.get("message_results") or []
    processed_ids = {str(mr.get("message_id", "")) for mr in msg_results if mr.get("message_id")}

    if message_ids is not None:
        allowed_ids = {str(mid) for mid in message_ids}
        missing_ids = sorted(allowed_ids - processed_ids)
        if missing_ids:
            msg = (
                f"Closing results cover {len(processed_ids & allowed_ids)}/{len(allowed_ids)} split messages "
                f"(missing {len(missing_ids)}: {missing_ids[:5]})."
            )
            if not allow_incomplete:
                raise ValueError(f"{msg} Pass allow_incomplete=True to evaluate partial results.")
            warnings.append(msg)
    else:
        allowed_ids = processed_ids

    if meta.get("completed") is False:
        halt_msg = (
            f"Closing pipeline run is marked incomplete "
            f"(halted at {meta.get('halted_scenario_id')}/{meta.get('halted_message_id')}: "
            f"{meta.get('halted_reason')})."
        )
        if not allow_incomplete:
            raise ValueError(f"{halt_msg} Pass allow_incomplete=True to evaluate partial results.")
        warnings.append(halt_msg)

    scoped_gold_promises = [
        g for g in gold_promises_list if str(g.get("message_id", "")) in allowed_ids
    ]
    gold_promise_lookup: dict[str, dict[str, Any]] = {}
    for g in scoped_gold_promises:
        gid = str(g.get("promise_id") or g.get("id") or "").strip()
        if gid:
            gold_promise_lookup[gid] = g

    scoped_gold_events = [
        ev
        for ev in gold_events_list
        if str(ev.get("message_id", "")) in allowed_ids
        and str(ev.get("promise_id", "")).strip() in gold_promise_lookup
    ]

    reg_promises_raw = (
        closing_payload.get("final_registry")
        or closing_payload.get("registered_promises")
        or []
    )
    scoped_reg_promises = [
        p for p in reg_promises_raw if str(p.get("message_id", "")) in allowed_ids
    ]

    pred_promise_lookup: dict[str, dict[str, Any]] = {}
    for p in reg_promises_raw:
        pid = str(p.get("promise_id") or "").strip()
        if pid:
            pred_promise_lookup[pid] = p
    for p in closing_payload.get("final_registry") or []:
        pid = str(p.get("promise_id") or "").strip()
        if pid and pid not in pred_promise_lookup:
            pred_promise_lookup[pid] = p

    pred_events_raw = closing_payload.get("predicted_events") or []
    scoped_pred_events = [
        ev for ev in pred_events_raw if str(ev.get("message_id", "")) in allowed_ids
    ]

    alignment = map_predicted_to_gold_promises(
        predicted_promises=scoped_reg_promises,
        gold_promises=scoped_gold_promises,
        iou_threshold=iou_threshold,
        action_overlap_threshold=action_overlap_threshold,
        manual_action_overrides=manual_action_overrides,
    )
    pred_to_gold: dict[str, str] = alignment["pred_to_gold"]
    gold_to_pred: dict[str, str] = alignment["gold_to_pred"]

    gold_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for gev in scoped_gold_events:
        key = (
            str(gev.get("promise_id", "")).strip(),
            str(gev.get("message_id", "")).strip(),
            str(gev.get("event", "")).strip().lower(),
        )
        gold_by_key[key] = gev

    matched_gold_keys: set[tuple[str, str, str]] = set()
    matched_events: list[dict[str, Any]] = []
    unmatched_predicted_events: list[dict[str, Any]] = []

    for pev in scoped_pred_events:
        pred_pid = str(pev.get("promise_id", "")).strip()
        mid = str(pev.get("message_id", "")).strip()
        ev_type = str(pev.get("event", "")).strip().lower()
        mapped_gid = pred_to_gold.get(pred_pid)
        pred_cross_app = _is_predicted_cross_app_event(
            pred_promise_id=pred_pid,
            closing_message_id=mid,
            pred_promise_lookup=pred_promise_lookup,
            messages_lookup=messages_lookup,
        )

        if mapped_gid is None:
            unmatched_predicted_events.append(
                {
                    "reason": "unmapped_promise_id",
                    "mapped_gold_promise_id": None,
                    "cross_app": pred_cross_app,
                    "prediction": pev,
                }
            )
            continue

        candidate_key = (mapped_gid, mid, ev_type)
        if candidate_key in gold_by_key and candidate_key not in matched_gold_keys:
            matched_gold_keys.add(candidate_key)
            gev = gold_by_key[candidate_key]
            gold_cross_app = _is_gold_cross_app_event(
                gold_promise_id=mapped_gid,
                closing_message_id=mid,
                gold_promise_lookup=gold_promise_lookup,
                messages_lookup=messages_lookup,
            )
            matched_events.append(
                {
                    "gold_promise_id": mapped_gid,
                    "pred_promise_id": pred_pid,
                    "message_id": mid,
                    "event": ev_type,
                    "cross_app": gold_cross_app if gold_cross_app is not None else pred_cross_app,
                    "prediction": pev,
                    "gold": gev,
                }
            )
        else:
            unmatched_predicted_events.append(
                {
                    "reason": "duplicate_prediction"
                    if candidate_key in matched_gold_keys
                    else "no_matching_gold_event",
                    "mapped_gold_promise_id": mapped_gid,
                    "cross_app": pred_cross_app,
                    "prediction": pev,
                }
            )

    missed_gold_events: list[dict[str, Any]] = []
    for key, gev in gold_by_key.items():
        if key in matched_gold_keys:
            continue
        gid, mid, _ = key
        cross_app = _is_gold_cross_app_event(
            gold_promise_id=gid,
            closing_message_id=mid,
            gold_promise_lookup=gold_promise_lookup,
            messages_lookup=messages_lookup,
        )
        missed_gold_events.append(
            {
                "reason": "promise_not_extracted"
                if gid not in gold_to_pred
                else "closing_event_not_detected",
                "cross_app": cross_app,
                "gold": gev,
            }
        )

    overall_prf = calculate_prf(
        tp=len(matched_events),
        fp=len(unmatched_predicted_events),
        fn=len(missed_gold_events),
    )

    per_event_type: dict[str, dict[str, float | int]] = {}
    for et in CLOSING_EVENT_TYPES:
        et_tp = sum(1 for m in matched_events if m["event"] == et)
        et_fp = sum(
            1
            for u in unmatched_predicted_events
            if str(u["prediction"].get("event", "")).strip().lower() == et
        )
        et_fn = sum(
            1
            for mg in missed_gold_events
            if str(mg["gold"].get("event", "")).strip().lower() == et
        )
        per_event_type[et] = calculate_prf(tp=et_tp, fp=et_fp, fn=et_fn)

    # Promise linking evaluation: each gold event can earn at most one correct link
    gold_msg_event_to_pids: dict[tuple[str, str], set[str]] = {}
    for gid, mid, et in gold_by_key:
        gold_msg_event_to_pids.setdefault((mid, et), set()).add(gid)

    linked_gold_keys: set[tuple[str, str, str]] = set()
    linking_evaluated = 0
    linking_correct = 0
    wrong_promise_link_errors: list[dict[str, Any]] = []
    for pev in scoped_pred_events:
        mid = str(pev.get("message_id", "")).strip()
        et = str(pev.get("event", "")).strip().lower()
        target_gids = gold_msg_event_to_pids.get((mid, et))
        if not target_gids:
            continue
        linking_evaluated += 1
        pred_pid = str(pev.get("promise_id", "")).strip()
        mapped_gid = pred_to_gold.get(pred_pid)
        if mapped_gid is not None and mapped_gid in target_gids:
            link_key = (mapped_gid, mid, et)
            if link_key not in linked_gold_keys:
                linked_gold_keys.add(link_key)
                linking_correct += 1
            else:
                wrong_promise_link_errors.append(
                    {
                        "reason": "duplicate_link",
                        "message_id": mid,
                        "event": et,
                        "pred_promise_id": pred_pid,
                        "mapped_gold_promise_id": mapped_gid,
                        "expected_gold_promise_ids": sorted(target_gids),
                        "prediction": pev,
                    }
                )
        else:
            wrong_promise_link_errors.append(
                {
                    "reason": "wrong_or_unmapped_promise",
                    "message_id": mid,
                    "event": et,
                    "pred_promise_id": pred_pid,
                    "mapped_gold_promise_id": mapped_gid,
                    "expected_gold_promise_ids": sorted(target_gids),
                    "prediction": pev,
                }
            )

    promise_linking = {
        "evaluated_predictions_on_gold_event_messages": linking_evaluated,
        "correct_links": linking_correct,
        "wrong_links": len(wrong_promise_link_errors),
        "accuracy": round(linking_correct / linking_evaluated, 6) if linking_evaluated > 0 else 0.0,
    }

    # Cross-app completion ('done') and cross-app overall PRF (including unmapped cross-app FPs)
    cross_app_done_tp = sum(
        1 for m in matched_events if m["event"] == "done" and m["cross_app"] is True
    )
    cross_app_done_fn = sum(
        1
        for mg in missed_gold_events
        if str(mg["gold"].get("event", "")).strip().lower() == "done"
        and mg["cross_app"] is True
    )
    cross_app_done_fp = sum(
        1
        for u in unmatched_predicted_events
        if str(u["prediction"].get("event", "")).strip().lower() == "done"
        and u["cross_app"] is True
    )

    cross_app_completion_prf = calculate_prf(
        tp=cross_app_done_tp,
        fp=cross_app_done_fp,
        fn=cross_app_done_fn,
    )

    cross_app_all_tp = sum(1 for m in matched_events if m["cross_app"] is True)
    cross_app_all_fn = sum(1 for mg in missed_gold_events if mg["cross_app"] is True)
    cross_app_all_fp = sum(1 for u in unmatched_predicted_events if u["cross_app"] is True)

    cross_app_overall_prf = calculate_prf(
        tp=cross_app_all_tp,
        fp=cross_app_all_fp,
        fn=cross_app_all_fn,
    )

    # Rescheduled deadline accuracy on matched rescheduled events
    matched_reschedules = [m for m in matched_events if m["event"] == "rescheduled"]
    reschedule_deadline_correct = 0
    reschedule_deadline_errors: list[dict[str, Any]] = []
    for m in matched_reschedules:
        pred_iso = _normalize_deadline_value(m["prediction"].get("new_due_iso"))
        gold_iso = _normalize_deadline_value(m["gold"].get("new_due_iso"))
        if pred_iso == gold_iso:
            reschedule_deadline_correct += 1
        else:
            reschedule_deadline_errors.append(
                {
                    "gold_promise_id": m["gold_promise_id"],
                    "message_id": m["message_id"],
                    "predicted_new_due_iso": pred_iso,
                    "gold_new_due_iso": gold_iso,
                    "prediction": m["prediction"],
                    "gold": m["gold"],
                }
            )

    rescheduled_deadline_accuracy = {
        "matched_rescheduled_count": len(matched_reschedules),
        "correct_deadlines": reschedule_deadline_correct,
        "accuracy": round(reschedule_deadline_correct / len(matched_reschedules), 6)
        if matched_reschedules
        else 0.0,
    }

    # Final promise status accuracy across scoped gold promises
    final_registry_raw = closing_payload.get("final_registry") or []
    pred_final_by_id: dict[str, dict[str, Any]] = {
        str(item.get("promise_id", "")).strip(): item
        for item in final_registry_raw
        if item.get("promise_id")
    }

    status_total = 0
    status_correct = 0
    final_status_errors: list[dict[str, Any]] = []
    for gid, gprom in sorted(gold_promise_lookup.items()):
        gold_status = str(gprom.get("status_final") or "").strip().lower()
        if not gold_status:
            continue
        status_total += 1
        mapped_pid = gold_to_pred.get(gid)
        pred_reg = pred_final_by_id.get(mapped_pid) if mapped_pid else None
        pred_status = (
            str(pred_reg.get("status") or "pending").strip().lower()
            if pred_reg is not None
            else "unextracted"
        )
        if pred_status == gold_status:
            status_correct += 1
        else:
            final_status_errors.append(
                {
                    "gold_promise_id": gid,
                    "pred_promise_id": mapped_pid,
                    "predicted_status": pred_status,
                    "gold_status_final": gold_status,
                }
            )

    final_promise_status = {
        "evaluated_gold_promises": status_total,
        "correct_final_status": status_correct,
        "accuracy": round(status_correct / status_total, 6) if status_total > 0 else 0.0,
    }

    failed_closing_calls: list[dict[str, Any]] = []
    for mr in msg_results:
        mid = str(mr.get("message_id", ""))
        if allowed_ids and mid not in allowed_ids:
            continue
        cl = mr.get("closing") or {}
        if not cl.get("success", True):
            failed_closing_calls.append(
                {
                    "message_id": mid,
                    "error": cl.get("error") or "Unknown closing failure.",
                }
            )

    return {
        "metadata": {
            "provider": meta.get("provider"),
            "model": meta.get("model"),
            "extraction_prompt_version": meta.get("extraction_prompt_version"),
            "extraction_mode": meta.get("extraction_mode"),
            "split": recorded_split or expected_split,
            "complete": len(warnings) == 0 and len(failed_closing_calls) == 0,
            "warnings": warnings,
            "evaluated_message_count": len(allowed_ids),
            "gold_promise_count": len(scoped_gold_promises),
            "registered_promise_count": len(scoped_reg_promises),
            "aligned_promise_count": len(pred_to_gold),
            "gold_closing_event_count": len(scoped_gold_events),
            "predicted_closing_event_count": len(scoped_pred_events),
        },
        "overall": overall_prf,
        "per_event_type": per_event_type,
        "promise_linking": promise_linking,
        "cross_app_completion": cross_app_completion_prf,
        "cross_app_overall": cross_app_overall_prf,
        "rescheduled_deadline_accuracy": rescheduled_deadline_accuracy,
        "final_promise_status": final_promise_status,
        "error_analysis": {
            "unmatched_predicted_events": unmatched_predicted_events,
            "missed_gold_events": missed_gold_events,
            "wrong_promise_links": wrong_promise_link_errors,
            "reschedule_deadline_mismatches": reschedule_deadline_errors,
            "final_status_mismatches": final_status_errors,
            "failed_closing_calls": failed_closing_calls,
        },
    }


def evaluate_unified(
    gold_promises: list[dict[str, Any]] | dict[str, Any] | str | Path,
    gold_events: list[dict[str, Any]] | dict[str, Any] | str | Path,
    closing_results: dict[str, Any] | str | Path,
    extraction_results: list[dict[str, Any]] | str | Path | None = None,
    messages: list[dict[str, Any]] | dict[str, dict[str, Any]] | str | Path | None = None,
    message_ids: list[str] | set[str] | None = None,
    expected_split: str | None = None,
    allow_incomplete: bool = False,
    iou_threshold: float = DEFAULT_SPAN_IOU_THRESHOLD,
    action_overlap_threshold: float = DEFAULT_ACTION_OVERLAP_THRESHOLD,
    manual_action_overrides: dict[tuple[str, str, str], bool] | None = None,
    pricing_per_1m_tokens: dict[str, tuple[float, float]] | None = None,
    is_free_tier_or_local: bool | None = None,
) -> dict[str, Any]:
    closing_payload = _load_closing_payload(closing_results)
    msg_results = closing_payload.get("message_results") or []

    if extraction_results is not None:
        ext_list = _load_results_list(extraction_results)
    else:
        ext_list = [mr["extraction"] for mr in msg_results if isinstance(mr.get("extraction"), dict)]

    meta = closing_payload.get("metadata") or {}
    confirmed_free = (
        is_free_tier_or_local
        if is_free_tier_or_local is not None
        else bool(meta.get("confirmed_free_tier_or_local", False))
    )

    extraction_report = evaluate_extraction(
        gold_promises=gold_promises,
        extraction_results=ext_list,
        message_ids=message_ids,
        iou_threshold=iou_threshold,
        action_overlap_threshold=action_overlap_threshold,
        manual_action_overrides=manual_action_overrides,
        pricing_per_1m_tokens=pricing_per_1m_tokens,
        is_free_tier_or_local=confirmed_free,
        allow_incomplete=allow_incomplete,
    )

    closing_report = evaluate_closing(
        gold_events=gold_events,
        gold_promises=gold_promises,
        closing_results=closing_payload,
        messages=messages,
        message_ids=message_ids,
        expected_split=expected_split,
        allow_incomplete=allow_incomplete,
        iou_threshold=iou_threshold,
        action_overlap_threshold=action_overlap_threshold,
        manual_action_overrides=manual_action_overrides,
    )

    summary = closing_payload.get("summary") or {}
    e2e_summary = summary.get("estimated_full_end_to_end_uncached") or {}
    combined_warnings = list(
        dict.fromkeys(
            (extraction_report["metadata"].get("warnings") or [])
            + (closing_report["metadata"].get("warnings") or [])
        )
    )

    return {
        "metadata": {
            "provider": meta.get("provider") or extraction_report["metadata"].get("provider"),
            "model": meta.get("model") or extraction_report["metadata"].get("model"),
            "extraction_prompt_version": meta.get("extraction_prompt_version")
            or extraction_report["metadata"].get("prompt_version"),
            "extraction_mode": meta.get("extraction_mode"),
            "split": closing_report["metadata"].get("split"),
            "complete": extraction_report["metadata"]["complete"]
            and closing_report["metadata"]["complete"],
            "warnings": combined_warnings,
            "evaluated_message_count": closing_report["metadata"]["evaluated_message_count"],
        },
        "extraction": extraction_report,
        "closing": closing_report,
        "end_to_end_performance": {
            "median_latency_per_message_seconds": e2e_summary.get(
                "median_latency_per_message_seconds"
            ),
            "median_closing_latency_per_active_message_seconds": e2e_summary.get(
                "median_closing_latency_per_active_message_seconds"
            ),
            "estimated_total_uncached_latency_seconds": e2e_summary.get("total_latency_seconds"),
            "estimated_total_uncached_cost_usd": e2e_summary.get("estimated_total_cost_usd"),
            "estimated_cost_per_1k_messages_usd": e2e_summary.get(
                "estimated_cost_per_1k_messages_usd"
            ),
            "actual_expenditure_usd": summary.get("actual_expenditure_usd"),
            "failed_extraction_inferences": summary.get("failed_extraction_inferences"),
            "failed_closing_inferences": summary.get("failed_closing_inferences"),
        },
    }