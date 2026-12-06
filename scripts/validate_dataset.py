"""
Integrity validator and statistics reporter for Project Ora dataset.
Run: python scripts/validate_dataset.py
"""

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
REQUIRED_SOURCES = {"whatsapp_group", "whatsapp_1on1", "email", "call"}


def load_json(name: str):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def get_app_family(source: str) -> str:
    """Normalize source into application family (whatsapp, email, call)."""
    if source.startswith("whatsapp"):
        return "whatsapp"
    return source


def validate():
    messages = load_json("messages.json")
    promises = load_json("gold_promises.json")
    events = load_json("gold_events.json")
    split = load_json("split.json")

    errors = []

    # 1. Minimum message count & required source coverage
    if len(messages) < 150:
        errors.append(f"Minimum 150 messages required, found {len(messages)}.")

    present_sources = {m["source"] for m in messages}
    missing_sources = REQUIRED_SOURCES - present_sources
    if missing_sources:
        errors.append(f"Missing required sources in dataset: {missing_sources}")

    # 2. Unique IDs & sender-not-in-recipients invariant
    msg_ids = [m["id"] for m in messages]
    if len(msg_ids) != len(set(msg_ids)):
        errors.append("Duplicate message IDs found.")

    for m in messages:
        if m["sender"] in m["recipients"]:
            errors.append(f"Message {m['id']} has sender '{m['sender']}' listed inside recipients.")

    prom_ids = [p["promise_id"] for p in promises]
    if len(prom_ids) != len(set(prom_ids)):
        errors.append("Duplicate promise IDs found.")

    msg_map = {m["id"]: m for m in messages}
    prom_map = {p["promise_id"]: p for p in promises}

    # 3. Validate timestamps & minimum 5-minute call duration per call thread
    call_threads: dict[str, list[datetime]] = defaultdict(list)
    for m in messages:
        try:
            dt = datetime.fromisoformat(m["timestamp"])
            if m["source"] == "call":
                call_threads[m["thread"]].append(dt)
        except ValueError:
            errors.append(f"Invalid timestamp in message {m['id']}: {m['timestamp']}")

    if not call_threads:
        errors.append("No call transcript threads found.")
    for thread, dts in call_threads.items():
        dur_s = (max(dts) - min(dts)).total_seconds()
        if dur_s < 300:
            errors.append(f"Call thread '{thread}' duration is {dur_s:.0f}s (< 300s / 5 mins minimum).")

    # 4. Validate promises (span, due_raw substring, due_iso ordering)
    for p in promises:
        mid = p["message_id"]
        if mid not in msg_map:
            errors.append(f"Promise {p['promise_id']} references missing message {mid}")
            continue

        msg = msg_map[mid]
        if p["source_span"] not in msg["text"]:
            errors.append(
                f"Span mismatch in {p['promise_id']} ({mid}): '{p['source_span']}' not in '{msg['text']}'"
            )

        if p["due_raw"] is not None and p["due_raw"] not in msg["text"]:
            errors.append(
                f"due_raw mismatch in {p['promise_id']} ({mid}): '{p['due_raw']}' not in '{msg['text']}'"
            )

        if p["due_iso"] is not None:
            try:
                due_dt = datetime.fromisoformat(p["due_iso"])
                msg_dt = datetime.fromisoformat(msg["timestamp"])
                if due_dt < msg_dt:
                    errors.append(f"Promise {p['promise_id']} has due_iso earlier than message timestamp.")
            except ValueError:
                errors.append(f"Invalid due_iso in {p['promise_id']}: {p['due_iso']}")

    # 5. Validate scenario-based split (zero leakage & dev source coverage)
    dev_scenarios = set(split["dev"]["scenario_ids"])
    test_scenarios = set(split["test"]["scenario_ids"])
    if dev_scenarios & test_scenarios:
        errors.append(f"Data leakage: overlapping scenarios {dev_scenarios & test_scenarios}")

    all_msg_scenarios = {m["scenario_id"] for m in messages}
    if all_msg_scenarios != (dev_scenarios | test_scenarios):
        errors.append("Split scenarios do not match message scenarios.")

    dev_sources = {m["source"] for m in messages if m["scenario_id"] in dev_scenarios}
    missing_dev_sources = REQUIRED_SOURCES - dev_sources
    if missing_dev_sources:
        errors.append(f"Dev split missing required sources: {missing_dev_sources}")

    def get_split_name(scenario_id: str) -> str:
        return "dev" if scenario_id in dev_scenarios else "test"

    # 6. Validate events, chronological ordering, split consistency, duplicate closings, and status_final match
    cross_source_closings = 0
    cross_app_closings = 0
    events_by_promise: dict[str, list[tuple[datetime, dict]]] = defaultdict(list)

    for idx, ev in enumerate(events):
        mid = ev["message_id"]
        pid = ev["promise_id"]
        if mid not in msg_map:
            errors.append(f"Event #{idx} references missing message {mid}")
            continue
        if pid not in prom_map:
            errors.append(f"Event #{idx} references missing promise {pid}")
            continue

        ev_msg = msg_map[mid]
        orig_msg = msg_map[prom_map[pid]["message_id"]]

        ev_dt = datetime.fromisoformat(ev_msg["timestamp"])
        orig_dt = datetime.fromisoformat(orig_msg["timestamp"])

        if ev_dt <= orig_dt:
            errors.append(f"Event on {mid} for {pid} does not occur strictly after original message {orig_msg['id']}.")

        if get_split_name(ev_msg["scenario_id"]) != get_split_name(orig_msg["scenario_id"]):
            errors.append(f"Split mismatch: promise {pid} and event on {mid} belong to different dataset splits.")

        if ev["event"] == "rescheduled" and not ev["new_due_iso"]:
            errors.append(f"Rescheduled event on {mid} for {pid} missing new_due_iso.")

        if ev["event"] == "done":
            if ev_msg["source"] != orig_msg["source"]:
                cross_source_closings += 1
            if get_app_family(ev_msg["source"]) != get_app_family(orig_msg["source"]):
                cross_app_closings += 1

        events_by_promise[pid].append((ev_dt, ev))

    for pid, p in prom_map.items():
        hist = sorted(events_by_promise.get(pid, []), key=lambda x: x[0])
        terminal_reached = None
        for _, ev in hist:
            if terminal_reached is not None:
                errors.append(
                    f"Promise {pid} received event '{ev['event']}' on {ev['message_id']} after already reaching terminal state '{terminal_reached}'."
                )
            if ev["event"] in {"done", "cancelled"}:
                terminal_reached = ev["event"]

        expected_status = hist[-1][1]["event"] if hist else "pending"
        if p["status_final"] != expected_status:
            errors.append(
                f"Status mismatch for {pid}: status_final='{p['status_final']}', expected '{expected_status}' from event history."
            )

    if errors:
        print("VALIDATION FAILED:")
        for e in errors:
            print(f"  - {e}")
        raise SystemExit(1)

    source_counts = Counter(m["source"] for m in messages)
    promise_msg_ids = {p["message_id"] for p in promises}
    no_promise_pct = (len(messages) - len(promise_msg_ids)) / len(messages) * 100
    hedged_count = sum(1 for p in promises if p["hedged"])
    event_counts = Counter(e["event"] for e in events)
    dev_msgs = [m for m in messages if m["scenario_id"] in dev_scenarios]
    test_msgs = [m for m in messages if m["scenario_id"] in test_scenarios]

    print("VALIDATION PASSED (0 integrity errors)\n")
    print(f"Total messages:          {len(messages)} (Dev: {len(dev_msgs)}, Test: {len(test_msgs)})")
    print(f"Source distribution:     {dict(source_counts)}")
    print(f"Messages w/o promises:   {len(messages) - len(promise_msg_ids)}/{len(messages)} ({no_promise_pct:.1f}%)")
    print(f"Total gold promises:     {len(promises)} (Hedged: {hedged_count})")
    print(f"Total lifecycle events:  {len(events)} {dict(event_counts)}")
    print(f"Cross-source closings:   {cross_source_closings} (includes group <-> 1:1)")
    print(f"Cross-app closings:      {cross_app_closings} (WhatsApp <-> Email <-> Call)")
    for thread, dts in call_threads.items():
        t_msgs = [m for m in messages if m["thread"] == thread]
        t_words = sum(len(m["text"].split()) for m in t_msgs)
        dur_m = (max(dts) - min(dts)).total_seconds() / 60
        print(f"Call '{thread}':     {len(t_msgs)} turns, {t_words} words, {dur_m:.2f} mins")


if __name__ == "__main__":
    validate()