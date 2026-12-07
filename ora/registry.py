from datetime import datetime
import hashlib
from ora.schema import (
    LifecycleRecord,
    Message,
    NormalizedPromise,
    PromiseStatus,
    RegisteredPromise,
)

ACTIVE_STATUSES: frozenset[PromiseStatus] = frozenset({"pending", "rescheduled"})
TERMINAL_STATUSES: frozenset[PromiseStatus] = frozenset({"done", "cancelled"})

def generate_prediction_id(
    scenario_id: str,
    message_id: str,
    owner: str,
    action: str,
    index: int,
) -> str:
    payload = (
        f"{scenario_id.strip()}|{message_id.strip()}|"
        f"{owner.strip().lower()}|{action.strip().lower()}|{index}"
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]
    return f"pred_{scenario_id.strip()}_{digest}"

class PromiseRegistry:
    def __init__(self) -> None:
        self._promises: dict[str, RegisteredPromise] = {}
        self._counter_by_message: dict[str, int] = {}
        self._sequence_counter: int = 0

    def register(
        self,
        promise: NormalizedPromise,
        message: Message,
    ) -> RegisteredPromise:
        idx = self._counter_by_message.get(message.id, 0)
        self._counter_by_message[message.id] = idx + 1
        seq = self._sequence_counter
        self._sequence_counter += 1

        pred_id = generate_prediction_id(
            scenario_id=message.scenario_id,
            message_id=message.id,
            owner=promise.owner,
            action=promise.action,
            index=idx,)

        initial_record = LifecycleRecord(
            message_id=message.id,
            timestamp=message.timestamp,
            event="created",
            status_after="pending",
            due_iso=promise.due,
            source_span=promise.source_span,)

        registered = RegisteredPromise(
            promise_id=pred_id,
            scenario_id=message.scenario_id,
            source=message.source,
            thread=message.thread,
            created_at=message.timestamp,
            sequence_index=seq,
            original_due=promise.due,
            original_due_raw=promise.due_raw,
            status="pending",
            history=[initial_record],
            **promise.model_dump(),)
        self._promises[pred_id] = registered
        return registered

    def get(self, promise_id: str) -> RegisteredPromise | None:
        return self._promises.get(promise_id)

    def all_promises(self) -> list[RegisteredPromise]:
        return list(self._promises.values())

    def retrieve_active(
        self,
        scenario_id: str,
        before_timestamp: datetime | None = None,
        participants: set[str] | None = None,
    ) -> list[RegisteredPromise]:
        normalized_participants = (
            {p.strip().lower() for p in participants if p.strip()}
            if participants
            else set())

        scored: list[tuple[int, datetime, int, RegisteredPromise]] = []
        for item in self._promises.values():
            if item.scenario_id != scenario_id:
                continue
            if item.status not in ACTIVE_STATUSES:
                continue
            if before_timestamp is not None and item.created_at > before_timestamp:
                continue

            overlap_score = 0
            if normalized_participants:
                promise_actors = {item.owner.strip().lower()}
                if item.counterparty:
                    promise_actors.add(item.counterparty.strip().lower())
                overlap_score = len(promise_actors & normalized_participants)

            scored.append((overlap_score, item.created_at, item.sequence_index, item))

        scored.sort(key=lambda row: (row[0], row[1], row[2]), reverse=True)
        return [row[3] for row in scored]

    def complete(
        self,
        promise_id: str,
        message_id: str,
        timestamp: datetime,
        source_span: str | None = None,
    ) -> RegisteredPromise:
        item = self._require_active(promise_id)
        item.status = "done"
        item.history.append(
            LifecycleRecord(
                message_id=message_id,
                timestamp=timestamp,
                event="done",
                status_after="done",
                due_iso=item.due,
                source_span=source_span,))
        return item

    def cancel(
        self,
        promise_id: str,
        message_id: str,
        timestamp: datetime,
        source_span: str | None = None,
    ) -> RegisteredPromise:
        item = self._require_active(promise_id)
        item.status = "cancelled"
        item.history.append(
            LifecycleRecord(
                message_id=message_id,
                timestamp=timestamp,
                event="cancelled",
                status_after="cancelled",
                due_iso=item.due,
                source_span=source_span,))
        return item

    def reschedule(
        self,
        promise_id: str,
        message_id: str,
        timestamp: datetime,
        new_due_iso: str,
        new_due_raw: str | None = None,
        source_span: str | None = None,
    ) -> RegisteredPromise:
        if not new_due_iso or not new_due_iso.strip():
            raise ValueError("Rescheduling requires a valid normalized deadline (new_due_iso).")
        item = self._require_active(promise_id)
        item.status = "rescheduled"
        item.due = new_due_iso
        if new_due_raw is not None:
            item.due_raw = new_due_raw

        item.history.append(
            LifecycleRecord(
                message_id=message_id,
                timestamp=timestamp,
                event="rescheduled",
                status_after="rescheduled",
                due_iso=item.due,
                source_span=source_span,))
        return item

    def reset(self) -> None:
        self._promises.clear()
        self._counter_by_message.clear()
        self._sequence_counter = 0

    def _require_active(self, promise_id: str) -> RegisteredPromise:
        item = self._promises.get(promise_id)
        if item is None:
            raise KeyError(f"Unknown promise_id '{promise_id}'.")
        if item.status in TERMINAL_STATUSES:
            raise ValueError(
                f"Promise '{promise_id}' is already terminal ('{item.status}').")
        return item