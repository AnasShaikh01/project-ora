from collections import defaultdict
from pydantic import BaseModel, Field
from ora import config
from ora.close import ClosingResult, _apply_event_to_registry, detect_closing_events
from ora.context import ConversationHistory
from ora.extract import ExtractionResult, extract_promises_from_message
from ora.registry import PromiseRegistry
from ora.schema import (
    Message,
    NormalizedClosingEvent,
    NormalizedPromise,
    RegisteredPromise,
)


def _is_quota_exhausted_error(error_msg: str | None) -> bool:
    if not error_msg:
        return False
    lowered = error_msg.lower()
    return (
        "tokens per day" in lowered
        or "tpd" in lowered
        or "daily token limit" in lowered
        or "quota exceeded" in lowered
        or "quota_exhausted" in lowered
    )


class MessagePipelineResult(BaseModel):
    message_id: str
    scenario_id: str
    extraction_replayed: bool = False
    closing: ClosingResult
    extraction: ExtractionResult
    newly_registered: list[RegisteredPromise] = Field(default_factory=list)


class ScenarioPipelineResult(BaseModel):
    scenario_id: str
    completed: bool = True
    halted_message_id: str | None = None
    halted_reason: str | None = None
    message_results: list[MessagePipelineResult] = Field(default_factory=list)
    raw_extracted_promises: list[NormalizedPromise] = Field(default_factory=list)
    registered_promises: list[NormalizedPromise] = Field(default_factory=list)
    closing_events: list[NormalizedClosingEvent] = Field(default_factory=list)
    final_registry: list[RegisteredPromise] = Field(default_factory=list)


class PipelineRunResult(BaseModel):
    provider: str
    model: str
    prompt_version: str
    extraction_mode: str = "live"
    completed: bool = True
    halted_scenario_id: str | None = None
    halted_message_id: str | None = None
    halted_reason: str | None = None
    scenarios: list[ScenarioPipelineResult] = Field(default_factory=list)
    all_raw_extracted_promises: list[NormalizedPromise] = Field(default_factory=list)
    all_registered_promises: list[NormalizedPromise] = Field(default_factory=list)
    all_closing_events: list[NormalizedClosingEvent] = Field(default_factory=list)
    all_final_promises: list[RegisteredPromise] = Field(default_factory=list)


def _is_reschedule_duplicate(
    promise: NormalizedPromise,
    rescheduled_items: list[tuple[RegisteredPromise, NormalizedClosingEvent]],
) -> bool:
    if not rescheduled_items:
        return False

    p_owner = promise.owner.strip().lower()
    p_cp = (promise.counterparty or "").strip().lower()
    p_tokens = set(promise.action.strip().lower().split())
    if not p_tokens:
        return False

    for reg, ev in rescheduled_items:
        if reg.owner.strip().lower() != p_owner:
            continue

        r_cp = (reg.counterparty or "").strip().lower()
        if p_cp and r_cp and p_cp != r_cp:
            continue

        r_tokens = set(reg.action.strip().lower().split())
        if not r_tokens:
            continue
        action_overlap = len(p_tokens & r_tokens) / max(1, min(len(p_tokens), len(r_tokens)))

        deadline_matches = (
            (promise.due is not None and ev.new_due_iso is not None and promise.due == ev.new_due_iso)
            or (
                promise.due_raw is not None
                and ev.new_due_raw is not None
                and promise.due_raw.strip().lower() == ev.new_due_raw.strip().lower()
            )
        )
        span_overlaps = (
            promise.source_span in ev.source_span
            or ev.source_span in promise.source_span
        )

        if action_overlap >= 0.75 and (deadline_matches or span_overlaps):
            return True

    return False


def run_scenario_pipeline(
    scenario_id: str,
    messages: list[Message],
    provider: str | None = None,
    model: str | None = None,
    prompt_version: str | None = None,
    window_size: int | None = None,
    use_cache: bool | None = None,
    registry: PromiseRegistry | None = None,
    replay_results: dict[str, ExtractionResult] | None = None,
) -> ScenarioPipelineResult:
    active_registry = registry if registry is not None else PromiseRegistry()
    active_registry.reset()

    history = ConversationHistory(window_size=window_size)
    indexed_messages = [
        (idx, msg)
        for idx, msg in enumerate(messages)
        if msg.scenario_id == scenario_id
    ]
    indexed_messages.sort(key=lambda pair: (pair[1].timestamp, pair[0]))

    msg_results: list[MessagePipelineResult] = []
    scenario_raw_extracted: list[NormalizedPromise] = []
    scenario_registered_extracted: list[NormalizedPromise] = []
    scenario_events: list[NormalizedClosingEvent] = []
    halted_message_id: str | None = None
    halted_reason: str | None = None

    for _, msg in indexed_messages:
        ctx = history.get_context(msg)

        closing_res = detect_closing_events(
            message=msg,
            registry=active_registry,
            context_messages=ctx,
            provider=provider,
            model=model,
            use_cache=use_cache,
            apply_updates=False,
        )

        if not closing_res.success and _is_quota_exhausted_error(closing_res.error):
            halted_message_id = msg.id
            halted_reason = f"Quota exhausted during closing on message '{msg.id}': {closing_res.error}"
            break

        is_replayed = False
        if replay_results is not None:
            if msg.id not in replay_results:
                raise KeyError(f"Missing replay extraction record for message '{msg.id}'.")
            extraction_res = replay_results[msg.id].model_copy(deep=True)
            is_replayed = True
        else:
            extraction_res = extract_promises_from_message(
                message=msg,
                context_messages=ctx,
                provider=provider,
                model=model,
                prompt_version=prompt_version,
                use_cache=use_cache,
            )
            if not extraction_res.success and _is_quota_exhausted_error(extraction_res.error):
                halted_message_id = msg.id
                halted_reason = f"Quota exhausted during extraction on message '{msg.id}': {extraction_res.error}"
                break

        rescheduled_items: list[tuple[RegisteredPromise, NormalizedClosingEvent]] = []
        for ev in closing_res.events:
            _apply_event_to_registry(ev, msg, active_registry)
            if ev.event == "rescheduled":
                target = active_registry.get(ev.promise_id)
                if target is not None:
                    rescheduled_items.append((target, ev))
        scenario_events.extend(closing_res.events)

        newly_registered_snapshots: list[RegisteredPromise] = []
        for prom in extraction_res.promises:
            scenario_raw_extracted.append(prom)
            if _is_reschedule_duplicate(prom, rescheduled_items):
                extraction_res.warnings.append(
                    f"Suppressed duplicate registration '{prom.action}' already handled as reschedule."
                )
                continue
            scenario_registered_extracted.append(prom)
            reg_item = active_registry.register(promise=prom, message=msg)
            newly_registered_snapshots.append(reg_item.model_copy(deep=True))

        history.record(msg)

        msg_results.append(
            MessagePipelineResult(
                message_id=msg.id,
                scenario_id=scenario_id,
                extraction_replayed=is_replayed,
                closing=closing_res,
                extraction=extraction_res,
                newly_registered=newly_registered_snapshots,
            )
        )

    final_snapshots = [
        p.model_copy(deep=True) for p in active_registry.all_promises()
    ]
    return ScenarioPipelineResult(
        scenario_id=scenario_id,
        completed=halted_reason is None,
        halted_message_id=halted_message_id,
        halted_reason=halted_reason,
        message_results=msg_results,
        raw_extracted_promises=scenario_raw_extracted,
        registered_promises=scenario_registered_extracted,
        closing_events=scenario_events,
        final_registry=final_snapshots,
    )


def run_end_to_end_pipeline(
    messages: list[Message],
    provider: str | None = None,
    model: str | None = None,
    prompt_version: str | None = None,
    window_size: int | None = None,
    use_cache: bool | None = None,
    replay_results: dict[str, ExtractionResult] | None = None,
) -> PipelineRunResult:
    selected_provider = (provider or config.DEFAULT_PROVIDER).strip().lower()
    selected_model = model or config.get_default_model(selected_provider)
    selected_prompt = (prompt_version or config.DEFAULT_PROMPT_VERSION).strip().lower()

    grouped: dict[str, list[Message]] = defaultdict(list)
    for msg in messages:
        grouped[msg.scenario_id].append(msg)

    registry = PromiseRegistry()
    scenario_results: list[ScenarioPipelineResult] = []
    all_raw_extracted: list[NormalizedPromise] = []
    all_registered: list[NormalizedPromise] = []
    all_events: list[NormalizedClosingEvent] = []
    all_final: list[RegisteredPromise] = []

    halted_scenario_id: str | None = None
    halted_message_id: str | None = None
    halted_reason: str | None = None

    for scenario_id in sorted(grouped.keys()):
        scen_res = run_scenario_pipeline(
            scenario_id=scenario_id,
            messages=grouped[scenario_id],
            provider=selected_provider,
            model=selected_model,
            prompt_version=selected_prompt,
            window_size=window_size,
            use_cache=use_cache,
            registry=registry,
            replay_results=replay_results,
        )
        scenario_results.append(scen_res)
        all_raw_extracted.extend(scen_res.raw_extracted_promises)
        all_registered.extend(scen_res.registered_promises)
        all_events.extend(scen_res.closing_events)
        all_final.extend(scen_res.final_registry)

        if not scen_res.completed:
            halted_scenario_id = scenario_id
            halted_message_id = scen_res.halted_message_id
            halted_reason = scen_res.halted_reason
            break

    return PipelineRunResult(
        provider=selected_provider,
        model=selected_model,
        prompt_version=selected_prompt,
        extraction_mode="replay" if replay_results is not None else "live",
        completed=halted_reason is None,
        halted_scenario_id=halted_scenario_id,
        halted_message_id=halted_message_id,
        halted_reason=halted_reason,
        scenarios=scenario_results,
        all_raw_extracted_promises=all_raw_extracted,
        all_registered_promises=all_registered,
        all_closing_events=all_events,
        all_final_promises=all_final,
    )