import json
from pathlib import Path
from ora.extract import ExtractionResult
from ora.schema import Message


def load_extraction_replay(
    replay_path: str | Path,
    messages: list[Message],
    expected_provider: str | None = None,
    expected_model: str | None = None,
    expected_prompt_version: str | None = None,
) -> dict[str, ExtractionResult]:
    path = Path(replay_path)
    if not path.exists():
        raise FileNotFoundError(f"Replay extraction file not found: {path}")

    raw_payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_payload, list):
        raise ValueError("Replay extraction JSON must be a top-level list of ExtractionResult objects.")

    expected_ids = {msg.id for msg in messages}
    if not expected_ids:
        raise ValueError("Cannot validate replay against an empty message list.")

    req_provider = expected_provider.strip().lower() if expected_provider else None
    req_model = expected_model.strip() if expected_model else None
    req_prompt = expected_prompt_version.strip().lower() if expected_prompt_version else None

    indexed: dict[str, ExtractionResult] = {}
    for idx, item in enumerate(raw_payload):
        res = ExtractionResult.model_validate(item)

        if res.message_id not in expected_ids:
            raise ValueError(
                f"Unexpected replay record for message_id '{res.message_id}' not present in target split."
            )

        if res.message_id in indexed:
            raise ValueError(f"Duplicate replay record for message_id '{res.message_id}' at index {idx}.")

        if not res.success:
            raise ValueError(
                f"Replay record for message_id '{res.message_id}' failed during original extraction: {res.error}"
            )

        if req_provider and res.provider.strip().lower() != req_provider:
            raise ValueError(
                f"Provider mismatch for '{res.message_id}': expected '{req_provider}', got '{res.provider}'."
            )

        if req_model and res.model.strip() != req_model:
            raise ValueError(
                f"Model mismatch for '{res.message_id}': expected '{req_model}', got '{res.model}'."
            )

        if req_prompt and res.prompt_version.strip().lower() != req_prompt:
            raise ValueError(
                f"Prompt version mismatch for '{res.message_id}': expected '{req_prompt}', got '{res.prompt_version}'."
            )

        for prom in res.promises:
            if prom.message_id != res.message_id:
                raise ValueError(
                    f"Extracted promise message_id '{prom.message_id}' does not match parent record '{res.message_id}'."
                )

        indexed[res.message_id] = res

    missing_ids = sorted(expected_ids - set(indexed.keys()))
    if missing_ids:
        raise ValueError(
            f"Replay file is missing {len(missing_ids)} required message_id(s): {missing_ids[:10]}"
        )

    return {mid: indexed[mid] for mid in expected_ids}