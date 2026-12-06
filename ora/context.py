import json
from collections import defaultdict, deque
from pathlib import Path
from ora import config
from ora.schema import Message

def load_split_messages(
    split: str = "dev",
    messages_path: Path | None = None,
    splits_path: Path | None = None,
) -> list[Message]:
    normalized_split = split.strip().lower()
    if normalized_split not in {"dev", "test"}:
        raise ValueError(f"Unsupported split '{split}'. Expected 'dev' or 'test'.")

    msg_file = messages_path or config.MESSAGES_PATH
    split_file = splits_path or config.SPLITS_PATH

    splits_data = json.loads(split_file.read_text(encoding="utf-8"))
    split_entry = splits_data.get(normalized_split)
    if not isinstance(split_entry, dict) or "scenario_ids" not in split_entry:
        raise ValueError(f"Invalid split structure in {split_file} for '{normalized_split}'.")

    allowed_scenarios = set(split_entry["scenario_ids"])

    raw_messages = json.loads(msg_file.read_text(encoding="utf-8"))
    filtered = [ Message.model_validate(item)
        for item in raw_messages
        if item.get("scenario_id") in allowed_scenarios]
    filtered.sort(key=lambda m: m.timestamp)
    return filtered

def format_message_block(message: Message) -> str:
    recipients_str = ", ".join(message.recipients) if message.recipients else "None"
    attachments_str = ", ".join(message.attachments) if message.attachments else "None"
    return (
        f"[{message.timestamp.isoformat()}] ({message.source} | thread: {message.thread})\n"
        f"Sender: {message.sender} | Recipients: {recipients_str} | Attachments: {attachments_str}\n"
        f"Text: {message.text}")

class ConversationHistory:
    def __init__(self, window_size: int | None = None) -> None:
        self.window_size = config.CONTEXT_WINDOW if window_size is None else window_size
        self._threads: dict[tuple[str, str, str], deque[Message]] = defaultdict(
            lambda: deque(maxlen=self.window_size))
    def get_context(self, message: Message) -> list[Message]:
        key = (message.scenario_id, message.source, message.thread)
        return list(self._threads[key])
    def record(self, message: Message) -> None:
        key = (message.scenario_id, message.source, message.thread)
        self._threads[key].append(message)
    def reset(self) -> None:
        self._threads.clear()

def build_context_for_message(
    target_message_id: str,
    split: str = "dev",
    window_size: int | None = None,
    messages_path: Path | None = None,
    splits_path: Path | None = None,
) -> tuple[Message, list[Message]]:
    messages = load_split_messages(split=split, messages_path=messages_path, splits_path=splits_path,)
    history = ConversationHistory(window_size=window_size)
    for msg in messages:
        if msg.id == target_message_id:
            return msg, history.get_context(msg)
        history.record(msg)

    raise KeyError(f"Message ID '{target_message_id}' not found in '{split}' split.")