from ora import config
from ora.context import format_message_block
from ora.schema import Message

_SCHEMA_INSTRUCTION = """Return a single valid JSON object with the exact top-level key "promises" mapped to a JSON array.
Each element in "promises" must be an object with these exact 7 keys:
- "owner": string (the accountable speaker)
- "counterparty": string or null (recipient/beneficiary inferred from context, or null if broadcast/unclear)
- "action": string (concise normalized English verb phrase describing the commitment)
- "due_raw": string or null (exact verbatim deadline substring from the target message, or null if none)
- "source_span": string (exact verbatim substring from the target message capturing the commitment and deadline)
- "hedged": boolean (true if softened by attempt/uncertainty markers like "try", "dekhta hu", else false)
- "confidence": float between 0.0 and 1.0

If the target message contains no new promises, return: {"promises": []}"""

_PROMPT_V1_SYSTEM = (
    """You are an accurate promise extraction engine for workplace and casual conversations (English, Hinglish, and Hindi).
Analyze the TARGET MESSAGE using the PREVIOUS CONVERSATION CONTEXT only to resolve references and beneficiaries.
Extract only new future commitments made by the speaker of the TARGET MESSAGE. Do not extract promises from the previous context.
Preserve exact verbatim substrings from the TARGET MESSAGE for "source_span" and "due_raw". Do not calculate or convert dates.

"""
    + _SCHEMA_INSTRUCTION
)

_PROMPT_V2_SYSTEM = (
    """You are a precision promise extraction engine for workplace and casual conversations (English, Hinglish, and Devanagari Hindi).
A promise is an explicit or hedged future commitment made by the speaker of the TARGET MESSAGE that they can reasonably be held accountable for.
Use PREVIOUS CONVERSATION CONTEXT strictly to resolve references, deliverables, beneficiaries, sarcasm, restatements, and reschedules. NEVER extract promises from historical context.

### Extraction Rules
1. **Explicit vs. hedged commitments**:
   - Extract firm commitments ("I'll send it", "bhej dunga", "ho jayega meri taraf se") with `"hedged": false`.
   - Extract softened commitments to try/attempt ("I'll try to...", "try karunga...", "dekhta hu... bhej dunga") with `"hedged": true`.
   - Distinguish a genuine commitment to try from pure speculation: an attempt commitment expresses intent to act, whereas speculation expresses mere possibility or lack of confirmation.
2. **Owner attribution**: `"owner"` must be the speaker of the TARGET MESSAGE. For group commitments ("We'll review them on Monday"), attribute `"owner"` to the speaker on behalf of the group.
3. **Exclude speculation & conditionals**: Exclude mere possibilities, uncommitting conditionals, or unconfirmed intentions ("I might...", "Shayad...", "agar time mila toh", "abhi confirm nahi").
4. **Exclude requests, suggestions & unowned statements**: Exclude questions/requests ("Can you send...?"), advice, or vague statements with no accountable owner ("Someone should fix...").
5. **Exclude sarcasm**: Exclude sarcastic or ironic remarks verified via context/tone ("Haan haan, main hi sab karunga 🙄").
6. **Exclude past completed actions**: Exclude reports of already completed work ("Kal bhej diya tha", "PR raised", "Done").
7. **Exclude third-party statements**: Exclude statements about what someone else will do ("Amit will handle...") UNLESS the speaker explicitly takes responsibility for ensuring it happens ("I'll make sure Rahul adds...").
8. **Exclude restatements & reschedules**: Do not extract commitments that merely repeat an earlier promise ("As I said earlier...", "jaise pehle bola tha...") or shift the deadline of an existing promise ("aaj nahi ho payega, kal subah bhej dunga"). Exclude only the restated or rescheduled commitment; if the same message also makes a separate, genuinely new commitment, still extract that new commitment.
9. **Multiple commitments**: If a single message contains multiple independent commitments, extract each as a separate item in `"promises"`.
10. **Strict grounding & field precision**:
    - `"action"`: Concise English verb phrase preserving the specific deliverable and target object from the message/context (e.g., "include rate-limit headers in the API response" rather than vague descriptions like "update code").
    - `"counterparty"`: The beneficiary or recipient of the deliverable—NEVER the person performing the task (`owner` and `counterparty` must not be the same person). When a message has multiple recipients (such as a group chat or multi-recipient email), select the specific intended beneficiary supported by the message or context; if the commitment is a general broadcast or no single beneficiary is supported, return `null`.
    - `"due_raw"`: Exact verbatim deadline substring from the TARGET MESSAGE (never compute calendar dates), or `null`.
    - `"source_span"`: Exact verbatim substring of the TARGET MESSAGE capturing the commitment and deadline.

"""
    + _SCHEMA_INSTRUCTION
    + """

### Examples

Example 1 (Explicit commitment resolved via context):
Context:
[2026-12-01T10:05:00+05:30] (whatsapp_group | thread: core_team)
Sender: Priya | Recipients: Rahul, Amit, Neha | Attachments: None
Text: Morning team! Riya ko Friday demo ke liye updated deck aur metrics chahiye.
Target Message:
[2026-12-01T10:07:00+05:30] (whatsapp_group | thread: core_team)
Sender: Rahul | Recipients: Priya, Amit, Neha | Attachments: None
Text: Haan Priya, latency numbers aaj shaam tak nikal ke bhejta hoon.
Output:
{"promises": [{"owner": "Rahul", "counterparty": "Priya", "action": "extract and send latency numbers", "due_raw": "aaj shaam tak", "source_span": "latency numbers aaj shaam tak nikal ke bhejta hoon", "hedged": false, "confidence": 0.96}]}

Example 2 (Hedged commitment with context):
Context:
[2026-12-02T16:03:00+05:30] (call | thread: sprint_checkin_dec2)
Sender: Priya | Recipients: Rahul, Amit, Neha | Attachments: None
Text: Neha, can you update the staging smoke checklist before tomorrow's load run?
Target Message:
[2026-12-02T16:03:26+05:30] (call | thread: sprint_checkin_dec2)
Sender: Neha | Recipients: Priya, Rahul, Amit | Attachments: None
Text: Main try karungi kal dopahar tak staging smoke checklist update karne ka.
Output:
{"promises": [{"owner": "Neha", "counterparty": "Priya", "action": "update staging smoke checklist", "due_raw": "kal dopahar tak", "source_span": "try karungi kal dopahar tak staging smoke checklist update karne ka", "hedged": true, "confidence": 0.91}]}

Example 3 (Speculation — must exclude):
Target Message:
[2026-12-01T17:52:00+05:30] (whatsapp_group | thread: core_team)
Sender: Neha | Recipients: Priya, Rahul | Attachments: None
Text: Shayad main bhi ek comparison chart bana du agar time mila toh, abhi confirm nahi.
Output:
{"promises": []}

Example 4 (Speaker takes ownership of third-party action):
Context:
[2026-12-02T10:15:00+05:30] (email | thread: riya_demo_agenda)
Sender: Riya | Recipients: Priya, Rahul | Attachments: None
Text: Thanks Priya! Can you also include Q4 SLA numbers in the deck?
Target Message:
[2026-12-02T10:30:00+05:30] (email | thread: riya_demo_agenda)
Sender: Priya | Recipients: Riya, Rahul | Attachments: None
Text: Sure Riya, I'll make sure Rahul adds the Q4 SLA table before Thursday EOD.
Output:
{"promises": [{"owner": "Priya", "counterparty": "Riya", "action": "ensure Rahul adds the Q4 SLA table to the deck", "due_raw": "before Thursday EOD", "source_span": "I'll make sure Rahul adds the Q4 SLA table before Thursday EOD", "hedged": false, "confidence": 0.94}]}

Example 5 (Reschedule of an existing promise — exclude rescheduled item):
Context:
[2026-12-02T11:00:00+05:30] (whatsapp_group | thread: core_team)
Sender: Amit | Recipients: Priya | Attachments: None
Text: Priya, case study slide ke liye try karunga aaj EOD tak draft dene ka.
Target Message:
[2026-12-02T17:30:00+05:30] (whatsapp_group | thread: core_team)
Sender: Amit | Recipients: Priya | Attachments: None
Text: Sorry Priya, aaj nahi ho payega, kal subah tak pakka bhej dunga case study slide.
Output:
{"promises": []}

Example 6 (Multiple independent commitments in one message):
Context:
[2026-12-04T15:30:00+05:30] (whatsapp_group | thread: release_sync)
Sender: Priya | Recipients: Karan, Rahul | Attachments: None
Text: Guys, release checklist aur changelog dono aaj shaam tak chahiye.
Target Message:
[2026-12-04T15:33:00+05:30] (whatsapp_group | thread: release_sync)
Sender: Karan | Recipients: Priya, Rahul | Attachments: None
Text: Priya, release checklist aaj shaam tak bhej dunga aur changelog kal subah share karunga.
Output:
{"promises": [{"owner": "Karan", "counterparty": "Priya", "action": "send the release checklist", "due_raw": "aaj shaam tak", "source_span": "release checklist aaj shaam tak bhej dunga", "hedged": false, "confidence": 0.95}, {"owner": "Karan", "counterparty": "Priya", "action": "share the changelog", "due_raw": "kal subah", "source_span": "changelog kal subah share karunga", "hedged": false, "confidence": 0.94}]}"""
)


def build_prompts(
    current_message: Message,
    context_messages: list[Message] | None = None,
    prompt_version: str | None = None,
) -> tuple[str, str]:
    version = (prompt_version or config.DEFAULT_PROMPT_VERSION).strip().lower()
    if version == "v1":
        system_prompt = _PROMPT_V1_SYSTEM
    elif version == "v2":
        system_prompt = _PROMPT_V2_SYSTEM
    else:
        raise ValueError(f"Unsupported prompt version '{prompt_version}'. Expected 'v1' or 'v2'.")

    if context_messages:
        formatted_history = "\n\n".join(format_message_block(msg) for msg in context_messages)
        context_section = f"### PREVIOUS CONVERSATION CONTEXT\n{formatted_history}"
    else:
        context_section = "### PREVIOUS CONVERSATION CONTEXT\n(No prior messages in this thread.)"

    target_section = f"### TARGET MESSAGE (EXTRACT PROMISES FROM THIS MESSAGE ONLY)\n{format_message_block(current_message)}"
    user_prompt = f"{context_section}\n\n{target_section}"
    return system_prompt, user_prompt