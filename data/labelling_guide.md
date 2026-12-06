# Project Ora — Promise Extraction & Lifecycle Labelling Guide

## 1. Core Definition
A **promise** is an explicit or hedged commitment made by a speaker to perform a future action that they can reasonably be held accountable for.

### Inclusion & Exclusion Rules
| Pattern / Example | Promise? | Policy |
| :--- | :--- | :--- |
| `"I'll send the report tomorrow"` | **Yes** | Explicit future commitment (`hedged: false`). |
| `"Bhai bhej dunga"` | **Yes** | Explicit future commitment with no deadline (`due_raw: null`). |
| `"I'll try to send it"` / `"Dekhta hu"` | **Yes** | Hedged commitment to attempt (`hedged: true`). |
| `"I might send it"` / `"Shayad bhej du"` | **No** | Speculation/possibility, not a commitment. |
| `"Someone should fix the build"` | **No** | No accountable owner. |
| `"We'll deploy tonight"` / `"We will review them on Monday"` | **Yes** | Speaker is the accountable owner on behalf of the group. |
| `"Rahul will send the deck"` | **No** | Third-party statement unless speaker takes responsibility. |
| `"I'll make sure Rahul sends the deck"` | **Yes** | Speaker takes ownership of ensuring completion. |
| `"Can you send the logs?"` | **No** | Request/question, not a commitment. |
| `"Haan haan, main hi sab karunga 🙄"` | **No** | Sarcasm (verified via conversational context). |
| `"Kal bhej diya tha"` | **No** | Past-tense statement / potential completion event. |
| `"As I said earlier, I'll send it"` / `"Jaise pehle bola..."` | **No** | Restated promise — maps to the existing promise ID, never creates a duplicate. |
| `"Aaj nahi ho payega, kal subah bhej dunga"` | **No (Event)** | Reschedule of an existing open promise — logged in `gold_events.json` (`event: "rescheduled"`), not a new promise. |

## 2. Annotation Schema
- **`owner`**: Speaker accountable for execution.
- **`counterparty`**: Recipient/beneficiary inferred from thread context (`null` if broadcast/unclear).
- **`action`**: Normalized English verb phrase describing the deliverable.
- **`due_raw`**: Exact deadline substring from `text` (`null` if unspecified).
- **`due_iso`**: Normalized ISO-8601 timestamp in IST (`+05:30`), or `null`.
- **`source_span`**: Exact verbatim substring from `text` capturing the commitment and deadline.
- **`hedged`**: `true` if softened by attempt/uncertainty markers (`try`, `dekhta hu`, `karta hu try`), else `false`.

## 3. Temporal Normalization Conventions (`Asia/Kolkata`, `+05:30`)
All relative expressions (Romanized Hinglish, English, and Devanagari) anchor to the parent message's `timestamp`:
- **`aaj` / `आज` / `today`**: Same calendar date.
- **`kal` / `कल` (future verb)**: Message date + 1 day.
- **`kal` / `कल` (past verb)**: Message date − 1 day (never a new promise).
- **`parso` / `परसों` (future verb)**: Message date + 2 days.
- **`subah` / `सुबह` / `morning`**: `09:00:00+05:30`
- **`dopahar` / `दोपहर` / `afternoon`**: `14:00:00+05:30`
- **`shaam` / `शाम` / `evening` / `EOD` / `COB`**: `18:00:00+05:30`
- **`aaj raat` / `रात` / `tonight`**: `21:00:00+05:30`
- **`in N minutes / N min mein / N मिनट में`**: Exact `timestamp + timedelta(minutes=N)`.
- **`in N hours / N ghante mein / N घंटे में`**: Exact `timestamp + timedelta(hours=N)`.
- **Weekdays (`Monday` / `सोमवार`, `Friday` / `शुक्रवार`, etc.)**:
  - Bare weekday (e.g., `"Monday"`, `"सोमवार को"`): Next upcoming occurrence of that weekday strictly after the message date (if the message is sent on Monday, it resolves to next Monday, +7 days).
  - `"next <weekday>"`: That weekday in the following calendar week (Monday-indexed).
- **Date-only expressions (e.g., `"kal tak"`, `"कल सुबह तक"` / `"Monday ko"`)**: Default to `18:00:00+05:30` unless paired with a time-of-day modifier (`subah`/`सुबह`, `dopahar`/`दोपहर`, `raat`/`रात`).
- **Ambiguous / no deadline**: `null` (never guess).

## 4. Lifecycle Events & Closing Pipeline Policies (`gold_events.json`)
Original promises are never deleted. Subsequent messages trigger state transitions:
- **`done`**: First canonical evidence of completion (explicit confirmation, `"sent"`, `"ho gaya"`, or matching file attachment). Saying `"I will email in 10 minutes"` is a status update, **not** completion evidence.
- **Already-closed promises**: Once a promise reaches `done` or `cancelled`, it is removed from the active candidate pool. Subsequent confirmation echoes or thank-you messages for already-closed promises must be ignored (`event: "none"`) rather than emitting duplicate events.
- **`cancelled`**: Explicit withdrawal or cancellation (`"cancel that"`, `"ab zarurat nahi"`).
- **`rescheduled`**: Explicit deadline shift (`"kal nahi, Monday ko bhejunga"`), accompanied by `new_due_iso`.
  - **Lifecycle state**: Rescheduled promises remain **open (`pending`)** with the updated deadline until subsequently completed (`done`), cancelled (`cancelled`), or left open at the end of the conversation (`rescheduled`).
  - **Evaluation policy**: Extraction precision is scored strictly against `gold_promises.json` with no blanket message exemptions; reschedule-induced false positives are tracked explicitly as an error category in error analysis.