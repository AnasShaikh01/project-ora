# Project Ora: Finding and Closing Promises

AI & Research Intern Assessment | Anas Shaikh

## 1. Overview

Ora is a "second brain" that remembers what people promise in chats, emails and calls, and notices when those promises are kept. This repo is the AI pipeline behind that idea:

1. Extract commitments from messy Hinglish/English conversations.
2. Resolve relative deadlines ("kal", "EOD", "in 2 hours") into real timestamps.
3. Track each promise's lifecycle (pending, done, cancelled, rescheduled), including across sources.
4. Compare a hosted LLM against a small local CPU model on accuracy, latency and cost.

**Scope:** text only (calls are already-transcribed). No audio, app integrations or frontend.

**Quick run (no API key, no Ollama needed):**

```
pip install -r requirements.txt
python -m scripts.run_eval
```

## 2. Stack and Design Decisions

| Tech | Purpose |
|---|---|
| Python 3.11+ | Pipeline and evaluation |
| Groq, `openai/gpt-oss-20b` | Hosted LLM |
| Ollama, `qwen2.5:1.5b` | Local CPU LLM (`num_gpu=0`, 8192 ctx) |
| Pydantic | Schema validation |
| HTTPX | Ollama API |
| Dateparser, datetime, ZoneInfo | Deadline normalization (own rules first, dateparser fallback) |
| JSON | Dataset, predictions, cache |
| Rich, Pytest, python-dotenv | Tables, tests, env config |

**Why this stack:** a 2-day deadline favoured dataset quality and measurement over infrastructure. JSON instead of a database (small, sequential, inspectable); no orchestration frameworks or vector DB (not needed); CLI-only for reproducible experiments; free-tier Groq and Ollama so no paid usage.

**Build order:** setup, dataset and labelling guide, extraction with Groq V1, error review and prompt V2, Ollama integration on the same pipeline, caching and tests, closing and lifecycle, end-to-end evaluation, one-command offline eval. Building hosted first, then adding the local model on the same code, helped separate prompt errors from model limits and pipeline bugs.

## 3. Dataset

Fictional conversations (no real private data), generated reproducibly by `scripts/build_dataset.py`. Nine scenarios: client presentation, backend, UI design, QA, client meeting, deployment, personal commitments, deadline changes, dev call.

| Source | Messages | | Annotation | Count |
|---|---:|---|---|---:|
| WhatsApp group | 75 | | Gold promises | 54 (7 hedged) |
| WhatsApp 1:1 | 50 | | Messages with no new promise | 165 (75.7%) |
| Email | 31 | | Lifecycle events | 36 (30 done, 3 cancelled, 3 rescheduled) |
| Call transcript | 62 | | Cross-source completions | 15 |
| **Total** | **218** | | Cross-app completions | 13 |

Cross-source includes WhatsApp group to 1:1. Cross-app means a different app or channel (for example promised on WhatsApp, closed by email).

**Calls:** sprint check-in (5.33 min, 12 turns) and client sync (9.75 min, 50 turns).

**Split (by scenario, not by message, to avoid leakage):**

| Split | Scenarios | Messages | Gold promises | Gold events |
|---|---:|---:|---:|---:|
| Dev | 3 | 64 | 16 | 12 |
| Test | 6 | 154 | 38 | 24 |

Dev was used for prompt refinement and model selection. Test was held out for final evaluation. The validator (`scripts/validate_dataset.py`) checks IDs, timestamps, sources, exact spans, deadline consistency, event chronology and split integrity, and passes with zero errors.

**Files:** `messages.json`, `gold_promises.json` (owner, counterparty, action, `due_raw`, `due_iso`, exact span, hedged, final status), `gold_events.json` (done/cancelled/rescheduled with evidence message and new deadline), `split.json`, `labelling_guide.md`. Gold labels are never shown to the model.

## 4. Labelling Rules (full guide: `data/labelling_guide.md`)

A promise is an explicit or hedged commitment by a speaker to a future action they can be held to.

| Example | Decision |
|---|---|
| "I'll send the report tomorrow" / "Bhai bhej dunga" | Promise (second has no deadline) |
| "I'll try to send it" / "Dekhta hu" | Promise, `hedged=true` |
| "I might send it" | Not a promise (speculation) |
| "Someone should fix the build" | Not a promise (no owner) |
| "Rahul will send the deck" | Not a promise (third party) |
| "I'll make sure Rahul sends it" | Promise (speaker takes responsibility) |
| "Can you send the logs?" | Not a promise (request) |
| "Haan haan, main hi sab karunga 🙄" | Not a promise (sarcasm) |
| "Kal bhej diya tha" | Not a promise (past tense, possible completion) |
| "Aaj nahi ho payega, kal bhejunga" | Reschedule event, not a new promise |

Restatements, cancellations and reschedules never create duplicate promises.

**Time conventions (Asia/Kolkata):** aaj = same day; kal (future) = +1 day; parso = +2 days; subah 09:00; dopahar 14:00; shaam/EOD 18:00; aaj raat/tonight 21:00; "in N min/hours" = timestamp + N; next Monday = Monday of the following week; date-only defaults to 18:00; ambiguous = `null`. These are documented dataset conventions, not universal truths.

## 5. Extraction Pipeline

Messages are processed chronologically with up to 6 preceding messages from the same thread as context. Output per promise: `owner, counterparty, action, due, source_span, confidence` (plus `message_id`, `due_raw`, `hedged`).

**Steps:** build prompt, call LLM, parse and validate JSON, verify grounding, null out unsupported counterparties, normalize deadlines, deduplicate.

**Deterministic grounding (valid JSON is not proof of a correct prediction):** owner must equal the sender; `source_span` must appear verbatim in the message; `due_raw` must be inside the span. Malformed output gets a limited schema-correction retry. Rejected predictions are logged for error analysis.

**Deadline handling:** the LLM extracts only the raw phrase (for example "kal subah tak"); a separate temporal module (English, Romanized Hinglish, some Devanagari) converts it to ISO-8601 from the message timestamp. This keeps date arithmetic out of the LLM and lets `due` be scored separately.

**Prompts:** V1 = basic definition and schema. V2 = explicit rules and few-shot examples drawn from dev errors (hedges vs speculation, requests, unowned suggestions, third-party commitments, sarcasm, completed actions, restatements and reschedules, counterparty, full actions, exact grounding). V2 was tuned on dev, so its dev scores are not a generalization measure.

## 6. Closing and Lifecycle Pipeline

- **Registry:** in-memory, deterministic unique IDs, stores origin message/scenario/source, owner, counterparty, action, **original** and **current** deadline, span, status and history. Statuses: pending, done, cancelled, rescheduled (a rescheduled promise stays open).
- **Order per message:** detect closing events first, then extract and register new promises. This stops a promise from being closed by the very message that creates it.
- **Candidates:** active promises in the current scenario, ranked by participant overlap and recency (overlap is a ranking signal, not a filter, since someone else may supply the evidence). No candidates means the closing LLM call is skipped.
- **Closing prompt** (separate from extraction): gets the message, context, candidates, and examples of cross-app and attachment evidence. Returns `promise_id, event, source_span, new_due_raw, confidence`.
- **Evidence validation:** promise must be an active candidate; evidence span must be in the message (or match an attachment filename); done/cancelled must not carry a new deadline; reschedule needs a parseable deadline; no duplicate events; some future-intention phrases are rejected as completion evidence.
- **Cross-app closing:** promises are stored independent of thread, so a WhatsApp promise can be closed by an email or call within a scenario.
- **Reschedule dedup:** a reschedule message often looks like a new promise, so new extractions matching a just-rescheduled promise (owner, counterparty, action overlap, deadline/span) are suppressed from the registry. Raw extractions are kept separately so this dedup does not inflate extraction scores.
- **Scenario isolation:** the registry resets between scenarios. Limitation: the 6 annotated S05 to S06 events (call promise, later email) cannot be linked. They stay in the held-out ground truth and count against recall. Cross-scenario state is a proposed fix, not implemented.

## 7. Evaluation Methodology

**Extraction:** one-to-one matching of predictions to gold.
- *Lenient:* same message, correct owner, span token-IoU >= 0.5.
- *Strict:* lenient + correct counterparty + equivalent action (verb/token-overlap heuristic) + correct normalized deadline.
- Also: per-field accuracy over lenient matches, latency, tokens, cost.

**Closing:** gold promises are first aligned to predicted promises with the extraction criteria. An event is correct if linked to the right promise, on the annotated evidence message, with the right type. Duplicates and events on unmatched promises are false positives; missed events (including those whose promise was never extracted) are false negatives. Reported: precision/recall/F1, per-event metrics, cross-app completion F1, promise-linking accuracy, reschedule-deadline accuracy, final status accuracy.

**Caveats:** linking and reschedule accuracy are conditional metrics (read with recall). Final status accuracy does not penalize extra false predictions or wrong evidence messages. Rescheduling accuracy is N/A when no reschedule is matched.

**Performance and cost:** median latency per message, latency excluding rate-limit waits, total time, input/output tokens, estimated cost per 1K messages (tokens x configured Groq price; local = $0 excluding electricity and hardware), actual spend ($0 throughout). Dev end-to-end latency is *reconstructed* from recorded extraction and closing measurements, not one live run.

**Incomplete runs:** coverage and metadata are validated before aggregates are published. Incomplete runs are kept for inspection but their full-split metrics show N/A.

## 8. Results

### 8.1 Development extraction (64 messages, 16 gold promises)

| Model | Prompt | TP | FP | FN | Precision | Recall | Lenient F1 | Strict F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-OSS-20B | V1 | 16 | 11 | 0 | 59.26% | 100% | 74.42% | 32.56% |
| GPT-OSS-20B | V2 | 16 | 3 | 0 | 84.21% | 100% | 91.43% | 62.86% |
| Qwen2.5-1.5B | V1 | 15 | 41 | 1 | 26.79% | 93.75% | 41.67% | 0% |
| Qwen2.5-1.5B | V2 | 12 | 27 | 4 | 30.77% | 75% | 43.64% | 32.73% |

Field accuracy (lenient matches): Counterparty / Action / Deadline / Hedged: Groq V1 56.25 / 81.25 / 100 / 100; Groq V2 81.25 / 87.50 / 100 / 100; Ollama V1 26.67 / 6.67 / 33.33 / 80; Ollama V2 100 / 83.33 / 91.67 / 91.67. Owner was 100% everywhere (partly because owner match is required).

| Model / Prompt | Median latency | Excl. rate-limit waits | Total time | API cost / 1K msgs |
|---|---:|---:|---:|---:|
| Groq V1 | 4.52s | 1.01s | 306.54s | $0.197 |
| Groq V2 | 6.31s | 1.16s | 626.01s | $0.394 |
| Ollama V1 | 5.64s | 5.64s | 377.13s | $0 |
| Ollama V2 | 6.78s | 6.78s | 469.55s | $0 |

**Findings:** V2 raised Groq lenient F1 from 74.42% to 91.43% and cut false positives from 11 to 3 with no recall loss. Local strict F1 rose from 0% to 32.73% but recall fell from 93.75% to 75%. Finding a promise is easier than getting every field right (lenient vs strict gap). Groq V2 used about 3x the tokens and 2x the cost of V1. About 87% of Groq V2's dev time was rate-limit waiting; Ollama V2 finished the dev run sooner despite higher per-message latency. **Selected: Groq V2 (primary) and Ollama V2 (local).**

### 8.2 Development end-to-end closing (V2, 64 messages, 12 gold events)

| Metric | GPT-OSS-20B | Qwen2.5-1.5B |
|---|---:|---:|
| Aligned gold promises | 16/16 | 12/16 |
| TP / FP / FN | 9 / 4 / 3 | 1 / 36 / 11 |
| Closing precision / recall / F1 | 69.23% / 75.00% / 72.00% | 2.70% / 8.33% / 4.08% |
| Cross-app completion F1 | 66.67% | 18.18% |
| Promise linking accuracy | 100% (9/9) | 20% (1/5) |
| Reschedule deadline accuracy | 100% (1/1) | N/A |
| Final status accuracy | 100% (16/16) | 31.25% (5/16) |
| Reconstructed median E2E latency | 20.672s | 12.149s |
| Est. cost / 1K msgs (actual spend) | $0.674 ($0) | $0 ($0) |

Groq's final status accuracy is 100% while closing F1 is 72%: reaching the right end state does not mean every event had correct evidence.

### 8.3 Held-out test (154 messages, 38 gold promises, 24 gold events)

| Metric | GPT-OSS-20B | Qwen2.5-1.5B |
|---|---:|---:|
| Status | **Incomplete** | Complete |
| Message coverage | 14/154 | 154/154 |
| Extraction precision / recall (lenient) | N/A | 25.84% / 60.53% |
| Extraction lenient / strict F1 | N/A | 36.22% / 15.75% |
| Closing precision / recall / F1 | N/A | 2.27% / 8.33% / 3.57% |
| Cross-app completion F1 | N/A | 0% |
| Promise linking accuracy | N/A | 10% |
| Final status accuracy | N/A | 34.21% |
| Median E2E latency | N/A | 13.169s |
| Est. cost / 1K msgs | N/A | $0 |
| Actual spend | $0 (partial) | $0 |

The local run produced 89 promises and 88 lifecycle events against 38 and 24 gold, with only 2 events correct.

**Hosted held-out status:** Groq's free tier allows 200,000 tokens/day for this model, and each message costs roughly 3.8k tokens (about 2.4k-token extraction prompt plus closing calls), so the test split needs about 3x the daily quota. Repeated resumable runs raised coverage from 5 to 14 of 154 messages without discarding earlier inference. To keep the model, prompt and configuration identical to the dev setup, I did not switch models, change prompts or use paid tiers.

## 9. Error Analysis and Corrections

### 9.1 Extraction errors

| Category | Examples | Next step |
|---|---|---|
| False promise (requests, suggestions, completed actions) | "kal 9 baje tak de dena" (request); "Staging deployed." (completed); "Can someone investigate the Redis key TTL settings..." (unowned request) | Stronger negative examples; two-stage extract-then-verify |
| Wrong/missing counterparty | `call_dev_04` (Priya missed), `call_dev_07`, `wa_g_019` | Better recipient/beneficiary resolution |
| Incomplete action | `wa_1_015` ("ping" without DB migration context), `wa_g_014` ("raise a PR" without the auth token refresh endpoint) | Keep full deliverable and context in action |
| Source grounding failure (local model alters text) | `wa_g_004`, `wa_g_019`, `call_dev_04` | Better verbatim span instructions |
| Restatement/reschedule read as new promise | Reschedule messages that sound like fresh commitments | Use existing promise state during lifecycle processing |

The local model was especially prone to treating requests and ordinary statements as commitments. I kept strict grounding even though it lowers recall: accepting text that is not in the message would make extracted promises untrustworthy.

### 9.2 Closing and lifecycle errors

| Category | Behaviour | Next step |
|---|---|---|
| False promise extraction | Requests and statements registered as commitments | Stronger negatives and classification |
| Premature completion | Future commitments read as done | Better tense and completion-evidence checks |
| Incorrect cancellation | Unrelated statements read as withdrawal | Require stronger cancellation evidence |
| Wrong promise link | Valid evidence tied to the wrong promise | Better candidate ranking, semantic matching |
| Error propagation | Missed promises cannot be retrieved as candidates; false promises create false closing chances | Fix extraction before closing |
| Overconfidence | Wrong predictions often get high confidence | Calibration, human review |

Real examples:

| Message | Error |
|---|---|
| `wa_g_016` (Groq) | Acknowledgement containing a future commitment taken as completion |
| `wa_1_012` (Groq) | "Okay got it." taken as completion |
| `call_dev_07` (Groq) | New commitment tied to an earlier, wrongly extracted promise |
| `wa_g_026` (Ollama) | Unowned suggestion ("We should really standardize...") taken as cancellation |
| `wa_g_040` (Ollama) | Future commitment ("kal subah regression suite run kar lungi") taken as completion |
| `wa_1_020` (Ollama) | Hedged future commitment ("I'll try to export the Lottie JSON tonight") taken as completion of an earlier promise |

Exact grounding is necessary but not sufficient: a prediction can quote real text and still assign the wrong meaning.

### 9.3 Pipeline and evaluation bugs found and fixed

| Issue | Problem | Fix |
|---|---|---|
| Promise ID alignment | First unified eval aligned events using extraction records without registry IDs, giving wrong alignment and misleading closing scores | Evaluator now uses final registry records (IDs plus original fields) |
| Original vs updated deadline | Scoring extraction against a rescheduled deadline would penalize a correct extraction | Registry keeps `original_due`; extraction uses original, reschedule scoring uses current |
| Reschedule metric showed N/A | Consolidated report read the wrong summary field | Use matched reschedule count and computed deadline accuracy; restored 100% (1/1) for hosted dev |
| Incomplete run could not be evaluated | Missing predictions failed coverage validation | Kept validation; added explicit incomplete-run handling that reports reason and coverage, excludes aggregates, and continues with other experiments |
| Reschedule duplicates | Reschedule text re-extracted as a new promise | Suppress matches from registry only; keep raw extractions so scores are not inflated |
| Mid-message interruption | Quota stop could leave partial lifecycle changes | Lifecycle updates applied only after all inference for a message succeeds |

### 9.4 Inference constraints

Hosted runs hit short-term rate limits (bounded retries and provider-specified waits) and the daily token quota (graceful stop and resume, see section 10). The local model avoided API limits but needed much longer CPU runs and was far weaker at classification and lifecycle reasoning. These are real trade-offs between capability, resources, privacy and cost.

## 10. Reproducibility and Token Economy

**Response cache:** file-based, keyed by SHA-256 of provider, model, prompts, generation settings and cache version. Stores only valid JSON-object responses, separates hosted and local, preserves original latency/tokens/request counts, rejects malformed entries, survives corrupted files, writes atomically, and can be bypassed for fresh inference.

**Token-saving mechanisms:** bounded context (6 messages), only active promises as candidates, skipping closing calls when no candidates, persistent cache, dev extraction replay, bounded retries, and offline evaluation. These cut redundant inference, not the size of each prompt. I kept the longer V2 prompt because it clearly improved accuracy.

**Extraction replay (dev only):** when Groq's quota ran out mid dev end-to-end run, saved extraction predictions were reused after validating provider/model, prompt version, message coverage, duplicates, success status and consistency. Held-out runs use the live pipeline with caching.

**Quota-aware execution:** daily-quota exhaustion is distinguished from ordinary failures; the run stops gracefully, saves processed messages/promises/events, records the exact scenario, message and reason, and keeps responses in cache. Resuming rebuilds state from cached responses (no serialized checkpoint).

**Hosted held-out attempts:** 5, then 7, then 9, then 14 of 154 messages. Latest attempt: 9 extraction and 6 closing responses served from cache (39,773 reused historical tokens), 22,199 fresh tokens, 5 promises and 2 events found, $0 spend. Cached tokens are historical, not newly consumed.

## 11. Running the Project

**Reproduce all results offline** (needs only Python 3.11+ and dependencies):

```
pip install -r requirements.txt
python -m scripts.run_eval
```

This loads data and splits, validates saved predictions, recomputes extraction and lifecycle metrics from predictions and gold, computes latency and cost from recorded measurements, flags incomplete runs, prints three tables (prompt comparison, end-to-end, performance/cost) and saves `results/evaluation_summary.json`. Seven of eight experiments are complete (4 dev extraction, 2 dev end-to-end, 2 held-out end-to-end; hosted held-out incomplete).

```
python -m pytest -q                    # tests
python -m scripts.validate_dataset     # dataset integrity
```

**Optional fresh inference** (Groq key in `.env`, or Ollama running with `qwen2.5:1.5b`):

```
python -m scripts.run_closing --split test --provider groq --prompt-version v2 --free-tier
python -m scripts.run_closing --split test --provider ollama --prompt-version v2
```

Cached responses are reused; runs may update saved prediction files; hosted runs depend on current quota and pricing.

Project Structure

    project-ora/
    ├── data/
    │   ├── messages.json
    │   ├── gold_promises.json
    │   ├── gold_events.json
    │   ├── split.json
    │   └── labelling_guide.md
    ├── ora/
    │   ├── config.py
    │   ├── schema.py
    │   ├── llm.py
    │   ├── context.py
    │   ├── prompts.py
    │   ├── temporal.py
    │   ├── extract.py
    │   ├── cache.py
    │   ├── registry.py
    │   ├── close.py
    │   ├── pipeline.py
    │   ├── replay.py
    │   └── metrics.py
    ├── scripts/
    │   ├── build_dataset.py
    │   ├── validate_dataset.py
    │   ├── run_extraction.py
    │   ├── run_closing.py
    │   ├── run_evaluation.py
    │   └── run_eval.py
    ├── tests/
    ├── results/
    ├── requirements.txt
    ├── .env.example
    ├── .gitignore
    └── README.md

### Core Module Responsibilities

| Module | Responsibility |
|---|---|
| `extract.py` | Promise extraction and prediction validation |
| `close.py` | Lifecycle event detection and evidence validation |
| `registry.py` | Active promise management and lifecycle history |
| `pipeline.py` | Chronological end-to-end processing |
| `replay.py` | Validated reuse of saved extraction predictions |
| `cache.py` | Persistent inference response caching |
| `metrics.py` | Extraction, closing and performance evaluation |

## 12. Testing

Unit and regression tests cover LLM integration (failures, retries), extraction (structure, multiple/negative messages, grounding), temporal normalization (relative, Hinglish, ambiguous), registry, closing detection and evidence validation, cross-app processing, pipeline order and dedup, replay validation, caching (keys, corruption), quota recovery, metrics, and the consolidated evaluator (missing files, incomplete runs, invalid metadata). Regression tests were added with each fix. They check deterministic behaviour, not that an LLM will interpret every unseen conversation correctly.

## 13. Privacy

Data is fictional. API keys live in environment variables and are git-ignored. Local inference keeps content on-device; hosted calls send the target message, history and (for closing) candidate promises to Groq. Offline evaluation sends nothing out. Cache and prediction files are unencrypted. A real deployment would need encrypted storage, consent, sensitive-data filtering, retention controls and access limits. Local inference helps privacy, but its current accuracy is too low for autonomous lifecycle management, so privacy and reliability must be considered together.

## 14. Known Limitations

- **Data/eval:** small synthetic, templated dataset; single annotator with no inter-annotator agreement; dev numbers may benefit from prompt tuning on dev; hosted vs local held-out comparison is incomplete; action equivalence is heuristic; conditional metrics do not reflect overall reliability.
- **Models:** small model weak on negatives, ambiguity and lifecycle reasoning; extraction errors propagate; grounding does not guarantee semantics; candidate lists can include unrelated promises; confidence is uncalibrated; future-intention rules may reject valid messages that mix completion and a new commitment.
- **Lifecycle:** registry is per scenario (no cross-scenario events); reschedule dedup is heuristic; final status accuracy ignores extra false predictions.
- **Infra:** dev E2E latency is reconstructed; Groq latency includes throttling; caching does not remove token needs for unseen messages; costs depend on configured pricing; electricity/hardware not measured; storage unencrypted; transcripts only, no audio or live integrations.

## 15. Next Steps (4-week roadmap)

1. Two-stage extract-then-verify to cut false promises and premature completions.
2. Cross-scenario promise registry to recover the 6 S05 to S06 closings.
3. Embedding-based candidate filtering for closing, as an ablation against recency/overlap ranking.
4. Fine-tune a small local model on synthetic Hinglish data.
5. Less templated, larger dataset with a second annotator and agreement score.
6. Confidence calibration and a user-in-the-loop correction flow.
7. Voice and attachment understanding; encrypted on-device storage.

## 16. Credits

Python, Groq SDK, OpenAI GPT-OSS, Ollama, Qwen2.5, Pydantic, HTTPX, Dateparser, Rich, Pytest, python-dotenv, Tzdata. AI tools were used for implementation help, code review, debugging and documentation.
