# Project Ora — Finding and Closing Promises

AI & Research Intern Assessment | Anas Shaikh

## 1. Project Overview

Ora is designed as a second brain that remembers what people promise across chats, emails and calls, and identifies when those promises have been fulfilled.

This project focuses on the AI pipeline behind that idea. The objective is to extract commitments from messy conversations, normalize relative deadlines, track their lifecycle across communication sources, and evaluate how well different language models perform at these tasks.

The system works with text-based conversations, including already-transcribed calls. Audio transcription and application-level integrations are outside the scope of this implementation.

## 2. Technology Stack and Design Decisions

Given the two-day assessment deadline, I chose a lightweight Python-based stack that allowed me to spend more time on dataset quality, extraction accuracy and evaluation rather than infrastructure.

| Technology | Purpose |
|---|---|
| Python | Core pipeline and evaluation |
| Groq — GPT-OSS-20B | Hosted LLM inference |
| Ollama — Qwen2.5-1.5B | Local CPU-based inference |
| Pydantic | Structured output and schema validation |
| HTTPX | Communication with the local Ollama API |
| Dateparser, datetime and ZoneInfo | Deadline normalization |
| JSON | Dataset, annotations, predictions and cache storage |
| Rich | Terminal output and evaluation tables |
| Pytest | Unit and regression testing |
| Python-dotenv | Environment variable management |

### Why this stack?

- **JSON instead of a database:** The dataset is small and the pipeline processes messages sequentially. JSON keeps the data readable, portable and easy to inspect without introducing database setup or migrations.
- **Free inference options:** Groq's free tier and Ollama allowed me to experiment with hosted and local models without paid API usage.
- **Small local model:** Qwen2.5-1.5B was selected to meet the CPU inference requirement while keeping resource usage manageable.
- **Plain Python pipeline:** I avoided orchestration frameworks, vector databases and unnecessary abstraction because the task did not require them.
- **CLI-based execution:** Instead of building a frontend or backend API, I focused on reproducible experiments and measurable results.

## 3. Incremental Development Approach

I divided the implementation into phases so that each component could be tested independently before integrating it into the complete pipeline.

### Phase 1 — Project Setup

- Set up the Python environment, dependencies and project structure.
- Configured Groq and Ollama.
- Established a common configuration and structured LLM response format.
- Verified hosted and local model availability.

### Phase 2 — Dataset and Labelling

- Defined the labelling guide before creating the dataset.
- Constructed fictional conversations across multiple communication sources.
- Annotated promises and their lifecycle events.
- Created scenario-based development and test splits.
- Implemented dataset integrity validation.

### Phase 3 — Promise Extraction and Model Comparison

I started with GPT-OSS-20B as the hosted baseline rather than developing both model integrations simultaneously.

The implementation followed this sequence:

1. Build the extraction pipeline using Groq and the initial V1 prompt.
2. Test representative development messages.
3. Review incorrect predictions and refine the prompt into V2.
4. Implement extraction metrics and evaluate both prompt versions.
5. Integrate Qwen2.5-1.5B through Ollama without changing the core extraction pipeline.
6. Evaluate the local model using the same dataset, prompts and metrics.
7. Compare both approaches and select the prompt versions for further evaluation.
8. Introduce response caching and regression tests.

This approach helped isolate prompt-related errors from model limitations and pipeline-level issues.


### Phase 4 — Promise Closing and Lifecycle Management

After completing the extraction pipeline, I extended the system to maintain the state of extracted promises and identify when subsequent messages indicate completion, cancellation or rescheduling.

- Implemented an in-memory promise registry with unique promise identifiers.
- Added lifecycle tracking and historical state preservation.
- Developed a separate closing prompt and structured response schema.
- Enabled cross-app promise closing within conversation scenarios.
- Added candidate selection, evidence validation and duplicate event prevention.
- Integrated extraction and closing into a chronological end-to-end pipeline.
- Implemented extraction replay to reuse previously generated development predictions.
- Added quota-aware stopping and cache-based resumable execution.

### Phase 5 — End-to-End Evaluation and Reproducibility

- Implemented lifecycle event matching and closing evaluation metrics.
- Measured cross-app completion, promise linking, rescheduling and final status accuracy.
- Evaluated both models using the selected V2 extraction prompt.
- Completed development evaluation for both models.
- Completed held-out evaluation using the local model.
- Attempted hosted held-out evaluation through multiple resumable runs.
- Implemented a consolidated evaluation command that reproduces metrics from saved predictions without requiring LLM inference.
- Added regression tests for incomplete runs, invalid predictions and evaluation consistency.

### Phase 6 — Documentation and Submission

- Consolidated architecture, implementation decisions and experimental findings.
- Documented model limitations, engineering challenges and error analysis.
- Established a one-command evaluation workflow.
- Prepared the assessment report and reproducible experiment artifacts.

## 4. Dataset Design

The dataset was constructed using fictional conversations rather than real private chats or emails.

I created nine conversation scenarios covering client presentations, backend development, UI design, QA testing, client meetings, deployment, personal commitments, deadline changes and development calls.

The conversations and annotations were defined programmatically in `scripts/build_dataset.py`, making the dataset reproducible.

### Dataset Distribution

| Source | Messages |
|---|---:|
| WhatsApp group chats | 75 |
| WhatsApp one-to-one chats | 50 |
| Email threads | 31 |
| Call transcripts | 62 |
| **Total** | **218** |

### Annotation Summary

| Category | Count |
|---|---:|
| Gold promises | 54 |
| Hedged promises | 7 |
| Messages without new promises | 165 |
| Completion events | 30 |
| Cancellation events | 3 |
| Rescheduling events | 3 |
| Total lifecycle events | 36 |
| Cross-source completions | 15 |
| Cross-app completions | 13 |

Approximately 75.7% of messages contain no new promises. This was intentional, as real conversations contain more than just commitments, and the system should avoid extracting promises from unrelated statements.

Cross-source completions include transitions between WhatsApp group and one-to-one chats, whereas cross-app completions involve different applications or communication channels.

### Call Transcripts

| Transcript | Duration | Turns |
|---|---:|---:|
| Sprint check-in | 5.33 minutes | 12 |
| Client sync | 9.75 minutes | 50 |

The transcripts are fictional, timestamped conversations designed to test commitment extraction from spoken-style language.

### Development and Test Split

| Split | Scenarios | Messages | Gold promises |
|---|---:|---:|---:|
| Development | 3 | 64 | 16 |
| Test | 6 | 154 | 38 |
| Total | 9 | 218 | 54 |

I split the dataset by conversation scenario rather than randomly splitting individual messages. This prevents related messages from the same scenario appearing in both development and test sets.

The development split was used for prompt refinement and model selection. The test split was reserved for final evaluation.

## 5. Labelling Decisions

A promise is defined as an explicit or hedged commitment made by a speaker to perform a future action for which they can reasonably be held accountable.

The labelling guide establishes the following rules:

| Example | Decision |
|---|---|
| "I'll send the report tomorrow" | Explicit promise |
| "Bhai bhej dunga" | Promise without a deadline |
| "I'll try to send it" | Hedged commitment to attempt |
| "I might send it" | Speculation, not a promise |
| "Someone should fix the build" | No accountable owner |
| "Rahul will send the deck" | Third-party statement |
| "I'll make sure Rahul sends it" | Speaker takes responsibility |
| "Can you send the logs?" | Request, not a promise |
| "Haan haan, main hi sab karunga 🙄" | Sarcasm, based on context |
| "Kal bhej diya tha" | Potential completion, not a new promise |
| "Aaj nahi ho payega, kal bhejunga" | Rescheduling an existing promise |

Restatements, cancellations and rescheduling do not create duplicate promises.

The complete annotation policy is available in [data/labelling_guide.md](data/labelling_guide.md).

## 6. Dataset and Ground Truth Files

| File | Description |
|---|---|
| `messages.json` | Input conversations with timestamps and metadata |
| `gold_promises.json` | Reference annotations for promise extraction |
| `gold_events.json` | Reference annotations for lifecycle events |
| `split.json` | Scenario-based development and test assignments |
| `labelling_guide.md` | Annotation rules and temporal conventions |

### What are gold promises?

Gold promises are the expected correct annotations against which model predictions are evaluated.

Each annotation contains:

- Unique promise ID and originating message ID.
- Owner and counterparty.
- Normalized action.
- Original deadline expression and normalized deadline.
- Exact source text span.
- Whether the commitment is hedged.
- Expected final lifecycle status.

### What are gold events?

Gold events represent expected changes to an existing promise.

Each event contains the message providing evidence, the original promise ID, the event type (`done`, `cancelled` or `rescheduled`), and the updated deadline where applicable.

Gold annotations are used for evaluation, not supplied to the model during inference.

### Dataset Validation

The dataset validator checks message IDs, timestamps, source distribution, annotation references, exact source spans, deadline consistency, lifecycle chronology and split integrity.

The dataset passed validation with zero integrity errors. This verifies structural consistency, although it does not guarantee that every subjective annotation is unambiguous.

## 7. Extraction Pipeline

The extraction pipeline processes messages chronologically and uses up to six preceding messages from the same conversation as context.

The main processing steps are:

1. Load the target message and relevant conversation history.
2. Build the system and user prompts.
3. Invoke the selected LLM.
4. Parse and validate the structured JSON response.
5. Verify the owner, source span and deadline expression.
6. Resolve unsupported counterparties to null.
7. Normalize relative deadlines.
8. Remove duplicate predictions.
9. Return structured promises and execution metadata.

Each extracted promise contains `owner`, `counterparty`, `action`, `due`, `source_span` and `confidence`, along with additional fields such as `message_id`, `due_raw` and `hedged`.

### Grounding and Validation

I added deterministic validation because valid JSON does not necessarily mean the model's prediction is correct.

The owner must match the message sender, the source span must exist verbatim in the original message, and the raw deadline must be contained within that span.

Malformed structured responses trigger a limited schema-correction retry. Unsupported predictions are rejected and recorded for error analysis.

### Relative Deadline Normalization

Instead of relying entirely on the LLM for date calculations, the model extracts the original deadline phrase and a separate temporal module converts it into an ISO-8601 timestamp.

All relative dates are anchored to the original message timestamp in the `Asia/Kolkata` timezone.

| Expression | Normalization rule |
|---|---|
| aaj / today | Same calendar date |
| kal / tomorrow | Following day for future commitments |
| parso | Two days later |
| subah / morning | 09:00 |
| dopahar / afternoon | 14:00 |
| shaam / EOD | 18:00 |
| tonight / aaj raat | 21:00 |
| in 2 hours | Message timestamp + 2 hours |
| next Monday | Monday of the following calendar week |
| Ambiguous deadline | null |

These are documented dataset conventions rather than universal interpretations of natural language.

The implementation supports English, Romanized Hinglish and selected Devanagari expressions, using deterministic rules with a dateparser fallback.

## 8. Model and Prompt Design

### Hosted Model

- Model: `openai/gpt-oss-20b`
- Provider: Groq
- Used as the initial extraction baseline.

### Local Model

- Model: `qwen2.5:1.5b`
- Provider: Ollama
- Configured for CPU inference using `num_gpu=0`.
- Context window: 8192 tokens.

Both models use the same extraction pipeline, output schema, conversation context and evaluation criteria.

### Prompt Versions

**V1 — Baseline**

Basic instructions defining promises, expected output fields and structured JSON requirements.

**V2 — Refined prompt**

Introduced more explicit classification rules and few-shot examples based on development errors, particularly for:

- Hedged commitments and speculation.
- Requests and unowned suggestions.
- Third-party commitments.
- Sarcasm and completed actions.
- Restatements and rescheduling.
- Counterparty identification.
- Complete action descriptions and exact source grounding.

V2 was refined using development examples. Its development performance should therefore not be treated as an independent measure of generalization.

## 9. Evaluation Methodology

I implemented custom evaluation metrics to compare extracted promises against the gold annotations.

### Extraction Metrics

| Metric | Meaning |
|---|---|
| True Positive (TP) | Correctly matched prediction |
| False Positive (FP) | Incorrect or additional prediction |
| False Negative (FN) | Gold promise missed by the model |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1-score | Harmonic mean of precision and recall |

### Lenient and Strict Matching

I used two evaluation levels to distinguish finding a promise from extracting all its important details correctly.

- **Lenient matching:** Same originating message, correct owner and source-span token Intersection over Union (IoU) of at least 0.5.
- **Strict matching:** Lenient matching plus correct counterparty, equivalent action and normalized deadline.

Predictions are matched one-to-one against gold promises to prevent duplicate predictions from receiving additional credit.

Action equivalence uses a deterministic verb and token-overlap heuristic rather than exact string equality. This accommodates some paraphrasing but has limitations when evaluating semantic equivalence.

### Additional Metrics

- Owner, counterparty, action, deadline and hedged-field accuracy among lenient matches.
- Execution success rate.
- Median processing latency per message.
- Total processing time.
- Rate-limit waiting time.
- Latency excluding rate-limit waiting.
- Input and output token consumption.
- Estimated API cost per 1,000 messages.

Field accuracy is calculated only over matched promises and should not be interpreted independently of extraction recall.

## 10. Development Evaluation Results

All four experiments were evaluated on the same 64 development messages containing 16 gold promises.

### Extraction Performance

| Model | Prompt | TP | FP | FN | Precision | Recall | Lenient F1 | Strict F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-OSS-20B | V1 | 16 | 11 | 0 | 59.26% | 100% | 74.42% | 32.56% |
| GPT-OSS-20B | V2 | 16 | 3 | 0 | 84.21% | 100% | 91.43% | 62.86% |
| Qwen2.5-1.5B | V1 | 15 | 41 | 1 | 26.79% | 93.75% | 41.67% | 0% |
| Qwen2.5-1.5B | V2 | 12 | 27 | 4 | 30.77% | 75% | 43.64% | 32.73% |

TP, FP, FN, precision and recall in this table refer to lenient matching.

### Field-Level Accuracy

| Model / Prompt | Counterparty | Action | Deadline | Hedged |
|---|---:|---:|---:|---:|
| Groq V1 | 56.25% | 81.25% | 100% | 100% |
| Groq V2 | 81.25% | 87.50% | 100% | 100% |
| Ollama V1 | 26.67% | 6.67% | 33.33% | 80% |
| Ollama V2 | 100% | 83.33% | 91.67% | 91.67% |

Owner accuracy was 100% among lenient matches in all four experiments, partly because correct owner matching is required by the validation and evaluation rules.

### Latency and Cost Comparison

| Model / Prompt | Median latency | Median excluding rate-limit waits | Total time | Estimated API cost/1K messages |
|---|---:|---:|---:|---:|
| Groq V1 | 4.52s | 1.01s | 306.54s | $0.197 |
| Groq V2 | 6.31s | 1.16s | 626.01s | $0.394 |
| Ollama V1 | 5.64s | 5.64s | 377.13s | $0 |
| Ollama V2 | 6.78s | 6.78s | 469.55s | $0 |

All four development runs completed successfully for all 64 messages.

Hosted cost figures are token-based estimates using the configured model pricing. Actual API expenditure during development was zero. Local API cost is zero but excludes electricity and hardware costs.

## 11. Major Findings

- **Prompt refinement improved hosted extraction considerably.** Groq's lenient F1 increased from 74.42% to 91.43%, while false positives decreased from 11 to 3 without losing recall.
- **The local model benefited from structured examples.** Strict F1 increased from 0% to 32.73%, although recall decreased from 93.75% to 75%.
- **Finding a promise is easier than extracting every field correctly.** The difference between lenient and strict F1 highlights remaining issues with action descriptions and counterparty identification.
- **Longer prompts have a cost.** Groq V2 consumed roughly three times as many total tokens as V1, with approximately twice the estimated API cost.
- **Rate limits significantly affected hosted processing time.** Around 87% of Groq V2's total development processing time was spent waiting for rate limits.
- **Local inference avoids API throttling.** Although Groq had lower median latency when rate-limit waits were excluded, Ollama V2 completed the full development run sooner.

Based on these findings, I selected Groq V2 as the primary extraction approach and Ollama V2 as the local alternative.

## 12. Extraction Error Analysis

| Error category | Examples observed | Possible improvement |
|---|---|---|
| Incorrect promise classification | Requests, suggestions and completed actions extracted as promises | Improve classification instructions and negative examples |
| Counterparty identification | `call_dev_04`, `call_dev_07`, `wa_g_019` | Improve recipient and beneficiary resolution |
| Incomplete actions | `wa_1_015`, `wa_g_014` | Preserve the complete deliverable and relevant context |
| Source grounding failures | `wa_g_004`, `wa_g_019`, `call_dev_04` | Improve verbatim span extraction |
| Duplicate lifecycle interpretation | Restatements and reschedules treated as new promises | Use existing promise state during lifecycle processing |

The local model was particularly prone to extracting requests and ordinary conversational statements as commitments.

I retained strict source grounding even when it reduced recall because accepting text that does not exist in the original message would make the extracted promises less reliable.

Detailed error examples and proposed improvements are included in the project report.

## 13. Caching and Reproducibility

Repeated LLM calls during development consumed unnecessary processing time, particularly because of Groq's free-tier rate limits.

I implemented a file-based response cache using SHA-256 hashes generated from the provider, model, prompts, generation settings and cache version.

The cache:

- Stores successful JSON-object responses.
- Separates hosted and local model responses.
- Preserves original LLM latency, token counts and request counts.
- Rejects malformed JSON and failed responses.
- Handles corrupted cache entries safely.
- Uses atomic file replacement to prevent partially written entries.
- Supports bypassing the cache for fresh inference.

Cached execution time is tracked separately from original inference latency. Reconstructed end-to-end benchmark latency is an approximation and should not be confused with directly measured live execution time.

Existing experiment outputs are also retained in `results/`, allowing extraction metrics to be recalculated without repeating inference.


### Reducing Unnecessary LLM Token Consumption

The extraction and closing pipeline requires multiple model calls across a conversation. Repeated inference during development and evaluation can consume a substantial number of tokens, especially when prompts contain conversation history and structured examples.

I implemented several mechanisms to reduce unnecessary inference:

| Mechanism | Purpose |
|---|---|
| Bounded conversation context | Limits conversation history to six preceding messages from the relevant thread |
| Active promise selection | Excludes completed and cancelled promises from closing candidates |
| Conditional closing inference | Skips the closing LLM call when no active promises are available |
| Persistent response caching | Reuses successful responses for identical inference requests |
| Extraction replay | Reuses existing development extraction predictions |
| Bounded retries | Prevents uncontrolled retries on invalid responses or API failures |
| Offline evaluation | Recalculates metrics without making additional LLM requests |

These optimizations primarily reduce redundant inference rather than reducing the token count of every individual prompt.

I retained the more detailed V2 extraction prompt despite its higher token consumption because development experiments demonstrated a meaningful improvement in extraction accuracy.

### Extraction Replay

During end-to-end development evaluation, Groq reached its daily token allowance before the complete pipeline could finish.

Rather than repeating extraction that had already been evaluated, I implemented a replay mechanism that loads previously generated extraction predictions from the same model, prompt version and dataset split.

The replay loader validates:

- Provider and model identity.
- Prompt version.
- Expected message coverage.
- Duplicate and unexpected message identifiers.
- Successful extraction status.
- Consistency between predictions and their originating messages.

The pipeline then performs closing inference using these saved extraction predictions.

This avoids repeating extraction inference for all 64 development messages per model while preserving the original experimental predictions.

Extraction replay is restricted to development evaluation. Held-out evaluation uses the live pipeline, with persistent caching available for interrupted execution.

### Handling Hosted API Rate Limits

Groq's free tier imposed both short-term rate limits and a daily allowance of 200,000 tokens for the selected model.

Short-term rate limits were handled through bounded retries and provider-specified waiting periods. Daily quota exhaustion required a different approach because repeatedly retrying an exhausted allowance would waste execution time.

I implemented quota-aware execution that:

1. Identifies daily token quota exhaustion separately from ordinary API failures.
2. Stops processing gracefully when the daily quota is exhausted.
3. Saves successfully processed messages, extracted promises and lifecycle events.
4. Records the exact scenario, message and reason for interruption.
5. Preserves successful inference responses in the persistent cache.
6. Allows subsequent execution to rebuild the pipeline state using cached responses before continuing with new inference.

Lifecycle updates are applied only after the required inference stages for a message have completed, preventing an interrupted message from leaving partially committed lifecycle changes.

The resume mechanism reconstructs state from the beginning using cached responses rather than loading a serialized runtime checkpoint.

### Observed Benefits of Caching

Repeated hosted held-out evaluation attempts demonstrated that previously completed inference work could be reused instead of discarded.

| Evaluation attempt | Processed messages |
|---|---:|
| Initial attempt | 5/154 |
| Subsequent attempt | 7/154 |
| Subsequent attempt | 9/154 |
| Latest recorded attempt | 14/154 |

In the latest recorded attempt:

- Nine extraction responses were retrieved from the cache.
- Six closing responses were retrieved from the cache.
- 39,773 previously processed input and output tokens were reused.
- Fresh inference reported 22,199 input and output tokens.
- Five promises and two closing events were identified.
- Actual API expenditure remained zero.

The cached token count represents historical inference tokens associated with reused responses, not newly consumed API tokens.

Although caching and replay substantially reduced redundant inference, they could not eliminate the provider's quota constraint for previously unseen messages.

The hosted held-out experiment therefore remains incomplete and is explicitly identified as such in the evaluation results.

## 14. Promise Closing and Lifecycle Management

Extracting a promise is only the first part of the problem. The system must also determine whether a later conversation provides evidence that the promise has been fulfilled, cancelled or rescheduled.

I implemented a stateful lifecycle pipeline that maintains extracted promises independently of their original communication source within each conversation scenario.

### Promise Registry

The promise registry stores extracted commitments together with their current lifecycle state.

Each registered promise contains:

- A deterministic, unique promise identifier.
- Originating message, scenario and communication source.
- Owner, counterparty and action.
- Original deadline and current deadline.
- Exact source span.
- Current lifecycle status.
- Historical lifecycle records.

The original deadline is preserved even when a promise is rescheduled. This allows extraction accuracy to be evaluated against the original commitment without confusing it with later lifecycle changes.

### Lifecycle States

| State | Meaning |
|---|---|
| Pending | A commitment has been extracted and remains active |
| Done | Evidence indicates that the commitment has been fulfilled |
| Cancelled | The commitment has been explicitly withdrawn |
| Rescheduled | The deadline has changed, but the commitment remains active |

A rescheduled promise can subsequently be completed, cancelled or rescheduled again.

Completed and cancelled promises are excluded from future active closing candidates.

### End-to-End Pipeline

    Input messages
          |
          v
    Chronological scenario processing
          |
          v
    Retrieve active promises
          |
          v
    Detect lifecycle events
          |
          v
    Extract new promises
          |
          v
    Validate and normalize predictions
          |
          v
    Apply lifecycle updates
          |
          v
    Register new commitments
          |
          v
    Update conversation history
          |
          v
    Process next message

Closing detection is performed before registering new commitments from the current message.

This prevents a newly extracted promise from being immediately treated as completed by the same message and allows existing commitments to be rescheduled without unnecessarily creating duplicate registry entries.

### Candidate Selection

Instead of providing the model with every previously extracted promise, the registry retrieves active commitments belonging to the current scenario.

Candidates are ranked using participant overlap and recency.

Participant overlap is used as a ranking signal rather than a mandatory filter because completion evidence may be provided by someone other than the original promise owner.

When no active candidates exist, the closing inference call is skipped entirely.

### Closing Prompt Design

The closing prompt is separate from the extraction prompt.

It receives:

- The current message and its metadata.
- Relevant preceding conversation context.
- Active candidate promises.
- Instructions distinguishing completion, cancellation, rescheduling and unrelated statements.
- Examples of cross-app completion and attachment-based evidence.

The model returns structured lifecycle events containing:

- `promise_id`
- `event`
- `source_span`
- `new_due_raw`
- `confidence`

The pipeline adds the originating event message ID and normalizes the new deadline when applicable.

### Evidence Validation

A predicted lifecycle event is not accepted solely because the LLM identifies it as valid.

The validation layer checks that:

- The referenced promise exists among the active candidates.
- The evidence span exists in the current message or matches an attachment filename.
- Completion and cancellation events do not introduce a new deadline.
- Rescheduling events contain a supported deadline expression.
- The new deadline can be normalized.
- Duplicate events are not applied repeatedly.
- Selected future-intention expressions are not incorrectly accepted as completion evidence.

These checks reduce unsupported state transitions, although they cannot guarantee complete semantic correctness.

### Cross-App Promise Closing

Promises are stored independently of their originating conversation thread.

Within a scenario, a commitment made in a WhatsApp conversation can be completed through an email or a call transcript, provided the later message supplies relevant evidence.

WhatsApp group and one-to-one conversations are treated as different sources within the same application for cross-app evaluation.

Cross-app completion is evaluated separately from overall closing performance.

### Rescheduling and Duplicate Prevention

A rescheduling message may contain language that resembles a new commitment.

To prevent unnecessary duplicate registry entries, the pipeline compares newly extracted promises against commitments rescheduled by the same message using:

- Owner consistency.
- Counterparty compatibility.
- Action token overlap.
- Deadline or source-span compatibility.

Matching predictions are suppressed from new registry registration.

Raw extraction predictions are retained separately so that lifecycle deduplication does not artificially improve extraction evaluation scores.

### Scenario Isolation

The registry is reset between independent conversation scenarios to prevent unrelated commitments from being linked together.

A limitation of this design is that it cannot resolve lifecycle events that span different scenario identifiers, even when those scenarios are related.

The current dataset contains six such annotated events between S05 and S06. These remain part of the held-out ground truth and expose a limitation of the current architecture.

Cross-scenario state management is a proposed improvement rather than an implemented capability.


## 15. Closing Evaluation Methodology

Closing evaluation measures whether the system correctly identifies a lifecycle event and associates it with the appropriate original promise.

The development split contains 16 gold promises and 12 gold lifecycle events. The held-out split contains 38 gold promises and 24 gold lifecycle events.

### Promise Alignment

Predicted promises have generated identifiers that differ from the identifiers used in the gold annotations.

Before evaluating lifecycle events, the evaluator aligns predicted promises with gold promises using the extraction matching criteria.

The original promise deadline is used for extraction evaluation, while the updated deadline is used for rescheduling evaluation.

This separation prevents a correctly rescheduled promise from being incorrectly penalized during extraction scoring.

### Lifecycle Event Matching

A closing prediction is considered correct when:

- It is linked to the correct gold promise.
- The evidence message matches the annotated event message.
- The predicted lifecycle event type is correct.

Duplicate event predictions and events linked to unmatched extracted promises are counted as false positives.

Missed gold events are counted as false negatives, including events associated with promises that were not successfully extracted.

### Closing Metrics

| Metric | Purpose |
|---|---|
| Closing precision | Proportion of predicted lifecycle events that are correct |
| Closing recall | Proportion of gold lifecycle events successfully detected |
| Closing F1 | Balance between closing precision and recall |
| Per-event metrics | Separate performance for completion, cancellation and rescheduling |
| Cross-app completion F1 | Completion performance across different applications |
| Promise linking accuracy | Correct promise association among evaluated linking opportunities |
| Rescheduling deadline accuracy | Correct normalized deadlines among matched rescheduling events |
| Final status accuracy | Correct final lifecycle status across gold promises |

Rescheduling deadline accuracy is reported as N/A when no rescheduling events are correctly matched.

Promise linking and rescheduling accuracy are conditional metrics and should be interpreted alongside overall closing recall.

Final status accuracy measures the eventual state of gold promises. It does not independently penalize additional predictions or guarantee that the correct evidence message was identified.

### Performance and Cost Measurement

The evaluation records:

- Actual execution wall-clock time.
- Original inference latency.
- Rate-limit waiting time.
- Cached and fresh inference token consumption.
- Median end-to-end latency per message.
- Estimated API cost per 1,000 messages.
- Actual API expenditure.

Development end-to-end latency is reconstructed from saved extraction measurements and closing inference measurements, including cached responses where applicable.

It is not presented as the wall-clock duration of a single fresh end-to-end execution.

### Incomplete Experiment Handling

The evaluation validates expected message coverage and experiment metadata before publishing aggregate results.

Incomplete runs are retained for inspection, but their full-split accuracy and performance metrics are reported as N/A in the consolidated evaluation.

This prevents partially processed datasets from being presented as complete held-out experiments.

## 16. End-to-End Evaluation Results

Both models were evaluated using the selected V2 extraction prompt and the same lifecycle processing approach.

### Development Closing Performance

All 64 development messages were successfully processed for both models.

| Metric | GPT-OSS-20B | Qwen2.5-1.5B |
|---|---:|---:|
| Gold lifecycle events | 12 | 12 |
| Aligned gold promises | 16/16 | 12/16 |
| True positives | 9 | 1 |
| False positives | 4 | 36 |
| False negatives | 3 | 11 |
| Closing precision | 69.23% | 2.70% |
| Closing recall | 75.00% | 8.33% |
| Closing F1 | 72.00% | 4.08% |
| Cross-app completion F1 | 66.67% | 18.18% |
| Promise linking accuracy | 100% (9/9) | 20% (1/5) |
| Rescheduling deadline accuracy | 100% (1/1) | N/A |
| Final status accuracy | 100% (16/16) | 31.25% (5/16) |

### Development Performance and Cost

| Metric | GPT-OSS-20B | Qwen2.5-1.5B |
|---|---:|---:|
| Reconstructed median E2E latency | 20.672s | 12.149s |
| Estimated API cost/1K messages | $0.674 | $0 |
| Actual API expenditure | $0 | $0 |

The hosted model demonstrated substantially stronger lifecycle reasoning and promise association.

Although its final status accuracy reached 100%, its closing F1 was 72%. This distinction is important because identifying the eventual correct state does not necessarily mean that every lifecycle event was detected using the correct evidence.

The local model generated considerably more false closing events, demonstrating that successful structured output generation does not guarantee reliable lifecycle reasoning.

### Held-Out Evaluation

The held-out split contains 154 messages, 38 gold promises and 24 gold lifecycle events.

| Metric | GPT-OSS-20B | Qwen2.5-1.5B |
|---|---:|---:|
| Evaluation status | Incomplete | Complete |
| Message coverage | 14/154 | 154/154 |
| Extraction precision (lenient) | N/A | 25.84% |
| Extraction recall (lenient) | N/A | 60.53% |
| Extraction lenient F1 | N/A | 36.22% |
| Extraction strict F1 | N/A | 15.75% |
| Closing precision | N/A | 2.27% |
| Closing recall | N/A | 8.33% |
| Closing F1 | N/A | 3.57% |
| Cross-app completion F1 | N/A | 0% |
| Promise linking accuracy | N/A | 10% |
| Rescheduling deadline accuracy | N/A | N/A |
| Final status accuracy | N/A | 34.21% |
| Median E2E latency | N/A | 13.169s |
| Estimated API cost/1K messages | N/A | $0 |
| Actual API expenditure | $0 (partial run) | $0 |

The local held-out experiment completed without replayed extraction predictions.

It generated 89 extracted promises and 88 lifecycle events, compared with 38 gold promises and 24 gold lifecycle events.

Only two lifecycle events were correctly matched. The high number of false positives indicates that the local model requires stronger classification and lifecycle validation before it can be considered reliable for autonomous promise tracking.

### Hosted Held-Out Evaluation Status

The hosted held-out experiment could not be completed within the available free-tier token allowance.

Multiple execution attempts were made using persistent caching and quota-aware recovery. Coverage increased from 5 to 14 messages without discarding previously completed inference work.

The incomplete predictions and interruption metadata are retained in the results directory.

I have deliberately excluded incomplete hosted accuracy and latency figures from the full held-out comparison rather than extrapolating from a small subset.

### Overall Findings

- GPT-OSS-20B demonstrated stronger extraction and closing performance on the development dataset.
- Prompt refinement improved extraction but increased inference token consumption.
- Lifecycle reasoning was considerably more challenging than standalone extraction for the local model.
- Extraction errors propagated into closing because missed commitments could not be retrieved as active candidates.
- False extracted promises increased the number of incorrect closing opportunities.
- Local inference eliminated hosted API expenditure and rate limits but produced substantially weaker accuracy.
- Persistent caching, replay and offline evaluation improved experimental reproducibility under limited resources.
- A complete hosted-versus-local held-out comparison remains unavailable due to the incomplete hosted experiment.

The development results support selecting GPT-OSS-20B as the stronger experimental approach, but they are not sufficient to establish its held-out generalization performance.

## 17. Engineering Challenges and Error Analysis

The implementation exposed several challenges involving model behaviour, inference constraints, state management and evaluation correctness.

### LLM Classification and Lifecycle Errors

| Error category | Observed behaviour | Proposed improvement |
|---|---|---|
| False promise extraction | Requests, suggestions and ordinary statements extracted as commitments | Stronger negative examples and classification |
| Premature completion | Future commitments interpreted as completed actions | Improved temporal and completion evidence checks |
| Incorrect cancellation | Unrelated statements interpreted as withdrawing commitments | Require stronger cancellation evidence |
| Incorrect promise linking | Valid completion evidence associated with the wrong commitment | Improve candidate ranking and semantic matching |
| Error propagation | Missed or incorrect extraction affects subsequent lifecycle processing | Improve extraction reliability before closing |
| Overconfident predictions | Incorrect predictions frequently receive high confidence scores | Confidence calibration and human review |

### Observed Closing Errors

| Message | Observed error |
|---|---|
| `wa_g_016` | Groq interpreted an acknowledgement containing a future commitment as completion evidence |
| `wa_1_012` | Groq interpreted "Okay got it." as evidence of completion |
| `call_dev_07` | Groq associated a new commitment with an incorrectly extracted earlier promise |
| `wa_g_026` | Ollama interpreted an unowned suggestion as cancellation evidence |
| `wa_g_040` | Ollama interpreted a future regression testing commitment as completed |
| `wa_1_020` | Ollama treated a hedged future commitment to export Lottie JSON as completion evidence |

These errors demonstrate that exact source grounding is necessary but insufficient. A prediction can quote genuine conversation text while assigning an incorrect semantic meaning to it.

### Evaluation Integration Issues

During development, I identified and corrected several evaluation issues.

#### Promise identifier alignment

An initial unified evaluation attempted to align lifecycle events using extracted promise records that did not contain the registry-generated identifiers.

This resulted in incorrect promise alignment and misleading closing scores.

The evaluator was corrected to use the final registry records, which preserve promise identifiers and original extraction fields.

#### Original versus updated deadlines

Lifecycle rescheduling changes the current deadline of a registered promise.

Using the updated deadline for extraction evaluation would incorrectly penalize an otherwise correct original extraction.

The evaluator therefore distinguishes the original deadline from the current lifecycle deadline.

#### Rescheduling metric reporting

The consolidated evaluation initially displayed N/A for a valid rescheduling deadline result because it referenced an incorrect summary field.

The reporting logic was corrected to use the matched rescheduling count and calculated deadline accuracy.

This restored the correct development result of 100% for one matched hosted rescheduling event.

#### Incomplete experiment validation

An interrupted experiment initially could not be evaluated as a complete dataset because expected message predictions were missing.

Rather than removing coverage validation, I implemented explicit incomplete-run handling in the consolidated evaluator.

The evaluator now reports the interruption reason and coverage, excludes incomplete aggregate results and continues evaluating the remaining experiments.

### API and Inference Constraints

The hosted model encountered repeated rate-limit responses and daily quota exhaustion.

I addressed these through bounded retries, persistent caching, extraction replay and graceful interruption handling.

The local model avoided hosted API constraints but required substantially longer CPU inference runs and demonstrated weaker classification and lifecycle reasoning.

These findings reflect practical trade-offs between model capability, inference resources, privacy and experimental cost.




## 18. Project Structure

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
| `run_eval.py` | Consolidated offline experiment reproduction |

The runtime cache is generated during inference. Saved prediction files required for offline evaluation are retained in the results directory.



## 19. Running the Project

### Reproduce All Evaluation Results

The repository includes the labelled dataset and saved model predictions required to reproduce the completed experiments.

Prerequisites:

- Python 3.11 or later.
- Project dependencies installed.

Install dependencies from the repository root:

    pip install -r requirements.txt

Run the complete evaluation using one command:

    python -m scripts.run_eval

No Groq API key, Ollama installation, model download or LLM API request is required for this evaluation workflow.

The command:

1. Loads the labelled dataset and development/test splits.
2. Validates saved experiment predictions and metadata.
3. Recalculates extraction and lifecycle evaluation metrics.
4. Calculates latency and estimated API cost from recorded inference measurements.
5. Identifies incomplete or invalid experiments.
6. Prints consolidated evaluation tables.
7. Saves the evaluation summary to:

       results/evaluation_summary.json

The evaluation recalculates metrics from saved predictions and gold annotations rather than simply displaying previously calculated scores.

### Expected Evaluation Output

The current experiment set contains:

- Four development extraction experiments.
- Two development end-to-end experiments.
- Two held-out end-to-end experiments.

Seven of the eight experiments are complete. The hosted held-out experiment is incomplete due to the provider's free-tier token quota.

The evaluation command prints three consolidated tables:

1. Extraction prompt comparison.
2. End-to-end evaluation.
3. Performance and cost comparison.

Incomplete experiments are explicitly marked and do not prevent completed experiments from being evaluated.

### Run Automated Tests

    python -m pytest -q

### Validate the Dataset

    python -m scripts.validate_dataset

### Optional: Run Fresh Model Inference

Fresh inference is separate from offline evaluation and is not required to reproduce the submitted results.

Hosted inference requires a Groq API key configured through environment variables.

Local inference requires a running Ollama installation with the `qwen2.5:1.5b` model available.

Run hosted held-out inference:

    python -m scripts.run_closing --split test --provider groq --prompt-version v2 --free-tier

Run local held-out inference:

    python -m scripts.run_closing --split test --provider ollama --prompt-version v2

Successful cached responses are reused when available.

Running inference may update the corresponding saved prediction files. The consolidated evaluation can subsequently be regenerated using the primary evaluation command.

Fresh hosted inference remains subject to the provider's current quota and pricing conditions.

## 20. Testing

Automated unit and regression tests cover the extraction pipeline, lifecycle processing, inference caching and evaluation framework.

| Component | Test coverage |
|---|---|
| LLM integration | Hosted and local responses, API failures and retry behaviour |
| Extraction | Structured output, multiple promises, negative messages and grounding |
| Temporal normalization | Relative deadlines, Hinglish expressions and ambiguous dates |
| Promise registry | Registration, active candidate retrieval and lifecycle transitions |
| Closing detection | Completion, cancellation, rescheduling and evidence validation |
| Cross-app processing | Promise completion across communication sources within a scenario |
| Pipeline integration | Chronological processing and duplicate registration prevention |
| Extraction replay | Metadata validation, coverage checks and prediction reuse |
| Caching | Cache keys, persistence, retrieval and corrupted response handling |
| Quota recovery | Graceful interruption and reconstruction using cached inference |
| Evaluation | Promise alignment, lifecycle matching and metric calculations |
| Consolidated evaluation | Missing files, incomplete experiments, invalid metadata and coverage validation |

Regression tests were added alongside implementation fixes to reduce the risk of previously resolved issues reappearing.

The automated test suite passed during development.

These tests validate deterministic pipeline behaviour and selected model-response scenarios. They do not guarantee that an LLM will correctly interpret every unseen conversation.



## 21. Privacy Considerations

The dataset contains fictional conversations and does not include private messages belonging to real users.

API credentials are stored in environment variables and excluded from version control.

The local inference approach allows conversation processing without sending message content to a hosted LLM provider.

Hosted extraction sends the target message and relevant conversation history to Groq. Hosted closing inference additionally includes active candidate promises.

The offline evaluation workflow does not transmit conversation data or predictions to an external inference provider.

The response cache and JSON prediction files may contain conversation content, extracted commitments and lifecycle evidence. They are not encrypted in the current implementation.

For real-world deployment, additional privacy controls would be necessary:

- Encrypted local storage.
- Explicit consent for conversation processing.
- Sensitive information filtering.
- Configurable data retention and deletion.
- Restricted access to stored commitments.
- Privacy-preserving inference strategies.

The local model demonstrates the feasibility of CPU-based inference, but its current accuracy is insufficient for reliable autonomous lifecycle management.

Privacy and model reliability must therefore be considered together rather than treating local inference alone as a complete solution.

## 22. Known Limitations

### Dataset and Evaluation

- The dataset is synthetic and relatively small compared with real-world communication.
- Annotations were created by a single annotator and have not undergone independent inter-annotator agreement evaluation.
- Development performance may benefit from examples used during prompt refinement.
- The hosted held-out experiment remains incomplete due to the free-tier daily token allowance.
- A complete held-out comparison between the hosted and local models is therefore unavailable.
- Action equivalence relies on deterministic heuristics rather than complete semantic understanding.
- Conditional field and linking accuracy metrics do not independently represent overall system reliability.

### Model Behaviour

- The small local model struggles with negative classification, ambiguous commitments and lifecycle reasoning.
- Incorrect extraction can propagate into subsequent closing predictions.
- Source grounding verifies textual evidence but cannot guarantee correct semantic interpretation.
- Candidate selection may include unrelated commitments.
- Model confidence scores are not calibrated probabilities.
- Future-intention validation rules may reject some valid messages containing both completion evidence and new commitments.

### Lifecycle Management

- The promise registry is scoped to individual conversation scenarios.
- Lifecycle events spanning different scenario identifiers are not currently supported.
- Rescheduling deduplication relies on deterministic action and deadline matching heuristics.
- Final status accuracy does not independently penalize additional false predictions.

### Performance and Infrastructure

- Development end-to-end latency is reconstructed from recorded inference measurements rather than measured in a single fresh execution.
- Hosted inference performance is affected by provider throttling.
- Caching reduces repeated inference but does not eliminate the token requirements of unseen messages.
- Estimated API costs depend on configured model pricing.
- Local electricity and hardware costs are not measured.
- JSON storage and cached responses are not encrypted.
- The system processes transcript text rather than raw audio.
- Real-time application integrations and production deployment are outside the scope of this implementation.

## 23. Libraries and Model Credits

- [Python](https://www.python.org/)
- [Groq Python SDK](https://github.com/groq/groq-python)
- [OpenAI GPT-OSS](https://github.com/openai/gpt-oss)
- [Ollama](https://ollama.com/)
- [Qwen2.5](https://github.com/QwenLM/Qwen2.5)
- [Pydantic](https://docs.pydantic.dev/)
- [HTTPX](https://www.python-httpx.org/)
- [Dateparser](https://dateparser.readthedocs.io/)
- [Rich](https://github.com/Textualize/rich)
- [Pytest](https://docs.pytest.org/)
- [Python-dotenv](https://github.com/theskumar/python-dotenv)
- [Tzdata](https://pypi.org/project/tzdata/)

AI tools were used during development for implementation assistance, code review, debugging and documentation.
