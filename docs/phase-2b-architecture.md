# Proposed audio integration architecture

Keep one FastAPI orchestration process, the existing Next.js client and three module boundaries. Use the December 3 measurements to nominate Whisper Small for Arabic transcription and ArA-DF for voice authenticity. The existing Phase 1A TF-IDF/logistic model remains the text fraud baseline. Promotion depends on the held-out call-domain evaluation and an explicit review. [Feasibility evidence](phase-2a-closeout.md) · [Evaluation gates](phase-2b.md)

```mermaid
flowchart LR
  UI["Next.js analyst view"] --> API["FastAPI orchestration"]
  API --> State["SQLite job and revision metadata"]
  API --> Provider["Configured audio inference provider"]
  Provider --> ASR["Whisper Small"]
  Provider --> DF["ArA-DF"]
  ASR --> Transcript["Versioned machine transcript"]
  Transcript --> Edit["Analyst review and edits"]
  Edit --> NLP["Existing Arabic fraud classifier"]
  DF --> Voice["Voice authenticity result"]
  NLP --> Fraud["Transcript fraud result"]
```

## Request and result lifecycle

1. The browser submits an authorized WAV/MP3 and an idempotency key to a proposed analysis operation. FastAPI validates byte size, actual container, decodability and duration, assigns a job ID, and streams the input to an access-controlled, expiring store. SQLite holds job, model revision, transcript revision, timestamps and per-stage status. Reuse a job for a repeated key with the same content digest; reject a conflicting digest. The existing health probe continues to measure API/storage availability.
2. Dispatch ASR and authenticity independently using the same immutable audio digest. A server-side provider adapter exposes submit, poll, cancel and capabilities. Each stage records provider job ID, attempts and deadline. Persist the job before dispatch; use the stage ID as the provider idempotency key and reconcile pending operations after a restart. Retry transient failures within the request deadline. Cap concurrent jobs and report capacity exhaustion explicitly.
3. Preserve the ASR text, segments/timestamps, model revision and audio digest as an immutable machine revision. Display the transcript in an editable Arabic RTL view. Submit edits with the parent revision ID and reject a conflicting edit. Show which revision the analyst selected. A new revision marks any older fraud result as superseded and triggers only text classification. A late response attaches to its own revision. The authenticity result stays attached to the original audio.
4. Evaluate fraud with the existing model on the selected text. Record the fraud label, scam-class probability, supporting terms, model version and threshold policy. The separate authenticity result carries the model revision, raw score, scale/direction, decision threshold, analyzed time interval and window coverage. ArA-DF currently crops/repeats to 4.0375 seconds per turn. A whole-call aggregation policy needs its own validation.
5. Return independent outputs even when one stage fails. A reviewed or user-provided transcript can produce a fraud result when ASR is unavailable. Show authenticity without a fraud verdict when ASR fails and no transcript is available. Display the result units and evidence separately. People can read fraudulent scripts aloud, and synthesized speech can contain legitimate content.

## Proposed contract and display states

Add versioned job submission/status and transcript revision operations in a later API change. Represent each module as a discriminated union. Include the input/audio or transcript revision, model identifier and policy version for each successful result. Keep raw detector logits distinct from calibrated probabilities. Extend OpenAPI and generated TypeScript declarations together. [Current API architecture](architecture.md)

| State | API and dashboard behavior |
| --- | --- |
| Queued / running | Show the stage and last update; allow polling and cancellation. |
| Succeeded | Render the measured output for the identified input and model. Display the evidence and scope beside the decision. |
| Needs review | The model ran, but a validated abstention rule, low speech quality, insufficient coverage, or an OOV transcript prevents a reliable decision. Include a reason. Confidence bands require validation data and versioning. |
| Unavailable | Dependency, approved artifact, configured provider, or supported capability is absent. Keep the result empty and identify the missing component. |
| Failed / expired / cancelled | Include a bounded error category, retryability and stage identifier. An expired recording can require resubmission. Keep input content and provider credentials out of error messages. |

## Provider and local development

Use a configurable, server-owned provider URL and credentials, a pinned model revision allowlist, TLS, connection/read timeouts and per-stage deadlines. Version the protocol for accepted input formats, bounded results, model identity and provenance. Give workers short-lived scoped access to the audio, validate returned job/input identifiers, and limit payload sizes. Authorize job reads and edits per user. Define consent, encryption, deletion TTLs and an audit policy before any production collection. Store each revision with access controls and minimize transcript logging.

| Mode | Proposed behavior |
| --- | --- |
| Local development | Start the ordinary API and web app without CUDA. Use the installed Phase 1A artifact for real text inference when available. Audio capabilities report unavailable by default. Exercise transport and state transitions through test-only adapters and fixtures. |
| Remote inference | Use a separately provisioned GPU worker/service with a durable request lifecycle behind the provider interface. Probe model readiness independently of health. Validate cost, queue delays, hardware memory, model licensing and failure recovery before enabling it. |
| Kaggle batch | Manually start approved experiments and export versioned measurements and thresholds. The application has no runtime dependency on notebook URLs, sessions, quotas or credentials. |

Before implementation, agree on allowed retention, threshold/abstention policy, minimum held-out evidence and the latency budget. Contract tests should cover partial success, edits racing a completed fraud job, provider timeout and retry, access control, expired audio, and explicit unavailability in local mode. No application endpoint, schema migration or UI rollout is part of this design.
