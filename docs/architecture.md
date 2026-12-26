# SADA Shield architecture

See the [AIE241 application diagram and demo](aie241-submission.md#what-runs-where) for the NLP Explorer and the original model replay. The Explorer and text prediction endpoints share the same fitted pipeline.

See the [Phase 4 architecture and sequence diagrams](phase-4.md#system-and-data-flow) for the current provider selection, experimental comparison, revision history, report export and retention boundaries.

## Local runtime

A Next.js App Router frontend and one FastAPI process share a versioned HTTP contract. SQLite uses the Python standard library and a local file. This gives the four-member AIE241 team a common development environment.

```mermaid
flowchart LR
    Browser["Browser dashboard"] -->|"GET /api/v1/health"| Web["Next.js"]
    Browser -->|"POST /api/v1/fraud/predict"| Web
    Browser -->|"Audio jobs and transcript revisions"| Web
    Web -->|"Same-origin rewrite to API origin"| API["FastAPI"]
    API -->|"Open and read sqlite_schema"| DB[("SQLite file")]
    API -->|"Arabic transcript"| NLP["Local TF-IDF and logistic regression"]
    API -->|"Job state and token digest"| DB
    API -->|"Original audio"| Voice["Configured authenticity provider"]
    API -->|"Original audio"| ASR["Configured Whisper provider"]
    ASR -->|"Machine transcript"| API
```

## Competition demo profiles

```mermaid
flowchart TD
    Page["Audio workspace · profile selection"] -->|GET profiles and approved sample| Server["Single FastAPI service"]
    Page -->|WAV or MP3 plus explicit profile| Server
    Server --> Check{"Validated recording"}
    Check -->|Live Local| CPU["Whisper Tiny and AASIST-L"]
    Check -->|Advanced Demo| Gate{"Original WAV digest and verified packets?"}
    Gate -->|No| Reject["422 mismatch or 503 unavailable"]
    Gate -->|Yes| Batch["Saved Whisper Small and ArA-DF"]
    CPU --> Text["Versioned Arabic transcript"]
    Batch --> Text
    Text --> LR["Live TF-IDF baseline"]
    Text -->|Advanced Demo only| Exact{"Exact original UTF-8 hash?"}
    Exact -->|Yes| Saved["Saved experimental CAMeLBERT"]
    Exact -->|No| NoMatch["No comparison"]
    CPU --> Auth["Independent voice card"]
    Batch --> Auth
    LR --> Snapshot["Revision history and browser PDF"]
    Saved --> Snapshot
    Auth --> Snapshot
```

`GET /api/v1/audio/profiles` reports operator-enabled profiles and the availability of the public sample. `GET /api/v1/audio/sample` serves only a single pinned WAV. `POST /api/v1/audio/analyses?profile=advanced_demo` requires the exact audio and verified packets. `live_local` uses the local subprocess providers. Omitting the parameter retains the configured default. These choices are per job and cannot change another session. The ordinary API refuses explicit demo modes unless the launcher enables them.

Each correction clears comparison state in the same job update. After live classification only a matching current revision can receive the saved result. The API checks the transcript hash again. The browser keeps distinct revision snapshots, suppresses stale text results while typing, and labels saved inference on the page and in the report. The waveform view uses browser-decoded audio, with no model-based claims about its shape.

## Request and failure handling

1. On the health page the browser requests `/api/v1/health` from Next.js. A server-side rewrite forwards that exact path to the configured API origin.
2. FastAPI opens the configured SQLite file, reads the schema and closes the connection. The first call may create the directory and database. This read probe checks reachability and readability. Later application writes need their own error handling.
3. On success, HTTP 200 carries `status=healthy` and `database=reachable`. A filesystem or SQLite failure returns HTTP 503 with `status=degraded` and `database=unavailable`. Both identify the service as `sada-api`. Health responses bypass caching.
4. The UI shows API reachability even when the database check fails. A network error, invalid response or five-second client timeout displays an unavailable API and unknown database state. Refresh repeats the probe.
5. The transcript form submits to a separate same-origin POST route. FastAPI loads the local model on first use. A missing or invalid artifact returns HTTP 503. Transcript requests and predictions stay out of SQLite. The [baseline guide](phase-1a.md) describes input validation and evaluation.

## Shared contract

Pydantic response schemas and the FastAPI route define the wire format. The API export script writes a deterministic OpenAPI snapshot. The root npm script generates TypeScript declarations from it. The web client consumes the operation's 200 and 503 types and validates the received fields before displaying a status. CI checks both generation steps for drift. FastAPI serves the same specification at `/openapi.json`.

## Model boundaries

The [Phase 3A implementation](phase-3a.md) covers the job lifecycle, current limits and worker protocol. The [Phase 2B proposal](phase-2b-architecture.md) also describes longer-term deployment options.

Each directory under `apps/api/sada/modules` is an independent Python package. Fraud NLP also accepts text directly at the existing Phase 1A endpoint.

| Package | Input | Output |
| --- | --- | --- |
| `speech_recognition` | Arabic speech audio | Arabic transcript for language analysis |
| `fraud_nlp` | Arabic transcript | Scam or non-scam label, scam probability and weighted terms supporting the label |
| `audio_deepfake` | Speech audio | Synthetic speech assessment with acoustic evidence |

The API starts independent ASR and authenticity tasks and runs fraud classification on the selected transcript revision. SQLite holds expiring job data. Private temporary directories hold recordings during processing. The Next.js application can access only the application job endpoints through its audio rewrite. Worker addresses and credentials are server-side configuration.

## Team boundaries

| Work area | Suggested coordination for four contributors |
| --- | --- |
| Web and experience | Own responsive routes, accessibility, navigation and truthful health presentation. |
| API and persistence | Own FastAPI, SQLite handling, response schemas and contract exports. |
| NLP and interpretation | Verify the ASLC partitions, notebook, trained pipeline and signed evidence in the Explorer. |
| Audio integration and verification | Own audio module interfaces, browser checks, presentation controls and CI. |

Use the root README for execution commands. See the [Phase 0 verification record](phase-0-report.md) for the tested environment and outcomes.

## Live microphone workspace

```mermaid
flowchart LR
  User[Explicit microphone start] --> Capture[16 kHz PCM worklet]
  Capture --> Gate[Adaptive energy gate and pre-roll]
  Gate --> Speech[Replaceable previews and ordered final segments]
  Speech --> ASR[Silero check and local Whisper]
  ASR -->|Preview only| UI[Live workspace]
  ASR -->|Committed revision| Text[Accumulated transcript]
  Text --> LR[TF-IDF and optional CAMeLBERT]
  Text --> Context[Recent clause rules and evidence]
  Context --> UI
  LR --> UI
  Capture --> Frames[Separate disjoint 64600-sample frames]
  Frames --> Voice[Silero check and AASIST-L diagnostic]
  Voice --> UI
  UI --> PDF[Final PDF]
  Talk[Talk to SADA] --> Endpoint[Separate microphone turn]
  Endpoint -->|Release input track| Question[Whisper question]
  Question --> Rules[Grounded Arabic guidance]
  Rules --> Qwen[Optional constrained local stream]
  Qwen --> TTS[Local Arabic voice or text]
  TTS -->|Rearm after playback| Endpoint
```

[Phase 8](phase-8.md) documents the current session. The loopback API accepts authenticated WAV requests for previews, final captions and voice frames. Only final speech updates the transcript. A separate context request scores a specific committed prefix. The original combined endpoint remains available to older clients. Stop drains all lanes, obtains the final snapshot and discards the server session. Live input stays separate from upload jobs, saved results and training data. [Microphone checks](microphone.md) cover the Windows endpoint.

### Phase 6 worker selection

The local launcher uses verified Whisper Small for microphone and question processing when installed. Tiny remains selectable. Short-window token limits and repetition checks suppress decoding loops. ASR prompts are disabled by default. Accumulated text continues to drive the baseline. If enabled, the original private CAMeLBERT worker also serves the experimental text endpoint. Exact last-input reuse is marked `local_cache`. Uploaded Advanced Demo jobs use the separate pinned Kaggle artifacts. See [Phase 6](phase-6.md) for condition-specific measurements and recovery commands.
