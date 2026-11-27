# SADA Shield architecture

## Phase 0 runtime

A Next.js App Router frontend and one FastAPI process share a versioned HTTP contract. SQLite uses the Python standard library and a local file. This gives a three-person team a common development environment within the 21-day schedule.

```mermaid
flowchart LR
    Browser["Browser dashboard"] -->|"GET /api/v1/health"| Web["Next.js"]
    Web -->|"Same-origin rewrite to API origin"| API["FastAPI"]
    API -->|"Open and read sqlite_schema"| DB[("SQLite file")]
```

The overview links to the three module details and a dedicated health page. The wave graphic is a static, labeled schematic. The module cards describe integration status. Only the health panel reads runtime data.

## Request and failure handling

1. On mount or refresh, the browser requests `/api/v1/health` from Next.js. A server-side rewrite forwards that exact path to the configured API origin.
2. FastAPI opens the configured SQLite file, reads the schema and closes the connection. The first call may create the directory and database. This read probe checks reachability and readability. Later application writes need their own error handling.
3. On success, HTTP 200 carries `status=healthy` and `database=reachable`. A filesystem or SQLite failure returns HTTP 503 with `status=degraded` and `database=unavailable`. Both identify the service as `sada-api`. Health responses bypass caching.
4. The UI shows API reachability even when the database check fails. A network error, invalid response or five-second client timeout displays an unavailable API and unknown database state. Refresh repeats the probe.

## Shared contract

Pydantic response schemas and the FastAPI route define the wire format. The API export script writes a deterministic OpenAPI snapshot. The root npm script generates TypeScript declarations from it. The web client consumes the operation's 200 and 503 types and validates the received fields before displaying a status. CI checks both generation steps for drift. FastAPI serves the same specification at `/openapi.json`.

## Model boundaries

Each directory under `apps/api/sada/modules` reserves an independent Python package. Phase 0 provides package declarations. The intended handoffs below describe future integration work.

| Package | Planned input | Planned output |
| --- | --- | --- |
| `speech_recognition` | Arabic speech audio | Arabic transcript for language analysis |
| `fraud_nlp` | Arabic transcript | Fraud-language indicators with supporting text |
| `audio_deepfake` | Speech audio | Synthetic speech assessment with acoustic evidence |

Future orchestration belongs in the API. Speech recognition supplies text to fraud NLP. Audio deepfake analysis can consume the original audio independently. Adding an inference endpoint requires a real model integration and a reviewed request, response and error contract. The current database has no application tables or audio retention behavior.

## Team boundaries

| Work area | Suggested coordination for three contributors |
| --- | --- |
| Web and experience | Own responsive routes, accessibility, navigation and truthful health presentation. |
| API and persistence | Own FastAPI, SQLite handling, response schemas and contract exports. |
| Module integration and verification | Own module interfaces, test coverage and CI. Coordinate later model work with the API and web owners. |

Use the root README for execution commands. See the [Phase 0 verification record](phase-0-report.md) for the tested environment and outcomes.
