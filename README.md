# SADA Shield

**AIE241 submission · 27 December 2026**

[Run and verify](docs/context-handoff.md) · [Dataset access and split](docs/phase-1a.md) · [Model setup](docs/aie241-submission.md#model-configuration) · [Evaluation data](docs/context-results/summary.json)

This public source includes the application, classroom materials, evaluation code and redacted research evidence. For a fresh checkout use the Windows PowerShell or macOS/Linux development steps below. Model inference requires separately authorized local assets. An unprovisioned checkout can run the app, health checks and source tests. It reports missing models explicitly.

## Context-aware classroom demonstration

Open [NLP Explorer](http://127.0.0.1:3000/nlp). Compare a direct request with a quoted warning using **Compare CAMeLBERT-DA**. Both original model outputs stay visible. The separate advisory uses explainable Arabic rules, vocabulary coverage and classifier disagreement. Its evidence can be reviewed in history and exported to PDF.

[Startup and verification](docs/context-handoff.md) · [Arabic demonstration guide](docs/context-demo-ar.md) · [Scope and policy](docs/context-aware-nlp.md) · [Measured diagnostic and limitations](docs/context-evaluation.md)

On an AI-authored diagnostic the combined advisory answered 56 of 84 binary prompts and deferred 28. Two answered cases were false alarms. Ten risky requests went to review. This result cannot establish real-call accuracy.

## AIE241 · Arabic NLP final submission

A four-member university project on explainable Arabic fraud-language classification. Start with the [submission report and presentation guide](docs/aie241-submission.md). The [classroom walkthrough](README-NLP.md) and [notebook](nlp.ipynb) show the text pipeline. The application adds local Arabic speech recognition, independent experimental voice analysis and an opt-in classifier comparison.

### Present on the provisioned Windows laptop

Double-click **Start-Submission.cmd** once. Wait for the browser to open [NLP Explorer](http://127.0.0.1:3000/nlp). Choose **Request → Explore text**, inspect the actual weights and select **Compare CAMeLBERT-DA**. Try **Warning** with the same steps. Check both decisions against the meaning of the sentence. Use fictional or authorized redacted input only.

The launcher checks for free ports, builds the web app for the selected API, starts both loopback services and warms the installed workers. Use `.\Start-Submission.cmd --check` before startup to inspect local evidence and dependency paths. For a second **separate copy** use `.\Start-Submission.cmd --web-port 3217 --api-port 8217` and visit [NLP Explorer](http://127.0.0.1:3217/nlp). Keep each checkout on its own ports. Use Ctrl+C in the launch terminal to end your session. Idle workers reload on demand. If the web stack is unavailable, run `.\.venv\Scripts\python demo.py --saved` from the root and open [the offline presentation](http://127.0.0.1:8765/).

### Compare two messages for Lectures 4–7

At [Text analysis](http://127.0.0.1:3000/text) or [Fraud NLP](http://127.0.0.1:3000/modules/fraud-nlp) choose **Direct request → Analyze transcript → Keep result and compare → Quoted warning → Analyze transcript**. Both results come from the same website classifier. Compare the supporting terms and change in uncalibrated scam score. **Clear all** resets the two messages in the form. Clear History separately.

For sparse-vector cosine and the word-context exercise, repeat with **Request → Explore text → Keep result and compare → Quoted warning → Explore text** in [NLP Explorer](http://127.0.0.1:3000/nlp). Expand **Lecture exercises**. The self-attention example uses three fixed teaching vectors and never changes the classification.

From the project root with the Python environment active, run one of these commands. Press Enter on a blank line to exit either prompt.

```powershell
python nlp.py --course
python nlp.py --interactive
python nlp.py --site --interactive
```

The first two use the self-contained classroom exercise. The last command requires the running website. See [classroom setup](README-NLP.md) for the saved-model notebook, course trace and controlled comparison.

### Public source and private resources

- For a class exercise without private assets, see [the standalone requirements](requirements-nlp.txt) and [classroom instructions](README-NLP.md). This runs a small fictional in-memory exercise when explicitly invoked.
- For the working application, use [API requirements](apps/api/requirements-dev.txt), Node dependencies pinned by `package-lock.json` and the local setup below. New checkouts have no trained models. The [asset checklist](docs/aie241-submission.md#model-configuration) explains which features need them.
- The live application uses the saved ASLC baseline. Each decision is computed for the submitted message. Live audio authenticity and fraud language are separate outputs. The Advanced Demo replays only integrity-checked matching evidence. Results cannot verify caller identity or authorize transactions.
- The [research notebooks](kaggle/README.md) are optional. Keep all private artifacts, API keys, raw recordings, workbook contents, local environment files and notebook outputs out of Git.

## Previous work and evidence

**[Phase 9 · Egyptian AI benchmark](docs/phase-9.md)** covers the unified Kaggle run, independent call collection, detector comparisons, validation-only fraud thresholds and the two assistant sizes. The Phase 8 application remains the live demo.

**[Phase 8 · Egyptian intelligence and voice modes](docs/phase-8.md)** covers adaptive captions, hands-free Arabic guidance, separate fraud and voice evidence, browser timings, the private call review kit and research downloads awaiting approval.

**[Microphone setup and troubleshooting](docs/microphone.md)** covers the local playback test, Windows mute detection, input selection, diagnostics and safe Start, Stop and Restart commands.

**[Phase 7 · Local intelligence](docs/phase-7.md)** adds automatic Whisper Small GPU selection with CPU fallback, live experimental CAMeLBERT comparison and optional constrained Qwen follow-ups. Open [Live](http://127.0.0.1:3000/live) and warm up the local models first. Both voice detectors made significant errors in diagnostics. See [measured results](docs/evidence/phase-7.json) before interpreting scores.

**[Phase 6 · Stronger local inference](docs/phase-6.md)** documents the verified Whisper Small CPU demo, private CAMeLBERT import, Arabic assistant checks and VISHGUARD measurements. The launcher selects installed Small for [Live](http://127.0.0.1:3000/live). Voice authenticity is experimental and has produced false alarms on human recordings.

SADA Shield analyzes Arabic text and recordings with separate fraud language and voice authenticity results. Upload a WAV or MP3, play it back, correct the Arabic transcript, and reanalyze the text without repeating voice inference. Review the model evidence, revisit results in this tab and download a PDF.

**[SADA Shield X · Live workspace](docs/phase-5.md)** adds opt-in Arabic microphone capture, incremental inference, a local rule-based assistant and a final session PDF. On the provisioned Windows machine, run `.\Start-Submission.cmd` once and open [Live](http://127.0.0.1:3000/live). Use only authorized speech. The CPU profile has demonstrated false alarms on human speech and ordinary conversations.

**[Phase 4 demo and handoff](docs/phase-4.md)** covers the tested offline profile, opt-in private worker, verified Kaggle batch results, architecture diagrams, performance, privacy and release checklist. This is a supervised research MVP. The API and SQLite health check work independently of model availability.

The [TF-IDF baseline](docs/phase-1a.md) remains the default. The [legacy CAMeLBERT experiment](docs/aslc-legacy-benchmark.md) is an optional comparison. The [Voice v2 diagnostic](docs/phase-4.md#voice-v2-diagnostic-closeout) admitted zero recordings, so custom XLS-R training is blocked.

## Run the competition demo

On the provisioned Windows machine, start from this repository root. Skip this command if the app is already running.

```powershell
.\Start-Submission.cmd
```

Open [Audio analysis](http://127.0.0.1:3000/audio) and choose **Advanced Demo → Load demo sample → Analyze recording**. Saved Kaggle results for Whisper Small, ArA-DF and CAMeLBERT require an exact matching input. TF-IDF runs live on every submitted revision. Editing the transcript clears mismatched comparisons. Select **Live Local** for on-device Whisper Tiny, AASIST-L and TF-IDF on new authorized audio. Press Ctrl+C to stop. Use `--check` to verify the original data.

See [model cards and verified evidence](docs/model-cards.md) and the [presentation guide](docs/phase-4.md#start-the-tested-demonstration). A clean checkout excludes recordings, private results, model weights and the isolated CPU interpreter.

## Run locally

If the trusted Phase 2A CPU assets and original baseline already exist, follow the [offline launch commands](docs/phase-4.md#start-the-tested-demonstration). A fresh checkout starts with audio providers disabled. For audio experiments, use the [Kaggle setup and evaluation guide](kaggle/README.md). The [Phase 2A report](docs/phase-2a.md) records the earlier local feasibility results.

Use Node.js 24 LTS with npm and Python 3.11. Start both processes from the repository root in separate terminals. The commands bind to your machine's loopback interface.

### Windows PowerShell

Install dependencies and copy the configuration templates once on a fresh checkout.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python -m pip install -r apps/api/requirements-dev.txt
npm.cmd ci
Copy-Item apps/api/.env.example apps/api/.env
Copy-Item apps/web/.env.example apps/web/.env.local
```

Start the API in terminal one.

```powershell
.\.venv\Scripts\python -m uvicorn sada.main:app --app-dir apps/api --reload --reload-dir apps/api --host 127.0.0.1 --port 8000
```

Start the dashboard in terminal two.

```powershell
npm.cmd run dev --workspace @sada/web -- --hostname 127.0.0.1 --port 3000
```

### macOS or Linux

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r apps/api/requirements-dev.txt
npm ci
cp apps/api/.env.example apps/api/.env
cp apps/web/.env.example apps/web/.env.local
```

In terminal one, start the API.

```sh
.venv/bin/python -m uvicorn sada.main:app --app-dir apps/api --reload --reload-dir apps/api --host 127.0.0.1 --port 8000
```

In terminal two, start the dashboard.

```sh
npm run dev --workspace @sada/web -- --hostname 127.0.0.1 --port 3000
```

Open the [dashboard](http://127.0.0.1:3000). Visit the [health endpoint](http://127.0.0.1:8000/api/v1/health) or [interactive API reference](http://127.0.0.1:8000/docs) to inspect the backend directly. Stop either process with Ctrl+C.

## Environment

| Setting | Read by | Default and behavior |
| --- | --- | --- |
| `SADA_DATABASE_PATH` | FastAPI | `data/sada.sqlite3`, relative to `apps/api`. An absolute path also works. The first health check opens the database and creates missing directories. |
| `SADA_FRAUD_MODEL_PATH` | FastAPI and training CLI | `data/models/fraud-baseline.joblib`, relative to `apps/api`. Load only artifacts produced by the local trainer. Restart the API to pick up a replacement after a successful load. |
| `SADA_API_ORIGIN` | Next.js server | `http://127.0.0.1:8000`. The browser calls same-origin health, fraud and audio routes. Restart Next after editing this value in development. Set it before a production build. |

The defaults work without local env files. The API process environment takes precedence over its template-derived file.

## Run checks

Activate the virtual environment in a fresh shell with `.\.venv\Scripts\Activate.ps1` on Windows or `. .venv/bin/activate` on macOS or Linux. On PowerShell systems that restrict scripts, use `npm.cmd` for npm commands and `..\..\.venv\Scripts\python` for Python commands inside `apps/api`.

```sh
cd apps/api
python -m unittest discover -s tests -v
python -m scripts.export_openapi --check
cd ../..
npm run contracts:check
npm test
npm run typecheck
npm run build
```

After changing a Pydantic response or API route, run `python -m scripts.export_openapi` from `apps/api`, then `npm run contracts:types` from the root. Include both generated files in the same pull request.

## Team handoff

Use short-lived branches and pull requests targeting `main`. GitHub Actions runs independent API and frontend jobs on pushes and pull requests. The architecture document describes team responsibilities, module boundaries and honest failure states. The Phase 0 report lists the source inventory, commands and verification results.

- [Architecture](docs/architecture.md)
- [Project rules](AGENTS.md)
- [Phase 0 report](docs/phase-0-report.md)
- [Phase 2A measured Kaggle results](docs/phase-2a-closeout.md)
- [Phase 2B evaluation, licensing and Kaggle setup](docs/phase-2b.md)
- [Phase 2B source audit, recording kit and acquisition instructions](docs/phase-2b-acquisition.md)
- [Phase 3B training data, human review and Kaggle execution](docs/phase-3b.md)
- [Start the Egyptian Arabic review tool, inspect diversity and freeze independent evaluation](docs/phase-3b-review.md)
