# SADA Shield | AIE241 final discussion

**Start here** · [Four-part NLP script](nlp.py) · [Notebook](nlp.ipynb) · [Setup, data and expected outputs](README-NLP.md)

This branch contains the reproducible text demonstration, the FastAPI and Next.js baseline, and Phase 2A research notebooks. The later Windows voice assistant and private model files are outside this snapshot.

**Live demonstration.** Start the original application using the instructions below, with the [trained baseline](docs/phase-1a.md). Open [Fraud NLP](http://127.0.0.1:3000/modules/fraud-nlp), enter a new message, press **Analyze transcript** and choose **Keep result and compare**. Now enter a warning with the same words. Run `python nlp.py --site --interactive` to query that website model from the script.

For the self-contained classroom exercise use Python 3.11 in a fresh virtual environment:

```bash
python -m pip install -r requirements-nlp.txt
python -m unittest -v test_nlp
python nlp.py --interactive
```

To project the Arabic analysis in a browser, run `python demo.py` and open http://127.0.0.1:8765/. The built-in fictional example scores about 0.5916 for scam. For the ASLC-448 experiment follow [the full guide](README-NLP.md) and use `--aslc`. Do not compare scores from different fitted vocabularies directly.

## Original application and research

SADA Shield is a monorepo for an explainable Arabic voice fraud and synthetic speech detection platform. Phase 1A adds a locally trained Arabic transcript classifier to the dashboard. The API and SQLite health check work independently of model availability. Speech recognition and audio deepfake detection are reserved for later phases.

To reproduce the model and held-out evaluation, follow the [Phase 1A training guide](docs/phase-1a.md). After training, open **Detection modules → Fraud NLP** to submit a transcript.

## Run locally

For audio experiments, use the [Kaggle setup and evaluation guide](kaggle/README.md). The [Phase 2A report](docs/phase-2a.md) records the earlier local feasibility results.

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
| `SADA_API_ORIGIN` | Next.js server | `http://127.0.0.1:8000`. The browser calls same-origin health and fraud routes. Restart Next after editing this value in development. Set it before a production build. |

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
