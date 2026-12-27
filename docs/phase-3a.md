# Phase 3A audio analysis

The [Phase 4 runbook](phase-4.md) adds a pinned CPU launcher, saved Kaggle inference and optional CAMeLBERT. Its hosting review supersedes the December 5 notes below.

The dashboard accepts a single recording at `/audio`. Speech recognition and voice authenticity start independently on the original bytes. A successful Arabic transcript feeds the existing TF-IDF/logistic regression classifier. An analyst can supply a transcript after an ASR failure or correct a machine transcript while authenticity is still running.

## Run locally

Follow the [root setup instructions](../README.md) for Node 24 and Python 3.11. Existing checkouts need the updated CPU API requirements, including PyAV 15.1.0. Start each command in a separate PowerShell terminal from the repository root.

```powershell
.\.venv\Scripts\python -m pip install -r apps/api/requirements-dev.txt
.\.venv\Scripts\python -m uvicorn sada.main:app --app-dir apps/api --host 127.0.0.1 --port 8000
```

```powershell
npm.cmd run dev --workspace @sada/web -- --hostname 127.0.0.1 --port 3000
```

Open [Audio analysis](http://127.0.0.1:3000/audio). With the default settings both audio providers report unavailable. Enter a transcript to run real text analysis if the trusted Phase 1A artifact is installed. For an existing Phase 2A Windows setup, add these settings to the ignored `apps/api/.env` and restart FastAPI. On Linux/macOS set the interpreter paths to the corresponding provisioned `bin/python`.

```dotenv
SADA_ASR_PROVIDER=local
SADA_ASR_PYTHON=data/phase-2a/venv/Scripts/python.exe
SADA_ASR_MODEL_DIR=data/phase-2a/whisper-tiny
SADA_AUTHENTICITY_PROVIDER=local
SADA_AUTHENTICITY_PYTHON=data/phase-2a/venv/Scripts/python.exe
SADA_AUTHENTICITY_MODEL_DIR=data/phase-2a/aasist-l
```

Each setting can be enabled independently. These relative paths resolve under `apps/api`. CPU mode uses the previously prepared multilingual Whisper Tiny and NAVER AASIST-L assets. Inference opens existing local files and checks their pinned hashes. A clean checkout supports uploads, progress and transcript editing without CUDA, downloads or checkpoints. Only point the fraud model path at a trusted joblib. [Local asset provenance](phase-2a.md)

## Jobs and retention

| Operation | Behavior |
| --- | --- |
| POST `/api/v1/audio/analyses` | Raw binary body with `Content-Type: audio/wav` or `audio/mpeg`. Returns HTTP 202 with a job and its private access token after validation. The server ignores the client filename, enforces an 8 MiB streaming limit and checks the actual container, decoded duration, nonzero signal and 5-minute maximum. |
| GET `/api/v1/audio/analyses/{id}` | Send `Authorization: Bearer <job token>`. Returns stage states, progress and results. Missing access returns 401. An inaccessible or expired job returns 404. |
| PUT `/api/v1/audio/analyses/{id}/transcript` | Use the same token and JSON with `text` and `base_revision`. Returns 202 or 409 for an outdated revision. Reclassification concerns only the new text. The ASR result retains the original machine text. |

Four uploads or audio jobs can be active in one API process. A stage can be queued, running, succeeded, unavailable, failed or in need of review. Empty or unrecognized text has an explicit outcome. Each successful result includes a model identifier/version and elapsed time. Fraud includes the terms supporting its label and the transcript revision. The detector compares its two raw class logits and returns its observed audio window, up to the initial 4.0375 seconds. Whole-call authenticity and a calibrated operating threshold need separate validation.

The browser keeps its job token in memory. Refreshing the page loses access from that tab. SQLite stores a token digest, the current transcript, machine evidence and results. Each job expires one hour after its last processing update or accepted edit. A running API sweeps expired rows every minute. The next initialization cleans up after downtime and marks interrupted stages failed. Resubmission creates a new job. Private temporary upload directories are removed after processing, including handled failures. A hard process or machine crash may leave temporary files until OS/operator cleanup. Operate a single Uvicorn worker on loopback or behind an authenticated gateway. This development API has no account system or durable multi-process task queue.

## Optional private GPU worker

Set one or both application provider modes to `remote`. Configure `SADA_WORKER_URL` on the API server and inject the same high-entropy `SADA_WORKER_TOKEN` into the API and worker via their secret stores. Use HTTPS with a trusted certificate. Loopback HTTP supports local contract testing. Review authorization for sending audio to the chosen worker first.

On an approved GPU host, place the reviewed repo (including `kaggle/sada_models.py` and its imports) beside two isolated interpreters and mount the pinned model directories read-only. Point the worker's `SADA_ASR_PYTHON`, `SADA_ASR_MODEL_DIR`, `SADA_AUTHENTICITY_PYTHON` and `SADA_AUTHENTICITY_MODEL_DIR` at these absolute paths. The serving process itself uses the ordinary Python 3.11 API environment. Start it behind the host's authenticated TLS ingress:

```sh
.venv/bin/python -m uvicorn sada.audio.worker:app --app-dir apps/api --host 127.0.0.1 --port 8001 --workers 1
```

| Stage | Provisioned GPU worker requirements |
| --- | --- |
| ASR | `Systran/faster-whisper-small@536b0662742c02347bc0e980a01041f333bce120`. Use the measured Python 3.12.12 profile, faster-whisper 1.2.1, CTranslate2 4.6.0, CUDA 12 and cuDNN 9. Set the GPU host library search path so the worker can load libcublas and libcudnn. Mount model.bin, config.json, tokenizer.json and vocabulary.txt. |
| Authenticity | `ArabicSpeech/ArA-DF-Baseline@31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37`. Python 3.10.19, torch and torchaudio 2.8.0+cu126, torchvision 0.23.0+cu126, DeepFense commit `3f2fe1146c48ea4bacc480dd96d806b6c72c09cf` with its vendored Fairseq loader. Mount best_model.pth, xlsr2_300m.pt, config.yaml and run_inference.py. The two weights alone total 7.60 GB. |

The [pinned package profiles and experiments](../kaggle/README.md) record the measured versions and scratch-space preflights. Size GPU memory for overlapping stages and allow for loading and hashing cold assets per request. This initial adapter starts an isolated subprocess for each stage and applies a ten-minute subprocess deadline.

Each `POST /worker/v1/asr` or `POST /worker/v1/authenticity` carries the original bytes, their SHA-256 and a worker bearer token. The worker authenticates, validates the bytes, verifies the matching digest and returns it with a typed JSON result. Each worker instance accepts one request per stage at a time. The API checks the returned digest, expected model revision and result schema. Worker failures produce independent stage errors. Keep proxies and application logs free of bodies, tokens and transcripts. The tested Kaggle sessions remain batch evaluation environments.

## Hosting options reviewed on December 5, 2026

- **Modal Starter** lists $30/month of included compute, with billing possible above that amount. A scale-to-zero custom worker is a candidate for an approved pilot. Measure cold model loading and confirm credit eligibility and storage charges before enabling it. [Modal pricing](https://modal.com/pricing)
- **Runpod Serverless Flex** supports per-second billing, custom containers and scale-to-zero workers. Its published entry price for the 16 GB class is $0.58/hour. An adapter or load-balancing endpoint must expose the private HTTP protocol. Include volume and cold-start costs in a pilot estimate. [Runpod Serverless](https://www.runpod.io/product/serverless)
- **Hugging Face ZeroGPU** offers shared, quota-based access for Gradio Spaces. Check the updated personal hosting eligibility in [Phase 4](phase-4.md). The SDK and quota restrictions make it a poor fit for the two isolated interpreters and private worker protocol. [ZeroGPU requirements](https://huggingface.co/docs/hub/spaces-zerogpu)

## Verification

All 80 lightweight tests passed locally on December 5. The suites covered 23 API and provider tests, 39 Kaggle workflow tests, six isolated CPU audio tests and 12 frontend tests. Both contract drift checks, the frontend typecheck, the production build and `pip check` passed. A headless Chrome upload through the production Next.js proxy reached all three terminal states with disabled audio providers. At 360 px the page had one result column, an RTL editor and no horizontal overflow. At 1280 px it had two result columns. Starlette emitted a deprecation warning for its httpx-backed test client.

The standalone detector notebook now uses the same verified pip bootstrap as the measured unified notebook. The fresh-worker regression passed with the other 25 Phase 2A workflow tests on the dedicated fix branch at `75e7d5f`. The Phase 2B acquisition kit and tooling are a separate commit, `e566886`. The review of draft [PR #2](https://github.com/MohamedMigo/sada-shield/pull/2) found successful [CI on its published head](https://github.com/MohamedMigo/sada-shield/actions/runs/47161706540), `d28684f`. Publishing the local fix would trigger a new CI run.

From `apps/api` with the API environment active, run `python -m unittest discover -s tests -v` and `python -m scripts.export_openapi --check`. With the existing isolated CPU audio interpreter run `python -m unittest experiments.audio.test_audio -v`. From the repository root run `python -m unittest discover -s kaggle -q`, `npm run contracts:check`, `npm test`, `npm run typecheck` and `npm run build`. The worker contract tests use generated tones and clearly scoped test doubles. They require neither GPU assets nor an external service.

One real local integration run on December 5 used the existing Google FLEURS `ar_eg/test` recording `10019390257075855641.wav` (CC BY 4.0, 8.16 s). Upload through completion took 12.08 s. Tiny took 11.31 s to return an Arabic transcript, AASIST-L took 4.89 s and classified the initial 4.0375 s as bona fide, and the existing fraud classifier took 0.024 s and labeled the transcript scam. Stage times include model preparation and overlap. The FLEURS passage has no fraud annotation. These observations verify the wiring on one public input. [Clip revision, attribution and license](phase-2a.md)

The December 3 measured Kaggle source fingerprint remains `456f8c66591fd4460a6aa2b73cbda66e9206dc843a26e853b580d82b75f2ac6d`. The separately preserved Phase 2B code input has fingerprint `08e35ff6752aa3fca70726df47c1a0819fea6b40c0dc2eec0b7b203c1a439651`. The remote protocol has local contract coverage. A live GPU-worker smoke test, approved hosting and the consented, annotated Egyptian call cohort remain outstanding. [Original measurements](phase-2a-closeout.md) · [Acquisition requirements](phase-2b-acquisition.md)
