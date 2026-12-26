# SADA Shield · Phase 4 demonstration and handoff

13 December 2026 · **GO for a supervised competition demonstration.** Live Local and Advanced Demo passed browser checks with the licensed recording. The three larger models ran on Kaggle. This application displays those saved results only for matching inputs. Arbitrary live GPU inference still needs an authorized worker. Independent evaluation and multi-user deployment remain open. See the [model cards and exact hashes](model-cards.md).

## Start the tested demonstration

Use the provisioned Windows workspace with Python 3.11, Node 24, the existing dependencies and original ignored data. From the repository root in PowerShell run the following commands. `-CheckOnly` exits after verification. The second command starts the API and optimized web server. Use `-Rebuild` on the first launch after a source update. The plain launcher reuses the build.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start-Demo.ps1 -CheckOnly
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start-Demo.ps1 -Rebuild
```

Open [Audio analysis](http://127.0.0.1:3000/audio). Leave the terminal open and press Ctrl+C there to stop both processes. The launcher checks that ports 3000 and 8000 are free, binds to loopback, and uses `apps/api/data/phase4-demo.sqlite3`. The application needs no GPU, cloud credentials, network inference or model downloads during this presentation. If the app is already running, use its URL directly.

### Presentation sequence

1. Select **Advanced Demo**, then **Load demo sample**. Play or seek in the waveform. It displays peaks decoded from the actual recording. The sample is a 522,298-byte Google FLEURS Arabic WAV under CC BY 4.0. It has no fraud label.
2. Select **Analyze recording**. Explain that Whisper Small and ArA-DF produced saved results on Kaggle. The server rechecks the submitted WAV. The local TF-IDF baseline runs live on the exact saved transcript. The experimental comparison loads only for the matching text.
3. Read both language decisions. TF-IDF flags scam language at 0.5829290. CAMeLBERT returns non-scam because 0.9593603 is below the validation threshold 0.9995236. These uncalibrated scores use different rules. There is no ground truth here to resolve the disagreement. The independent voice output is bona fide for the first 4.0375 s. It cannot establish identity or intent.
4. **Download PDF** before editing. Correct a recognition error in the RTL editor, then **Reanalyze fraud**. Draft text hides the prior text cards and export. The new revision runs TF-IDF and clears a mismatched CAMeLBERT result. Original ASR and voice evidence remain unchanged. Review the two snapshots under **History**.
5. Switch to **Live Local** to analyze the same sample or another authorized WAV or MP3 (8 MiB, five minutes maximum). Whisper Tiny, AASIST-L and TF-IDF run on the CPU. Switching modes clears the current editor and job selection. Completed history is scoped to this tab. The theme button remembers the display preference.
6. **Text analysis** accepts new Arabic inputs for live TF-IDF. Optional comparison in the demo accepts only the exact original Whisper text. **Models** distinguishes the legacy benchmarks from the saved demonstration. Clear history and protect exported reports after presenting.

### Required private files

The [launcher](../Start-Demo.ps1) starts [scripts.demo](../apps/api/scripts/demo.py), which checks the trusted baseline `apps/api/data/models/fraud-baseline.joblib`, the Phase 2A CPU interpreter and pinned assets in `apps/api/data/phase-2a/`. The [profile handler](../apps/api/sada/audio/demo.py) uses the exact filenames under `apps/api/data/` listed in the [evidence table](model-cards.md#verified-hosted-product-evidence). The public WAV is `phase-2a/samples/human-0.wav`. Preserve all bytes and the original case. The mode is disabled if any saved output fails verification. The sample endpoint refuses missing or modified content independently. Use the original private files to resolve a mismatch. Never regenerate JSON from reported numbers.

A clean clone requires [one-time dependency setup](../README.md#run-locally) and authorized restoration of these private inputs. The regular API starts without them and uses its configured providers. The demo does not modify `.env`. Diagnostics are available through [profiles](http://127.0.0.1:8000/api/v1/audio/profiles) and [API/SQLite health](http://127.0.0.1:8000/api/v1/health).

## System and data flow

```mermaid
flowchart LR
    U["Browser · RTL editor and playback"] --> N["Next.js same-origin routes"]
    N --> A["FastAPI /api/v1"]
    A -->|text| F["TF-IDF + logistic regression"]
    A -->|explicit comparison| C["CAMeLBERT-DA · experimental"]
    A -->|validated temporary audio| J["Single-process audio jobs"]
    J --> S["ASR provider"]
    J --> V["Authenticity provider"]
    S -->|Arabic transcript| F
    J --> D[("SQLite · token digest and job state")]
    S -.-> P["Selected local, private worker or exact batch result"]
    V -.-> P
    C -.-> Q["Private worker or exact batch result"]
    U --> H["Tab history and private PDF"]
```

```mermaid
sequenceDiagram
    actor Analyst
    participant API
    participant ASR
    participant Voice
    participant Fraud
    Analyst->>API: POST /audio/analyses with profile and WAV or MP3
    API-->>Analyst: 202 with ID and private job token
    par Transcription
        API->>ASR: Original audio
        ASR-->>API: Text or explicit failure
        opt Usable text
            API->>Fraud: Score current revision
        end
    and Independent detector
        API->>Voice: Original audio
        Voice-->>API: Window, raw logits and decision or failure
    end
    Analyst->>API: GET job with bearer token
    API-->>Analyst: Independent stage states and evidence
    Analyst->>API: PUT transcript with base_revision
    API->>Fraud: Clear old comparison and score new text only
    opt Advanced Demo and matching text digest
        API->>API: Verify saved CAMeLBERT result
    end
    API-->>Analyst: Updated revision, original voice result retained
```

- [Versioned OpenAPI](../packages/contracts/openapi.json) and [generated TypeScript](../packages/contracts/api.d.ts) cover `POST /api/v1/fraud/predict`, `POST /api/v1/fraud/experimental` and the [job operations](phase-3a.md#jobs-and-retention). In Advanced Demo, the comparison is part of the audio job for the matching revision. Text-only comparison receives the exact submitted text. Failure leaves the baseline intact. No combined risk score is computed.
- The API validates containers, size, signal and decoded duration, streams to private temporary storage and removes the file after processing. A crash may require operator cleanup. It retains transcript and job evidence for one hour after the last update, sweeps every minute and cleans expired records at startup. Use one Uvicorn worker. A refresh loses the in-memory job token. No user accounts, durable distributed queue or public ingress are included.
- Browser `sessionStorage` keeps at most 20 snapshots including transcripts, model versions and results. Reads prune entries older than one hour. The history omits tokens, filenames and media. It is unencrypted. Clearing it does not erase the server record or downloaded PDFs. PDF generation is client-side. Arabic lines use browser-shaped images for correct RTL display, so Arabic in these PDFs is not searchable. Treat reports, screenshots, saved JSON and local databases as sensitive.
- Use redacted, authorized material. Remote audio stages receive the recording. The remote comparison receives the transcript on explicit request. Keep the application on loopback unless an approved authenticated gateway, retention policy, abuse controls and data permissions are in place.

## Choose the inference profile

The launcher already selects both profiles. To run a different batch or a remote worker, stop it, edit the ignored `apps/api/.env` using [the template](../apps/api/.env.example) and run the ordinary API from the repository root. Restart after changing settings. Process environment values take precedence.

```powershell
.\.venv\Scripts\python -m uvicorn sada.main:app --app-dir apps/api --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

| Stage | Local demo | Saved Kaggle / live private worker | Required model identity |
| --- | --- | --- | --- |
| Fraud language | TF-IDF + logistic regression | Same local default | `aslc448-v5-tfidf-lr-v1` |
| Optional comparison | Disabled | Private CAMeLBERT-DA epoch 3 | `9e0145232707c122798662e8f45543646b8e6d619d0d301ca1b69db975b60fe6` |
| Arabic ASR | Whisper Tiny | Whisper Small | `536b0662742c02347bc0e980a01041f333bce120` |
| Voice | NAVER AASIST-L | ArA-DF, provisional | `31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37` |

Choose `disabled`, `local`, `remote` or `batch` independently for each audio provider. CAMeLBERT accepts `disabled`, `remote` or `batch`. For example use the [local audio settings](phase-3a.md#run-locally) with a batch comparison. Missing providers never switch models automatically. The worker and saved responses bind inputs to SHA-256 digests, expected versions and typed results. Detector logits are uncalibrated. The detector observes at most the initial 64,600 samples at 16 kHz (4.0375 seconds).

### Zero-budget GPU option · private Kaggle batch

Use this for a known demonstration input if the account has free GPU time. No public endpoint, tunnel or training stage is needed. The three original hosted outputs were verified on 13 December. The competition demo needs no rerun. These reproduction instructions cover a separately authorized new input. Do not reuse benchmark aggregates as input-specific predictions.

1. The three private code inputs are staged together under `kaggle/dist/phase4-input/` on this workspace. On a fresh clone, generate the TXT using `.\.venv\Scripts\python kaggle/training_bundle.py bundle` and verify all hashes before use. Use the existing [unified training notebook](../kaggle/SADA_Shield_Model_Training.ipynb) privately. Add the previously verified `kaggle/dist/sada-training-source.b64.txt`, [product_batch.py](../kaggle/product_batch.py) and, for comparison, [camel_infer.py](../apps/api/sada/modules/fraud_nlp/camel_infer.py) as private code inputs. Preserve original LF bytes. The TXT SHA-256 is `c001a4c74094e7b19ef80b3a7f516321afdb8201addaf70b70b3d0d1d3a54d5f`. The decoded ZIP is `466510f80e066e1c026ff1195a9d24224746035c42b92580c49d0f03c0eafa12`. The adapter verifies the classifier script against `f35fb8f7be113c379c837701d9280f2d8c4e01e51208e42a16a4ad672b9b9d2a`.
2. Attach one authorized public WAV/MP3 or an exact UTF-8 Arabic TXT up to 8,000 characters. Preserve whitespace, including any terminal newline. For CAMeLBERT, attach the existing private Kaggle export as input and locate `legacy_export/563fc459e76612331c14ec60f1b1282df99881b418024c3a18cb11214e9561b5/model/`. Keep weights in the cloud. The evidence has no saved version URL or weights. A fresh hosted CAMeLBERT run requires that folder. The local demo reads the verified saved result.
3. Use a fresh private T4 session with Internet for setup, preferably one session per model. In cell 2 leave `MODE = "preview"` and `EXPECTED_SOURCE` unchanged, set `SOURCE_PATH` to the exact copied `/kaggle/input/.../sada-training-source.b64.txt` path. Run cells 2 and 4, counting markdown. Keep training and test switches off.
4. In one temporary cell use the following code. Replace the placeholders with paths copied from Kaggle. Select **one** model. Only change `APPROVED` after checking the input rights, dependency terms, free quota and space. Small needs a 483,546,902-byte checkpoint, 3 GiB free GPU memory and 6 GiB scratch for installation. ArA-DF needs about 7.60 GB of weights, 8 GiB free on one GPU, 10 GiB host RAM and 14 GiB scratch at install. The isolated classifier worker requires 8 GiB GPU and 10 GiB scratch to install. All large files stay on the hosted machine.

```python
import hashlib, runpy
from pathlib import Path

source = activate_source(EXPECTED_SOURCE, SOURCE_PATH)
script = Path("/kaggle/input/<code>/product_batch.py").resolve(strict=True)
expected = "e853812543500d6d31a4c660619ec242162f4c710b02c94dc0b88293151a2902"
if not script.is_relative_to(Path("/kaggle/input")) or hashlib.sha256(script.read_bytes()).hexdigest() != expected:
    raise ValueError("Untrusted batch adapter")
run_product = runpy.run_path(str(script))["run"]
model = "small"  # or "aradf" on the same audio, or "camel" on exact text
APPROVED = False
options = {}
if model == "camel":
    item = "/kaggle/input/<authorized-text>/<exact-transcript>.txt"
    options = dict(folder="/kaggle/input/<private-export>/<path>/model",
                   camel_code="/kaggle/input/<code>/camel_infer.py")
else:
    item = "/kaggle/input/<authorized-audio>/<recording>.wav"
run_product(source, model, item, authorized=APPROVED, install=True, **options)
```

5. Preserve `/kaggle/working/sada-<model>-<input SHA-256>.json`. Copy the **printed result SHA-256** directly from the trusted session separately. Transfer only the small JSON privately to `apps/api/data/`. For Small and ArA-DF use byte-identical audio. For CAMeLBERT use exactly the text shown in the submitted revision. The adapter refuses to overwrite an existing output.
6. Configure only the completed stages as shown below. Substitute the actual filenames and corresponding **result** hashes. Restart the regular API and submit the matching input. The page and report identify saved inference. A different file or corrected text requires a new matching result for that batch stage. The live local fraud model can still reanalyze edits. SHA-256 pins detect changes but do not authenticate an untrusted publisher.

```dotenv
SADA_ASR_PROVIDER=batch
SADA_ASR_BATCH=data/<small-result>.json
SADA_ASR_BATCH_SHA256=<copied-small-result-hash>
SADA_AUTHENTICITY_PROVIDER=batch
SADA_AUTHENTICITY_BATCH=data/<aradf-result>.json
SADA_AUTHENTICITY_BATCH_SHA256=<copied-aradf-result-hash>
SADA_CAMEL_PROVIDER=batch
SADA_CAMEL_BATCH=data/<camel-result>.json
SADA_CAMEL_BATCH_SHA256=<copied-camel-result-hash>
```

### Temporary live worker

Use an approved institution or team GPU with an authorized operator and private network. The [Whisper Small model card](https://huggingface.co/Systran/faster-whisper-small) lists MIT and the [ArA-DF publisher](https://huggingface.co/ArabicSpeech/ArA-DF-Baseline) lists Apache-2.0. Review the underlying checkpoint and dependency terms, attribution and competition permissions separately. Keep ArA-DF off until cleared. Use only trusted pinned detector weights because its publisher loader deserializes Python objects. Keep private model files on authorized cloud storage.

1. Follow the [isolated GPU profiles](../kaggle/README.md) and [worker configuration](phase-3a.md#optional-private-gpu-worker). Mount verified model folders read-only. The live worker fetches nothing. Set absolute `SADA_ASR_PYTHON` and `SADA_ASR_MODEL_DIR` paths for Small and `SADA_AUTHENTICITY_PYTHON` and `SADA_AUTHENTICITY_MODEL_DIR` for ArA-DF. Use separate environments with appropriate CUDA library paths. The detector requires CPython 3.10.19, PyTorch and torchaudio 2.8.0+cu126, torchvision 0.23.0+cu126 and DeepFense `3f2fe1146c48ea4bacc480dd96d806b6c72c09cf`.
2. For authorized access to the saved classifier set `SADA_CAMEL_MODEL_DIR` to the original six-file model directory and `SADA_CAMEL_PYTHON` to its interpreter on the worker. Reference environment is Python 3.11.13, torch 2.8.0+cu126, transformers 4.55.4, tokenizers 0.21.4 and safetensors 0.6.2. [Classifier code](../apps/api/sada/modules/fraud_nlp/camel_infer.py) hashes the files, loads offline, checks class order and pools logits over up to three 256-token windows. The original validation threshold is `0.9995236396789551`. No fitting occurs.
3. Inject the same random high-entropy `SADA_WORKER_TOKEN` through each host's secret store. Behind a private TLS gateway on the worker run the following command with the standard API environment.

```sh
.venv/bin/python -m uvicorn sada.audio.worker:app --app-dir apps/api --host 127.0.0.1 --port 8001 --workers 1 --no-access-log
```

4. On the application host set `SADA_WORKER_URL` to the approved HTTPS origin. Set `SADA_ASR_PROVIDER=remote`, `SADA_AUTHENTICITY_PROVIDER=remote` and `SADA_CAMEL_PROVIDER=remote` only for stages mounted and authorized. Restart the ordinary API. Test a licensed sample and an altered transcript, confirm versions and live mode, then stop the worker and revoke credentials after the demo. Avoid logging requests, bodies or tokens. Allow for cold loads and overlapping GPU allocations. A live GPU run of this integration remains outstanding.

### Hosting decision · checked 12 December 2026

| Option | Practical use |
| --- | --- |
| Existing CPU assets | Working now with zero additional spend. Suitable for arbitrary authorized local inputs. |
| Private Kaggle | Manually start the batch above when free GPU quota is available. Keep the private model in Kaggle. No permanent hosting or public server. |
| Borrowed GPU | A temporary worker can handle new inputs live if access, terms and capacity allow. No such host was connected. |
| [Hugging Face ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) | Eligible personal accounts in good standing, with verified email and older than 30 days, can host up to two free Spaces. The listed free-user quota is five GPU minutes per day. Gradio integration, queueing and isolated runtimes would need separate work. Check [Space creation rules](https://huggingface.co/docs/hub/spaces-overview) before relying on a free CPU tier. |
| [Google Colab](https://research.google.com/colaboratory/faq.html) | Free capacity varies and remote-control and alternate web UI restrictions apply. Exclude from serving. |
| [Modal](https://modal.com/pricing) | Starter lists $30 of monthly compute with metered overage and separate API charges. Out of scope for a strict zero-spend demonstration. |

No cloud resources were provisioned. For a live presentation, rehearse the local profile first. Label any saved Kaggle result explicitly and use the same input.

## Model comparison and data provenance

| Measurement | Evidence and interpretation |
| --- | --- |
| ASLC-448 v5, 267 train / 90 validation / 91 historical test | [Mohammed Tawfik, CC BY 4.0](https://doi.org/10.17632/p384bgyzz3.5). Both systems matched 45 non-scam and 46 scam labels, matrix `[[45,0],[0,46]]`, accuracy, precision, recall, macro F1, PR-AUC and coverage all 1.000. These are original simulated-call labels. Retrospective reports may also be labeled scam. |
| Text cost | TF-IDF averaged 0.781714 ms on CPU with 125,782 package bytes. CAMeLBERT epoch 3 averaged 13.052827 ms on T4 with 437,438,914 bytes and 475,911,168 bytes peak GPU allocation. Different hardware and a reused test set provide no evidence of transformer superiority. [Legacy experiment and receipt](aslc-legacy-benchmark.md) |
| Arabic ASR | [Google FLEURS](https://huggingface.co/datasets/google/fleurs) `ar_eg` test, CC BY 4.0, three read-speech clips, 38.34 seconds. Small made 20/69 word errors (28.99% WER, 1.389 s inference), Base 25/69 (36.23%, 1.419 s). No validation of dialectal conversation or phone noise. |
| ArA-DF | Three FLEURS human recordings and three ASLC OpenAI TTS recordings. TP 3, TN 3, FP 0, FN 0. Source differences and one TTS source confound this tiny experiment. [Audio results, timings and revisions](phase-2a-closeout.md) |
| Independent evaluation | Egyptian calls, human labels, permissions, unseen speakers and generators remain separate [evaluation requirements](phase-2b-acquisition.md). No synthetic text approvals, new thresholds or training decisions were created by the app. |

### Voice v2 diagnostic closeout

**NO-GO for XLS-R training or held-out scoring.** The [final receipt and audit](evidence/voice-final-audit.json) match the [screening record](voice-screening.md) and [acquisition evidence](voice-acquisition.md). Original `sada-voice-final-audit.zip` is preserved byte-for-byte under ignored `kaggle/dist/voice-v2/evidence/e3980499b6a3d575b42780ab3113b4fdcbecdade319a6a60ccaf53c4a8130717/`. The directory name is its SHA-256. The source archive under `kaggle/dist/source-archive/` retains the matching `466510f8…eafa12` notebook and inputs.

Verified both archive members, CRC, the audit payload hash, stage receipt and its link to the source and earlier screen receipt. The review SHA-256 is `8da9dd26305d266d592287a4eda6f7f66ac78cb4308a983142377c288bc701de`. This verifies the metadata chain. The provided audit contains no raw audio to rescore independently.

| Partition | Pairs screened | Duration flags, human / spoof | Clean pairs | Full-window pairs | Admitted recordings |
| --- | ---: | ---: | ---: | ---: | ---: |
| ArVoice train | 64 | 4 / 0 | 60 | 51 | 0 |
| Lingua Libre / eSpeak NG validation | 16 | 0 / 1 | 15 | 0 | 0 |
| Lingua Libre / MBROLA test | 16 | 3 / 12 | 4 | 0 | 0 |
| Total | 96 | 7 / 13 | 79 | 51 | 0 |

Of 192 recordings (96 per class), 172 passed individual technical checks. Excluding both members of 17 affected pairs leaves 158. All 192 remain pending. The one human training speaker and the perfect training-rate shortcut (16 kHz human versus 24 kHz synthesis) defeat attribution to authenticity. The synthetic recording was shorter in all 60 clean training pairs. The recordings share WAV PCM16 encoding. Resampling alone cannot remove original bandwidth differences. No full-window validation or test pair exists. Preserve the controls and research gates separately. The provisional pretrained ArA-DF uses its own weights.

## Verification on this workspace

**182 distinct tests passed** across 31 API, six isolated CPU audio, 20 web and 125 Kaggle workflow tests. The main Python environment passed 120 Kaggle tests and skipped five optional Streamlit tests. All five ran successfully in the local Python 3.11 review environment. OpenAPI drift, generated types, TypeScript and Next.js production build passed. Existing notices include the Starlette test-client deprecation and Next.js experimental proxy timeout.

```powershell
.\.venv\Scripts\python -m unittest discover -s kaggle
py -3.11 -m unittest discover -s kaggle -p test_review_streamlit.py
Push-Location apps/api
..\..\.venv\Scripts\python -m unittest discover -s tests
.\data\phase-2a\venv\Scripts\python -m unittest experiments.audio.test_audio
..\..\.venv\Scripts\python -m scripts.export_openapi --check
Pop-Location
npm.cmd run contracts:check
npm.cmd test
npm.cmd run typecheck
npm.cmd run build
```

For the [real browser smoke test](../scripts/check-demo.cjs), start both demo processes, then run the following with installed Chrome. Set `CHROME_PATH` if installed elsewhere. This uses the existing licensed clip and CPU models. The optional test dependency stays in ignored storage.

```powershell
npm.cmd install --prefix kaggle/dist/browser-test playwright-core@1.56.1 --ignore-scripts --no-audit --no-fund
# Optional licensed MP3 transcode, already available on this workspace
if (Test-Path kaggle/dist/browser-test/sample.mp3) {
    $env:SADA_DEMO_MP3 = "kaggle/dist/browser-test/sample.mp3"
}
node scripts/check-demo.cjs
node scripts/check-advanced.cjs
```

- Headless Chrome exercised text, WAV playback, real model inference, correction, unavailable comparison, session history, PDF export and clearing. One recording submission and one transcript update produced revision 2. An additional local MP3 check and 42 page-width checks (seven routes at 320, 360, 768, 851, 1024 and 1440 px) passed. PDF parsing verified model identifiers, revision, absence of bearer credentials, Arabic image content and a four-page long report.
- On the public FLEURS file `10019390257075855641.wav` (8.16 s), Tiny produced Arabic text and AASIST-L labeled the first 4.0375 s bona fide. The text baseline labeled the machine transcript scam (60.6%). A deliberate UI test replacement with the unrelated appointment sentence above returned non-scam (44.9% scam score). This checks the revision workflow only. The speech sample has no fraud label. Do not present the edited PDF as a faithful transcript.
- The second real browser test compared the full response objects against the three original hashed files. It verified waveform playback, a one-byte WAV change rejected, a changed transcript rescored on CPU, a text-only trailing-space rejection, unchanged voice results and history isolation. Both themes passed 42 layout checks each. Six PDFs were parsed, including the saved comparison and edited revision. Saved CAMeLBERT scores were absent from the edited report.
- Private presentation files are under `kaggle/dist/browser-test/` including `advanced-desktop.png`, `advanced-dark.png`, `advanced-mobile.png`, `advanced-mobile-dark.png` and `advanced.pdf`. Keep screenshots and PDFs outside the public release.
- The browser read verified hosted results locally. No live GPU endpoint was used. See [private export verification](model-cards.md#private-export-verification-boundary) for the missing numbered Kaggle version and the read-only validation cell.

## Consolidation and GitHub release

Local branch review on 13 December 2026 using cached tracking refs. The demo changes share the current working tree with earlier research. Nothing is staged, committed, pushed or merged by the launcher. Verify live GitHub state before publication.

| Local branch or group | Tip | Action |
| --- | --- | --- |
| `main`, `phase-1a/arabic-fraud-baseline` | `188600d`, `dbae517` | Main contains the Phase 1A squash. Preserve the original branch. |
| `phase-2a/audio-feasibility` | `75e7d5f` | One commit ahead of cached `origin/phase-2a/audio-feasibility` at `d28684f`. Check PR #2 and CI on the actual head. The integrated branch already contains the equivalent fix `e0d8ca9`. |
| `phase-2b/expanded-audio-evaluation` | `e566886` | Review acquisition separately. Includes `a311a15`. |
| `phase-3a/audio-analysis` | `f6c5947` | API and audio jobs. Avoid applying the Phase 2A fix twice. |
| `phase-3b/model-training` | `c2f6d87` | Research pipeline and gates. |
| `phase-3b/ai-assisted-review`, `phase-3b/aslc-legacy-benchmark`, `phase-3b/dataset-quality-review`, `phase-3b/professional-review-console` | `0e8c7bb` | Shared tip. Changes in the working tree still require review and commits. |
| `phase-4/product-integration` | `0e8c7bb` | Current working branch, including prior uncommitted work. No release has been published. |

1. Preserve an access-controlled backup of the working tree and ignored evidence separately. Recheck `git status --short --untracked-files=all`, `git diff --stat` and live main/PR ancestry in a clean worktree. Keep every existing branch intact.
2. Review explicit file lists and hunks. Separate the pending Streamlit review and admission work, legacy benchmark and source loader, Voice v2 acquisition/screening and original receipts, then Phase 4 API/worker/contracts, batch adapter/tests, web UI/lockfile and handoff. Include the audit summary with its test. Avoid bulk staging. Preserve source hashes and LF bytes.
3. Inspect staged diffs and run secret scanning on the intended history. Keep raw evidence ZIPs, Kaggle outputs, datasets, grants, personal information, recordings, checkpoints, tokens, model caches, demo SQLite and PDFs private. The local filename, size and common token-pattern check found no flagged files in the proposed tree. It cannot prove absence of secrets.
4. Reconcile older changes with reviewed upstream PRs in dependency order. Use reviewed PRs with fresh CI for each coherent change, including contract regeneration checks and a clean-clone run without assets. Repeat the demo and confirm provider availability and rights before tagging a demonstration release. Require explicit review before any push or merge.
