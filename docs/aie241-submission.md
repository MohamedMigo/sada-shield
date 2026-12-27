# SADA Shield · AIE241 final submission

26 December 2026 · Four team members · Local demonstration and source review

**Ready for a supervised classroom demonstration.** The main result is an inspectable Arabic text classifier. A similarity to a simulated scam, a low scam score or a detector output cannot establish a caller’s identity, intent or safety. This project has no independent real-call accuracy estimate.

## Presentation

On the provisioned Windows computer, double-click [Start-Submission.cmd](../Start-Submission.cmd). If the managed demo is already running, use [NLP Explorer](http://127.0.0.1:3000/nlp) directly. Wait for startup confirmation. Keep the launcher open. The worker logs identify the hardware actually selected. Models can unload after two minutes of inactivity. Use **Live → Settings → Warm up live models** before presenting after a long pause. Qwen also loads on demand.

| Suggested speaker | Demonstration | Point to explain |
|---|---|---|
| 1 · Data and normalization | In Explorer choose Request, then Explore text. Compare original and normalized Arabic. | ASLC-448 v5 contains simulated transcripts. Normalize character variants, remove marks and mask digits. Keep negation. Group related examples before splitting. |
| 2 · Representation | Inspect tokens, unigrams, bigrams and outlined missing terms. | Each active training term has a column. Use sublinear term frequency, smoothed inverse document frequency and L2 normalization. The full saved vector has 9,224 columns. |
| 3 · Decision | Inspect the signed coefficient products and intercept. Change to Warning and repeat. | Add the contributions to the intercept to recover the logit. Apply the sigmoid. The baseline selects scam above 0.5. No known terms means abstention. A quoted request may still activate scam features. |
| 4 · Evaluation and application | Compare CAMeLBERT-DA, download the PDF and show tab history. Open Audio analysis → Advanced Demo → Load demo sample → Analyze recording. | The experimental model has a different threshold. The advanced sample uses verified saved evidence. Editing the text invalidates a mismatched comparison. Voice authenticity is independent. |

For a live demonstration use only consented speech. Open [Live](http://127.0.0.1:3000/live), select the physical microphone, allow access and check the moving meter. Run the local microphone test, speak an invented sentence, play it back and confirm it is audible. Start a fresh analysis, speak for at least eight seconds and stop normally. Check the transcript and timeline. If input stays silent use the [microphone guide](microphone.md) or the authorized advanced sample. Never pass saved outputs off as live. Close the tab or clear History before the next demonstration.

## What runs where

```mermaid
flowchart LR
  M[Arabic message] --> E["POST /api/v1/fraud/explain"]
  E --> V[Saved TF-IDF vectorizer]
  V --> L[Logistic regression and signed contributions]
  M --> C[Optional CAMeLBERT comparison]
  A[Live microphone] --> W[Whisper Small]
  W --> T[Arabic transcript]
  T --> V
  A --> D[Independent AASIST-L diagnostic]
  U[Local upload] --> B[Whisper Tiny and editable transcript]
  B --> V
  U --> D
  L --> R[Tab history and PDF]
  C --> R
  D --> R
```

The Explorer uses the same fitted pipeline as `POST /api/v1/fraud/predict`. The new read-only operation exposes active weights, terms and the decision. A classified response can be compared through `POST /api/v1/fraud/experimental`. Storage availability is checked via `GET /api/v1/health`, worker status via `GET /api/v1/live/status`. The demo binds to loopback. [Architecture](architecture.md) and [model cards](model-cards.md) contain the earlier research history.

## Model configuration

All paths below are relative to `apps/api`. Supply authorized copies only. A public source checkout intentionally lacks the private artifacts. No model download is part of startup.

| Component | Required files and behavior |
|---|---|
| Saved text classifier | `data/models/fraud-baseline.joblib`, SHA-256 `ce8a7162dd6fcad07219720fbff61ebc3440308188c8e05bcedb0037e67622c0`. Only load the trusted original. The launcher checks this digest. |
| Historical audit | Download the unchanged original [ASLC-448 v5 workbook](https://data.mendeley.com/datasets/p384bgyzz3/5) following [the dataset guide](phase-1a.md). Credit Mohammed Tawfik, CC BY 4.0, DOI `10.17632/p384bgyzz3.5`. Store as `data/aslc448/arabic_scam_dataset_complete.xlsx`, SHA-256 `c797ac903e06834ed2b4bbbd71463bdfa2cac1529a2e4b50b89fb2c47f996ee6`. The saved verification needs both files. |
| Local uploads | `data/phase-2a/venv`, `whisper-tiny` and `aasist-l` under `data/phase-2a`. See [isolated requirements](../apps/api/experiments/audio/requirements.txt). |
| Microphone | The provisioned demo detects `data/live/whisper-small` and verified `data/live/cuda12`. Automatic GPU selection can fall back to CPU. Check the actual device before claiming GPU use. |
| Optional comparison | `data/live/camel` contains the original epoch-3 export. Its frozen score cutoff is 0.9995236396789551. [Verification and original experiment](aslc-legacy-benchmark.md). The optional private import uses `SADA_CAMEL_NOTEBOOK` or ignored `data/camel-import/kaggle-notebook.txt` for the authorized owner/slug. No credentials belong in either. |
| Assistant | `data/live/qwen` and `data/live/qwen-runtime` enable constrained Qwen2.5-0.5B-Instruct CPU follow-ups. Deterministic safety guidance and locally synthesized speech remain separate. |
| Advanced Demo | The issued sample WAV plus three hash-pinned private JSON results for Whisper Small, ArA-DF and CAMeLBERT. [Evidence and requirements](phase-4.md). An altered recording cannot reuse this evidence. |

For a fresh checkout use [the setup instructions](../README.md#run-locally). The public [classroom exercise](../README-NLP.md) uses 32 fictional training examples and 16 diagnostic examples. It can be run independently. On the provisioned laptop use `nlp.py --saved`, `demo.py --saved` or the default saved notebook setting. These routes never refit the baseline. Classroom tests fit only small, disposable test fixtures.

## Verification results

For the final 299-test run, alternate ports and cold start, see [the context handoff](context-handoff.md). The following results describe the earlier course snapshot.

**287 distinct automated tests passed** across the educational tests (14), API (73), browser-component tests (50), audio experiments (6) and Kaggle tooling (144). The main Kaggle environment passed 139 and skipped five Streamlit tests. The five passed in the separate Streamlit environment. Both contract checks, strict TypeScript and the Next.js production build passed. The source-only check runs in an empty directory without assets. Its minimal environment skips the five Streamlit tests, which require the separate installation. The Starlette test-client deprecation warning is nonblocking.

The [read-only replay](../verify_nlp.py) checked all 448 rows against the original workbook, split IDs, fitted features and scores. Split counts were 267 training, 90 validation and 91 historical test. The model reproduced validation matrix `[[45,0],[0,45]]` and test matrix `[[45,0],[0,46]]` in non-scam/scam order. Test precision, recall and F1 were 1.0 with zero abstentions. These are historical simulated-data results. They do not measure fraud detection on genuine calls.

### Updated classroom and website comparison

Use the [two-message exercise](../README.md#compare-two-messages-for-lectures-47) or [the CLI walkthrough](../README-NLP.md). The following checks use **ابعتلي كود التحقق دلوقتي** and **لو حد قال لك ابعتلي كود التحقق دلوقتي اقفل المكالمة**. Both classify as scam language in both pipelines. The second message is a warning, illustrating the limits of lexical features.

| Execution | Request score | Warning score | Change in percentage points | TF-IDF cosine |
|---|---:|---:|---:|---:|
| Fictional classroom model | 0.591568 | 0.536377 | −5.5 | 0.776099 |
| Saved application model | 0.593160 | 0.619047 | +2.6 | 0.823010 |

The course command reproduced the supplied classroom example output. Both interactive commands accepted Arabic input and declined an unknown term. All five notebook cells ran in saved mode without fitting. The browser used the same fitted sparse columns for cosine and displayed the same score change as the website client. The optional self-attention matrix is a fixed mathematical exercise independent of TF-IDF and CAMeLBERT.

### Six fresh diagnostic messages

The [browser script](../scripts/check-nlp.cjs) supplies exact fictional Arabic text. Normalized exact overlap was zero across 448 ASLC, 24 frozen VISHGUARD and 48 classroom records. This check cannot exclude semantic overlap. The messages have no independent labels. Each model ran locally on the submitted text. These are uncalibrated scam scores rounded to seven decimals.

| Input context | Active terms | TF-IDF + LR | CAMeLBERT-DA |
|---|---:|---|---|
| Everyday conversation | 1 | 0.5656091 · scam | 0.4429793 · non-scam |
| Banking service | 10 | 0.3899631 · non-scam | 0.8382924 · non-scam |
| Fictional direct request | 13 | 0.6278734 · scam | 0.9995678 · scam |
| Negation | 12 | 0.6038729 · scam | 0.9995092 · non-scam |
| Quoted warning | 8 | 0.6113624 · scam | 0.9994990 · non-scam |
| Ambiguous message | 8 | 0.5704606 · scam | 0.9801577 · non-scam |

The models disagreed on four messages. The baseline flagged a benign-looking message with one recognized term. Negation and quotation were close to the transformer cutoff. Neither the difference in labels nor the raw score magnitudes demonstrate model superiority.

### Browser and audio checks

- Headless Chrome passed the Explorer, text, live, assistant, two-turn hands-free, advanced comparison, microphone and latency checks. Desktop and narrow layouts, theme persistence, tab history, playback, transcript corrections and PDF generation worked. A long PDF spanned four pages. The separate saved text demo passed direct request, quotation, ordinary text and clear controls.
- The virtual microphone used licensed FLEURS read speech and a separate silence control. The browser captured at 44.1 kHz, the context ran at 48 kHz, and the service received 16 kHz PCM. Five first-loud-signal-to-caption trials ranged from 812 to 989 ms on this setup. The Windows default input reported unmuted at 88%. **No physical microphone recording was performed.**
- Whisper Small used CUDA on the RTX 3050. AASIST-L labeled all four scored windows of one known human control as spoof. Two other windows lacked sufficient audio. This is a failure example. Keep authenticity experimental and avoid using the detector to judge a speaker.
- Qwen emitted actual constrained follow-ups. The local Microsoft Hoda Arabic voice completed a spoken reply. Interrupted playback emitted browser cancellation/error events. Recognition of the synthetic Arabic question contained errors. The synthetic question is excluded from human-speech evidence.

## Reproduce and review

Run from the repository root with the existing Python environments and installed Node dependencies. For the authorized local browser checks, the existing test harness uses Playwright Core 1.56.1 under `kaggle/dist/browser-test/node_modules` and Chrome. The local test audio, optional MP3 and Hoda question are excluded from the submission. See [microphone setup](microphone.md).

```powershell
.\.venv\Scripts\python -m unittest -v test_nlp
.\.venv\Scripts\python nlp.py --saved
.\.venv\Scripts\python -m unittest discover -s kaggle -q
py -3.11 -m unittest discover -s kaggle -p test_review_streamlit.py -q
Push-Location apps/api
..\..\.venv\Scripts\python -m unittest discover -s tests -q
..\..\.venv\Scripts\python -m scripts.export_openapi --check
.\data\phase-2a\venv\Scripts\python -m unittest experiments.audio.test_audio -q
Pop-Location
npm.cmd run contracts:check
npm.cmd test
npm.cmd run typecheck
npm.cmd run build
.\Start-Submission.cmd --check
```

Start the demonstration before running these browser checks. Use a second PowerShell window. Only point the MP3 setting at the authorized local test file.

```powershell
$env:SADA_REQUIRE_SMALL = "1"
$env:SADA_REQUIRE_PHASE7 = "1"
$env:SADA_TALK_TWO_TURNS = "1"
$env:SADA_DEMO_MP3 = "kaggle/dist/browser-test/sample.mp3"
node scripts/check-course.cjs
node scripts/check-nlp.cjs
node scripts/check-context.cjs
node scripts/check-live.cjs
node scripts/check-assistant.cjs
node scripts/check-talk.cjs
node scripts/check-demo.cjs
node scripts/check-advanced.cjs
node scripts/check-microphone.cjs
node scripts/check-latency.cjs
```

**Source provenance.** The classroom files originate from `aie241/nlp-final` at `b665db1a7d2150a6caba1e85242196a520f96b5d`, updated through `9ebf6ecafa47333df3c1bdbf5244647a2cb0dfd2`. The `aie241/context-submission` snapshot incorporates the advanced application and [context evaluation](context-evaluation.md). Its history starts at the reviewed source snapshot to exclude private development history. The model artifacts and original recordings remain private.
