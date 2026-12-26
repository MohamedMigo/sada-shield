# SADA Shield X · Local intelligence

Local demonstration measured on 13 December 2026. [Aggregate evidence and per-window decisions](evidence/phase-7.json) accompany this report. Preserve the [earlier CPU run](phase-6.md) and the separate hosted batch evidence. No new classifier training or independent real-call accuracy study was conducted.

## Run the provisioned Windows machine

From the repository root, run the following commands in PowerShell.

```powershell
# Start in the SADA Shield repository root
$env:SADA_LIVE_WHISPER = 'small'
$env:SADA_LIVE_ASR_DEVICE = 'auto'
$env:SADA_LIVE_CAMEL = '1'
$env:SADA_LIVE_QWEN = '1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start-Demo.ps1 -Rebuild
```

1. Open [Live](http://127.0.0.1:3000/live). Choose **Warm up live models** before presenting. Inspect the actual device and readiness for each model. Qwen loads on its first turn. Cold starts can take tens of seconds. Unused workers expire after 120 seconds plus up to one cleanup interval.
2. Obtain permission from every speaker. Press **Start microphone** and allow microphone access. Arabic transcription is incremental, in disjoint 4.0375 s windows. The timeline separates capture time from processing latency. TF-IDF and experimental CAMeLBERT score the accumulated recognized text. An utterance can cross a boundary. Review the actual transcript before relying on an explanation.
3. Pause or stop capture before asking a voice question. In SADA Assistant check **متابعة بالمصري مع Qwen محليًا**. Try **ما نتيجة التحليل؟** followed by **طب لو طلب مني كود أعمل إيه؟**. A detected local Arabic TTS voice is required for speech. Use the stop or mute controls as needed. Skip entering any private data.
4. Stop capture and select **Session PDF**. This exports the session evidence, uncalibrated model scores, timing and limitations. Local history, PDFs and screenshots can contain private content. Keep them outside Git.
5. Use [Text](http://127.0.0.1:3000/text) for a new Arabic conversation. Choose **Analyze transcript**, then **Compare CAMeLBERT-DA**. The optional worker operates on the exact text and marks a cached repeat. [Audio](http://127.0.0.1:3000/audio) retains the separate Tiny upload path and exact-identity Advanced Demo path. A mismatched batch result cannot substitute for local inference.
6. Ctrl+C stops the launcher. Omit `-Rebuild` to reuse this build. For CPU-only, set `$env:SADA_LIVE_ASR_DEVICE='cpu'` before launching. To disable experimental text inference or Qwen set the corresponding variable to `'0'`. Strict `cuda` returns an error on failure. Auto mode checks runtime presence and at least 1,600 MiB free, retries once on CPU if CUDA fails, and reports the fallback.

## Reproducibility and budget

The prior Phase 2A/6 environments, licensed samples, authentic baseline and local evidence are prerequisites. No driver installation or global PATH edits. The provisioner checks SHA-256, byte limits and partial downloads. These exact re-verification commands also acquire missing approved assets. Keep Python 3.11 and the existing isolated audio environment. No model loads at install time.

```powershell
Push-Location apps/api
$py = '..\..\.venv\Scripts\python.exe'
$worker = '.\data\phase-2a\venv\Scripts\python.exe'
& $py -m scripts.provision_live camel --approved --from-weight data/camel-import/model.safetensors
& $py -m scripts.provision_phase7 cuda --approved
& $py -m scripts.provision_phase7 rawnet --approved
& $py -m scripts.provision_phase7 qwen --approved
& $py -m scripts.provision_phase7 runtime --approved
Pop-Location
```

| Component | Bytes | Local use |
|---|---:|---|
| CAMeLBERT-DA ASLC v5 epoch 3 | 436,355,056 weights, 437,438,914 total | Original local file plus five receipt-verified configuration and tokenizer files |
| Whisper Small | 486,212,372 | Existing multilingual CTranslate2 artifact at 536b0662742c02347bc0e980a01041f333bce120 |
| NVIDIA wheels | 977,253,057 | CUDA runtime 12.6.77, cuBLAS 12.6.4.1, cuDNN 9.6.0.74, NVRTC 12.6.85 |
| RawNetLite | 986,880 | CPU research comparison only |
| Qwen2.5-0.5B-Instruct | 491,400,032 | Q4_K_M CPU GGUF, 1,536-token context |
| llama-cpp-python 0.3.2 and diskcache 5.6.3 | 3,227,917 | CPython 3.11 Windows wheels in a private target |

The [provisioner](../apps/api/scripts/provision_phase7.py) pins the assets. The [Qwen publisher](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) lists Apache 2.0. The [llama-cpp-python release](https://github.com/abetlen/llama-cpp-python/releases/tag/v0.3.2) is MIT. The release wheel pin is a local SHA-256 of the HTTPS download with release size checked, without a separate publisher signature. Diskcache uses the [PyPI digest](https://pypi.org/project/diskcache/5.6.3/). NVIDIA wheels use official PyPI hashes and vendor terms. Keep all binaries private. The CUDA worker adds only the extracted DLL directories to its own PATH. The API's CPU environment remains unchanged.

[faster-whisper](https://github.com/SYSTRAN/faster-whisper) 1.2.1 uses CTranslate2 4.6.0. The original PyTorch 2.8.0 CPU worker uses Transformers 5.14.1 and NumPy 1.26.4. The corresponding [Windows CUDA 12.6 wheel](https://download.pytorch.org/whl/cu126/torch/) returned 2,915,474,854 bytes by HTTP HEAD. It exceeds the remaining budget. No CUDA PyTorch install or CAMeLBERT GPU measurement. No 7.60 GB ArA-DF download.

## Measurements

### Text on the frozen VISHGUARD cohort

The [v3 source](https://doi.org/10.5281/zenodo.20429763) supplied synthetic scripts with publisher labels, 12 per class. The same 24 inputs scored under both frozen thresholds, with full coverage. The ordered cohort SHA-256 is `0172540f1ab2d3d7d6c14345a8224dbe1aa337a734737f599a259e3b22eaaac2`. The verified CAMeLBERT weight digest is `9e0145232707c122798662e8f45543646b8e6d619d0d301ca1b69db975b60fe6`. Its cutoff remains 0.9995236396789551. Confusion matrices use actual rows, predicted columns and legitimate then fraud order. PR-AUC uses average precision.

| Classifier | Accuracy | Precision | Recall | Macro F1 | PR-AUC | FPR | Matrix | Mean call |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| TF-IDF + LR | 91.67% | 85.71% | 100% | 0.9161 | 1.0000 | 16.67% | [[10,2],[0,12]] | 3.53 ms |
| CAMeLBERT-DA | 91.67% | 91.67% | 91.67% | 0.9167 | 0.9755 | 8.33% | [[11,1],[1,11]] | 92.15 ms |

CAMeLBERT loaded in 7.91 s and warmed in 0.099 s. Its last sampled worker RSS was 755 MiB. CPU call times exclude loading, network and UI. Brier scores were 0.2006 and 0.2073, respectively. Treat scores as uncalibrated. Both models made two mistakes. CAMeLBERT traded one fewer false alarm for one missed fraud example. TF-IDF stays default. Development probes remain separate from VISHGUARD. Of 18 authored probes, 2 have unresolved intent. Among the other 16, both models flagged two warnings. CAMeLBERT missed 3 of 6 direct attempt probes. No threshold tuning or human adjudication occurred.

### Whisper Small on RTX 3050 Laptop, 4 GiB, 16 GB RAM

One existing FLEURS Arabic human read recording, human-1, four consecutive windows including the tail. Beam 1, no previous-window decoding prompt. Timings exclude microphone capture and worker startup. A repeat pair was measured separately from the detector sweep.

| Device | Worker startup | Mean ASR | Mean pipeline/window | Last ASR worker RSS | Device-wide memory used |
|---|---:|---:|---:|---:|---:|
| CPU INT8 | 7.38 s | 2,596 ms | 2,902 ms | 539 MiB | n/a |
| CUDA FP16 | 8.14 s | 290 ms | 615 ms | 1,012 MiB | 1,448 MiB |

Same output hash on both devices. The observed ASR speedup was 8.95× on these four windows. Both had 16 word edits for 30 reference words. A fast response can still include serious transcription errors. WDDM did not expose process VRAM. CUDA reported 2,648 MiB free across the device after processing. These are snapshots, not peaks. Scheduling reserves the live slot for one operation, including microphone chunks, questions, warm-up, optional local text comparison and generation. CPU workers process the same session serially. Do not run simultaneous upload benchmarks in another tab.

### Matched detector diagnostics

The three pinned [FLEURS](https://huggingface.co/datasets/google/fleurs) human Arabic read clips and three [ASLC v5](https://data.mendeley.com/datasets/p384bgyzz3/5) synthetic recordings are from [Phase 2A](phase-2a.md). Never count the latter as genuine calls. Use the original source attribution and restrictions. The [RawNetLite release](https://huggingface.co/SpeechAntiSpoofingBenchmarks/RawNetLite/tree/f37dee3dabef8af2be3e9731d5b6c95d7d486dfc) follows [Andrea Di Pierno's implementation](https://github.com/adipiz99/RawNetLite/tree/fcb0fe8d0f40146d110e322c00a0723ba27d5520) with the [MIT notice](rawnetlite-license.txt). It uses a 64-channel Conv1d, three residual blocks, pooling, a bidirectional GRU and two linear layers. Positive raw logit indicates spoof. No probability calibration. Strict state loading uses weights-only mode.

For each condition, identical full 64,600-sample windows enter both adapters. AASIST-L uses 4.0375 seconds. RawNetLite peak-normalizes each supplied window and observes its first 48,000 samples at 16 kHz. No padding. The telephone stress case filters 300–3,400 Hz, resamples to 8 kHz, applies 8-bit mu-law quantization and returns to 16 kHz. Noise uses deterministic white noise at 12 dB SNR. Counts are per window and correlated within speakers and clips.

| Condition | AASIST-L human false alarms | RawNetLite human false alarms | AASIST-L spoof detected | RawNetLite spoof detected |
|---|---:|---:|---:|---:|
| Clean | 5/8 | 0/8 | 0/12 | 3/12 |
| Simulated telephone | 8/8 | 0/8 | 5/12 | 1/12 |
| Added noise | 8/8 | 3/8 | 8/12 | 4/12 |

Neither model supports a reliable whole-call judgment. Keep AASIST-L diagnostic only. RawNetLite remains outside the product path. Less than two scored windows means insufficient evidence. Conflicting labels mean uncertain. Agreement is descriptive and cannot identify the speaker or prove authenticity. The two classes come from different sources. Codec, subject and generator shortcuts remain possible.

### Bounded Arabic generation

Qwen runs on four CPU threads and produces a constrained Egyptian Arabic follow-up using the current question, up to three prior turns, routed topic and a signal-presence flag. Only the deterministic renderer can cite observed labels, disagreements and terms. The model cannot set a score, send a link, request secrets or promise safety. A finite grammar limits generation to combinations of defensive clauses and questions. The child and parent separately validate every prefix. This sacrifices open-ended conversation for evidence integrity. Speech uses the browser's local Arabic voice. A missing voice gives text only. A missing model or interrupted generation preserves the rule-based answer. Stop cancels the stream and discards the partial reply.

Three CPU development prompts produced 129 tokens at 19.62 tokens/s overall including prompt processing, with 359 ms mean model first-token time excluding cold load. Load took 0.89 s. Maximum observed end-of-turn RSS was 509 MiB. No claim about conversational quality follows from three prompts. Reproduce via the [worker](../apps/api/scripts/qwen_worker.py) using the three input records below.

```powershell
Push-Location apps/api
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
@'
{"question":"هو الصوت ده حقيقي؟","topic":"voice","observed":true,"history":[]}
{"question":"طب أعمل إيه لو طلب مني كود؟","topic":"code","observed":true,"history":[{"question":"هو الصوت ده حقيقي؟"}]}
{"question":"إزاي أتأكد من البنك؟","topic":"safety","observed":false,"history":[{"question":"طب أعمل إيه لو طلب مني كود؟"}]}
'@ | .\data\phase-2a\venv\Scripts\python -u -m scripts.qwen_worker
Pop-Location
```

## Additional conversations and evaluation boundary

No new real telephone audio was acquired or admitted. No fraud labels can be inferred from a corpus title, speaker identity or recording channel. The following are acquisition leads only.

| Resource | Eligible scope and access decision |
|---|---|
| [MagicHub ASR-EgArbCSC](https://magichub.com/datasets/egyptian-arabic-conversational-speech-corpus/) | First no-cost candidate. The catalog lists CC BY-NC-ND 4.0, nine themed Egyptian Arabic conversations, 5.5 hours and only two speaker pairs. Confirm the specific file release, download terms and project noncommercial status before internal use. Keep originals intact. Do not distribute clips or adaptations. These are conversations, without an established telephone channel. |
| [LDC2019S04 CALLFRIEND Egyptian Arabic](https://catalog.ldc.upenn.edu/LDC2019S04) | About 25 hours of historical spontaneous calls in 8 kHz two-channel audio. Access under an applicable LDC agreement only. Check an existing institutional license first. No purchase. |
| [CALLHOME Egyptian Arabic audio](https://catalog.ldc.upenn.edu/LDC97S45) and [transcripts](https://catalog.ldc.upenn.edu/LDC97T19) | Genuine calls. Verify both grants separately. Use [BOLT](https://catalog.ldc.upenn.edu/LDC2025S09) as an alternative edition, never as independent extra speakers or recordings. |
| [QCRI QASR](https://huggingface.co/datasets/QCRI/QASR/blob/main/README.md) | Requested-access Aljazeera broadcast speech. The card lists CC BY-NC 2.0. Check the release agreement and underlying broadcast reuse rights. Only clearly identified conversational segments could form a separate broadcast stratum. Exclude it from real-call counts. |

**Bounded independent pilot.** First inventory rights, evidence of permitted analysis, speaker IDs, collection conditions, annotator access and retention limits. Limit the initial evaluation to at most 12 unique licensed telephone calls and two additional topical conversations, one per disjoint speaker pair. Use at most one 30-second segment per recording, selected by a fixed order of SHA-256 of source release and recording ID before decoding, with the first eligible speech interval as the anchor. Keep source audio private, log every exclusion and do not spread either channel of a call across splits. If individual speaker separation or rights cannot be verified, quarantine the recording. No new large downloads under this approval.

Freeze IDs, hashes, channel identities and versions before any inference. Exclude all known prior training, development or benchmark overlap, including duplicate audio, near-identical scripts, shared speakers or reissues. Unknown pretraining exposure remains a limitation. Separate real calls, themed human dialogues, read speech, authored simulations, synthetic speech and channel perturbations. Require two independent Arabic-speaking reviewers to transcribe and classify context as direct attempt, warning/discussion, legitimate or unresolved, with disagreements separately adjudicated. Never infer a verified crime from the recording alone. No voice cloning or synthetic conversion.

On the same recordings compare WER/CER, keyword retention, disagreement, latency, memory, coverage and abstentions. Compare text models on reference and ASR transcripts separately with frozen cutoffs. Report false alarms by category. Without adjudicated positives, omit fraud recall and PR-AUC. Without verified synthetic speech, omit spoof recall. Report by call and speaker group, with counts and uncertainty. These small groups cannot establish real-world accuracy. No tuning on these samples.

## Verification commands

Run model diagnostics serially with the browser demo stopped to avoid measuring resource contention. Keep the frozen VISHGUARD input in its Phase 6 location.

```powershell
Push-Location apps/api
$py = '..\..\.venv\Scripts\python.exe'
$env:SADA_LIVE_WHISPER='small'
$env:SADA_LIVE_CAMEL='1'
$env:SADA_LIVE_BEAM='1'
$env:SADA_LIVE_CONTEXT='0'
& $py -m scripts.evaluate_calls vishguard --both
& $py -m scripts.evaluate_calls probe --both
& $py -m scripts.benchmark_live --device cuda
& $py -m scripts.benchmark_live --device cpu
.\data\phase-2a\venv\Scripts\python -m scripts.compare_voice
& $py -m unittest discover -s tests -q
& $py -m scripts.export_openapi --check
.\data\phase-2a\venv\Scripts\python -m unittest experiments.audio.test_audio -q
Pop-Location
.\.venv\Scripts\python -m unittest discover -s kaggle -q
py -3.11 -m unittest discover -s kaggle -p test_review_streamlit.py -q
npm.cmd run contracts:check
npm.cmd run typecheck
npm.cmd test
```

Start the demo with `-Rebuild`. In another shell on the provisioned machine, use Chrome with the existing isolated Playwright installation and the synthetic Hoda question prepared by `scripts/prepare-question.ps1`. The MP3 is the existing licensed FLEURS-0 transcode. These checks use virtual microphones only.

```powershell
$env:SADA_REQUIRE_PHASE7='1'
$env:SADA_REQUIRE_SMALL='1'
$env:SADA_DEMO_MP3='kaggle/dist/browser-test/sample.mp3'
node scripts/check-live.cjs
node scripts/check-assistant.cjs
node scripts/check-advanced.cjs
node scripts/check-demo.cjs
```

**Results.** 60 API, 6 audio, 32 frontend and 129 Kaggle tests passed. Five of the 129 skipped in the minimal environment and passed under the separate Streamlit interpreter. Both contract checks, type checking and the Next.js production build passed. The FastAPI test client emitted a deprecation warning concerning httpx. No paid infrastructure, driver changes or private audio uploads.

The desktop test captured 14.248 seconds in 5 windows from the verified human-1 virtual microphone. It exercised pause, a spoken question, resume, stop, Qwen streaming with follow-up history, explicit cancellation, mute, permission denial and a 1-page live PDF. **AASIST-L flagged every full window of this human speech as spoof.** TF-IDF changed from a scam signal to the non-scam label as text accumulated. A deliberate speech cancellation produced a native error event after a completed utterance. In a separate uninterrupted speech check, a synthetic question was recognized imperfectly but routed to verification-code guidance. Microsoft Hoda emitted both start and completion for the combined response. No physical microphone, audible listening test or physical mobile device was involved.

The browser suites passed WAV/MP3 upload, history, edited text, exact Advanced Demo identities, altered-input refusal, theme switching, 42 light and 42 dark layout checks plus live checks down to 320 px. PDF files parsed successfully, including a four-page long report. The first MP3 run lacked the optional path. The rerun used the provisioned file after verifying waveform cross-correlation of 0.991596 against FLEURS-0. Local screenshots are in `kaggle/dist/browser-test/phase7-{desktop,mobile,capture}.png`. Keep generated screenshots out of Git.
