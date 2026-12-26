# SADA Shield X · Live operator guide

Checked 13 December 2026 on the Windows development machine. The CPU research demo runs on new authorized audio. Independent Egyptian call evaluation, production deployment, GPU operation and model promotion remain blocked. No training took place.

## Run and demonstrate

On the provisioned Windows machine, start in the repository root with no other demo on ports 3000 and 8000.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start-Demo.ps1 -Rebuild
```

1. Visit [Live](http://127.0.0.1:3000/live) in current Chrome or Edge. Keep the server on loopback. On-disk status means files exist. Warm means the offline worker verified its files, loaded the model and finished private warmup. The API health endpoint still measures storage.
2. Use only a consenting speaker and fictional details. Click **Start microphone**, grant permission and speak Arabic for at least two full windows. The browser never captures a phone line. It captures only the selected microphone. The first result can take several seconds beyond the window duration.
3. Select **Pause**. This releases the microphone and finishes queued work. Compare the latest accumulated text result with the individual voice windows. A spoof flag can be wrong on human speech. Text warnings and everyday words can also trigger false alarms. A non-scam result cannot establish safety.
4. Type «ما نتيجة التحليل؟» or press «سؤال صوتي», speak, then press «إنهاء وإرسال». Questions stop automatically after 14 seconds. Try «ليه؟» and «أعمل إيه؟». Assistant questions never enter the call transcript. The assistant has 12 turns of in-page history, uses curated Arabic rules and cites relevant guidance from the [Central Bank of Egypt](https://www.cbe.org.eg/ar/news-publications/news/2024/10/16/13/44/the-central-bank-of-egypt-asserts-on-the-importance-of-protecting-banking-and-personal-information) and [FTC](https://consumer.ftc.gov/consumer-alerts/2026/01/how-handle-unexpected-calls-claim-your-money-risk). It cannot infer caller identity.
5. Spoken replies require a browser voice marked [localService](https://developer.mozilla.org/en-US/docs/Web/API/SpeechSynthesisVoice/localService) with Arabic language. Microsoft Hoda ar-EG was available here. No remote speech fallback. Use «إيقاف الصوت» or «كتم الصوت». Call capture and assistant audio are mutually exclusive. Text questions remain possible during capture.
6. **Resume** starts another mic capture. **Stop** waits for the last partial window, seals the session and enables **Session PDF**. Export before starting again. The PDF contains sensitive text and decisions. Keep it private. Close the tab to discard in-page history. Press Ctrl+C in the launcher to stop both servers. Future starts can omit `-Rebuild` until web code changes.

For a clean checkout, follow [Phase 4](phase-4.md) and [Phase 2A](phase-2a.md) for the authorized existing baseline, audio environment and offline assets. The standard app can still start without models. The competition launcher checks the original assets. Uploaded audio, editable text, saved Advanced Demo and analysis history remain separate.

## Runtime and resource envelope

- Windows 11 Enterprise, i5-12500H (12 cores, 16 threads), 15.63 GiB RAM, 1.44 GiB available at initial inspection. Free space was 14.52 GiB on C and 7.72 GiB on D. NVIDIA RTX 3050 Laptop, 4096 MiB VRAM, 3712 MiB free at inspection, driver 617.14. Free memory varies.
- Python 3.11.0 virtual environments for the API and audio. The audio interpreter at `apps/api/data/phase-2a/venv/Scripts/python.exe` uses faster-whisper 1.2.1, CTranslate2 4.6.0, NumPy 1.26.4, av 15.1.0, ONNX Runtime 1.28, torch 2.8.0+cpu and psutil 7.0. The installed environment uses user-site typing_extensions and psutil. Use only a trusted interpreter and trusted package paths. Transformers 5.14.1 is installed. Loading the private checkpoint in it remains untested.
- CUDA startup failed on both workers. CTranslate2 enumerated the GPU but the required cuBLAS 12 and cuDNN 9 operations DLLs were missing. Torch is CPU only. No GPU timing or process VRAM measurement is available. No CUDA installation was attempted. See [faster-whisper runtime requirements](https://github.com/SYSTRAN/faster-whisper).
- [ArA-DF](https://huggingface.co/ArabicSpeech/ArA-DF-Baseline/tree/31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37) remains a hosted research option. The 7.60 GB checkpoint pair, separate DeepFense/Fairseq environment and existing Kaggle guard of 8 GiB VRAM, 10 GiB host memory and 14 GiB scratch exceed this laptop's available capacity. These are project preflight budgets. No local feasibility claim or new use authorization. [Qwen2.5 0.5B GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) was considered for conversation. With tight memory and no validated grounding, the assistant stays rule-based.

The [architecture](architecture.md#live-microphone-workspace) uses one API process and lazy local child processes. The live Next.js rewrite only accepts a loopback API destination. No Kaggle replay is available to live sessions. The worker verifies pins, uses local-only loading, four CPU threads and a private warmup. Sessions have random bearer tokens, monotonic indices, hashed retry identity, a six-session limit and a single processing slot. Identical retries are idempotent. Gaps, altered retries and writes after finalization are rejected. Transport failures interrupt capture and mark remaining results partial.

The worklet emits 16 kHz mono audio. The browser pauses at five outstanding frames, flushes any partial tail and caps the session at 75 windows. Windows never overlap. Repeated words recognized by ASR remain visible. Speech boundaries can split words. No score is issued for digital silence, failed voice activity detection or tails under half a second. Silero VAD requires at least 250 ms of speech. AASIST-L requires all 64,600 samples and never repeats short audio. Fraud uses concatenated ASR text, with abstention for unsupported text, missing features or more than 8,000 characters. Text and voice findings remain separate. There is no fused confidence or calibrated probability.

Only the current WAV is staged in a temporary directory. Completed sessions are deleted on the server after finalization by the browser. Orphaned sessions expire after 600 seconds idle. The cleanup sweep runs every minute, closing workers after 120 seconds idle at the next sweep. A worker exchange has an 80-second watchdog. Timing in the window log covers backend processing. Model status shows the most recent call, and RAM is sampled RSS, excluding other processes.

## Optional provisioning requires approval

No model was downloaded. The local 50,000,000-byte rule applies to both weights. Obtain explicit approval for each exception before using `--approved`. No purchase or cloud deployment is needed. Preview offline from the repository root.

```powershell
Push-Location apps/api
$py = '..\..\.venv\Scripts\python.exe'
& $py -m scripts.provision_live small
& $py -m scripts.provision_live camel
Pop-Location
```

| Asset | Expected bytes | Destination under apps/api |
|---|---:|---|
| [Multilingual Small](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120), MIT, four files | 486,212,372 | data/live/whisper-small |
| Private ASLC-448 CAMeLBERT-DA epoch 3, six files | 437,438,914 | data/live/camel |

The private notebook (operator setting `SADA_CAMEL_NOTEBOOK`) needs owner authentication. Its saved version number is unverified. Check that the chosen version contains `sada-legacy-aslc/legacy_export/563fc459e76612331c14ec60f1b1282df99881b418024c3a18cb11214e9561b5/model`, with the hashes from `camel_infer.FILES`. The CLI was unavailable here. Use the authenticated [official Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) with versioned kernel output or a previously authorized private export. Never paste credentials into the repository.

```powershell
# Only after explicit approval. Run only the lines approved for that asset.
Push-Location apps/api
$py = '..\..\.venv\Scripts\python.exe'
& $py -m scripts.provision_live small --approved
$version = [int](Read-Host 'Verified private saved version number')
& $py -m scripts.provision_live camel --version $version --approved
# Alternative for an existing six-file folder, instead of the Kaggle command
# & $py -m scripts.provision_live camel --from-dir 'D:\private\model' --approved
Pop-Location
```

The installer checks sizes, verifies Git blob or SHA-256 pins in staging and refuses to overwrite an existing model. Only after success, set `SADA_LIVE_WHISPER=small` and/or `SADA_LIVE_CAMEL=1` in `apps/api/.env` and restart the API. Keep CPU devices and the TF-IDF default. Restore `tiny` and `0` to disable the options. Missing models never trigger simulated or saved output.

## Measurements

[Machine-readable worker measurements](evidence/phase-5-live.json) include hashes, individual times and failed GPU preflight. The same [Google FLEURS](https://huggingface.co/datasets/google/fleurs) ar_eg human read utterance (`human-1.wav`, CC BY 4.0, 14.16 s) was evaluated clean and with deterministic additive Gaussian noise at 12 dB SNR, seed 501. It is a prior feasibility sample, distinct from the saved Phase 4 recording. This tests new window inputs and degradation, with no independent new speaker or fraud annotation.

| CPU run | Clean | 12 dB |
|---|---:|---:|
| ASR / voice startup incl. warmup, s | 4.058 / 4.128 | 4.154 / 3.729 |
| Mean ASR / detector / TF-IDF, ms | 795.76 / 299.60 / 4.84 | 917.87 / 309.41 / 5.02 |
| Mean complete backend window, s | 1.176 | 1.314 |
| End RSS ASR / detector, MiB | 335 / 1014 | 335 / 1014 |
| Word edits / reference words, including tail | 19 / 30 | 24 / 30 |
| Final text decision | scam | not_scam |
| Full human windows marked spoof | 3 / 3 | 3 / 3 |

Timing means cover the three complete windows after warmup. The 2.0475-second tail received no voice decision. Browser timing differs because device processing, permission prompts, queuing and cold starts matter. This cannot establish real-time capability, authenticity accuracy or fraud detection quality.

[Diagnostic text results](evidence/phase-5-calls.json) come from the original pinned classifier. On 18 AI-authored stress probes, two ambiguous inputs were excluded from binary metrics. The classifier flagged one ambiguous fragment and abstained on a missing-text probe. On 16 explicit authored expectations, coverage was 16/16, confusion `[[6,4],[0,6]]` in negative/positive order, precision 0.600, recall 1.000, macro F1 0.750, average precision as PR-AUC 0.76627 and FPR 0.400. Both everyday calls and both warnings were false positives. Removing «دلوقتي» lowered one ordinary score by 0.01701, and removing «ما» lowered another by 0.02486. Deletion also changes neighboring bigrams and vector normalization. These observations give no basis for a word blacklist or changing thresholds. The fictional attempts contain conspicuous cues, so their recall cannot be generalized. No human annotation was created.

The classifier flagged two of three FLEURS references and all three original Tiny transcripts. No fraud metrics were assigned to those clips. No independent call comparison or retraining occurred. The experimental classifier still requires its private checkpoint. See [call cohort and permissions](phase-5-calls.md).

## Reproduce and verify

```powershell
Push-Location apps/api
$py = '..\..\.venv\Scripts\python.exe'
& $py -m scripts.benchmark_live --device cpu
& $py -m scripts.benchmark_live --device cpu --snr-db 12
& $py -m scripts.benchmark_live --device cuda
& $py -m scripts.evaluate_calls probe
& $py -m scripts.evaluate_calls read
& $py -m unittest discover -s tests -q
& $py -m scripts.export_openapi --check
.\data\phase-2a\venv\Scripts\python -m unittest experiments.audio.test_audio -q
Pop-Location
.\.venv\Scripts\python -m unittest discover -s kaggle -q
py -3.11 -m unittest discover -s kaggle -p test_review_streamlit.py -q
npm.cmd run contracts:check
npm.cmd test
npm.cmd run typecheck
# Stop the launcher before rebuilding
npm.cmd run build
```

Local checks passed 46 API, 6 audio, 128 Kaggle/tooling and 30 frontend tests. Five optional Streamlit tests skipped in the API environment passed in the separate Python 3.11 environment, counted once. OpenAPI, TypeScript contract synchronization, typecheck and production build passed. FastAPI emitted a Starlette/httpx deprecation warning. Streamlit reported bare-mode warnings.

With the launcher active, installed Chrome and the existing local Playwright Core under `kaggle/dist/browser-test`, run the following from root.

```powershell
node scripts/check-live.cjs
node scripts/check-advanced.cjs
$env:SADA_DEMO_MP3 = 'kaggle/dist/browser-test/sample.mp3'
node scripts/check-demo.cjs
```

The virtual microphone used only the hash-checked licensed FLEURS WAV. The final run processed 14.768 seconds across five windows. First cold processing took 11.016 seconds. A separate Arabic speech request returned HTTP 200. Capture, waveform, pause/resume, question separation, typed answer, final transcript, one-page PDF, permission denial, mobile navigation and layouts from 320 to 1440 px passed. The browser advertised local Arabic synthesis. Audible quality and a physical microphone were not tested. The prior checks passed saved result identity, input mutations, MP3/WAV, editing, history, playback, PDFs and 84 layout checks. Screenshots stay under ignored `kaggle/dist/browser-test/live-*.png`. Do not publish recordings or private reports.

Keep the working branch `phase-5/live-voice-intelligence` local until review. The checkout contains earlier uncommitted work. Review prior phase files separately, stage by explicit paths, check for secrets and model/data files, then review the live API and generated contracts, web changes, and evaluation diagnostics as distinct changes. No automatic push or merge.
