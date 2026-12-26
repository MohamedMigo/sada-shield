# SADA Shield X · Phase 6 handoff

13 December 2026. Local CPU demonstration only. The local live microphone now uses the installed multilingual Whisper Small. TF-IDF + logistic regression remains the default fraud classifier. AASIST-L is a separate research signal with serious false alarms. No training, deployment, new paid services or model promotion occurred.

## Start

From the root of the provisioned Windows checkout, use the existing launcher with ports 3000 and 8000 free.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start-Demo.ps1 -Rebuild
```

Open [Live](http://127.0.0.1:3000/live). Confirm Small appears under Local engine. Only start with everyone’s permission. Pause before asking a question. Use **Stop** then **Session PDF**. Close the launcher with Ctrl+C. Omit `-Rebuild` for later starts. The [live guide](phase-5.md) covers retention and controls.

The launcher selects Small if its installed directory exists. An explicit `SADA_LIVE_WHISPER=tiny` selects the prior worker. For a normal Uvicorn launch, set `SADA_LIVE_WHISPER=small` in `apps/api/.env`. The upload page's Live Local profile still uses Tiny. Advanced Demo still verifies and replays the original exact-input Kaggle artifacts.

## Local models and manual action

- [Systran faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120) revision `536b0662742c02347bc0e980a01041f333bce120` downloaded into ignored `apps/api/data/live/whisper-small`. Four verified files total 486,212,372 bytes. The model SHA-256 is `3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671`. Startup verifies all pinned Git blob or SHA-256 identities before CPU INT8 inference. For an authorized clean installation use `python -m scripts.provision_live small --approved` from apps/api in the API environment. The installer refuses overwrites.
- The private epoch-3 notebook (operator setting `SADA_CAMEL_NOTEBOOK`) requires owner access. No authenticated CLI, access token or local weight file was available. Its numbered version remains unverified. The local evidence ZIP matched SHA-256 `56d3048739175724f6b7997fc195519659861dda6763d3a8095c6c8d4b9694dc`. All six receipt entries and the five included tokenizer/configuration files passed verification. The missing weight file is 436,355,056 bytes by subtraction from the original package size. Its expected SHA-256 is `9e0145232707c122798662e8f45543646b8e6d619d0d301ca1b69db975b60fe6`. The complete package is 437,438,914 bytes. See [legacy evidence](evidence/camelbert-aslc448.json).

**Shortest path to complete CAMeLBERT**

1. Sign in to Kaggle as the owner. Open the notebook above, then its saved versions and the **Output** for the successful legacy export. Confirm the directory below and record the version number. Do not rerun training.
2. Download only `model.safetensors` from `sada-legacy-aslc/legacy_export/563fc459e76612331c14ec60f1b1282df99881b418024c3a18cb11214e9561b5/model/`. Save it at `apps/api/data/camel-import/model.safetensors`. This file stays private. Never put credentials in chat or source code.
3. Stop the demo. Use the following commands. The importer restores five original supporting files from the verified evidence ZIP, verifies every file and the combined size, then installs into `apps/api/data/live/camel`. If the entire six-file folder is already present, use `--from-dir data/camel-import` instead of `--from-weight data/camel-import/model.safetensors`.

```powershell
Push-Location apps/api
$py = '..\..\.venv\Scripts\python.exe'
& $py -m scripts.provision_live camel --approved --from-weight data/camel-import/model.safetensors
if ($LASTEXITCODE -ne 0) { Pop-Location; throw 'Checkpoint verification failed' }
& $py -m scripts.evaluate_calls vishguard --both
& $py -m scripts.evaluate_calls probe --both
Pop-Location
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start-Demo.ps1
```

An alternative with an already installed [official Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/skills/references/auth.md) is `kaggle auth login` followed by `& $py -m scripts.provision_live camel --approved --version $version` from apps/api using the verified positive saved version. No CLI package was installed.

The launcher enables the installed model unless explicitly disabled. Set `SADA_LIVE_CAMEL=1` for the regular API or if an existing environment sets 0. Enter new Arabic text at [Text](http://127.0.0.1:3000/text), analyze and request comparison. The endpoint `POST /api/v1/fraud/experimental` accepts a JSON object containing `text`. A single persistent verified worker serves that endpoint and the live session. The worker uses the original FP32 model and frozen 0.9995236396789551 cutoff. It caches only the last validated result by exact UTF-8 SHA-256 while warm and labels reuse `local_cache`. A text change triggers new inference. No batch fallback on local failure. With the local model disabled, the demo's saved comparison still requires the original transcript. CAMeLBERT runtime compatibility, memory, performance and arbitrary-input predictions remain unmeasured pending the weight file.

## CPU measurements and safeguards

[Raw diagnostic measurements](evidence/phase-6-asr.json) use licensed Google FLEURS ar_eg read speech, 16 kHz, 4.0375-second disjoint frames. These are development checks on prior feasibility inputs. No Egyptian telephone caller or independent fraud outcome is represented. Each benchmark starts fresh workers, performs private warmup and reuses them for consecutive windows. RSS is a process snapshot. Processing time excludes recording and transport.

| Input | Tiny word errors | Small word errors | Small full-window mean ASR / backend |
|---|---:|---:|---:|
| One clean read clip | 19/30 | 16/30 | 2.89 / 3.25 s |
| Same clip with 12 dB additive noise | 24/30 | 20/30 | 2.66 / 2.96 s |
| Three 12 dB clips with simulated phone channel | 54/69 | 42/69 | 3.28 / 3.64 s |

Clean and noisy Tiny references come from the [prior CPU report](evidence/phase-5-live.json). Phone checks apply seeded noise, a 300–3400 Hz filter, 8 kHz resampling, 8-bit mu-law companding and resampling back to 16 kHz. The phone simulation has eight complete windows. Tiny averaged 0.97 s per complete window and Small 3.64 s. Small ended at roughly 540 MiB RSS, compared with Tiny at 333–335 MiB. AASIST-L consumed about 1 GiB in its own worker. Small startup including warmup took 8.01–9.03 s on these three runs. There is no sustained real-time guarantee.

An initial greedy Small run generated 56 and 59 words in two short windows. Total phone word errors were 141/69 including insertions. Limiting generated tokens by duration and suppressing repeated four-token sequences brought the rerun to 42/69 (60.87% WER). Tiny had 54/69 (78.26%). Per-file Tiny → Small errors were 14 → 12, 23 → 24 and 17 → 6. These same clips informed the fix, so these numbers quantify a regression check only. Four repeated word blocks trigger abstention before fraud analysis. Ordinary doubled words remain intact. One noisy window returned no transcript. No silence or unscored window is treated as safe.

On the development clip, original beam 5 had 15/30 clean and 19/30 noisy errors. Clean full processing averaged 4.09 s. Small uses greedy decoding by default for lower latency. Optional `SADA_LIVE_BEAM=5` restores the wider search. A maximum 16-word prior ASR prompt increased greedy errors from 16 to 18 clean and 20 to 23 noisy, so `SADA_LIVE_CONTEXT=0` remains the default. This switch affects only ASR prompts. Text risk always uses the accumulated conversation. The assistant has separate question history, private local Arabic speech recognition and local speech synthesis. It uses curated rules with evidence, never a generative model.

## External text evaluation

[VISHGUARD v3](https://zenodo.org/records/20429763) by Yasser Hmimou, Mohamed Tabaa, Azeddine Khiat and Zineb Hidila. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The Zenodo metadata and internal license agree. Only original transcript text and annotations were used to select a deterministic evaluation subset. Do not redistribute recordings. No audio or full archive was downloaded. Four pinned 206 responses totaled 1,253,056 archive bytes, including the original index, license and annotation member. Full archive MD5 remains publisher-declared. Range SHA-256, annotation CRC and transcript UTF-8 lengths and CRCs were checked. The cache and selected scripts remain private and ignored.

The archive has 3,059 annotations including 998 marked Arabic, 499 per class. The initial filename matcher missed 24 IDs with a trailing b. One Arabic-tagged English script was excluded. The remaining 997 contain 720 distinct raw scripts. This differs from the [paper's corpus description](https://pmc.ncbi.nlm.nih.gov/articles/PMC13683328/). Selection uses a deterministic hash order and character 4-gram duplicate rejection. The evaluator verifies the selected content hash and checks for near overlap with all 448 ASLC rows. Human semantic independence is unverified. The 24 frozen inputs are synthetic MSA scripts. They never enter training or the human ledger. The publisher classes preserve their original meaning.

[Measured TF-IDF results](evidence/phase-6-vishguard.json) on 12 fraud and 12 legitimate scripts were TN 10, FP 2, FN 0, TP 12. Precision 85.71%, recall 100%, macro F1 0.9161, average precision 1.000, FPR 16.67%, coverage 24/24, abstentions zero. Brier score 0.2006 is descriptive. Good ranking on 24 scripts does not establish calibration. Two false alarms were close to the unchanged cutoff, at approximately 0.510 and 0.501. Influential terms included «حسابك», «مبلغ», «جمعية» and «حملة». No terms were blacklisted. No thresholds were fitted on these cases. No model comparison is available until the private export loads.

Use [Phase 5 probes](phase-5.md#measurements) separately for fictional direct requests, banking, ordinary Egyptian Arabic and warnings. They are AI-authored diagnostics. No genuine authorized Egyptian conversational evaluation recording was supplied. [The original independent cohort requirements](phase-5-calls.md#minimum-practical-pilot) still apply. The original sampler planning section is superseded by this acquisition and its immutable evaluation-only result.

## Hardware and candidate decisions

The RTX 3050 Laptop has 4,096 MiB VRAM, 3,962 MiB free at inspection, driver 617.14. CUDA startup for the local Small and AASIST-L workers failed. The CTranslate2 4.6.0 Windows path is missing cuBLAS 12 and cuDNN 9 operations libraries and torch 2.8.0+cpu cannot run the detector on CUDA. No GPU latency or process VRAM was measured. The driver alone is insufficient. See [faster-whisper GPU requirements](https://github.com/SYSTRAN/faster-whisper#gpu), which document pip instructions specifically for Linux.

Possible isolated Windows x64 CUDA 12.6 components from PyPI are listed below for review. Package sizes are download bytes. These files remain uninstalled and compatibility on this machine is unproven.

| Optional dependency | Download bytes |
|---|---:|
| [cuBLAS 12.6.4.1](https://pypi.org/project/nvidia-cublas-cu12/12.6.4.1/#files) | 434,535,301 |
| [cuDNN 9.6.0.74](https://pypi.org/project/nvidia-cudnn-cu12/9.6.0.74/#files) | 502,799,547 |
| [CUDA runtime 12.6.77](https://pypi.org/project/nvidia-cuda-runtime-cu12/12.6.77/#files), if needed | 891,773 |
| [NVRTC 12.6.85](https://pypi.org/project/nvidia-cuda-nvrtc-cu12/12.6.85/#files), if needed | 39,026,436 |

Total 937,334,848 bytes for the first two, up to 977,253,057 bytes for all four before extraction. A GPU torch install is outside these figures. Separate authorization for dependency downloads and local CUDA installation is required. Leave AASIST-L on CPU. If later authorized, test only Small FP16 on the GPU first, in a separate interpreter with verified DLL search paths. Run the CPU profile on failure. ArA-DF's 7.60 GB pair remains outside scope and no weights were downloaded.

[Qwen2.5-0.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) Q4_K_M is 491,400,032 bytes under Apache 2.0. [The model family](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) includes Arabic. Based on its [configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json), FP16 KV cache at 2,048 tokens would use 24 MiB (24 layers × 2 KV heads × 64 × 2 matrices × 2 bytes × 2,048). Allow roughly 1–1.5 GiB of free RAM for a CPU-only trial including buffers, as an engineering estimate. No GPU required for a CPU runtime. Model and runtime were not installed. At one reading only 1.70 GiB system memory remained available. The local rule-based assistant is preferable until resource and grounding checks pass.

### Voice authenticity

The deployed AASIST-L marked all eight complete noisy telephone simulation windows as spoof despite their human origin. Neither a single window nor the aggregate establishes identity. No new detector was installed.

The following are **external** [Speech Anti-Spoofing Arena](https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena) results. The [pinned report](https://huggingface.co/spaces/SpeechAntiSpoofingBenchmarks/SpeechAntiSpoofingArena/blob/b0dc29491a70080e9ad7b9f2363e738f31dde04b/cache.json) covers 144,210 ArA-DF Track 1 and 127,746 Track 2 trials. [Extracted measurements and revisions](evidence/phase-6-detectors.json) retain reported score direction even above 50% EER. The benchmark describes inference reproductions. Source separation from all model training cannot be independently guaranteed. Lower EER is better. These results are neither local timings nor real-call accuracy.

| Detector and declared license | File bytes | Track 1 / Track 2 EER | Feasibility |
|---|---:|---:|---|
| [AASIST-L](https://huggingface.co/SpeechAntiSpoofingBenchmarks/AASIST-L), MIT | 426,428 | 65.41% / 61.95% | Current CPU reference, high error |
| [AASIST](https://huggingface.co/SpeechAntiSpoofingBenchmarks/AASIST), MIT | 1,281,532 | 67.04% / 64.50% | CPU candidate, no advantage here |
| [Res2TCNGuard](https://huggingface.co/SpeechAntiSpoofingBenchmarks/Res2TCNGuard), MIT | 834,633 ONNX | 68.75% / 65.17% | CPU inference plausible, no advantage |
| [RawNetLite](https://huggingface.co/SpeechAntiSpoofingBenchmarks/RawNetLite/tree/f37dee3dabef8af2be3e9731d5b6c95d7d486dfc), [MIT upstream](https://github.com/adipiz99/RawNetLite) | 986,880 | 40.28% / 40.16% | Best compact candidate here, 0.241M parameters, CPU PyTorch, 16 kHz and 3 s peak-normalized input. Still high error |
| [Whisper-MFCC-MesoNet](https://huggingface.co/SpeechAntiSpoofingBenchmarks/WhisperMFCCMesoNet), MIT | 32,983,925 PyTorch | 45.37% / 44.76% | CPU possible, 30 s encoder, tiny.en frontend, libsox and torchaudio constraints |

These candidates have no measured local latency or VRAM here. Keep them experimental. A future RawNetLite test should verify architecture, weights, polarity, framing and performance on matched human and synthetic Arabic recordings before any UI change.

## Reproducibility

```powershell
Push-Location apps/api
$py = '..\..\.venv\Scripts\python.exe'
& $py -m scripts.evaluate_calls vishguard
foreach ($model in 'tiny','small') {
    $env:SADA_LIVE_WHISPER=$model
    foreach ($n in 0,1,2) {
        & $py -m scripts.benchmark_live --device cpu --snr-db 12 --telephone --sample $n
    }
}
& $py -m scripts.benchmark_live --device cpu
& $py -m scripts.benchmark_live --device cpu --snr-db 12
& $py -m scripts.benchmark_live --device cuda
Pop-Location
```

The frozen selection SHA-256 is `0172540f1ab2d3d7d6c14345a8224dbe1aa337a734737f599a259e3b22eaaac2` over canonical row JSON. The prior acquisition command `.\.venv\Scripts\python kaggle/call_domain.py acquire --approve-vishguard` is only needed for an authorized, empty private data directory. The selector never overwrites an existing snapshot. The new 4-range reader verifies the pinned archive portions before using them. Do not add the private source cache, reports with call content or checkpoints to Git.

Follow the [regression commands](phase-5.md#reproduce-and-verify). With Chrome, the local Playwright Core installation and the demo running, verify the stronger model as follows.

```powershell
$env:SADA_REQUIRE_SMALL='1'
node scripts/check-live.cjs
if (!(Test-Path -LiteralPath 'kaggle/dist/browser-test/synthetic-question.wav')) {
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/prepare-question.ps1
}
node scripts/check-assistant.cjs
node scripts/check-advanced.cjs
```

The final 15.128-second virtual microphone session returned five windows. First cold processing was 14.544 s. Three complete windows gave two spoof labels and one bona fide. Two short tails received no voice decision. Speech question HTTP 200, final PDF one page, evidence timeline, stop, pause, resume, permission denial, navigation and widths 320–1440 passed. Screenshots remain private under `kaggle/dist/browser-test/phase6-*.png`.

The separate synthetic question, «هل أشارك رمز التحقق مع المتصل؟», was voiced by local Microsoft Hoda ar-EG. Small recognized «هل أشاركوا رمز التحققين مع المتصلين؟» in 2.813 s. The rule-based assistant returned the intended verification-code guidance and the local speech engine signaled start and completion. Explicit cancellation of a subsequent reply in the main test generated a native speech error event. The uninterrupted assistant check completed normally. These checks did not open a physical microphone, capture a caller, or assess audible quality. The synthetic question is a transport check only.

217 distinct tests passed (52 API, 6 audio, 129 research/tooling including five separately run Streamlit tests, 30 frontend). Both contract checks, production build and TypeScript passed. Saved advanced evidence and altered-input rejection still passed. The optional private checkpoint remains untested on this machine. The comparison code has contract tests only. No independent real-call performance claim is supported.
