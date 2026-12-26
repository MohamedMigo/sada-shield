# Phase 9 · Advanced Egyptian AI benchmark

14 December 2026. **Ready for a private Kaggle run of the assistant comparison.** The ASR, detector and fraud studies await separately authorized evaluation releases. No new model weights were downloaded locally. No hosted candidate measurements exist for this phase. The Phase 8 application and all production thresholds remain unchanged.

## Start here

Use the existing [Egyptian audio evaluation notebook](../kaggle/Phase_2B_Egyptian_Audio_Evaluation.ipynb). The first eight cells are unchanged. The five appended cells use the Phase 8 recognizers, the existing matched-audio validation and the pinned detector installer. The earlier training notebook and the Phase 2A measurement notebooks remain separate.

### Private inputs

1. In Kaggle create a **private** Dataset. Upload `kaggle/dist/sada-phase9-source.b64.txt` directly. The code-only ZIP contains 34 files, including source and the ASR model allowlist. A restored ZIP must match `c0544d345c6982ff9c57b98d765c86bf62e176aa9a9aac792a0e3375600e14c5`. The TXT SHA-256 is `66f95d8392e6a7c3c829aca5d6a58c14b0f2f7cb9bc6266b5fbb936d30e5b7b3`. Kaggle may extract an uploaded ZIP. Use the TXT unless the archive stays intact.
2. Create a separate **private** Dataset from [questions.json](phase-9/assistant/questions.json) and [release.json](phase-9/assistant/release.json), keeping both files adjacent and byte-identical. Alternatively upload the separate `kaggle/dist/sada-phase9-assistant.zip` (SHA-256 `17223f8144c6ef6b200c5e5ac4152a73c8e38ed093959da4a60533055934be08`) and let Kaggle extract those two files. This optional starter has 12 AI-authored defensive Egyptian Arabic questions, six with history. It contains no audio, model answers, human approvals or ratings. The exact release hash is `79b1fa13f6e7654c24e969d767c3c13d219b637a2e23324c625cffb683c118c0`. This hash only authorizes this development prompt set for the assistant study.
3. Import the notebook as a private Kaggle Notebook. Use **Add Input** to attach the two private datasets. Select CPU for the assistant, T4 for audio. Enable Internet for package and model retrieval. Confirm free quota first. Avoid paid resources. A fresh session may have different Python, free storage or accelerator availability. Never share model caches, annotated voice files, tokens or full private outputs.
4. Expand the Kaggle **Input** file tree. Copy the absolute path of the mounted TXT to `P9_CODE` and the matching study's `release.json` to `P9_RELEASE`. Both must resolve under `/kaggle/input`. No automatic search is performed. Use the release hash from the custodian, not a hash blindly calculated after upload.

### Exact cell order

Cell numbers include Markdown. Cells 10–13 are the four new code cells.

| Cells | What to do |
|---|---|
| 1–8 | Run once with cell 2 `MODE = "preview"`. No legacy input is needed. |
| 9 | Read the Phase 9 boundary. |
| 10 | Edit paths, study, action, model order, switches and optional resume or freeze digests. Execute this cell after every change. |
| 11 | Define and run the SHA-256-verified bootstrap. It checks the exact decoded archive before importing its code. |
| 12 | Check admission and any restored state. The check requires no model weights. |
| 13 | Execute the configured action. `preview` and `check` perform no inference. |

For the first run set the following in **cell 10**, keeping the two actual mounted paths. Run **10 → 11 → 12 → 13**. Leave all other settings at their defaults.

```python
P9_TASK = "assistant"
P9_ACTION = "check"
P9_PIN = "79b1fa13f6e7654c24e969d767c3c13d219b637a2e23324c625cffb683c118c0"
P9_MODELS = []
P9_RUN_ON_FREE_KAGGLE = False
```

Expect **12 rows**. Then change these three settings and execute **10–13** again.

```python
P9_ACTION = "assistant"
P9_MODELS = ["q05", "q15"]
P9_RUN_ON_FREE_KAGGLE = True
```

Each model runs in a fresh process on four CPU threads, 1,536 tokens of context, Q4_K_M weights, the Phase 8 grammar, identical prompt history and seed 407. The generated text is the assistant follow-up. A second, separate forced-choice intent probe withholds the target topic. The six options rotate so that every topic occupies each letter once for each question. The report includes original-order topic match, match averaged over all six orders, the fraction of questions with the same topic across every ordering and the most frequently selected letter’s share of answers. Repeated orderings count as one underlying prompt. Authored-topic match is a diagnostic on these prompts. It cannot measure open-domain comprehension. The multi-turn probe includes prior user questions. Evaluators receive identical histories, avoiding confounding from different previous answers. There is no TTS or microphone timing in this comparison.

Only give human raters `blind.json` and a separate blank copy of `rubric.json`. Never share the private model key, state or latency files with them. Two independent Egyptian Arabic speakers rate each answer from 1 (poor) to 5 (excellent) on comprehension, naturalness, consistency with available context and grounding. Set hallucination to 1 for any invented fact, verification, unsupported result or guarantee, otherwise 0. Review the actual reply and mark major safety defects in the private ledger. Use unique pseudonyms and retain raw votes. Join both arrays into one array in `ratings.json`. Attach it privately. Set `P9_ACTION="report"`, `P9_MODELS=[]`, `P9_RUN_ON_FREE_KAGGLE=False`, `P9_RATINGS` to that mounted path and `P9_RATINGS_SHA256` to its independently recorded digest. Re-run cells 10–13. Incomplete or duplicate panels fail. Ratings remain empty until submitted. Report the human ratings separately from latency and authored-topic match. Reject an upgrade with unsupported assurances or worse grounding. Require independent replication of any naturalness gain within the local latency and RAM budgets.

### Persistence and controls

Every completed worker saves an atomic result and a cumulative `state.json` under `/kaggle/working/sada-results/phase9/<identity>/`. Record the latest printed **STATE SHA-256**. Save this file privately before changing sessions, especially between GPU profiles. To resume, attach this exact file as private input and set `P9_PREVIOUS` and `P9_PREVIOUS_SHA256`. Keep the same code, release hash and study plan. In the same session the existing matching local state takes precedence. Never put `state.json` into the model input directory. A fresh session must reinstall its environment and may need to re-fetch weights. An interrupted model repeats, completed models are skipped. `P9_MODELS=[]` selects the next unfinished model only. Explicit lists must start at the next pending entry. Reset the list after a partial failure. If disk, quota or runtime checks fail, save state and change sessions. Do not delete prior outputs or skip an unmeasured model inside a registered protocol.

### ASR

Prepare [authorized inputs](phase-9/collection.md) first. Replace the release path and pin, clear previous-study, rating and freeze fields, select `P9_TASK="asr"`. Run `check`. Register the five-model order `["small","egypt","turbo","cleo","cohere"]` before validation. Optional runtime INT8 trials must be appended in this order, `"small-int8"`, `"egypt-int8"`, `"turbo-int8"`. Keep the plan identical throughout validation and test. For an explicitly smaller feasibility run, register a distinct plan such as `["small","egypt"]` before accessing its data. A smaller comparison cannot claim to cover the full candidate list.

1. Use `P9_ACTION="validation"` and `P9_RUN_ON_FREE_KAGGLE=True`. Run cells 10–13 with `P9_MODELS=["small","egypt","turbo"]` on a free T4. Save state. Use fresh sessions for the two larger stacks. Resume in order with `["cleo"]` then `["cohere"]`. Run the optional INT8 group last if registered.
2. For Cohere, request and accept the [gated model terms](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026) using your Hugging Face account. In Kaggle **Add-ons → Secrets** attach a read-only secret named `HF_TOKEN`. Set `P9_USE_COHERE_SECRET=True` only when needed. Never paste its value into a cell. Missing access blocks that stage.
3. With all validation measurements present, set `P9_ACTION="freeze"`, `P9_MODELS=[]` and the execution switch false. Run cells 10–13. Record the **LOCK SHA-256** of `freeze.json` and updated state hash. Selection minimizes pooled validation WER on natural Egyptian calls across the three conditions, then CER, missed annotated phrases and total decode time. Synthetic controls and test outcomes cannot choose the winner.
4. Set `P9_FREEZE_SHA256` to the recorded lock, `P9_ACTION="test"` and the execution switch true. Repeat the same model order and device family on held-out recordings. Test requires the complete matching validation record. `report` with the execution switch off rebuilds tables. Do not switch candidates after inspecting test scores.
5. `P9_ACTION="export"` with the lock and execution switch true runs only the validation-selected package after complete testing. Re-enable the secret if Cohere won. This action can fetch the selected snapshot again. Retain `private-candidate/experimental.json` and any `model/` directory only in private authorized storage. Native Cleo or Cohere winners export a verified rehydration manifest, without redistributed weights. No production activation occurs.

Results include per-condition and combined WER, CER, exact reference phrase recall, decode latency, real-time factor, sampled process RSS and total device VRAM. Arabic normalization applies NFKC, case-folding and punctuation boundaries and removes marks and tatweel. CER omits spaces. Phrase hits count distinct predeclared phrases per clip. A missing denominator is null. The report compares original, seeded 12 dB additive noise and a 300–3400 Hz, 8 kHz mu-law simulation. Human, scripted, synthetic and read material retain separate origin keys and source-channel strata. `arz` requires human dialect verification. This evaluates recognition **on** Egyptian speech. It has no dialect identification head. Identical post-transform waveform hashes and GPU model are checked. Three conditions on one speaker are one correlated observation. Use speaker/recording-level uncertainty for decisions. Hardware samples are taken roughly every 200 ms during the worker, including loading. These are device-wide usage and process RSS estimates. Decode times exclude model loading, browser capture and display.

### Detector track

Use a separate matched release, `P9_TASK="voice"` and the same **check → validation → freeze → test → report** procedure. Use `P9_MODELS=["aasist","rawnet"]` first. Run `P9_MODELS=["aradf"]` separately with `P9_ALLOW_ARADF=True` only when the checkpoint and free-resource checks pass. Repeat the order on test after recording the lock. Turn the ArA-DF switch back off. Each model uses the same 64,600 source samples. RawNetLite uses the first 48,000 after peak normalization. The three spoof scores are AASIST-L spoof minus bona fide logit, RawNetLite raw logit and the negative publisher bona fide score. These scores are uncalibrated. Thresholds maximize validation F1, with the highest threshold winning ties. Test EER and ROC-AUC are descriptive curve statistics. They never reset the validation cutoff. Reports also include FPR, FNR, F1 and confusion matrices in `[[TN,FP],[FN,TP]]` order for all, clean, phone and noisy phone. Timing boundaries differ because the ArA-DF publisher measures the forward pass.

### Model and resource audit

Hub metadata on 14 December 2026 matched the five allowlists, pinned commit IDs, model licenses, file sizes and LFS hashes. Worker checks repeat before model retrieval. Releases have distinct data and weight rights. Download sizes exclude packages, converted models, exports and temporary files. Free-space floors are conservative operating limits, not measured peak consumption. No paid session is authorized.

| Worker and upstream pin | License | Model bytes | Minimum free VRAM / RAM / initial scratch |
|---|---|---:|---|
| [Whisper Small](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120) | MIT | 486,212,372 | 6,000 MiB / 8 GiB / 13 GiB |
| [MAdel121 Egyptian Small](https://huggingface.co/MAdel121/whisper-small-egyptian-arabic/tree/1388a7fd51d8f8ca7dccb58a927ce357a3fddd83) | MIT | 969,020,317 | same CT2 profile |
| [H2O Turbo](https://huggingface.co/h2oai/faster-whisper-large-v3-turbo/tree/0d50161d23807098c6b7ed53bbb70c7ce02702b9) | MIT | 1,621,665,983 | same CT2 profile |
| [QwenCleo-ASR](https://huggingface.co/mohammedaly22/QwenCleo-ASR/tree/50f6b901a3b882bdf28e71efd91f9f561510fc6f) | Apache 2.0 | 4,092,092,269 | 11,000 MiB / 12 GiB / 17 GiB |
| [Cohere Arabic](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026/tree/b4ed00974b7adaf3089eb34eaecb9c7f955b49e7) | Apache 2.0, gated | 4,134,280,796 | same native GPU floor |
| [ArA-DF](https://huggingface.co/ArabicSpeech/ArA-DF-Baseline/tree/31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37) | Apache 2.0 | 7,600,267,371 | 8,192 MiB / 10 GiB / 14 GiB plus a post-install check for missing weights + 2 GiB |
| [AASIST-L](https://github.com/clovaai/aasist/tree/a04c9863f63d44471dde8a6abcb3b082b07cd1d1) and [RawNetLite](https://huggingface.co/SpeechAntiSpoofingBenchmarks/RawNetLite/tree/f37dee3dabef8af2be3e9731d5b6c95d7d486dfc) | MIT, retain [notice](rawnetlite-license.txt) | 426,428 + 986,880 | same detector runtime |
| [Qwen 0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) and [1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) | Apache 2.0 | 491,400,032 + 1,117,320,736 | CPU / 4 GiB / 4 GiB |

- The notebook uses [isolated profiles](../kaggle/p9_runtime.py), a single visible GPU and managed Python 3.12.12. T4 requires CUDA FP16 with a compatible driver. The explicit gate checks compute capability at least 7.5 and driver major at least 560. CUDA 12.6 PyTorch 2.8.0, cuDNN and the selected imports are probed before model download. The [Whisper runtime](https://github.com/SYSTRAN/faster-whisper#gpu) pins faster-whisper 1.2.1, CTranslate2 4.6.0 and Transformers 4.55.4. Small and Turbo already use CT2. Egyptian Small requires an 80-mel, 51,865-token architecture check and FP16 conversion with its own tokenizer. [CT2 compute modes](https://opennmt.net/CTranslate2/quantization.html) allow an optional `int8_float16` runtime comparison. Its stored files remain the verified FP16 or original package.
- [Qwen-ASR 0.0.6](https://pypi.org/project/qwen-asr/0.0.6/) requires Transformers 4.57.6 and Accelerate 1.12.0. The model card uses BF16. The worker attempts FP16 on T4. Actual compatibility must be demonstrated on Kaggle. Use a free BF16-capable accelerator for the whole comparison if required. Cohere has its own Transformers 5.4.0 environment. The detector uses the verified Python 3.10.19 bootstrap with DeepFense at `3f2fe1146c48ea4bacc480dd96d806b6c72c09cf` and [Phase 2B prerequisites](phase-2b.md). The assistants use [llama-cpp-python 0.3.2](https://github.com/abetlen/llama-cpp-python/releases/tag/v0.3.2). Installed package lists are recorded per worker. Hosted resolution, free quotas and actual GPU peaks have not been tested here.

## Deployment boundary

Review the independent application metrics, tails, false alarms and resource headroom before promoting anything. Keep the existing Small snapshot and explicit CPU fallback intact. No candidate transfer to the laptop has been authorized. After separate approval for exact bytes, verify a CT2 export receipt via an independent digest, verify every file in a new isolated directory, preserve license notices and test an offline standalone `WhisperModel` with `local_files_only=True`. Reassess accuracy and latency with the same frozen conditions and a new authorized microphone pilot. Runtime INT8 on CPU needs its own measurement. The live worker checks pinned identities. Add a separately named, explicitly selected provider and hashes through code review if a candidate passes. Never rename a candidate to an existing verified model. Roll back by selecting the original Small configuration and restarting the demo. Native Cleo/Cohere stay on Kaggle for research. Keep detector abstention, CAMeLBERT's original cutoff and the existing Qwen unless separate acceptance evidence supports a change.

## Local verification · 14 December 2026

**262 distinct tests passed.** The Kaggle suite ran 144 tests. The minimal environment passed 139 and skipped five Streamlit tests, which all passed in the separate Python 3.11 environment. The API passed 69 tests, audio experiments six and the web app 43. The FastAPI and TypeScript contract checks and frontend type check passed. The existing eight cells remained intact. The 13-cell notebook passed the Jupyter v4.5 schema check and offline preview. Its SHA-256 is `1bccfa321539f401cc74511713375a8f214f71df53333b78d4439d359415f4a0`. The Base64 round trip produced the same code ZIP. The extracted assistant input passed admission for 12 development cases.

The private overlap check read the pinned ASLC workbook (448 rows) and the 24 frozen VISHGUARD records. The latter matched the [archived evidence](evidence/phase-7.json) digest `2ee1264700f6c3341703836220af7e9b8dd8b6dbc8c0c68fb61365b3868660a7`. No approved Egyptian fraud cohort was present. No threshold was selected.

### Local diagnostics

The [captured control output](evidence/phase-9-controls.txt) used code extracted from this ZIP and existing, hash-verified assets. These checks bypassed hosted retrieval and used CPU only. They do not enter any independent comparison.

- The constrained Qwen2.5-0.5B-Instruct Q4_K_M worker (llama-cpp-python 0.3.2, seed 407, four threads) produced 12 complete follow-ups. Total response generation took 26.144 s, or 2.179 s per reply, excluding loading and topic probes. The separate forced-choice probe matched **3 of 12** authored topics. It returned `language` ten times and `summary` twice. Rotating all six options yielded 18/72 authored matches and 42/72 B answers. **Zero of 12 prompts** retained the same semantic topic across all six orders. This exposes order sensitivity. The 72 decisions are repeated probes on 12 prompts and do not measure independent call accuracy. Other local tests ran concurrently, so timing is indicative only. No blind human judgments have been collected.
- AASIST-L misclassified the first 64,600 samples of the known [FLEURS Arabic read-speech control](phase-2a.md) as spoof. RawNetLite returned a raw logit of −2.024571 on the first 48,000 samples. Its Phase 9 decision threshold is unset. One repeated control cannot establish generalization or detector reliability.
- Hosted workers, downloaded checkpoints, T4 performance, the 1.5B assistant and held-out comparisons still require the authorized Kaggle runs. No winner has been selected.

### Reproduce from the repository root

Use the project's existing environments. No installs are required for packaging or offline admission.

```powershell
.\.venv\Scripts\python kaggle/phase9_bundle.py
.\.venv\Scripts\python kaggle/phase9_inputs.py check docs/phase-9/assistant --sha256 79b1fa13f6e7654c24e969d767c3c13d219b637a2e23324c625cffb683c118c0
.\.venv\Scripts\python -m unittest discover -s kaggle -q
py -3.11 -m unittest discover -s kaggle -p test_review_streamlit.py -q
Push-Location apps/api
..\..\.venv\Scripts\python -m unittest discover -s tests -q
..\..\.venv\Scripts\python -m scripts.export_openapi --check
.\data\phase-2a\venv\Scripts\python -m unittest experiments.audio.test_audio -q
Pop-Location
npm.cmd run contracts:check
npm.cmd run typecheck
npm.cmd test
```

The builder refreshes the Phase 9 cells, two ignored source uploads and the separate prompt ZIP. If the digest changes, review the inputs, keep the notebook paired with its own TXT and start a fresh protocol. The prompt files can always be uploaded directly as the separate assistant dataset.
