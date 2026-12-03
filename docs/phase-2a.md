# Phase 2A · Arabic audio feasibility

The [3 December Kaggle closeout](phase-2a-closeout.md) records the successful Whisper Base, Small and ArA-DF runs.

The local commands below record the original experiment. Use the [Kaggle workflow](../kaggle/README.md) for new heavy audio runs. The local asset preparer now enforces a 50 MB per-download limit and can reuse verified files already on disk.

Verified on 30 November 2026 on `phase-2a/audio-feasibility`, from merged main commit `188600d`. Both audio packages started as declarations. The new entry points are local Python experiments. The API, frontend, SQLite schema and shared contracts retain their Phase 1A behavior.

| Component | Local outcome | Decision for Phase 2B |
| --- | --- | --- |
| Multilingual Whisper tiny via faster-whisper | WAV and MP3 transcribed on CPU with Arabic text and segment timestamps. Three human recordings produced 35 word edits across 69 reference words. | Advance to an analyst-reviewed transcript pilot. Measure call-domain recognition before feeding a transcript to fraud NLP automatically. |
| ArabicSpeech/ArA-DF-Baseline | Verified release, source, configuration and checkpoint sizes. Inference was blocked on this machine. | Evaluate on a separately provisioned machine with approval for both weights. |
| NAVER AASIST-L fallback | Scored all six clips on CPU. It accepted all three synthetic samples as bona fide and rejected one human sample. | Keep experimental. These results do not support a user-facing authenticity verdict. |

## Host and isolation

| Resource | Observed |
| --- | --- |
| OS / CPU | Windows 11 Enterprise, build 26300. Intel Core i5-12500H, 12 physical cores and 16 logical processors. Both CPU experiments used four inference threads. |
| Memory / storage | 15.63 GiB OS-visible RAM, 1.79 GiB available at initial inspection. D: had approximately 10.7 GB free. Availability varies during use. |
| GPU | NVIDIA RTX 3050 Laptop, 4,096 MiB VRAM, 3,962 MiB initially free, driver 617.14. Intel Iris Xe also present. |
| Python / PyTorch | Application and audio Python 3.11.0. Host PyTorch 2.8.0 CPU build reported `torch.version.cuda = None`. The application venv has no PyTorch. |
| Audio environment | Separate ignored `apps/api/data/phase-2a/venv`, with read access to host packages to reuse CPU PyTorch. faster-whisper 1.2.1, CTranslate2 4.6.0, PyAV 15.1.0, NumPy 1.26.4, psutil 7.0.0. |

## Arabic speech recognition

The experiment uses `Systran/faster-whisper-tiny`, revision `d90ca5fe260221311c53c58e660288d3deb8d356`. The publisher identifies it as an MIT-licensed CTranslate2 conversion of the multilingual OpenAI Whisper tiny model. The four approved files total 78.20 MB. Preparation checks each SHA-256. The runner requires a local model and tokenizer and calls faster-whisper with `local_files_only=True`. [Pinned model card](https://huggingface.co/Systran/faster-whisper-tiny/tree/d90ca5fe260221311c53c58e660288d3deb8d356) · [faster-whisper v1.2.1](https://github.com/SYSTRAN/faster-whisper/tree/v1.2.1)

PyAV decodes a local WAV or MP3 and resamples the first audio stream to mono 16 kHz float32. Validation covers file existence, extension/container agreement, empty or corrupt content, non-finite samples, digital silence, a 64 MiB input limit and a five-minute decoded limit. The ASR runner fixes the language to Arabic and the task to transcription, uses beam size 5, and disables VAD and previous-text conditioning. It consumes the segment generator before recording the inference time. Output JSON includes transcript text, segment text and start/end seconds, duration, execution mode and measurements.

### Human samples and method

Google FLEURS `ar_eg/test` contains recordings of people reading reference sentences. The publisher specifies CC BY 4.0. We used the first three WAV members in its pinned test archive and joined them by filename to the normalized reference column of the matching publisher TSV. For the separate MP3 check we encoded the first recording at 24 kHz. The evaluator keeps that derivative out of WER and speaker counts. [Conneau et al., FLEURS collection method](https://arxiv.org/html/2205.12446) · [Google FLEURS release](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ar_eg) · [Dataset license](https://huggingface.co/datasets/google/fleurs)

| Local clip | FLEURS ID / original WAV stem | Audio s | Segments | Word edits / reference words | Model load s | Inference s | Total s | Peak RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| human-0 | 1993 / 10019390257075855641 | 8.16 | 2 | 10 / 15 | 0.187 | 0.599 | 0.795 | 425.5 |
| human-1 | 1730 / 10035416633083120372 | 14.16 | 1 | 13 / 30 | 0.195 | 0.779 | 0.986 | 428.1 |
| human-2 | 1995 / 10080665469720750912 | 16.02 | 2 | 12 / 24 | 0.197 | 0.960 | 1.170 | 426.4 |
| human-0, MP3 derivative | Same recording | 8.16 | 2 | Excluded | 0.188 | 0.648 | 0.853 | 425.9 |

**CPU int8 WER was 50.7%** on these three recordings. The scorer uses minimum word insertions, substitutions and deletions after NFKC, case folding, removal of combining marks and tatweel, and punctuation-to-space conversion. As an example, the first reference starts “تشكلت في المحيط الأطلسي”; the model returned “دشكلات في المحيد الأطلاص”. Its segments were 0.00–5.46 s and 5.46–7.76 s. Timestamps are model estimates. This sample provides no timestamp alignment ground truth.

Each table row comes from a fresh process run serially. The timed region includes decode, model construction and inference after the top-level runtime imports. Total time excludes interpreter startup. RSS is total process resident memory sampled every 10 ms during the timed region, including its initial footprint. A brief peak may fall between samples. OS file caches could remain warm. These measurements describe this host and input set.

### GPU result

CTranslate2 enumerated one CUDA device and reported FP16 support. An actual CUDA transcription failed during the native call because `cudnn_ops64_9.dll` could not be loaded. A subsequent DLL check also failed to load `cublas64_12.dll`. The Windows runner now checks the required runtime libraries before entering inference. CPU int8 worked. There is no measured GPU latency, peak GPU memory or GPU transcript. Re-test in a CUDA 12/cuBLAS and cuDNN 9 environment matched to CTranslate2 before sizing an accelerated deployment. faster-whisper uses CTranslate2 for inference independently of PyTorch's CUDA build. [Upstream GPU requirements](https://github.com/SYSTRAN/faster-whisper/tree/v1.2.1#gpu)

## ArabicSpeech baseline compatibility

The Apache-2.0 model release at `31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37` uses wav2vec2 XLS-R 300M features of dimension 1,024, an AASIST backend and two-class cross entropy. Its included `run_inference.py` builds the detector using DeepFense, loads the trained checkpoint and emits a class-1 bona fide score. The publisher’s scoring procedure converts clips to 16 kHz mono and crops or repeat-pads to 64,600 samples. Label 0 is spoof and label 1 is bona fide. [Pinned inference code](https://huggingface.co/ArabicSpeech/ArA-DF-Baseline/blob/31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37/run_inference.py) · [Config and license](https://huggingface.co/ArabicSpeech/ArA-DF-Baseline/tree/31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37)

| Required checkpoint | Publisher size | Purpose |
| --- | ---: | --- |
| `xlsr2_300m.pt` | 3,808,868,242 bytes | Frontend configured through `model.frontend.args.ckpt_path` |
| `best_model.pth` | 3,791,399,129 bytes | Trained detector state |

**Local blocker.** Neither checkpoint was cached or approved for download. Together they require 7,600,267,371 bytes. DeepFense, torchaudio and OmegaConf were also absent. Available host memory was already low before checkpoint loading. VRAM capacity and checkpoint file sizes alone cannot establish the actual inference memory requirement. There was no ArA-DF model execution, out-of-memory test, local score or latency measurement.

**Fairseq and PyTorch.** The model card suggests Python 3.10. DeepFense source at `3f2fe1146c48ea4bacc480dd96d806b6c72c09cf` declares Python ≥3.10, torch and torchaudio ≥2.1.0 and ≤2.9, and OmegaConf. In that revision the `source: fairseq` frontend imports **DeepFense’s bundled Fairseq-format loader**. Installing standalone Fairseq is unnecessary for this code path. The legacy Fairseq 0.12.2 release has no Windows CPython 3.11 wheel and pins older Hydra/OmegaConf. The supplied detector and XLS-R loaders use full PyTorch checkpoint deserialization; stage the exact publisher files in a dedicated environment. Python 3.11 incompatibility was not established. The host's CPU torch alone cannot supply the missing stack. [DeepFense package metadata](https://github.com/Yaselley/deepfense-framework/blob/3f2fe1146c48ea4bacc480dd96d806b6c72c09cf/pyproject.toml) · [Bundled XLS-R loader](https://github.com/Yaselley/deepfense-framework/blob/3f2fe1146c48ea4bacc480dd96d806b6c72c09cf/deepfense/models/modules/fairseq_local/loader.py) · [Fairseq release files](https://pypi.org/project/fairseq/0.12.2/#files)

## Verified compact alternative

The fallback uses NAVER's official **AASIST-L**, revision `a04c9863f63d44471dde8a6abcb3b082b07cd1d1`, using the repository's MIT-licensed implementation, its light configuration and the approved 426,428-byte pretrained checkpoint. This ASVspoof 2019 LA model runs directly on the waveform without XLS-R or Fairseq. The runner verifies the upstream Python source, config and weight digests, uses `weights_only=True`, loads the state strictly and runs in evaluation/inference mode. It applies the reference crop/repeat-pad rule to the first 4.0375 s. Output includes both raw logits, the larger-logit class, and the observed audio duration. A logit is uncalibrated. [Upstream release and weights](https://github.com/clovaai/aasist/tree/a04c9863f63d44471dde8a6abcb3b082b07cd1d1) · [Class convention and padding](https://github.com/clovaai/aasist/blob/a04c9863f63d44471dde8a6abcb3b082b07cd1d1/data_utils.py)

The three **synthetic** recordings are from Mohammed Tawfik, ASLC-448 v5, DOI `10.17632/p384bgyzz3.5`, CC BY 4.0. The publisher identifies the audio as OpenAI TTS. All three selected WAVs are in `audio/not_scam/` inside its audio ZIP. That directory describes the dialogue's fraud label; **all three authenticity labels are spoof**. Acquisition reads only the verified compressed member ranges. The three bona fide files are the FLEURS human recordings above. Individual SHA-256 digests are in the preparation script. [ASLC-448 v5, generation method and license](https://data.mendeley.com/datasets/p384bgyzz3/5)

| Clip | Ground truth | AASIST-L output | Bona fide logit | Inference s | Total s | Peak RSS MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| human-0 | Bona fide | Bona fide | 0.155 | 0.252 | 0.338 | 815.3 |
| human-1 | Bona fide | Spoof | −1.370 | 0.225 | 0.317 | 816.1 |
| human-2 | Bona fide | Bona fide | 2.048 | 0.215 | 0.301 | 816.6 |
| CONV_0195 | Spoof | Bona fide | 5.058 | 0.218 | 0.311 | 816.0 |
| CONV_0331 | Spoof | Bona fide | 6.794 | 0.226 | 0.318 | 816.7 |
| CONV_0150 | Spoof | Bona fide | 0.286 | 0.214 | 0.313 | 818.9 |

The fallback correctly classified **2/3 human and 0/3 synthetic** clips. Source corpus, speaker style and recording channel differ between classes. Six examples and one TTS source are insufficient for estimating deployment error rates or setting a detection threshold. The CPU-only torch build also correctly rejected a CUDA scoring request.

## Reproduce locally

From the repository root in PowerShell, switch to the API project. The following setup reuses the installed host CPU PyTorch 2.8.0. For a machine without an appropriate host torch installation, create a standard venv without `--system-site-packages` and install `torch==2.8.0` into that venv from the [official PyTorch CPU wheel index](https://download.pytorch.org/whl/cpu). The ASR dependencies are separate from the service requirements.

```powershell
Set-Location apps/api
py -3.11 -m venv --system-site-packages data/phase-2a/venv
$audioPython = '.\data\phase-2a\venv\Scripts\python.exe'
py -3.11 -m pip --python data/phase-2a/venv install -r experiments/audio/requirements.txt
```

Preparation is explicit and uses curl with download limits. Run the model commands only for approved weights. The samples command fetches the TSV, a 2 MiB prefix of the FLEURS archive, and three small ranges of ASLC audio. It verifies the selected audio bytes before use. A viewer API later refused random access due to its scan limit; the preparation script uses the pinned release files directly. These commands write beneath ignored `apps/api/data/phase-2a/`.

```powershell
& $audioPython -m experiments.audio.prepare whisper
& $audioPython -m experiments.audio.prepare aasist
& $audioPython -m experiments.audio.prepare samples
$env:HF_HUB_OFFLINE = '1'
& $audioPython -m sada.modules.speech_recognition.transcribe data/phase-2a/samples/human-0.wav --model-dir data/phase-2a/whisper-tiny
& $audioPython -m sada.modules.audio_deepfake.score data/phase-2a/samples/CONV_0195.wav --model-dir data/phase-2a/aasist-l
& $audioPython -m experiments.audio.evaluate | Out-File -Encoding utf8 data/phase-2a/results.json
& $audioPython -m unittest experiments.audio.test_audio -v
```

Supply a local WAV/MP3 path as the first CLI argument. Both runners default to CPU and accept `--device cuda` for a suitably configured machine. The evaluator uses fresh CPU subprocesses, stores the derived MP3 temporarily and emits detailed transcripts, timestamps, scores, labels, timings and memory measurements as JSON.

## Regression results and Phase 2B

All 11 existing backend tests and 9 existing frontend tests passed. The 6 isolated audio tests passed, including stereo WAV resampling, MP3 decoding, invalid formats, digital silence, duration limits and offline model errors. Both contract checks, Python application dependency checks, frontend type checking and production build passed. A separate probe of the existing app returned HTTP 200 for both SQLite health and the fitted Phase 1A fraud endpoint. The existing backend suite fits small temporary NLP test fixtures as part of its tests. All audio inference used pretrained weights.

For Phase 2B, evaluate a stronger multilingual ASR model against tiny on consented, independently transcribed telephone speech, split by speaker, dialect and channel. Include fraud-relevant words, numbers and negation; an analyst should be able to correct a transcript before classification. For authenticity, prioritize the ArabicSpeech model on a provisioned host with matched torch/torchaudio and sufficient RAM/disk. Start with batch size one and measure actual load and inference peaks. Compare both detectors on a larger, rights-cleared, source-balanced set including multiple generators and phone codecs before choosing a model or threshold.
