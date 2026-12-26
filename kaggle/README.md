# SADA Shield audio benchmarks on Kaggle

For **Phase 9** use [the unified evaluation notebook](Phase_2B_Egyptian_Audio_Evaluation.ipynb) with the [upload files and cell order](../docs/phase-9.md). The [input guide](../docs/phase-9/collection.md) covers private recordings and release checks. Earlier feasibility studies are documented below.

Use notebooks 01 and 02 in separate, manually started Kaggle GPU sessions. Notebook 03 consumes their saved outputs on CPU. The laptop needs only Python’s standard library to package and test this workflow. The Phase 2A CPU findings remain in the [original report](../docs/phase-2a.md).

| Notebook | Public input | Output of a successful run |
| --- | --- | --- |
| [01 · Whisper benchmark](01_whisper_benchmark.ipynb) | Three FLEURS Arabic human recordings and references | Six transcriptions with segments, latencies and memory measurements |
| [02 · Arabic deepfake](02_arabic_deepfake.ipynb) | The same three human recordings and three labeled TTS clips | Six sets of raw logits, decisions, publisher scores and timings |
| [03 · Audio evaluation](03_audio_evaluation.ipynb) | Exact JSON outputs of 01 and 02 | Corpus WER and speed per Whisper model, detector confusion counts, precision, recall, F1, accuracy and ROC AUC |

## Prepare a code input locally

From the monorepo root run the following commands with Python 3.10 or later.

```sh
python -m unittest discover -s kaggle -p test_workflow.py -v
python kaggle/bundle.py
```

The second command creates `kaggle/dist/sada-audio-source.zip` and prints a source fingerprint. The archive contains an explicit list of Python files, including the Phase 2A sample preparer, Arabic text normalization and audio decoder. Inspect the inventory with `python -m zipfile -l kaggle/dist/sada-audio-source.zip`. Only this code ZIP is needed. Leave the project directory, local data, recordings, `.env` files and credentials on the laptop.

1. Create a **private Kaggle Dataset** containing the single code ZIP. Record its version and printed fingerprint. Kaggle may expand the ZIP on ingestion. The notebooks support both the ZIP and a directory containing its extracted Python files.
2. Create a private notebook and import the corresponding checked-in `.ipynb` through the editor’s notebook import/upload control. Use **Add Input** to attach the code dataset to each notebook. Select the same input version for all three. If discovery finds multiple inputs, set `SOURCE` to the exact ZIP or extracted directory shown in the Input panel.
3. For 01 and 02, enable Internet and choose an NVIDIA T4 or newer GPU with sufficient **free** memory. A T4 ×2 allocation uses one GPU. For 03, choose CPU and leave Internet off. Access to GPU sessions or Internet may require account verification and available quota.
4. Run each setup cell. Review the GPU name and free space on `/tmp`, `/kaggle/input` and `/kaggle/working`. Input is read-only. Weights, Python environments and public audio use session scratch under `/tmp/sada-audio`. Only result JSON and CSV files go under `/kaggle/working/sada-results`.

Kaggle documents a 12-hour CPU/GPU session limit and 20 GB of saved working output. The account’s current accelerator availability, weekly quota, idle timer and session limits in the editor determine whether a run can finish. Stopping a session can release scratch contents. Save the output version while the results are present. [Kaggle Notebooks specifications and output chaining](https://www.kaggle.com/docs/notebooks)

### Update an existing private source dataset

1. Create a **new version** of the existing private `sada-audio-source` dataset. Replace its previous ZIP with the regenerated `kaggle/dist/sada-audio-source.zip` in that version.
2. For the detector fix, import the updated `02_arabic_deepfake.ipynb`. In its Input panel select the new dataset version, then restart the session to clear Python’s module and ZIP caches. A future paired evaluation needs the same source version in all three notebooks.
3. Enable Internet and the T4 accelerator. Run the source and session resource cells with the switches off. Check the displayed kernel version, selected `worker_python` and **mounted source fingerprint**. For this fix the embedded fingerprint is `456f8c66591fd4460a6aa2b73cbda66e9206dc843a26e853b580d82b75f2ac6d`. The ZIP file itself has a separate checksum.
4. For notebook 02, enable **only** `PREPARE_WORKER` and execute that cell. It installs the pinned interpreter if needed, creates the dedicated detector venv and runs its resource checks there. Expect `python` and `worker_python` to both show `3.10.19`, with `executable` under `/tmp/sada-audio/venv-aradf-managed-3.10.19/`. Stop here for the requested new worker preflight. Preserve the earlier Whisper run and its source version. Notebook 03 requires matching producer fingerprints for a future paired evaluation.

## Run 01 and 02

### Detector preflight on the Python 3.13.16 Kaggle image

The model card creates a Python 3.10 environment. DeepFense 0.2.2 at `3f2fe1146c48ea4bacc480dd96d806b6c72c09cf` declares Python ≥3.10, torch/torchaudio ≥2.1 and ≤2.9, and torchvision ≥0.12 and ≤0.23. Its wav2vec2 frontend imports its bundled Fairseq-format loader. The pinned inference stack uses this loader directly and has no separate Fairseq package pin. We selected the publisher’s Python minor and the CPython 3.10.19 patch shipped in the pinned uv manifest. [Publisher setup](https://huggingface.co/ArabicSpeech/ArA-DF-Baseline/blob/31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37/README.md) · [DeepFense dependency ranges](https://github.com/Yaselley/deepfense-framework/blob/3f2fe1146c48ea4bacc480dd96d806b6c72c09cf/pyproject.toml) · [Bundled loader](https://github.com/Yaselley/deepfense-framework/blob/3f2fe1146c48ea4bacc480dd96d806b6c72c09cf/deepfense/models/modules/fairseq_local/loader.py)

The 3.13.16 kernel selects the GPU and starts child processes. Worker preflight checks both the running Python patch and the detector venv path, including when reusing a cached interpreter. Package installation and both model actions execute with this same venv’s Python. The Whisper worker has its own site-packages. After the interpreter check, two further opt-in steps are available:

- `INSTALL_PACKAGES` installs the CPython 3.10 Linux CUDA 12.6 wheels for torch/torchaudio **2.8.0+cu126** and torchvision **0.23.0+cu126**. In the worker, it runs pip check, imports the decoder, OmegaConf, DeepFense and its Fairseq loader, checks the registered detector, frontend, AASIST backend and classification head, and synchronizes a CUDA tensor operation. Record the reported worker path, device and cuDNN version.
- `INSPECT_CHECKPOINTS` checks the publisher config, hashes and tensor indexes using one bounded 1 MiB read per checkpoint. It reports whether the full files would fit. Keep `RUN_BENCHMARK=False` throughout preflight. No detector prediction is produced by inspection.

**Storage.** All detector pip temporary files, wheel staging, venv and checkpoint writes use the scratch filesystem under `/tmp/sada-audio`. The worker setup and bounded inspection require 1 GiB free scratch. A fresh dependency install has a separate 14 GiB admission threshold: the compressed torch, audio, vision, NVIDIA and Triton wheels alone total about 3.38 GB before expansion and DeepFense dependencies. Working storage needs 1 MiB for small results. A reported 19.5 GiB on Working establishes only that mount’s available space. Check the separate scratch reading after installation.

For a future full run, the transfer gate checks the **checkpoint directory** for the combined missing bytes plus 2 GiB headroom, both before fetching samples and before each weight. An empty cache requires **9,747,751,019 free bytes** (about 9.08 GiB). Each streamed file is renamed on the same filesystem. Correct-size cached files still undergo their pinned SHA-256 verification. The single-device 8 GiB free VRAM and 10 GiB available host RAM guards also apply; GPU memory is never summed across the two T4s.

### Benchmark execution

Each switch is initially `False`. In an interactive session change one switch, execute its cell, and review its output before progressing.

1. Enable `INSTALL_PACKAGES` on the selected Kaggle GPU. Each workflow creates a separate Python environment. The ArA-DF CUDA wheel set is itself a multi-GB download. Installation checks the selected GPU, host memory and scratch disk before invoking pip.
2. Enable `INSPECT_CHECKPOINTS`. This imports the inference stack and checks pinned Hub metadata, expected weight sizes and SHA-256 digests. For Whisper it checks auxiliary files under 4 MB each, the Arabic tokenizer ID, 128 KiB of each binary, CTranslate2 FP16 support and native CUDA libraries. For ArA-DF it checks the bundled Fairseq loader, detector registry, config, labels, input size and PyTorch CUDA operation. A 1 MiB HTTP range from each PyTorch file contains its shape index. The runner verifies the prefix hashes and compares the layer-24 XLS-R dimensions, overlapping frontend tensors and two-class head before downloading weights.
3. Enable `RUN_BENCHMARK` when ready for the full transfers. The runner repeats preflight and checks the public sample hashes before fetching the weights. It streams and verifies each weight under the pinned revision. ArA-DF uses the publisher’s config and model builder, substitutes the verified XLS-R path, loads the full detector state strictly on CPU, then moves it to the GPU. Full tensor compatibility and actual peak memory become known at this step. Any failed check stops the run before results are published.
4. Record the printed run directory and save the notebook version with outputs. In an interactive session, use the save option that retains the current outputs when offered. **Save & Run All** executes a fresh session and can consume GPU quota again. A fresh run requires the installer and benchmark switches enabled together. Keep the switches off in the GitHub copy.

| GPU environment | Whisper Base and Small | ArA-DF |
| --- | --- | --- |
| Python | Standard CPython 3.10–3.14, Linux x86-64, glibc 2.28+. Other kernel ABIs use a managed CPython 3.12.12 worker. | Dedicated managed CPython 3.10.19, Linux x86-64, glibc 2.28+ |
| Runtime pins | faster-whisper 1.2.1, PyAV 15.1.0, psutil 7.0.0, cuBLAS 12.6.4.1, cuDNN 9.10.2.21 and the per-Python pins below | DeepFense 0.2.2 from commit `3f2fe1146c48ea4bacc480dd96d806b6c72c09cf`, PyTorch/torchaudio 2.8.0 and torchvision 0.23.0 CUDA 12.6, OmegaConf 2.3.0, transformers 4.55.4, librosa 0.11.0 |
| Free GPU / host RAM guard | 3 GiB / 3 GiB | 8 GiB / 10 GiB |
| Free scratch guard, install / model step | 6 GiB / 2 GiB | 14 GiB install / 1 GiB inspection / missing weights + 2 GiB for full transfer |
| State and batch | CTranslate2 FP16, one model at a time | FP32 eval mode, batch size one |

The guards are conservative admission thresholds. This recipe checks for NVIDIA driver major 560 or newer and compute capability 7.0 or newer. Actual compatibility also depends on the native imports and GPU tests. Each producer records installed packages from its isolated interpreter, Python, GPU, driver, resource readings, model revisions and source fingerprint in JSON. Retain the Kaggle image/version alongside those outputs for repeat runs. The package resolver may select newer transitive dependencies in a fresh environment. [faster-whisper GPU requirements](https://github.com/SYSTRAN/faster-whisper/tree/v1.2.1#gpu) · [PyTorch CUDA wheel combinations](https://pytorch.org/get-started/previous-versions/) · [DeepFense package requirements](https://github.com/Yaselley/deepfense-framework/blob/3f2fe1146c48ea4bacc480dd96d806b6c72c09cf/pyproject.toml)

### Python and wheel compatibility

The earlier exception did not report the kernel minor version. Notebook 01 now displays it and selects the following worker profile. ONNX Runtime is a dependency of faster-whisper even with VAD disabled. The full dependency graph resolved using Linux wheel metadata for each standard CPython minor from 3.10 through 3.14.

| Worker Python | CTranslate2 | NumPy | ONNX Runtime |
| --- | --- | --- | --- |
| 3.10–3.12, including the managed worker | 4.6.0 | 1.26.4 | 1.23.2 |
| 3.13–3.14 | 4.6.2 | 2.3.5 | 1.24.4 |

| Pinned distribution | Published Python compatibility for Kaggle Linux x86-64 |
| --- | --- |
| faster-whisper 1.2.1 | Python ≥3.9, universal wheel. Requires CTranslate2 ≥4 and <5. [Release metadata](https://pypi.org/pypi/faster-whisper/1.2.1/json) |
| CTranslate2 4.6.0 / 4.6.2 | Both require Python ≥3.9. Standard CPython wheels cover 3.9–3.13 / 3.9–3.14 respectively. [4.6.0 files](https://pypi.org/project/ctranslate2/4.6.0/#files) · [4.6.2 files](https://pypi.org/project/ctranslate2/4.6.2/#files) |
| NumPy 1.26.4 / 2.3.5 | Standard CPython wheels cover 3.9–3.12 / 3.11–3.14 respectively. [1.26.4 files](https://pypi.org/project/numpy/1.26.4/#files) · [2.3.5 files](https://pypi.org/project/numpy/2.3.5/#files) |
| ONNX Runtime 1.23.2 / 1.24.4 | Standard CPython wheels cover 3.10–3.13 / 3.11–3.14 respectively. [1.23.2 files](https://pypi.org/project/onnxruntime/1.23.2/#files) · [1.24.4 files](https://pypi.org/project/onnxruntime/1.24.4/#files) |
| PyAV 15.1.0 / psutil 7.0.0 | PyAV has standard CPython 3.9–3.14 wheels. psutil uses the CPython 3.6+ stable ABI. [PyAV files](https://pypi.org/project/av/15.1.0/#files) · [psutil files](https://pypi.org/project/psutil/7.0.0/#files) |
| nvidia-cublas-cu12 12.6.4.1 / nvidia-cudnn-cu12 9.10.2.21 | Python 3 platform wheels containing native CUDA 12 libraries. NVIDIA lists Turing compute capability 7.5 for this cuDNN release. Installation loads cuBLAS 12 and cuDNN 9 and checks visible CUDA hardware and FP16 through CTranslate2. [cuBLAS files](https://pypi.org/project/nvidia-cublas-cu12/12.6.4.1/#files) · [cuDNN files](https://pypi.org/project/nvidia-cudnn-cu12/9.10.2.21/#files) · [NVIDIA support matrix](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.10.2/reference/support-matrix.html) |
| uv 0.9.18 (fallback bootstrap) | Python ≥3.8 for its Linux installer wheel. Its manifest pins the CPython 3.12.12 and 3.10.19 standalone builds and SHA-256 digests. [uv wheel](https://pypi.org/project/uv/0.9.18/#files) · [Interpreter manifest](https://github.com/astral-sh/uv/blob/0.9.18/crates/uv-python/download-metadata.json) |
| ArA-DF pins | The CUDA 12.6 torch 2.8.0, torchaudio 2.8.0 and torchvision 0.23.0 indexes have standard CPython 3.9–3.13 wheels. DeepFense 0.2.2 requires Python ≥3.10. OmegaConf 2.3.0 requires ≥3.6, transformers 4.55.4 ≥3.9, and librosa 0.11.0 ≥3.8. The detector also uses psutil 7.0.0. Notebook 02 uses a separate CPython 3.10.19 worker for this stack. [torch](https://download.pytorch.org/whl/cu126/torch/) · [torchaudio](https://download.pytorch.org/whl/cu126/torchaudio/) · [torchvision](https://download.pytorch.org/whl/cu126/torchvision/) · [OmegaConf](https://pypi.org/project/omegaconf/2.3.0/) · [transformers](https://pypi.org/project/transformers/4.55.4/) · [librosa](https://pypi.org/project/librosa/0.11.0/) |

On notebook 01, for an unverified kernel ABI, a free-threaded build or a kernel missing `ensurepip`, preflight reports `managed_worker=True`. The explicit install cell bootstraps uv, provisions CPython 3.12.12 and creates its venv under `/tmp/sada-audio`. All Whisper installs require binary wheels. Package installation, checkpoint inspection and inference use the same venv. Kaggle Internet access must allow PyPI and, for the fallback, the interpreter release on GitHub. [Managed Python installation](https://docs.astral.sh/uv/guides/install-python/)

### Model files

| Publisher model and license | Immutable revision | Weight bytes |
| --- | --- | ---: |
| [Systran/faster-whisper-base · MIT](https://huggingface.co/Systran/faster-whisper-base/tree/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66) | `ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66` | 145,217,532 |
| [Systran/faster-whisper-small · MIT](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120) | `536b0662742c02347bc0e980a01041f333bce120` | 483,546,902 |
| [ArabicSpeech/ArA-DF-Baseline · Apache-2.0](https://huggingface.co/ArabicSpeech/ArA-DF-Baseline/tree/31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37) | `31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37` | 3,791,399,129 detector + 3,808,868,242 XLS-R |

Both Whisper releases are multilingual CTranslate2 conversions. ArA-DF uses a Fairseq-format wav2vec2 XLS-R 300M frontend, 1,024-dimensional features, AASIST backend and two-class cross-entropy head. Class 1 is bona fide. The runner uses the publisher’s audio loading, 16 kHz mono crop/repeat-pad to 64,600 samples, and class-1 scoring. DeepFense supplies the Fairseq-format loader. These PyTorch files require full deserialization, restricted here to the exact checked publisher hashes. [Publisher inference script](https://huggingface.co/ArabicSpeech/ArA-DF-Baseline/blob/31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37/run_inference.py) · [Published architecture](https://huggingface.co/ArabicSpeech/ArA-DF-Baseline/blob/31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37/config.yaml)

### Required public samples and attribution

- **Google FLEURS, Conneau et al., CC BY 4.0.** Egyptian Arabic locale `ar_eg`, test split, release `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. Human WAV stems are `10019390257075855641`, `10035416633083120372` and `10080665469720750912`. References come from the normalized transcript column of the matching test TSV. Acquisition uses a bounded archive range. Whisper resamples the recordings to 16 kHz mono for inference. [Pinned test files](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ar_eg) · [Dataset card and license](https://huggingface.co/datasets/google/fleurs)
- **Mohammed Tawfik, ASLC-448 v5, CC BY 4.0**, DOI `10.17632/p384bgyzz3.5`. The detector uses `CONV_0195`, `CONV_0331` and `CONV_0150`. All three are OpenAI TTS and labeled spoof, including recordings in the publisher’s `not_scam` folder. Acquisition fetches individual ZIP member ranges. Detector preprocessing uses only the first 4.0375 seconds of longer recordings and repeat-pads shorter ones. Preserve these attributions with shared derived results. [Publisher record, generation method and license](https://data.mendeley.com/datasets/p384bgyzz3/5) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Evaluate and read the outputs

In 03 choose **Add Input → Notebook Output** for each completed producer version. Run the path-discovery cell and copy the exact paths for `whisper.json` and `aradf.json` into `WHISPER_JSON` and `ARADF_JSON`. Enable `RUN_EVALUATION`. The evaluator checks the source fingerprint, revisions, complete sample sets, hashes, labels, finite measurements and duplicate rows. Each run publishes a new directory containing a JSON document and a CSV table. An interrupted run produces no completed result pair.

- **Whisper** uses Arabic transcription, beam 5, temperature zero, VAD off and previous-text conditioning off. The timer spans transcription and segment iteration. File decoding and model loading are separate from inference time. There is no warm-up, so the first clip includes first-inference overhead. Corpus WER is total word edits divided by total reference words using Phase 2A NFKC normalization, punctuation handling and diacritic/tatweel removal. Corpus real-time factor is total inference seconds divided by total audio seconds. Empty hypotheses count as deletions.
- **ArA-DF** times the synchronized forward pass after input transfer. The larger of the two class logits sets the class; a tie selects class 0. The confusion counts and precision, recall and F1 use spoof as positive. Undefined precision is JSON null and an empty CSV field. ROC AUC ranks the publisher’s raw bona fide score with half credit for ties. These logits are uncalibrated. The six recordings have different corpus and recording conditions by class, which can confound accuracy.
- **Memory and provenance** are in producer JSON. Sampled resident process memory covers model loading, decode and inference. Device-wide VRAM sampled every 100 ms can include other processes and miss short spikes. The detector also records PyTorch peak allocated bytes. Per-clip CSV repeats the model load time for lookup. Count it once per model. Evaluation JSON records the run IDs and SHA-256 of both input reports.

These public clips support feasibility and timing checks. Three read-speech references and one synthetic voice source cannot establish call-domain WER, general deepfake detection performance or an operational threshold. Use the reports as inputs to a later review before changing application behavior.

## GitHub and optional Kaggle CLI

Keep the notebooks, helpers and allowlist in GitHub. Build a new version of the private code input from the reviewed checkout when a helper changes. Import the matching notebook revision, record the Git commit alongside the input version, and retain the measured JSON/CSV on Kaggle. To bring editor changes back, download or pull the small notebook code into a scratch directory, clear outputs, restore opt-in switches to false, review the diff and run the offline checks before opening a PR.

For optional CLI use, authenticate via Kaggle’s official instructions and keep credentials in the user profile. Place each notebook and its metadata in its own ignored `kaggle/dist/` subdirectory. Replace the angle-bracket fields below with the actual directory, account and notebook slug. In metadata set `code_file`, `kernel_type=notebook`, `language=python`, private visibility and the code `dataset_sources`. Notebook 03 can reference the producer slugs in `kernel_sources`. Review the attached versions in the editor.

```sh
kaggle kernels init -p <folder>
kaggle kernels push --help
kaggle kernels push -p <folder> --no-run
kaggle kernels status <owner>/<slug>
kaggle kernels files <owner>/<slug>
kaggle kernels pull <owner>/<slug> -p <review-folder> -m
```

Use the push example only when you intend to publish the code and your installed CLI lists `--no-run`. Plain `kernels push` starts a job. For local results review, select individual JSON/CSV files in the output panel and check their sizes against the 50 MB limit. [Official CLI commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) · [Kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md) · [CLI credentials](https://github.com/Kaggle/kaggle-cli/blob/main/docs/configuration.md)

## Verified unified run

The standalone detector installer also provisions the dedicated worker and seeds pip and typing-extensions from PyPI before the CUDA wheel install. A fresh-worker regression checks the actual notebook entry point and its bootstrap against the measured unified notebook. This notebook-only stabilization retains the December 3 code bundle fingerprint `456f8c66591fd4460a6aa2b73cbda66e9206dc843a26e853b580d82b75f2ac6d`. Use the updated notebook 02 with the existing pinned code dataset.

The [unified notebook](SADA_Shield_All_in_One_Kaggle.ipynb) completed on 3 December 2026. Attach one matching code dataset, select a GPU, enable Internet and set MODE to "all" to repeat the run. The preview default is offline. The worker bootstrap checks pip and typing-extensions before installing detector dependencies. The [closeout report](../docs/phase-2a-closeout.md) records the measured outcomes, revisions, evidence hashes and local verification.
