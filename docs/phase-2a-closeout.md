# Phase 2A closeout · 3 December 2026

The unified Kaggle run completed on a Tesla T4, driver 580.178.04. Whisper Small made five fewer word errors than Base on the same 38.34 seconds of Arabic speech. ArA-DF separated the six selected recordings. The experiment establishes that both inference paths run. Three read-speech clips, one TTS source, and distinct recording conditions per class cannot establish Egyptian call-domain performance or justify a deployment threshold.

| Model | Clips | Word edits / words | WER | Sum of inference time | RTF | Peak process RSS | Sampled peak device memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whisper Base | 3 | 25 / 69 | 36.23% | 1.419 s | 0.037 | 821.60 MiB | 377 MiB |
| Whisper Small | 3 | 20 / 69 | 28.99% | 1.389 s | 0.036 | 1191.92 MiB | 921 MiB |
| ArA-DF | 6 | — | — | 1.771 s | — | 5928.93 MiB | 1565 MiB |

ArA-DF evaluated three human and three synthetic clips. With spoof as the positive class it produced TP 3, TN 3, FP 0, FN 0. Accuracy, precision and recall were 100%, F1 was 1.000 and the publisher's bona fide logit yielded ROC-AUC 1.000. Timing sums exclude model loading. Device memory is sampled device-wide every 100 ms. The timings come from one run and do not establish a speed advantage for Small.

## Revisions and inputs

| Component | Pinned revision |
| --- | --- |
| Systran/faster-whisper-base | `ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66` |
| Systran/faster-whisper-small | `536b0662742c02347bc0e980a01041f333bce120` |
| ArabicSpeech/ArA-DF-Baseline | `31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37` |
| DeepFense | `3f2fe1146c48ea4bacc480dd96d806b6c72c09cf` |
| SADA source fingerprint | `456f8c66591fd4460a6aa2b73cbda66e9206dc843a26e853b580d82b75f2ac6d` |

Human references came from the ar_eg test split of Google FLEURS. The ASLC-448 v5 recordings are OpenAI TTS, including recordings with legitimate content. Both sources carry CC BY 4.0. Clip-level identities and hashes are checked by the pinned evaluator. [FLEURS](https://huggingface.co/datasets/google/fleurs) · [ASLC-448 v5, Mohammed Tawfik](https://doi.org/10.17632/p384bgyzz3.5)

Whisper used Python 3.12.12 and the detector used Python 3.10.19. The unified notebook provisions separate workers. Before accessing the PyTorch cu126 index the detector worker checks pip, uses ensurepip if missing, then installs pip 25.3 and typing-extensions 4.15.0 from PyPI if below those minima. It verifies the actual interpreter and import. The regression suite checks this ordering. The original JSON contains each worker's full pip freeze. [Unified notebook](../kaggle/SADA_Shield_All_in_One_Kaggle.ipynb) · [Execution instructions](../kaggle/README.md)

## Evidence

The original seven files were copied byte-for-byte into ignored local storage under `kaggle/dist/phase-2a-evidence/`, retaining the report's relative links. The Whisper run is `20261203T170607Z-2597f61d`, ArA-DF is `20261203T171149Z-961f107c`, and evaluation is `20261203T171151Z-17567a3b`. Verification matched CSV cells to JSON, checked clip hashes, model revisions, the evaluator's producer run IDs and byte hashes, and reproduced both the summary rows and report text from the originals.

| Original file | SHA-256 |
| --- | --- |
| whisper.json | `59c565f1ac056f56b11532b6dda8244e2118951f951e9f12d472c66a8322c450` |
| whisper.csv | `3425c3b915fed1d39ef28a3f955dba89c2ac13016bacc85c371a483b79245cfe` |
| aradf.json | `e32376c5f52189d7515d14db8a18c88861c8ec5e25d8ff082211c610c52fa61c` |
| aradf.csv | `1b6b4dca79b757ff7cc929f10e34abb01a3a8a4ace1c293dea82868bed6fa02c` |
| evaluation.json | `820f3911450c7c0d121e503a0a648d35f1b2241c73181bdf33ce0dc371ffc22d` |
| evaluation.csv | `b3db261c2453b17e84f3b4d3bf6858fb7972ecc37b940df6e23471b58f69b6f8` |
| report.md | `a4634be6af0a477ec4a15f0cbdd3687711f25e968700286ec6d6bcdb3a079479` |

## Local verification

On 3 December all 51 lightweight tests passed (25 Kaggle, 11 API, 6 audio and 9 web). The OpenAPI and TypeScript contract checks and frontend typecheck passed. The Kaggle tests run all four Phase 2A notebooks in offline preview. The [local CPU experiment](phase-2a.md) records the earlier Tiny and AASIST-L results separately.
