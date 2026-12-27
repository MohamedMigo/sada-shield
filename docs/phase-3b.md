# Phase 3B candidate model training

The ASLC-448 historical text benchmark has a separate GPU training track in the unified notebook. Its frozen publisher labels and split are verified. The custom Egyptian release still requires independently reviewed training and evaluation material. [Legacy benchmark and exact Kaggle settings](aslc-legacy-benchmark.md)

The current Fraud v2 packet contains 6,339 text candidates. Human approvals, independent validation and test examples, and admitted audio clips are all zero. The original 5,367-row packet is preserved. The new review guide covers the diversity audit, local Streamlit annotation and mandatory test freeze. [Dataset quality and review](phase-3b-review.md)

## What was acquired

| Text source | Actual review queue | Origin and limits |
| --- | ---: | --- |
| Original four-turn Egyptian Arabic conversations | 5,000 | Fictional, template-generated. Proposed categories are 2,500 retrospective fraud examples, 1,250 legitimate banking conversations and 1,250 everyday conversations. Twenty scenario families contain 60 distinct event/outcome combinations. |
| New Egyptian Arabic dialogue branches | 972 | Four distinct events and three context-specific outcomes in each of 81 new families. Each candidate still requires human review. |
| MASSIVE Arabic Saudi train split | 100 | Human-localized single utterances. Selected 20 distinct texts each for cooking, weather, alarms, calendar and music from 11,514 source rows. These supply ordinary negatives after review. |
| ASLC-448 v5 | 267 | Previously assigned to the original TF-IDF training split, including 155 scam, 112 legitimate and 51 Egyptian examples. Published simulations. The original 90 validation and 91 test calls stay reserved. |

The expanded packet is in `kaggle/dist/phase-3b/quality-v2/`. The original packet remains in `kaggle/dist/phase-3b/review-packet/`. Keep review databases and data outside Git.

MASSIVE is CC BY 4.0. Pin the SetFit conversion at `88c4768ff44705c6aae8470250a67ae91de09af7`. Retain Amazon and author attribution, the license link, the filtering description and any subsequent changes. ASLC-448 v5 is CC BY 4.0, credited to Mohammed Tawfik, DOI `10.17632/p384bgyzz3.5`. Keep these credits in derivative releases. Preserve the FLEURS credit for the reserved references. Exact source URLs, byte lengths and checksums are in the acquisition code and packet provenance. [MASSIVE license](https://huggingface.co/datasets/AmazonScience/massive/blob/ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740/LICENSE) · [Pinned MASSIVE files](https://huggingface.co/datasets/SetFit/amazon_massive_intent_ar-SA/tree/88c4768ff44705c6aae8470250a67ae91de09af7) · [ASLC publisher and license](https://data.mendeley.com/datasets/p384bgyzz3/5)

## Assemble the reviewed Fraud v2 release

Use the local Streamlit ledger for independent votes, revisions and disagreements. The coordinator imports privately authored calls, records source-specific grants, and freezes an immutable release before training. To admit ASLC examples, complete the 448-row family mapping. The current guide gives the exact review, export and freeze commands. [Review and independent authoring](phase-3b-review.md)

The original exclusion register has 996 entries covering 448 ASLC conversations, 20 Phase 2B scripts with 100 individual turns, and 428 Arabic FLEURS test references. Preparation checks normalized text, scenario and reviewer-assigned groups, character four-gram cosine at 0.86 and multilingual MiniLM embedding cosine at 0.88 across partitions. Quarantine flagged material before freezing a new release. Independent review remains important for paraphrases that thresholds miss. [Semantic model](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42)

## Run the unified notebook on Kaggle

1. Import `kaggle/SADA_Shield_Model_Training.ipynb` into a private notebook. Upload `kaggle/dist/sada-training-source.b64.txt` as a private input to avoid Kaggle ZIP extraction. Set `SOURCE_PATH` in cell 2 to the exact mounted source file copied from the current dataset. The notebook verifies the decoded ZIP against `EXPECTED_SOURCE` before importing any bundled code. An intact `sada-training-source.zip` also works. Start a fresh session when switching versions. Rebuild from this checkout with `.\.venv\Scripts\python kaggle/training_bundle.py bundle`. The printed SHA-256 must match `EXPECTED_SOURCE` in the notebook.
2. Run all cells with the default `MODE="preview"`. For optional fresh packet acquisition, set `TASK="fraud"`, `MODE="prepare_text"`, `BUILD_REVIEW_PACKET=True`, and `SCRIPTS` to the mounted `docs/phase-2b-kit/scenarios.tsv`. Enable Internet. This uses the CPU notebook kernel with openpyxl, downloads only bounded text files, and prints the private packet path. The human review above takes place before GPU preparation.
3. Attach the frozen release as a private input. Set `BUILD_REVIEW_PACKET=False`, `TASK="fraud"`, `DATA` to its actual mounted directory, `RELEASE_SHA256` to its release lock and `FROZEN_TEST_SHA256` to the digest recorded separately by the custodian. Attach the trusted Phase 1A joblib privately and enter its actual path in `BASELINE` for fraud evaluation.
4. Select a GPU accelerator, enable Internet for the initial install/download, and set `INSTALL_WORKER=True` on a fresh session. Allow at least 8 GiB free VRAM on one GPU and 10 GiB of scratch for provisioning, plus space for model caches and outputs. The isolated worker uses Python 3.11.13, pip 25.3, typing-extensions 4.15.0, PyTorch 2.8.0+cu126, Transformers 4.55.4, tokenizers 0.21.4 and scikit-learn 1.7.1. The full list is in `kaggle/training/runtime.py`. Training outputs record installed versions.
5. Set `MODE="prepare_text"` and run all cells. Then run `MODE="train_fraud"`. This fits CAMeLBERT-DA for three epochs with AdamW at 0.00002 and seed 42. Long calls use at most three 256-token windows. The score threshold maximizes validation F1, with ties resolved toward the higher threshold. Inspect the saved threshold and split counts before opening the test.
6. Set `MODE="evaluate"` and explicitly set `OPEN_HELD_OUT_TEST=True` for the frozen candidate. CAMeLBERT-DA and the original TF-IDF model receive the identical held-out call IDs. Compare full candidate metrics, baseline coverage and abstentions, metrics on jointly scored calls, confusion matrix and dialect/category slices. After inspecting the report, run `MODE="export"`. Further candidate selection requires fresh independent evidence.
7. Save the notebook output privately. To resume in a fresh session, attach prior private output versions and set `PREVIOUS_ROOTS` to the mounted top-level `sada-training` directories. Each stage verifies upstream receipts and output hashes. A failed stage can be rerun. An interrupted training stage restarts that stage from its beginning.

Find the verified export under `/kaggle/working/sada-training/fraud-export/<key>/` or the reused private output path printed by the notebook. It contains safetensors weights, tokenizer/config, `threshold.json`, `provenance.json`, `environment.json`, `predictions.json`, `evaluation.json`, `MODEL_CARD.md` and `receipt.json`. Check attribution and redistribution rights before sharing an export. Model activation requires a separate decision based on independent results and regression review. [Pinned CAMeLBERT-DA](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da/tree/231698eab9ebf0ae7b518a64277b81b2fe829f2d)

## Arabic deepfake data and the XLS-R candidate

Use the [Voice v2 screening closeout](voice-screening.md) and [training guide](voice-v2.md) for the current cohort, licensing decisions and notebook settings. The [legacy CAMeLBERT experiment](aslc-legacy-benchmark.md) is closed.

| Source investigated | Admission decision |
| --- | --- |
| ArA-DF-2026 at `2b1f042dc166b1d372841cb0d7110661ea5b2a93` | Excluded. The challenge agreements restrict use to the competition and prohibit redistribution. Anonymous identifiers also leave speaker, source recording and generator grouping unresolved. [Agreements and split audit](phase-2b-acquisition.md) |
| ArVoice at `98ade23b24851329f0a528dac4edc0f453f71121` | Candidate public material. The CC BY 4.0 release covers the public Human_3/Arabic Speech Corpus and synthetic partitions. The six professional voices have a separate data-use agreement. The public human subset represents one speaker. Google Standard and WaveNet provide two engine families across four stock voices. Group matched text, and group original and normalized audio under the same recording parent. Trace source text, voice and engine for each selected clip. Additional independent speakers and a separate held-out engine are still needed. [Dataset card](https://huggingface.co/datasets/MBZUAI/ArVoice) · [Authors' methods](https://www.isca-archive.org/interspeech_2025/toyin25_interspeech.pdf) |
| AFAD-MSA at `ea5d14bc0f913175421a12beb30f335aeb45d5c5` | Pending per-asset rights. The authors describe several generators and assembled human material, including Common Voice and Arabic Speech Corpus, with incomplete speaker metadata. Publication rights for the paper do not establish rights for every recording or cloned voice. Resolve source license, generator/version, authorization and speaker/parent mapping first. [Release](https://huggingface.co/datasets/elsayedissa/AFAD-MSA/tree/ea5d14bc0f913175421a12beb30f335aeb45d5c5) · [Authors' methods and limitations](https://www.mdpi.com/2079-3197/14/1/20) |
| ASLC-448 and Arabic FLEURS | Historical evaluation controls. ASLC audio is OpenAI TTS across both fraud labels. FLEURS is human read speech. Exclude both from new detector training. [ASLC v5](https://data.mendeley.com/datasets/p384bgyzz3/5) · [FLEURS](https://huggingface.co/datasets/google/fleurs) |

To run the detector candidate once audio is eligible:

1. Create a separate private audio release. Include the packet's unchanged `reserved.jsonl`, all additional frozen material in `additional_frozen.jsonl`, a completed `grants.json` and `audio.jsonl` with relative WAV/FLAC paths. Every row needs `id, path, sha256, split, label, dialect, text, speaker, family, semantic_group, parent_id, origin_ref, source, decision, annotator, qa_reviewer`. Use pseudonymous grouping identifiers. Record `approve` and two distinct reviewers only after checking audio, label and rights. For synthetic rows add `generator, generator_revision, voice_basis=licensed_stock_voice`.
2. Include `bonafide` and `spoof` in each partition. Keep speaker, source recording, script family, semantic group and derivative audio together. Use at least two training engines. Use disjoint engine families across training, validation and test. Record the applicable rights before uploading licensed public clips.
3. Calculate the lock with `.\.venv\Scripts\python kaggle/training_bundle.py lock deepfake <audio-release-directory>`. In the same notebook set `TASK="deepfake"`, `DATA` and `RELEASE_SHA256` to this release. Run `prepare_audio` with Internet enabled for the bounded historical exclusion check. Then select the GPU and run `extract_audio` followed by `train_deepfake`. Inspect the validation threshold, opt in to held-out scoring and run `evaluate`, then `export`.
4. Inspect `deepfake-export/<key>/` for the safetensors head, feature extractor, frozen encoder revision, provenance, validation threshold, held-out ROC-AUC/EER/F1, confusion matrix and model card. The frozen encoder pools up to four natural seconds of mono 16 kHz audio without padding or repetition. The linear head trains for twelve epochs. This design can miss artifacts later in a call. [Pinned XLS-R 300M encoder](https://huggingface.co/facebook/wav2vec2-xls-r-300m/tree/1a640f32ac3e39899438a2931f9924c02f080a54)

## Reproducibility and local checks

The original Phase 3B code ZIP SHA-256 was `4e543500047ab86fc24dc403abca7f5d59555ae32b7ee26442fb4d5df80bed7b`. The dataset-quality revision uses `cdb16d1f56e7fd9346be8773a1396a55b784607c7aea1c65ae64b58bba340309`. The trusted TF-IDF artifact SHA-256 is `ce8a7162dd6fcad07219720fbff61ebc3440308188c8e05bcedb0037e67622c0`.

```powershell
# Offline suite from the repository root.
.\.venv\Scripts\python -m unittest discover -s kaggle -v

# Optional new private packet. Use a fresh destination and enable Internet for the bounded text inputs.
.\.venv\Scripts\python kaggle/training_bundle.py packet kaggle/dist/new-text-review --workbook apps/api/data/aslc448/arabic_scam_dataset_complete.xlsx
```

The API, frontend and contract regression commands are in the [root README](../README.md). The optional `kaggle/check_training_cpu.py` exercises small randomly initialized models and generated tones using an existing CPU environment with PyTorch, Transformers, SciPy and soundfile. These checks verify execution and isolation. They produce no candidate quality measurements. The first full managed-worker installation, pretrained-model training and independent evaluation still require an explicitly started Kaggle session and approved inputs.

On December 6, 2026, 52 Kaggle workflow tests, 23 API tests, 6 audio tests and 12 frontend tests passed. Both API contract checks, frontend typecheck and the production build passed. The training notebook passed the official nbformat 4.5 schema and offline preview. The deterministic ZIP contained 22 Python files and matched the notebook fingerprint. The CPU smoke test exercised BERT backpropagation and a trainable speech head with a frozen encoder. The trusted original TF-IDF artifact also loaded successfully after its digest check.
