# ASLC-448 historical text benchmark

**Closed on 12 December 2026. Keep the existing TF-IDF classifier.** Both systems gave the same decisions on all 91 historical calls. This experiment establishes no advantage for CAMeLBERT and supplies no independent evidence of real-world accuracy. Production configuration was unchanged.

**13 December update.** The experimental classifier returned a [verified saved result](model-cards.md#verified-hosted-product-evidence) through the product batch adapter. The original benchmark report and private evidence remain unchanged. The notebook reference supplied separately has no version identifier.

## Verified Kaggle run

The [aggregate evidence](evidence/camelbert-aslc448.json) records the two classification reports, runtime, recipe, three epoch records and checksums. The original private ZIP is archived unchanged under `kaggle/dist/legacy-evidence/56d3048739175724f6b7997fc195519659861dda6763d3a8095c6c8d4b9694dc/`. Its directory name is its SHA-256. The verifier matched the receipt and all 14 included payload hashes. It checked split membership and labels against the original workbook, recomputed the threshold from the 90 validation scores, reproduced the original joblib predictions, and recomputed both paired reports and latency summaries. The source ZIP used on Kaggle was `68b684a43c2d295999c4d85b79ceca2c9b8bd5c0a505d9ffba70821b16aa2518`. Its ZIP and TXT are preserved in the ignored source archive under that digest.

| Historical test measure | CAMeLBERT-DA | TF-IDF + logistic regression |
| --- | ---: | ---: |
| Accuracy, positive precision and recall | 1.000 each | 1.000 each |
| Macro F1, PR-AUC and coverage | 1.000 each | 1.000 each |
| Matrix in legitimate, scam order | [[45, 0], [0, 46]] | [[45, 0], [0, 46]] |
| Mean batch-one latency | 13.052827 ms on Tesla T4 | 0.781714 ms on CPU |
| Package bytes | 437,438,914 | 125,782 |
| Peak GPU allocation during scoring | 475,911,168 bytes | CPU only |

Epoch 3 used a validation-selected scam threshold of `0.9995236396789551`. It is a decision rule for this run. The scores are uncalibrated. Latency includes preprocessing after one warmup and excludes loading. The hardware differs. Historical simulations, previously evaluated test calls and recurring scenarios limit interpretation. Future promotion requires independent human-authored evaluation.

The export receipt identifies the private run's model directory at `/kaggle/working/sada-legacy-aslc/legacy_export/563fc459e76612331c14ec60f1b1282df99881b418024c3a18cb11214e9561b5/model/`. The saved Kaggle version URL was absent from the ZIP. Keep the weights in private cloud storage. The receipt lists `model.safetensors` SHA-256 `9e0145232707c122798662e8f45543646b8e6d619d0d301ca1b69db975b60fe6`. The evidence ZIP omits the weights, so their contents and remote retention were not independently verified. The GPU measurements are recorded observations from the export.

## Dataset and experimental question

The task is to predict the original `scam` or `not_scam` label from `full_conversation`. Mohammed Tawfik published version 5 on July 30, 2026 under CC BY 4.0. It contains 448 simulated five-turn calls across nine Arabic dialects. Retain the author credit, DOI, license and description of adaptations in the private input and any permitted redistribution. The workbook is the only dataset attachment. Audio, category, dialect, risk scores and the numeric label supply no classifier features. The code checks each publisher string label against its binary encoding. A retrospective account keeps its original publisher label. This experiment supplies no four-class or direct-attempt ground truth. [Publisher and license](https://data.mendeley.com/datasets/p384bgyzz3/5) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Methodology](https://doi.org/10.7717/peerj-cs.3985)

| Frozen historical partition | Legitimate | Scam | Total |
| --- | ---: | ---: | ---: |
| Training | 112 | 155 | 267 |
| Validation | 45 | 45 | 90 |
| Test | 45 | 46 | 91 |

The identity of the split comes from SADA's Phase 1A joblib. I verified the ordered ID lists against a fresh run of the original splitter. Runtime membership is pinned independently of future splitter behavior. Each of the 448 IDs appears in one partition. All five near-duplicate families stay together, yielding 443 groups and zero normalized exact duplicates under the original character-four-gram Jaccard rule at 0.70. The raw text, labels and ordered rows in each partition have separate SHA-256 locks. Preparation exports only training and validation text. The test membership and aggregate class counts are available for integrity auditing. The previously published historical test results, recurring scenarios and synthetic writing style limit claims to this benchmark. [Original benchmark evidence](phase-1a.md)

## Attach these three files

Import the updated `kaggle/SADA_Shield_Model_Training.ipynb` into a **private Kaggle Notebook**. Upload the TXT unchanged as a new version of the private code dataset. Under **Add Input**, select that version and the private benchmark input containing the workbook and joblib. If all three files share one dataset, keep the two original benchmark files in the new version. Include the publisher attribution above. Detach older code inputs and start a fresh session. Kaggle can extract uploaded ZIPs, including nested archives. Leave the TXT uncompressed.

| File in the checkout | Purpose | Expected SHA-256 |
| --- | --- | --- |
| `kaggle/dist/sada-training-source.b64.txt` | Base64 transport of the code-only ZIP. This checksum covers the uploaded TXT as built. | `c001a4c74094e7b19ef80b3a7f516321afdb8201addaf70b70b3d0d1d3a54d5f` |
| `apps/api/data/aslc448/arabic_scam_dataset_complete.xlsx` | Original v5 text workbook, 138,155 bytes | `c797ac903e06834ed2b4bbbd71463bdfa2cac1529a2e4b50b89fb2c47f996ee6` |
| `apps/api/data/models/fraud-baseline.joblib` | Original Phase 1A TF-IDF and logistic regression, 125,782 bytes | `ce8a7162dd6fcad07219720fbff61ebc3440308188c8e05bcedb0037e67622c0` |

The **current unified notebook** uses decoded ZIP SHA-256 `466510f80e066e1c026ff1195a9d24224746035c42b92580c49d0f03c0eafa12`. This includes the Voice v2 additions. Keep the measured run's original notebook and source together for any resume. Stage receipts are version-specific. The earlier hosted ZIP `d0ed8cadfb0d9fae62e00ea24c2d85bb83a5e1bc68bd60c928e76a3f0ede5615` belongs to the prior notebook version. Do not edit the fingerprint or add a manual decoding cell.

In cell 2 set `SOURCE_PATH` to the full path of the current `sada-training-source.b64.txt` under `/kaggle/input`. For each hosted stage, cell 4 reads the selected file, decodes it in memory, verifies the ZIP bytes and restores `/kaggle/working/sada-training-source.zip`. It checks the restored file before importing code. An intact `sada-training-source.zip` under the input mount also works directly. Explicit selection ignores unrelated sources in saved outputs. Automatic discovery with an empty `SOURCE_PATH` requires matching versions. A stale working copy, mismatched input or previously loaded training version requires a fresh session with the matching input. Each isolated worker rechecks the ZIP before importing the package.

Only the verified source ZIP has this working-directory exception. Empty `LEGACY_WORKBOOK` and `BASELINE` settings locate their files by name below `/kaggle/input`. If names are duplicated, enter the actual mounted XLSX and joblib paths from the Kaggle input browser. A changed checksum stops the run. Joblib deserialization happens only after the trusted baseline digest check. Leave all custom review packets and credentials off the notebook.

## Optional rerun in a new experiment

Select a **free GPU** such as a T4. Enable Internet for the initial managed worker and the pinned CAMeLBERT download. The runtime checks for at least 8 GiB free on a single GPU, 10 GiB free scratch for worker installation, and CUDA availability. Allow additional scratch for Hugging Face caches and at least 5 GiB free working storage for checkpoints and the export. These are planning allowances; actual GPU peaks will be recorded during the run. The isolated worker pins Python 3.11.13, PyTorch 2.8.0+cu126, Transformers 4.55.4 and scikit-learn 1.7.1. CPU preflight uses the notebook kernel's openpyxl and scikit-learn. If openpyxl is absent, install `openpyxl==3.1.5` in the Kaggle kernel before the preparation step. [Pinned base model, files and Apache-2.0 license](https://huggingface.co/CAMeL-Lab/bert-base-arabic-camelbert-da/tree/231698eab9ebf0ae7b518a64277b81b2fe829f2d)

There are two executable cells. For each row below, edit and run **cell 2, `settings`**, then run **cell 4, `stage`**. The other two cells are Markdown. Begin in the same interactive session for the simplest workflow.

Set `TASK="fraud"`, `BUILD_REVIEW_PACKET=False`, `LEGACY_STOP_AFTER_EPOCH=3` and `PREVIOUS_ROOTS=[]` for a fresh run. Leave `LEGACY_WORKBOOK` and `BASELINE` empty for auto-discovery. Leave `DATA`, `SCRIPTS`, `RELEASE_SHA256`, `FROZEN_TEST_SHA256`, `AI_SNAPSHOT` and `BLIND_BATCH` empty throughout this track. Keep `EXPECTED_SOURCE` as distributed.

| Step | `MODE` | `INSTALL_WORKER` | `OPEN_HELD_OUT_TEST` | Result |
| --- | --- | --- | --- | --- |
| 1 | `"legacy_prepare"` | `False` | `False` | Verifies all three inputs, prints class counts and saves the frozen membership plus training/validation text. |
| 2 | `"legacy_train"` | `True` on a fresh GPU session | `False` | Trains three epochs, publishes each completed checkpoint and prints the frozen validation threshold and validation metrics after epoch 3. |
| 3 | `"legacy_evaluate"` | `False` for an already provisioned worker, `True` in a fresh one | `True` | After inspecting the threshold, scores both models on exactly the same 91 historical test IDs and prints their measurements. |
| 4 | `"legacy_export"` | `False` | `False` | Packages the measured results, final weights, tokenizer, configuration and experimental model card. |

The three-epoch recipe is fixed in code before evaluating test outcomes. It uses CAMeLBERT-DA revision `231698eab9ebf0ae7b518a64277b81b2fe829f2d`, AdamW at `2e-5`, weight decay 0.01, batch size four, gradient clip 1.0 and seed 42. The tokenizer uses up to three 256-token windows per transcript, with mean logits across selected windows. Epoch 3 is the candidate. Only validation scores select the positive-class F1 threshold, with ties resolved toward the higher threshold. The comparator uses its original TF-IDF vocabulary, logistic weights, decision rule and abstention behavior.

### Resume and export

Each stage prints its actual directory under `/kaggle/working/sada-legacy-aslc/`. To pause cleanly after epoch 1 or 2, set `LEGACY_STOP_AFTER_EPOCH` to that number for the training step. Save the completed Kaggle outputs privately while they are available. For a new session, attach the saved outputs as inputs and list each mounted **directory named `sada-legacy-aslc`** in `PREVIOUS_ROOTS`. Use the paths shown by your input browser. If separate versions contain preparation, training and evaluation outputs, include all necessary roots. Reused artifacts can reside in read-only prior inputs. Keep the same source TXT and notebook throughout a run.

Set the epoch limit back to 3 and rerun `legacy_train`. A completed checkpoint restores model weights, optimizer state and RNG state. An interrupted epoch restarts at its beginning. A new session requires fresh worker provisioning if its ephemeral worker is gone. Stage receipts check file hashes and chain downstream work to the prep, recipe, source and previous checkpoint. A cached evaluation can be reused for export.

Save the directory printed by `legacy_export`. It contains `model/` (safetensors, model configuration and tokenizer files), `configuration.json`, `threshold.json`, `validation-predictions.json`, `predictions.json`, `evaluation.json`, `training-history.json`, `audit.json`, `split-ids.json`, `MODEL_CARD.md` and the stage receipt. Optimizer state belongs to intermediate resume checkpoints.

## Measurements and limitations

**Local verification on December 11, 2026.** The original TF-IDF model scored 90/90 historical validation calls. Accuracy, scam precision, scam recall, macro F1 and trapezoidal PR-AUC were all 1.000. Its confusion matrix was `[[45, 0], [0, 45]]`, with actual rows and predicted columns ordered `[not_scam, scam]`. On the local Intel CPU, one warm batch-size-one pass had mean 0.368 ms, median 0.356 ms and p95 0.480 ms per call. The serialized original artifact was 125,782 bytes. These figures describe validation and this workstation. Phase 1A already recorded a historical test confusion matrix of `[[45, 0], [0, 46]]`. The later Kaggle comparison is recorded above. [Original test report](phase-1a.md#observed-evaluation--29-november-2026)

On Kaggle, both models receive the same test IDs and an untimed training-row warm-up. Each measured call includes tokenization or TF-IDF vectorization and classification. GPU timings synchronize the selected device. Reports include counts, abstentions, coverage, accuracy, scam precision and recall, macro F1, PR-AUC, average precision, matrix, model bytes and mean/p50/p95 latency. When the baseline abstains, metrics identify the scored denominator and the candidate is also scored on those common IDs. Model size distinguishes the candidate's weights and complete model directory; the baseline byte count covers its original serialized package. Training history reports peak allocated and reserved CUDA bytes per epoch. Evaluation reports the candidate's inference peaks. CPU-only baseline inference uses no GPU. Peak allocator counters exclude other processes and driver overhead.

**Custom Egyptian track.** The 6,339 candidates, 1,224 representatives, 24 pilot rows and 113 audit cases remain in their original private packets. The AI evidence snapshot verified against `e7cd9a73bc1782693c611fcb6cfba17e79b80a8c800724b56a7f84535cca1b2b`. There are still 29 saved blind B reviews and zero approved custom training, validation or test examples. The legacy mode consumes no custom votes, grants or release waivers. Custom admission and independent testing remain blocked. [Custom admission report](training-admission.md)

## Reproduce local checks

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py kaggle/verify_legacy_evidence.py "$HOME/Downloads/sada-fraud-training-evidence.zip"
& $py kaggle/training_bundle.py verify-legacy apps/api/data/aslc448/arabic_scam_dataset_complete.xlsx apps/api/data/models/fraud-baseline.joblib
& $py kaggle/training_bundle.py bundle
& $py -m unittest discover -s kaggle -q
py -3.11 -m unittest discover -s kaggle -p test_review_streamlit.py -q
```

The `bundle` command rebuilds both transports and updates the fingerprint and embedded standard-library loader in the existing notebook. Keep the resulting notebook and TXT together.

**December 12, 2026.** All 137 distinct lightweight tests passed locally. The project environment passed 91 Kaggle and research tests, the review environment passed the five optional Streamlit tests, and 23 API, six isolated audio and 12 web tests passed. The official Jupyter nbformat 4.5 schema and offline preview passed. With temporary local mounts, the notebook prepared and resumed the real workbook and baseline from both the TXT and intact ZIP. Both runs verified 267/90/91 membership and exported only train and validation conversations. Changed attachments failed even on resume. The isolated worker tests verified loading and tamper rejection. The later Kaggle evidence supersedes the earlier pending status.

In the earlier local checks, an offline tiny CPU BERT fixture restored AdamW and RNG state and reproduced uninterrupted epoch weights exactly. The existing soundfile dependency for the separate audio smoke check was supplied through the local `kaggle/dist/training-test-libs` directory.
