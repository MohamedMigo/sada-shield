# SADA Voice v2 screening closeout · 12 December 2026

**Final update, 12 December 2026.** The [hosted diagnostic](phase-4.md#voice-v2-diagnostic-closeout) is complete. There are 51 full-window training pairs, zero full-window validation or test pairs and zero admitted recordings. Retain the following as the historical screening record.

**GO for the saved-screen diagnostic. NO-GO for publisher-label training, official training and held-out scoring.** The attached evidence supports the screening counts. There are zero admitted recordings in every partition. No model was fitted or evaluated.

## Evidence and disposition

[Verified aggregate report](evidence/voice-screening.json) · [Acquisition and control attribution](voice-acquisition.md) · [Frozen model recipe](voice-v2.md#frozen-training-run)

The original archive was copied byte-for-byte into ignored storage at `kaggle/dist/voice-v2/evidence/11ee22d2ea06dcbda745dca133bf6cc2f0bfb856ec5aaf93f70c94e2f8b5d9b7/sada-voice-screening-evidence.zip`. Its directory name is its SHA-256. The original screening notebook and code transports are preserved under `kaggle/dist/source-archive/f19450ee36f780ad65269b3ebd98dbf981892a0bb0eb0d6776b93d8be24966ab/`. The operator reported scoping source discovery to the current dataset after a prior notebook output introduced an older ZIP.

The verifier rebuilt the stage key from the original source hash, acquisition receipt and control manifest. It reproduced receipt `935c304562beb17940501aa843dab68fd5246db81a290fef778ca554b180180d` and checked all six metadata payloads and 192 audio path/hash entries. The exact concatenation of the two original manifests matches review SHA-256 `8da9dd26305d266d592287a4eda6f7f66ac78cb4308a983142377c288bc701de`. IDs, labels, paired texts, splits, exceptions and blank review fields agree. All 35 grant entries remain unapproved.

The ZIP includes no WAVs. All 64 local controls passed fresh file, full decoded PCM, historical window, codec and signal checks. The 128 ArVoice waveform measurements come from Kaggle. Their hashes agree with acquisition and screening receipts. Rechecking those bytes requires the saved stage below. No cross-partition speaker credit, generator, parent, script, family, origin reference or semantic group was found. All 192 file, PCM and historic window hashes are distinct. No exact recording hash or normalized script matched the local 996-entry historical registry. Identity aliases, re-encodings and additional frozen data still need checking before release.

| Partition | Screened human / spoof | Flagged human / spoof | Clean pairs | Both tracks at least 4.0375 s | Admitted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 64 / 64 | 4 / 0 | 60 | 51 | 0 |
| Validation | 16 / 16 | 0 / 1 | 15 | 0 | 0 |
| Test | 16 / 16 | 3 / 12 | 4 | 0 | 0 |
| Total | 96 / 96 | 7 / 13 | 79 | 51 | 0 |

**172** individual recordings have no technical flag. Exclude the **17 complete pairs** touched by a flag, including 14 unflagged partners. Three test pairs have both tracks flagged. This leaves **158** recordings for technical consideration only. Do not move controls into training. No original file was deleted, extended, relabeled or reassigned.

| Partition | Class | Speaker or voice | Generator | Exceptions | Duration in seconds |
| --- | --- | --- | --- | ---: | --- |
| Train | Bona fide | `male_asc` | None | 4 | 21.304813–26.296750 |
| Validation | Spoof | `espeak-ng:ar` | eSpeak NG | 1 | 0.928750 |
| Test | Bona fide | One Egyptian Lingua Libre speaker credit | None | 3 | 0.816000–0.952000 |
| Test | Spoof | `mbrola:ar1` | MBROLA AR1 | 12 | 0.545750–0.940375 |

All flags were on 16 kHz mono tracks. No duplicate, silence, clipping or low-rate flags appeared. See `duration-exclusions.csv` in the private packet for every ID, exact speaker credit, partner and duration.

## Shortcuts and the smallest proposed pilot

- Training rate identifies the label perfectly. All 64 recorded tracks are 16 kHz and all 64 Google tracks are 24 kHz. The 64 controls are mono PCM16 WAV at 16 kHz. ArVoice containers were checked as RIFF/WAVE at acquisition. The receipt has no codec subtype or prior encoding history. Run the diagnostic to recover subtypes. Resampling cannot guarantee removal of source bandwidth or codec artifacts.
- In clean pairs, synthesis was shorter in 60/60 training, 12/15 validation and 4/4 test pairs. Across the full test split median durations were 1.169375 s recorded and 0.886813 s synthesized. Quiet-frame fractions also vary by source. One human accounts for all training speech. Studio ASC, short public prompts, Google voices and stock non-neural controls differ in channel, dialect, pronunciation and style. Three of the four retained test pairs share a human speaker. Two short-control engines do not establish generalization to unseen neural systems.
- The new QC and XLS-R code share mono conversion and polyphase resampling to 16 kHz. The model receives at most the first 64,000 natural samples. No repetition or padding is used. The old repeated-window digest remains a separate integrity and duplicate check. Out-of-range durations outside 1–20 s cannot be waived by a review note. The proposed pilot uses natural clips at least 64,600 samples long for a full XLS-R window and optional reference models. This is a design choice, separate from the general duration rule.
- A publisher-label benchmark would require a separate immutable research manifest and verified scope of use. The 128 ArVoice tracks are training-only, drawn from one human speaker. The controls combine recording metadata and locally executed stock synthesis. They are not a publisher-labeled independent benchmark. Neither a random resplit nor an approval override is appropriate. No weak-label route was enabled.

**Proposed collection budget for an exploratory run.** This is a concrete balanced design, without a power or accuracy claim. Use one distinct prompt per pair, natural 4.0375–20 s utterances, no reused actors or voices across splits, and two or more generator families in training. Match script, channel treatment and language within pairs. Balance dialect and recording conditions across labels. Include Egyptian speech. With two speakers per split, report individual speaker and generator results and treat aggregate estimates as descriptive.

| Split | Existing pairs to seek clearance for | Additional bona fide | Additional stock synthesis | Required grouping |
| --- | ---: | ---: | ---: | --- |
| Train | 8 ArVoice pairs, four per Google family | 8 | 8 | One new speaker. Counterbalance the original rate association using 24 kHz human and native 16 kHz stock recordings. Check actual source codecs and channel processing. |
| Validation | 0 | 16 | 16 | Two new speakers, eight pairs each. A separate licensed generator family and stock voices. Match native rate and codec within pairs. |
| Test | 0 | 16 | 16 | Two further speakers, eight pairs each. A further unseen family and stock voices, preferably neural. Match native rate and codec within pairs. |

This route needs **80 additional recordings** from five new human speakers and licensed stock sources if all eight original pairs qualify. If the Google build, rights or channel balance cannot be resolved, replace all eight original pairs and use **96 new recordings** in total, six human speakers and at least four independent generator families across the three partitions. For that route, match native format within every pair. Avoid perfect class cues from duration, codec, silence, voice identity, file history and provider. Reject confounded batches before fitting. Pre-register the selection, include all old controls and their derivatives in exclusions, lock validation and test before training and never tune on held-out outcomes.

## Minimal human work

Open `kaggle/dist/voice-v2/sada-voice-screening-review.zip` privately. Its checksums cover the untouched original metadata, 96 pair dispositions, 20 flags, four source questions and eight proposed training pairs drawn by deterministic parent hash within generator. It contains no media or new approvals.

1. Resolve `01-source-questions.csv` first. The [ArVoice card](https://huggingface.co/datasets/MBZUAI/ArVoice/blob/main/README.md) and [Arabic Speech Corpus](https://en.arabicspeechcorpus.com/) specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain credits, license links, revision and transformation notices. Check third-party terms and applicable voice/privacy and private hosted processing rights. Exclude the six professional agreement-only voices. Require evidence for both Google stock engine revisions. The dataset commit alone does not identify them.
2. For new sources verify genuine human provenance, distinct speakers, licensed stock output use, exact generator revision, allowed research training or evaluation and private Kaggle processing. Preserve source terms and credits. Do not infer permissions from an engine software license. For controls retain the original [file-level credits and AR1 terms](voice-acquisition.md#expansion-and-rights). No need to approve unused controls.
3. Only if the original tracks remain viable, listen to `02-training-listen.csv` against the saved WAVs. Verify the transcript, source assignment, intelligibility, identity aliases and recording artifacts. Keep the original ledger untouched. The shortlist is triage. For an official release use distinct real annotator and QA decisions on every included recording. Work on a separate copy of the original metadata and run `.\.venv\Scripts\python kaggle/voice_review.py <review-directory>` to join the approved pairs. Add separately reviewed new rows with the [required fields](phase-3b.md#arabic-deepfake-data-and-the-xls-r-candidate) and verified grants. Never submit blank grant templates as permission.

## Kaggle execution

1. Use the existing `kaggle/SADA_Shield_Model_Training.ipynb` in a fresh private session. Upload `kaggle/dist/sada-training-source.b64.txt` as a new private source dataset version without zipping. TXT SHA-256 is `c001a4c74094e7b19ef80b3a7f516321afdb8201addaf70b70b3d0d1d3a54d5f`. Decoded ZIP SHA-256 and `EXPECTED_SOURCE` are `466510f80e066e1c026ff1195a9d24224746035c42b92580c49d0f03c0eafa12`. Intact ZIP inputs work too. Use **Copy File Path** for the current source. Explicit selection isolates it from old archives in other outputs. An ambiguous folder, altered file or stale working ZIP stops execution. Restart with a fresh working directory on a version change.
2. For the **only runnable voice step now**, attach the saved screening notebook output. Copy the full mounted path ending in `sada-training/screen_audio/64bf55f38ab883c992d68aebe685167863d8cd5e668cb1c11c7dcc97a400c087`. This must include `audio/`, `controls/` and the seven metadata files. The small evidence ZIP cannot supply the media. Use CPU, Internet off. Set these fields in **cell 2** with the two real paths and leave the remaining defaults untouched. Run **cell 2 then cell 4**.

```python
SOURCE_PATH = "<copied /kaggle/input/.../sada-training-source.b64.txt file>"
MODE = "audit_audio"
TASK = "deepfake"
DATA = "<copied /kaggle/input/.../screen_audio/64bf55... stage directory>"
CONTROL_INPUT = ""
PREVIOUS_ROOTS = []
RELEASE_SHA256 = ""
INSTALL_WORKER = False
ACQUIRE_ARVOICE = False
OPEN_HELD_OUT_TEST = False
BUILD_REVIEW_PACKET = False
```

3. Keep `/kaggle/working/sada-training/screen-diagnostic/<key>/screen-audit.json` and the receipt. The diagnostic checks all original bytes and signal hashes, lists codec by class, reports zero admissions and issues **no** release lock. Stop here for this dataset.
4. **After admission only**, change `DATA` to a separate authorized release with `audio.jsonl`, unchanged original `review.jsonl` for retained registered records, verified `grants.json`, unchanged `reserved.jsonl`, complete `additional_frozen.jsonl` and the exact WAV/FLAC paths referenced in the manifest. Keep personal forms, review ledgers and private recordings off Kaggle. Use Internet for the pinned historical controls and worker downloads. Run cells 2 and 4 again for each row. Keep the source fixed.

| MODE | RELEASE_SHA256 | INSTALL_WORKER | OPEN_HELD_OUT_TEST | Runtime and output |
| --- | --- | --- | --- | --- |
| `audit_audio` | Empty | False | False | CPU. Check reviewed counts and record the printed lock. |
| `prepare_audio` | Printed lock | False | False | CPU. Validate release again and freeze test IDs and provenance. |
| `extract_audio` | Same | True on a fresh worker | False | T4. Verify frozen XLS-R 300M and extract only train and validation representations. |
| `train_deepfake` | Same | False if installed | False | T4. Fit the 1,024-to-2 linear head and inspect the validation-only threshold and receipt. |
| `evaluate` | Same | False if installed | True | T4. Open the independent test only after freezing the head and threshold. |
| `export` | Same | False | False | CPU. Save `deepfake-export/<key>/` with head, processor, encoder reference, metrics, threshold and model card. |

For a new session attach the saved output, set `PREVIOUS_ROOTS` to a list of copied mounted `sada-training` directories, and enable worker installation only for a fresh GPU worker. Use one free T4 with at least 8 GiB free VRAM and 10 GiB free scratch plus encoder space. The pinned encoder download is 1,269,737,156 bytes. The [optional reference comparisons](voice-v2.md#frozen-training-run) require test permission, verified recording independence, reference licenses and explicit opt-in. No reference download is needed for this screen.

## Local verification

With the archived project inputs and existing local Python 3.11 checks environment, run from the repository root.

```powershell
$env:PYTHONPATH = (Resolve-Path kaggle/dist/training-test-libs).Path
py -3.11 kaggle/verify_voice_screening.py "$HOME/Downloads/sada-voice-screening-evidence.zip"
.\.venv\Scripts\python kaggle/training_bundle.py bundle
.\.venv\Scripts\python -m unittest discover -s kaggle
py -3.11 -m unittest discover -s kaggle -p test_review_streamlit.py
py -3.11 kaggle/check_training_cpu.py
```

163 distinct tests passed. The project environment passed 117 Kaggle and research tests, with five optional Streamlit tests passing separately. API 23, isolated audio six, frontend 12. The application interpreter lacks faster-whisper, so the audio suite ran in its dedicated Phase 2A environment. Notebook schema 4.5, offline preview, 37-file code bundle, original evidence checks, older-output collision regression, real ASLC preparation, natural-window checks and tiny CPU fixture smoke tests passed. No hosted re-audit, pretrained fitting or held-out comparison ran locally.
