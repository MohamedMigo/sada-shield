# SADA Voice v2 · 12 December 2026

**Final update, 12 December 2026.** The [hosted diagnostic](phase-4.md#voice-v2-diagnostic-closeout) is complete. There are 51 full-window training pairs, zero full-window validation or test pairs and zero admitted recordings. Retain the following as the historical screening record.

**Screening closed. NO-GO for training.** The [screening closeout](voice-screening.md) records 192 screened recordings, 79 technically clean pairs and zero admissions. Use its current notebook inputs, diagnostic instructions and pilot requirements.

## Original ArVoice training candidate inventory

The [metadata audit](evidence/arvoice-selection.json) read 445,273 bytes using bounded HTTP ranges over three public ArVoice training shards. Across 1,669 rows, 375 ASC scripts matched exactly by original filename and transcription across human, Standard-A and WaveNet-B. Deterministic selection keeps 64 distinct normalized scripts, one human and one synthetic rendition each. This is a small MSA feasibility cohort. A single human voice creates a severe shortcut for any classifier. Do not interpret success on it as Egyptian dialect coverage.

| Source track | Metadata candidates | Admitted train | Admitted validation | Admitted test |
| --- | ---: | ---: | ---: | ---: |
| ASC `male_asc` | 64 | 0 | 0 | 0 |
| Google `ar-XA-Standard-A` | 32 | 0 | 0 | 0 |
| Google `ar-XA-Wavenet-B` | 32 | 0 | 0 | 0 |

The ignored file `kaggle/dist/voice-v2/ffc353f4a0f859a549611961ed74e195c307ff3e0b7c00da27d7d7d1e597effd/metadata-only.jsonl` records the selection. Its directory name is the canonical selection fingerprint. Rerun with `py -3.11 kaggle/audit_arvoice.py` using PyArrow 21.0.0. The audit reads projected metadata, not a complete file digest. The Kaggle acquisition code enforces exact sizes, LFS SHA-256 and the selection fingerprint before writing a review packet. No publisher test shard, normalized-track duplicate or professional recording enters this selection.

## Rights and provenance decisions

| Source | Training decision |
| --- | --- |
| [MBZUAI ArVoice](https://huggingface.co/datasets/MBZUAI/ArVoice/blob/98ade23b24851329f0a528dac4edc0f453f71121/README.md) and [Nawar Halabi's Arabic Speech Corpus](https://en.arabicspeechcorpus.com/) | The public ASC and synthetic subsets are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), permitting reuse and adaptation including model research subject to attribution, license notice and change disclosure. Credit Halabi and [Toyin et al.](https://www.isca-archive.org/interspeech_2025/toyin25_interspeech.html). Preserve the original terms and any applicable privacy or third-party restrictions. The six professional voices need their own agreement. The public columns identify stock voices and engine families but provide no service build revision. Confirm that evidence before admitting spoof rows. |
| [ArFake](https://huggingface.co/datasets/Mohammed01/ArFake/tree/3e67c063d5f6c9fbdd2e91096b81b46ef40e4aa0) | Stronger dialect coverage, four generators and underlying [Casablanca](https://huggingface.co/datasets/UBC-NLP/Casablanca/tree/8951b1b88e28c1107142ced57967b8d16350951d) recordings. Gated release with no license field in the inspected metadata. Casablanca declares CC BY-NC-ND 4.0. Do not infer permission for the derived audio or Kaggle processing. Obtain explicit terms and traceable voice authorization first. |
| [XMAD](https://huggingface.co/datasets/SpeechAntiSpoofingBenchmarks/XMAD/tree/186f56f22edec91d75d73e2e456baa466db9f6c8) | The package declares CC BY-NC-SA 4.0. Arabic Common Voice rows have speaker IDs and include FreeVC attacks. Conversion does not meet the licensed stock-voice gate. Keep out pending source-level rights, pairing and noncommercial eligibility. |
| [NAUSS-Spoof50](https://huggingface.co/datasets/Mostafa-Moallim/nauss-spoof50/tree/1bc0048ee8ccabc9df33c36733dbc6d3a616c4b5) | CC BY-NC 4.0 metadata and controlled audio access. No institutional agreement, authorized Kaggle use or eligible stock-only subset was supplied. |
| [ArA-DF-2026](https://huggingface.co/datasets/ArabicSpeech/ArA-DF-2026/tree/d412fdef986c81f66ef7cb3a35bdaf55cebec2a2) | Both [track 1](https://www.codabench.org/api/competitions/17138/) and [track 2](https://www.codabench.org/api/competitions/17139/) terms still restrict use to the competition and exclude redistribution. Verified terms SHA-256 `eceb4a361a4d2408368bd09e2a9c30b62d8d462264811db4c0c9f1bd4de0bc23`. Exclude the challenge corpus. The detector has separate terms. |
| [Masri 100h](https://huggingface.co/datasets/ehabnegm/100-hour-Egyptian-dataset-single-speaker/blob/03e4938f4c53b2ed6d2d36ca4dbf73175b1c43ee/README.md) | Egyptian single-narrator material. Packaging rights do not clear underlying third-party recordings. Exclude. ASLC and FLEURS remain historical controls. |

## Run the existing notebook

Use the [updated source and saved screening stage](voice-screening.md#kaggle-execution). Always keep the original acquisition receipt and measured source archive. A fresh acquisition is necessary only if the hosted recordings are unavailable.

## Manual admission requirements

- Check each original recording, transcript, speaker, generator, parent and rights. An annotator and a different QA reviewer must independently confirm each row. Only include accepted records in `audio.jsonl` with `decision="approve"` and the real pseudonymous `annotator` and `qa_reviewer`. Blank fields in the candidate file indicate unfinished work. For stock voices, verify `generator_revision` with the publisher or replace the recording with one that has traceable revision evidence. The dataset commit alone does not identify a TTS build.
- Verify independent recordings for **both** validation and test. The new short controls are for a limited pilot. Replace or supplement them with independently licensed conversational material before making broader comparisons. Each partition needs bona fide and spoof speech. With the two training engine families, the minimum grouping requirement is two additional distinct held-out engine families, one for validation and another for test. Use different human speakers, stock voices, recordings, prompts and script families in each split. More than one speaker per split is advisable. Include Egyptian speakers with documented permissions. Never clone a participant or use the reserved evaluation controls. The structural minimum is inadequate for an accuracy claim.
- Retain the [manifest fields](phase-3b.md#arabic-deepfake-data-and-the-xls-r-candidate). Include stable engine family names across all versions and aliases. Check segmentation, re-encodings and derivatives manually and share the same parent identifier. The automated checks catch shared identifiers, normalized text, file digests and identical decoded windows in compatible formats. They cannot establish speaker identity or detect every acoustic transformation.
- Create one separate, private, authorized Kaggle Input root. Include unchanged `review.jsonl`, the human-reviewed `audio.jsonl`, relative audio paths, `grants.json`, the unchanged `reserved.jsonl` from the existing private packet and complete `additional_frozen.jsonl`. Record actual source grants, attribution, revision, provenance and rights references. Set `kaggle_ok` and the applicable `training_ok` or `evaluation_ok` only when supported. Never upload personal consent forms, private recordings or the review ledger. The notebook rejects unapproved rows. The T4 ceilings are 10,000 training, 2,000 validation and 2,000 test clips.

## Frozen training run

Set `DATA` to the actual mounted release directory below `/kaggle/input`. Keep `ACQUIRE_ARVOICE=False` throughout. The source and release must remain identical. Run in sequence.

| MODE | INSTALL_WORKER | OPEN_HELD_OUT_TEST | Outcome |
| --- | --- | --- | --- |
| `audit_audio` | False | False | Leave `RELEASE_SHA256=""`. Check counts, exclusions and generators. Record the reported hash independently and enter it as `RELEASE_SHA256` for every remaining stage. |
| `prepare_audio` | False | False | Revalidate the release, pin the test manifest, write provenance and partitions. Both CPU stages need Internet for the bounded FLEURS control check. |
| `extract_audio` | True on a new worker | False | Select a free T4. Verify and freeze [XLS-R 300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m/tree/1a640f32ac3e39899438a2931f9924c02f080a54). Cache only training and validation features in safetensors. |
| `train_deepfake` | False if installed | False | Train the 1,024-to-2 linear head for 12 epochs using AdamW, learning rate 0.001, batch size 32, seed 42. Review the validation F1 threshold and receipt before unlocking test. |
| `evaluate` | False if installed | True | Score held-out recordings. Save predictions, confusion matrix, F1, ROC-AUC, EER, PR-AUC, elapsed time and GPU allocator peak. |
| `compare_aasist` | False if installed | True | Optional. Use the verified [NAVER AASIST-L implementation](https://github.com/clovaai/aasist/tree/a04c9863f63d44471dde8a6abcb3b082b07cd1d1) and official checkpoint on the same test IDs. Retain the [MIT notice](https://github.com/clovaai/aasist/blob/a04c9863f63d44471dde8a6abcb3b082b07cd1d1/LICENSE). |
| `compare_aradf` | True on a new detector worker | True | Optional, explicitly starts the separate Python 3.10.19 [ArA-DF](https://huggingface.co/ArabicSpeech/ArA-DF-Baseline/tree/31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37) worker with 7.60 GB of checkpoints. Use a separate session if needed. |
| `export` | False | False | Save the printed `deepfake-export` directory with head, processor, frozen encoder reference, thresholds, measurements, provenance and model card. Preserve each optional comparison directory separately. |

The training worker uses Python 3.11.13, PyTorch 2.8.0+cu126 and Transformers 4.55.4. Reserve at least 8 GiB free on one T4 and 10 GiB free scratch for installation plus room for the 1,269,737,156-byte frozen encoder. ArA-DF has separate resource and checkpoint preflight checks. To resume, mount prior private outputs and set `PREVIOUS_ROOTS` to their mounted `sada-training` directories. Completed stages verify receipts. An interrupted stage repeats its own computation.

The candidate averages frame representations over up to four natural seconds at mono 16 kHz without padding or repetition. Later manipulations may be missed. Both optional detectors use their original fixed logit argmax rule, with spoof-minus-bona-fide margins for ranking. Raw margins are uncalibrated. Comparisons require a verified candidate evaluation and identical recordings. Check permission and upstream training overlap before enabling either. No automatic promotion occurs.

## Local checks

The earlier 146 distinct regressions passed on 12 December 2026. The project environment ran 100 Kaggle and research tests and the review environment ran the five optional Streamlit tests. API, isolated audio and frontend suites passed 23, six and 12 tests respectively. The official notebook schema, offline preview, code-only bundle, both legacy source transports, temporary PyArrow projection and WAV materialization fixture, and tiny CPU speech/linear-head smoke check passed. The later acquisition is documented in the closeout. Hosted reference workers and pretrained fitting remain unexecuted.
