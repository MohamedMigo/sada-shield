# Independent Egyptian evaluation releases

**Current eligibility** — No authorized, independently reviewed Egyptian call release or matched detector release was attached. Zero new calls and zero matched voice recordings are admitted here. The existing 24 VISHGUARD scripts are protected. The 12 [assistant prompts](assistant/questions.json) are a separate development instrument. They supply no speech, human labels or fraud training data.

## Sources and authorization

The [Casablanca Egypt tree](https://huggingface.co/datasets/UBC-NLP/Casablanca/tree/8951b1b88e28c1107142ced57967b8d16350951d/Egypt) lists two validation and two test shards. Rechecked via metadata only. Validation sizes are 284,718,756 and 287,257,047 bytes. Test sizes are 289,913,994 and 295,365,512 bytes. Total 1,157,255,309 bytes. The [dataset card](https://huggingface.co/datasets/UBC-NLP/Casablanca) lists CC BY-NC-ND 4.0. The [license](https://creativecommons.org/licenses/by-nc-nd/4.0/) limits use to noncommercial purposes and restricts sharing adaptations. Clarify competition, cloud access, derivative sharing and underlying media rights before acquisition. Segment ID, reference, duration and gender do not establish independent speakers or provenance. The [Egyptian Whisper adaptation data](https://huggingface.co/datasets/MAdel121/arabic-egy-cleaned/tree/e7d410a193e90eabfab6e839589cfa2b209df315) include material identified as collected from YouTube. Podcast, video and broadcast reuse is plausible. No verified upstream recording and speaker crosswalk excludes overlap across all candidate training sets. Do not infer that overlap occurred either. Casablanca is excluded from this independent benchmark. If explicitly cleared later, retain original splits and report a separate descriptive study. Do not use the ArA-DF challenge dataset under the weights' license. See [acquisition terms](../phase-2b-acquisition.md).

Prefer new unpublished, consensual adult Egyptian conversations recorded after the pinned models were released. Follow the [Arabic consent form and recording workflow](../phase-8-kit/README.md). Obtain all parties' permission before capture. Local analysis, private Kaggle handling, channel transformations and any release need distinct permission. Keep signed records and the reidentification key encrypted offline. Never include real credentials, private calls, bystanders, account details or unlicensed cloned voices. Do not upload anything with unclear grants. Make the evaluation-only condition explicit.

Separate natural nonfinancial speech, legitimate service and banking topics, fictional defensive simulations, reported scams and warnings, and licensed stock synthesis. Preserve channel and origin independently. Record original codec, device, accent, noise, episode and date privately. Two independent Egyptian reviewers transcribe verbatim without seeing model output or one another's votes. A third adjudicates conflicts. Mark exact predeclared phrases and dialect. Exclude unresolved references. Freeze speaker and author pseudonyms, incident and script families, voices, synthesis families, original recordings, translations and repeated takes into disjoint partitions. Exclude ASLC, FLEURS controls, VISHGUARD, previous benchmarks, training data and prior candidate variants, including semantic and acoustic matches. Record manual overlap evidence. No evaluation media, labels, ASR text or derivatives may enter training.

Copy blank templates into a private directory, never fill in the tracked originals. Use UTF-8 JSON without a BOM. Hash **file bytes** after the last edit. Use `(Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLowerInvariant()`. Review and freeze the root release hash independently before attaching anything. A program can check consistency and declarations. It cannot authenticate a speaker's identity, consent or a license.

## ASR input

```text
release.json
validation.json
test.json
receipts/<sha256>.json
audio/<pseudonym>.wav
```

1. Use [asr.row.template.json](templates/asr.row.template.json) inside each split's JSON array, 1–48 cases each. A first error-finding pilot might use 12 validation and 24 test excerpts. Include genuine `natural_call` examples and predeclared critical phrases on both splits. Include `defensive_simulation` and `synthetic` as separate controls. Use `read` only for a separately authorized read stratum. `channel` is `native` or `telephone` for the original input, independent of future transforms. Original call and simulated channel results must remain distinguishable.
2. Supply `source`, `dialect="arz"`, manual `dialect_verified`, `split`, unique `recording`, `family`, `author_group`, pseudonym arrays `speakers` and `reviewers`, optional synthetic `generator_family`, `reference`, `critical` array, relative `wav` and `sha256`. Use mono PCM16 16 kHz WAV, 0.5–15 seconds, one distinct excerpt per speaker, recording and family. Never pad a short take. Preserve natural pauses. Use a stable incident group for unscripted origins. Do not invent a speaker or independent recording to increase counts.
3. Keep the three [Phase 8 receipt contracts](../phase-8-kaggle.md#reproducible-asr-comparison). The row's `rights`, `review` and `overlap` are three different SHA-256 digests. Each points to `receipts/<digest>.json` with matching `kind`, `recording_sha256` and actual `approved` decision. Rights require `private_kaggle_evaluation` and `allow_noise_and_phone`. Review binds the same ordered `reviewers` array and `text_sha256` of the exact UTF-8 reference. Overlap requires `excluded_training_overlap` and the five full checkpoint `revisions` from [the pins](../../kaggle/phase8_models.json). If exclusion cannot be established, withhold that recording.
4. Complete [asr.release.template.json](templates/asr.release.template.json) as `release.json`. Its `files` object binds both split hashes. Only sign off after reviewing the ledger. Check locally with the command below. Attach the exact folder contents privately, preserving relative paths.

## Matched detector input

Use a distinct study. The legacy 200-file plan reused the same two engines across partitions, so that assignment cannot meet the new unseen-generator requirement. Keep historical measurements intact. Use new, unrelated matched scripts, four or more independently licensed generator **families**, at least two per split, each representing both fraud and legitimate banking. Hold out all test families from validation. One provider's voice names or aliases cannot substitute for generator diversity. Verify recording and model-training provenance before claiming unseen status.

1. Use [voice.master.template.json](templates/voice.master.template.json) for each line of `masters.jsonl`. Supply `clean/<id>.wav` and a trusted `aslc-v5.xlsx` copy of the original workbook for the overlap check. The workbook SHA-256 must be `c797ac903e06834ed2b4bbbd71463bdfa2cac1529a2e4b50b89fb2c47f996ee6`. Retain the [publisher's attribution and license](https://data.mendeley.com/datasets/p384bgyzz3/5). It supplies exclusion evidence only.
2. Keep [Phase 2B matched-label requirements](../phase-2b.md). Use `authenticity` = `bonafide` or `spoof`. Supply `generator` and `generator_family` for synthetic speech only. Use `fraud` = `scam` or `not_scam`. Include `scenario="banking"` with legitimate speech in each split. Use an independent `conversation` and `family`, one-based `turn`, distinct `rendition` per voice source, at least two turns with two human speakers and identical adjudicated references and keyword arrays across renditions. Include keywords on both splits. Use a distinct `recording` per master, unchanged across its three derivatives. Preserve reviewer, attribution, source, authorized rights reference, speaker and author IDs. Each clean master must contain 64,600 or more genuine samples at 16 kHz mono PCM16, up to 60 seconds. Every detector observes the same first full window. Exclude unusable takes and their paired counterparts. No silence padding.
3. Place these files in restricted storage. Prepare channels under the agreed permissions with the following offline CPU utility. It uses the original Phase 2B seeded 12 dB noise and G.711 recipe. It does not generate voices, labels, grants or approvals. Keep all output private.

```powershell
$root = Read-Host 'Approved private master directory'
$pin = Read-Host 'Approved masters.jsonl SHA-256'
.\.venv\Scripts\python kaggle/phase9_inputs.py channels $root --sha256 $pin
```

4. Use [voice.release.template.json](templates/voice.release.template.json) with the reviewed `manifest.jsonl` digest. The runtime verifies the workbook, matched conversation rules, generator families, no cross-split groups, all clean and derivative hashes and exact transformation recipes. For cloud input include only `release.json`, `manifest.jsonl`, `aslc-v5.xlsx` and the generated `audio/<id>/{clean,phone,noisy_phone}.wav` files. Do not upload signed grants or private recordings. The phone controls use G.711 mu-law at 8 kHz, decoded and linearly resampled identically to 16 kHz before slicing. They do not cover every telephony codec. Retain carrier, device and codec strata in the ledger. Test other real codecs in independently approved releases.

For **either** authorized study verify before upload from the repository root.

```powershell
$root = Read-Host 'Directory containing the reviewed release.json'
$pin = Read-Host 'Reviewed release.json SHA-256'
.\.venv\Scripts\python kaggle/phase9_inputs.py check $root --sha256 $pin
```

## Fraud study

Use the existing [private two-reviewer kit](../phase-8-kit/README.md) under ignored `apps/api/data/calls`. The [experimental threshold runner](../../apps/api/scripts/phase9_calibrate.py) checks the pinned 448-row workbook, unchanged VISHGUARD cohort and development probes for overlap before model scoring. It requires all five resolved strata in validation and test, verified Egyptian dialect, distinct authors across splits, review receipts, and genuine consent. In the adjudication receipt require `arz_verified`, `independent_authors` and the matching `intent`. Use the mapping below. The existing production classifier stays frozen.

| Case category | Reviewed intent | Target |
|---|---|---|
| `attempt` | `suspicious_request` | Current deceptive solicitation in a fictional defensive exchange |
| `service`, `banking` | `legitimate_service` | Legitimate service request including difficult financial vocabulary |
| `warning` | `warning` | Advice, awareness or prevention |
| `information` | `quotation` | Specifically adjudicated quotation, report or retrospective discussion |
| `everyday` | `ordinary` | Ordinary unrelated conversation |
| `ambiguous` | `uncertain` | Excluded from binary scoring, retained in coverage accounting |

Do not automatically convert general information into quotation. Require human adjudication. Keep descriptions, quotations and warnings distinct from direct requests. Audit who requested what of whom and which speaker reports it. Never use a known fraud word alone as an admission label.

```powershell
Push-Location apps/api
$py = '..\..\.venv\Scripts\python.exe'
$pin = Read-Host 'Frozen approved cohort.json SHA-256'
& $py -m scripts.phase9_calibrate validation --sha256 $pin
if ($LASTEXITCODE) { throw 'No authorized validation lock' }
# After independent sign-off only
$lock = Read-Host 'Recorded threshold.json SHA-256'
& $py -m scripts.phase9_calibrate test --sha256 $pin --lock $lock
Pop-Location
```

The comparison uses the same redacted references with real TF-IDF and CAMeLBERT inference, unchanged `0.9995236396789551` versus a validation-selected cutoff maximizing macro F1, then lower FPR and higher threshold. This is decision-threshold selection. It does not calibrate scores into probabilities. Results under `apps/api/data/calls/phase9/<pin>/` include confusion, FPR, FNR, macro F1, precision, recall, PR-AUC, Brier and coverage where defined. A different score calibration method would require prespecified held-out calibration data. Never optimize on VISHGUARD or the final test. Keep any ASR-input study separate using the Phase 8 evaluator.

For subsequent training use a third cohort with distinct authors, speakers, scripts and paraphrase families. Retain human and synthetic origins separately. Use the existing strict human approval and disagreement workflow for every admission, with blind double annotation, adjudication, immutable grants, semantic overlap review, frozen validation/test manifests and no overlap with this evaluation. Sample legitimate hard negatives and ordinary dialogue alongside fictional defensive simulations. Compare all eligible candidates against TF-IDF on identical independent evidence. Preserve abstention. No new training or release is authorized here.
