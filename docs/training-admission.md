# Fraud training admission and reviewer diagnosis

**Decision on December 11, 2026: NO-GO for CAMeLBERT-DA training.** The private pilot contains 24 proposals, 12 per binary class. The live ledger has zero finalized training, validation or test examples. A real local freeze stopped at the requirement for both reviewed classes in training. Keep the 6,310 outstanding blind reviews paused. Start with human judgments on the 24-row pilot.

## What failed in the reviewer

The legacy Ollama call passed the complete Arabic dialogue as a JSON string, an English rubric and the B-pass question as the system message, and a seven-field response schema to the decoder. The schema was absent from the prompt itself. The parser uses the model's exact label string, rejects unknown values and checks a verbatim Arabic evidence span. Neither the rubric nor the input contains the prior AI label. The 29 historical database receipts preserve accepted structured responses. Historical invalid attempts were not retained, so the historical rejection rate is unknown.

The new diagnostic locked a balanced reference key *before* inference. Six Egyptian ASLC v5 conversations use the publisher's matching string and numeric labels from the checksum-verified workbook and the **original training partition only**. Three brief public Arabic prevention statements use the banks' explicit descriptions of their pages as anti-fraud guidance. For three ambiguous cases the identical opening occurs in two different ASLC training calls with opposite publisher labels. Both continuations were verified and withheld from the model. These are constructed diagnostic references. No four-class independent human annotation or real-world accuracy estimate is available. The examples are outside the independent model evaluation. [ASLC publisher](https://data.mendeley.com/datasets/p384bgyzz3/5) · [CIB guidance](https://www.cibeg.com/ar/personal/ways-to-bank/security-awareness) · [Banque Misr campaign](https://banquemisr.com/ar-EG/ABOUT-US/News/Information-security-awareness-campaign)

The installed Qwen3 4B Q4_K_M model ran locally under Ollama 0.40.21. Pinned model digest `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7`. Reference-file SHA-256 `f795c4b7995fc2d2c16b3a99f2068e3cf9659d34d29395f942dd36d05ba7e245`. Each receipt preserves the exact response text, completion reason, validation errors, input hash and accepted label. In the table, an invalid or missing result counts as incorrect, and coverage is the fraction with a valid response.

| Protocol | Cases | Correct | Macro F1 | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Original structured B pass | 12 | 3 | 0.100 | 12/12 |
| Same full prompt, reversed decoder class order | 4, one per class | 0 | 0.000 | 2/4 |
| Original with explicit schema also in the prompt | 12 | 6 | 0.450 | 12/12 |
| Same explicit-schema prompt, generic JSON decoder | 12 | 6 | 0.450 | 12/12 |
| Short Arabic prompt, unstructured output, 16-token budget | 12 | 0 | 0.000 | 0/12 |
| Arabic label-only JSON decision, full transcript, 360-token budget | 12 | 9 | 0.729 | 12/12 |

Rows below are the reference classes. Columns are predicted attempt, legitimate, discussion and uncertain. No responses were missing in either of these two runs.

| Reference | Original B | Arabic label-only JSON |
| --- | --- | --- |
| Attempt | 3, 0, 0, 0 | 3, 0, 0, 0 |
| Legitimate | 3, 0, 0, 0 | 0, 3, 0, 0 |
| Discussion | 3, 0, 0, 0 | 0, 1, 1, 1 |
| Uncertain | 3, 0, 0, 0 | 0, 1, 0, 2 |

All 12 original raw responses contained `scam` and passed the evidence parser on their first attempt. That excludes label mapping, fallback values and parser rejection as explanations for the collapse on these controls. Reversing the enumeration left the five parsable raw JSON labels across initial calls and retries at `scam`. Two keys failed final admission in that ablation. Adding the missing schema to the system message improved six of twelve correct versus three. With that exact explicit prompt, switching between constrained and generic JSON produced identical classifications. All 12 short unstructured responses hit the generation limit. The strongest diagnostic protocol changes several factors together, so the gain cannot be attributed to language, input quoting, token budget or task simplification alone. It demonstrates some four-class ability and still misses two of three warnings. Its single-field output is insufficient for a full quality review.

**Disposition.** The local legacy reviewer blocks this model revision for pass B. The unified Kaggle worker rejects B shards larger than 16. Before considering a new version for bulk use, acquire a fresh balanced human-labeled reviewer challenge, lock its key, test the complete evidence-producing protocol, inspect errors per class and preserve invalid responses. The existing 12 controls were used to compare prompts. Keep them out of that fresh challenge. No new corpus cross-reviews were run.

## Representative audit and supplemental material

| Source | Refined | Attempt | Legitimate | Discussion | Uncertain | Median words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Egyptian simulator | 60 | 0 | 30 | 30 | 0 | 30 |
| New Egyptian simulator | 972 | 0 | 584 | 196 | 192 | 26 |
| ASLC v5 | 97 | 0 | 97 | 0 | 0 | 37 |
| MASSIVE Arabic | 95 | 0 | 80 | 0 | 15 | 5 |
| Total | **1,224** | **0** | **791** | **226** | **207** | |

These representatives contain 1,224 distinct normalized texts across 118 source/family groups. Of them, 1,136 carry representative similarity warnings, 1,111 have a formulaic-language flag, 242 a financial-hard-negative flag, 64 a coherence flag and five an unnatural-Egyptian flag. The 1,050 rows tagged `arz` describe source dialect. Naturalness still needs native speakers. ASLC examples all have five turns, and MASSIVE examples all have one. This creates a source/length shortcut. The 155 original direct-attempt suggestions were withheld from the refined set on safety grounds. The coordinator audit includes a small subset of those flagged originals for inspection.

The separate private supplement contains **12 fictional live attempts in 12 families** and **six same-source legitimate contrasts**. Conflicting claims about authorship, work performed, ownership, charges and entitlement arise during the exchange. No accounts, credentials, links or instructions for carrying out financial scams were supplied. Six existing Egyptian representatives add three genuine banking and three ordinary proposed negatives, making the workable 12/12 pilot. Selection used unique families, excluded ambiguous and low-quality flags, and checked original review status. The new text passed normalized and character-overlap checks against the existing candidates, edits, diagnostics, history and protected references. Multilingual comparison of independent data is still a Kaggle preparation gate. Explicit contradictions, commercial disputes and one AI writing source are concentrated in the new positives. The pilot cannot establish coverage of covert telephone or banking fraud.

The source intake is `kaggle/dist/phase-3b/pilot-intake-v1/drafts.jsonl`, SHA-256 `6719dd08651e8a02c9db60449207c62e3436e1aefff0cd298fa1436c25f80ce6`. The working packet is **`kaggle/dist/phase-3b/training-pilot-v2/`**. Use v2 for review and any future freeze. It keeps verbatim bank excerpts local. The parent corpus, pending human decision, source rights ledger, original model evidence and frozen registers were preserved.

## Human work and admission

1. **Audit the 24 pilot rows first.** Give each annotator only a fresh copy of `pilot-blind.csv`. It shows an opaque token, SHA-256, transcript and blank decision fields. Use the independently completed copies and actual identities for submission. Check native Egyptian wording, coherent intent, a live attempt directed at the listener, safety, PII, and distinct meaning. One annotator and one different QA reviewer each assign a decision, class and semantic group. Related variations should share a group. Keep each reviewer blind to the other's answers. Use a neutral pre-agreed group registry when needed. Reject unsafe or incoherent text, record discussion as `discussion`, and leave genuinely ambiguous intent `uncertain`. Never force a binary label to satisfy a quota.
2. **Targeted broader audit.** The roster covers 113 distinct IDs, including all 25 AI disagreements, 12 sampled withheld attempts, 12 ambiguous items, 12 banking hard negatives, eight warnings, five seeded random examples from each original source, and the pilot. Groups overlap. The remaining 89 have a separate blind form and ledger under `audit-only/`. Their decisions do not enter the training export. The broader audit can run alongside the pilot. Original partial votes stay in the parent ledger. Frozen test calls are absent from both audit forms.
3. **Source grants.** Keep the evidence file separate from the active private `grants.json`. Record the actual `rights_ref`, `license`, `attribution`, `revision`, `provenance`, the applicable `training_ok` or `evaluation_ok`, and `kaggle_ok` for each admitted source. For the 24-row pilot the project custodian still needs to record rights for `sada-defensive-v1` and `sada-sim-v2`, plus actual contributors' independent evaluation grants when available. Keep signed documents private. ASLC v5 and MASSIVE have verified CC BY 4.0 evidence and attribution obligations. Neither is needed as pilot training data. Training on ASLC later additionally requires the reviewed historical family map. Bank-site excerpts are reserved for local diagnostics. The authoring program keeps their exact text out of the shippable release and locally checks for lexical overlap at freeze. Confirm private processing permissions for the existing historical exclusion inputs before uploading them. [Source-by-source evidence](phase-3b-kit/training-source-evidence.json) · [ASLC release](https://data.mendeley.com/datasets/p384bgyzz3/5) · [MASSIVE publisher notice](https://github.com/alexa/massive/blob/main/NOTICE.md)
4. **Independent authoring.** For a small *exploratory* paired evaluation, commission **20 validation conversations (10 per binary class)** and **42 test conversations (21 per class)**. Allocate equal numbers of ordinary and financial hard negatives as closely as possible. Prespecify the population as fictional Egyptian Arabic conversations and a 50% case mix. Register disjoint author groups and scenario families before writing. One independent unit per class per author group in the test requires at least 21 test groups; a group may write one case of each class. Use a separate validation author pool. More repeated work per author reduces effective sample size and requires reporting clustering. Authors must have no exposure to training content, prompts, reviewer challenges or held-out material from the other partition. Both human roles review the exact text independently. Do not include generator outputs, translated training scripts or copies of defensive examples. Replace unusable or disputed submissions with fresh families before locking the manifest. [Intake columns and author instructions](phase-3b-kit/authoring.md)
5. **Interpretation.** The proposed 21 test examples per class give a worst-case Wilson 95% half-width of about 0.20 for *one* class-specific proportion under independent sampling. Ten validation examples per class give a noisy exploratory threshold. These numbers support a small pipeline and error-analysis pilot only. Give per-class counts, paired predictions, precision, recall, F1, PR-AUC and coverage with their denominators. Precision and PR-AUC here reflect the constructed case mix. Use the broader 200/300 collection for a stronger comparison. Do not claim production improvement from the pilot.
6. **Technical minimum versus pilot.** The parser and freeze gates can run with as few as three distinct approved training cases (one direct, one banking negative and one ordinary negative, with Egyptian coverage) and two separately authored approved examples per evaluation split (one of each class). That is seven conversations and 14 matching human votes before rights, group, freeze and overlap checks. A two-call test has no useful performance resolution. For the proposed pilot, 24 training plus 62 independent conversations means **86 final binary decisions and 172 individual human votes**, plus replacements for rejections. Wider diagnostic auditing is separate. No source-grant or vote should be recorded solely to unlock a job.

## Commands from the repository root

```powershell
$py = '.\.venv\Scripts\python.exe'
$p = 'kaggle/dist/phase-3b/training-pilot-v2'
& $py kaggle/training_pilot.py --status
# Regenerate privately into a NEW directory if needed. This preserves existing votes.
# & $py kaggle/training_pilot.py --out kaggle/dist/phase-3b/training-pilot-rebuild
# Replay verified diagnostic receipts, with no corpus review.
& $py kaggle/reviewer_diagnostic.py original schema_in_prompt json_only enum_order plain decision
```

Use `approve` or `reject`, one of `scam`, `not_scam`, `discussion`, `uncertain`, and a reviewed `semantic_group` for approvals. Blank decisions are ignored. Import actual independently completed forms in annotator-then-QA order. Each submission validates tokens, text, revision, role and identity; an identical retry is safe. Conflicts stay in the human ledger for reconciliation. Repeat on `"$p/audit-only"` for the additional 89. The primary coordinator index is `targeted-audit-coordinator.jsonl`.

```powershell
# Set these variables to each real person's identifier and their own completed CSV file.
& $py kaggle/pilot_votes.py submit $p $annotatorCsv --role annotator --identity $annotatorId
& $py kaggle/pilot_votes.py submit $p $reviewerCsv --role reviewer --identity $reviewerId
# $independentCsv is the real author intake. Never substitute the generated training drafts.
& $py kaggle/review_tools.py import-independent $p $independentCsv
# Issue a fresh blank form after import. Previously recorded decisions can be left blank.
& $py kaggle/pilot_votes.py form $p "$p/with-independent-blind.csv"
# Submit the two actual completed forms, record the source grants and recheck counts.
& $py kaggle/training_pilot.py --status
& $py kaggle/review_tools.py freeze $p kaggle/dist/phase-3b/fraud-pilot-release-v1
& $py kaggle/training_bundle.py bundle
```

## Kaggle execution after a successful freeze

1. Record the printed `RELEASE_SHA256` and `FROZEN_TEST_SHA256` separately with the evaluation custodian. Check rights and review the approved class counts and exclusions. Mount only the frozen release, the matching `sada-training-source.b64.txt` and the trusted baseline as private inputs. Leave the human ledgers, returned forms, diagnostic responses and local-only references on the workstation.
2. Import the existing `kaggle/SADA_Shield_Model_Training.ipynb`. The ZIP decoded automatically from the mounted TXT must match `EXPECTED_SOURCE`. On a free Kaggle GPU enable Internet for the pinned dependencies and encoder. Set `TASK="fraud"`, `BUILD_REVIEW_PACKET=False`, `INSTALL_WORKER=True` on a fresh session, `OPEN_HELD_OUT_TEST=False`, `DATA` to the actual mounted **frozen release directory**, and both hash settings to the recorded values. Set `BASELINE` to the mounted `fraud-baseline.joblib` with SHA-256 `ce8a7162dd6fcad07219720fbff61ebc3440308188c8e05bcedb0037e67622c0`.
3. Run all cells once with `MODE="prepare_text"`. Resolve any group, lexical or semantic leakage before preparing a fresh release. Run `MODE="train_fraud"` to fit pinned CAMeLBERT-DA and select its threshold on validation. The historical logistic-regression model retains its original decision rule.
4. Inspect the validation threshold and its IDs. Only then authorize the single test opening, set `OPEN_HELD_OUT_TEST=True` and run `MODE="evaluate"`. Run `MODE="export"`. Both scorers see identical frozen test IDs. The report includes full candidate coverage, baseline abstentions and metrics on the common scored subset. PR-AUC uses trapezoidal integration over grouped score ties; average precision is also exported. Single-class subsets have undefined PR-AUC. Save the printed private `fraud-export` directory with weights, tokenizer, threshold, reports, predictions and model card. No automatic promotion takes place.

## Verification

122 distinct lightweight tests passed. The project environment ran 76 Kaggle, review and training tests successfully. Five optional Streamlit integrations passed separately. The API passed 23, isolated audio passed six and the frontend passed 12. Both API contract checks passed, and the unified notebook ran its offline preview against the deterministic source ZIP. Source ZIP SHA-256: `71360d3ecd6dfffd956555276faafb9769d1047446558b4e5424e13987857946`. The trusted baseline matched its recorded digest. Each diagnostic protocol replayed its saved raw responses with the same scores. The original candidate checksum and its 29 saved B reviews were preserved. No CAMeLBERT-DA model weights or comparative scores were produced in this run.
