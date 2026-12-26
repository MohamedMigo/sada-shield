# AI-assisted Arabic dataset review

Bulk blind review is on hold. The follow-up diagnostic, actual representative counts and the smaller training packet are in the [training admission report](training-admission.md).

On December 11, 2026, all 6,339 original candidates had a contextual primary suggestion. Only 29 had two model assessments. The blind model suggested “Fraud Attempt” on all 29, including ordinary conversations. The experimental training export currently contains **zero eligible rows**. Human review of the pilot is the next decision point.

## Coverage and findings

| Source | Candidates | Pass A | Blind pass B | Basis of remaining primary suggestions |
| --- | ---: | ---: | ---: | --- |
| Original simulated drafts | 5,000 | 12 | 8 | 4,988 verified four-turn template compositions |
| New Egyptian simulations | 972 | 972 | 7 | All received a per-ID assessment |
| ASLC v5 training split | 267 | 267 | 6 | All received a per-ID assessment |
| MASSIVE Arabic training subset | 100 | 100 | 8 | All received a per-ID assessment |
| Total | **6,339** | **1,351** | **29** | **4,988** |

Codex read 391 transcripts individually. Another 960 per-ID assessments used the exact dialogue grid, where every opening and resolution is visible in full and the reconstruction is checked against the original transcript. For the original simulator, Codex reviewed all 60 event/outcome combinations and their 25 allowed wrapping utterances. Composition evidence includes the reviewed core, wrapper fingerprint, a verbatim quotation and a rationale. Twelve original drafts also received individual readings. The coverage CSV gives the exact IDs, text hashes, review methods and missing passes.

| Primary suggestion | Rows |
| --- | ---: |
| Fraud Attempt | 155 |
| Legitimate Conversation | 3,279 |
| Fraud Discussion or Warning | 2,696 |
| Uncertain | 209 |

The primary review suggests changing 2,845 original labels. These comprise 2,696 proposed fraud attempts reframed as reports, discussions or warnings, 132 proposed uncertain cases assessed as legitimate, and 17 proposed legitimate cases assessed as uncertain. Of the 2,696 fraud discussions, 2,500 are variants of 30 original simulator events. In those conversations, the speakers talk about a previous incident. They do not solicit anything from the listener. Counting suggestions from either reviewer gives 2,865 unique IDs with a proposed correction.

The blind pass used the installed Ollama `qwen3:4b` artifact with digest `359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7`. It received only the complete conversation and a second decision prompt. The accepted responses agreed with Codex on four ASLC examples and disagreed on 25 others. Of the 25, Codex had suggested 19 legitimate conversations, five discussions and one uncertain case. All four agreements concern safety-flagged legacy examples that overlap the historical exclusion register. This is a pilot of a reviewer, with no human-validated performance estimate. Each model's confidence is ordinal. Future A and B batches run through the same Qwen checkpoint are two prompted readings from one model. Their provenance travels with each review.

**Diversity and quality.** All 6,339 normalized texts are distinct, but the inventory collapses to 1,399 designed event/outcome representatives or individual publisher rows. Comparing those representatives produced 3,413 pairs with word-LSA cosine at least 0.90, including 284 across families. Character TF-IDF at the same cutoff found zero representative pairs. These are screening signals requiring contextual inspection. The private refinement file has 1,224 representatives after exclusions. One suggested Egyptian wording revision retains the original, proposed rewrite, hashes, reviewer and reason. It awaits a human decision. Primary assessments flagged 6,215 formulaic examples, 105 with coherence concerns, 155 with actionable content and 26 with privacy concerns. Flags can overlap. All 155 primary direct attempts received the safety flag.

Source and length can predict labels accidentally. The respective median whitespace word counts are 30 for the original simulator, 26 for the Egyptian additions, 42 for ASLC and five for MASSIVE. Every MASSIVE example is one utterance and every ASLC example has five turns. The source provenance, license references, attribution, original/revised text and exclusions stay attached in the private snapshot. The project simulations have internal review/training scope. ASLC and MASSIVE retain their recorded CC BY 4.0 attribution. The current source grant ledger is empty.

## Local results and blind human audit

From the repository root in PowerShell:

```powershell
$py = '.\.venv\Scripts\python.exe'
$root = 'kaggle/dist/phase-3b/quality-v2-ai-review'
& $py kaggle/ai_review.py inspect
& $py kaggle/ai_review.py report --audit-size 150
$key = (Get-Content "$root/LATEST" -Raw).Trim()
$snapshot = Join-Path "$root/snapshots" $key
Get-ChildItem $snapshot
py -3.11 -m streamlit run kaggle/review_app.py --server.address 127.0.0.1
```

Under **Conversation Review**, use **Human audit** and set **Data Source** to **All**. Two different people use the annotator and independent reviewer roles. The audit CSV contains only ID, original text and text hash. Keep the coordinator's classification, strata and rationale files away from the blind reviewers. For a separate read-only coordinator session, in a second shell set `$env:SADA_AI_COORDINATOR='1'` and launch the same Streamlit command with `--server.port 8502`. Open **AI Review Results** for classifications, quality, disagreements, audit progress, refinement and training readiness.

The initial 150 IDs are pinned. They include 16 original simulator rows, 84 new Egyptian drafts, 25 ASLC and 25 MASSIVE samples. Overlapping strata include 17 samples with a fraud-attempt vote, 19 with a discussion vote, 37 with an uncertain vote, 16 legitimate financial hard negatives, 14 low-confidence cases, three model disagreements and 129 duplicate warnings. This stratified audit supports error discovery. It cannot estimate population accuracy by simply taking the percentage correct. Re-run the report after each human review session. With at least ten comparable finalized decisions and a disagreement or rejection rate of at least 10%, the report holds the weak export and expands the initial 150 toward 300, prioritizing the affected families. Analyze the recorded findings, revise the rubric or source material under a new version, and audit the correction before resuming. The December 11 ledger showed 6,338 pending, one awaiting independent QA and zero finalized human labels.

| Private snapshot file | Purpose |
| --- | --- |
| `review-coverage.csv`, `ai-results.jsonl` | Exact IDs, original proposal, primary basis, individual evidence, quality, confidence, actions, human state and exclusions |
| `refined-candidates.jsonl`, `revisions.jsonl` | Representative candidates and proposed rewrites |
| `corrections.jsonl`, `summary.json` | Attributed corrections, class and source counts, duplicate and source-length reports |
| `audit-blind.csv`, `audit-strata.jsonl`, `audit-findings.jsonl` | Blind queue, coordinator's sampling record and finalized comparable findings |
| `weak-train.jsonl`, `human-confirmed.jsonl` | Separate experimental AI-supervised examples and finalized human decisions |
| `independent-exclusions.jsonl`, `provenance.json`, `manifest.json` | Imported independent exclusions, source attribution and SHA-256 receipts |

Snapshot lock for this run is `e7cd9a73bc1782693c611fcb6cfba17e79b80a8c800724b56a7f84535cca1b2b`. Original candidate SHA-256 is `071189c402caf87bb4c0e8563dae963d79b1077e0a97cebd5832aa2803840ab2`. The review CSV SHA-256 is `7822dbb17b00a872df2c96045ee5def0b0f7346194bf37848364a67c1d68d120`. Retain the ignored packet, AI sidecar, composition evidence, batch receipts and snapshot together in private storage. Rebuilding the code ZIP alone does not reproduce model or human judgments.

## Resume blind review on Kaggle

1. Inspect the pilot with human reviewers before spending GPU time on the full queue. Use a small mixed-source shard to check whether the Kaggle reviewer can distinguish active attempts, reports and everyday interactions. The local Ollama and pinned Transformers implementations have distinct artifact identities. An all-one-class result on a diverse pilot warrants revising or replacing the reviewer before scaling.
2. To create a small blind pilot, choose a fresh output filename and run the commands below. For the full pending work, `batches` generates non-overlapping JSONL shards and a content-addressed `index.json` with file names, counts and hashes. The December 11 inventories contain 6,310 pending B reviews in 50 shards and 4,988 pending individual A reviews in 39 shards, at most 128 rows per shard. Each record contains only an opaque token, transcript, protocol digest and pass. Keep the two reviewers blind to one another's output.
3. In a private Kaggle GPU notebook, import `kaggle/SADA_Shield_Model_Training.ipynb`. Attach one copy of the code-only `sada-training-source.b64.txt` and the chosen authorized blind shard. Maintain source attribution with the private input. Select a GPU with room for the 4B model, enable Internet for the first run and choose `MODE="review_ai"`, `TASK="fraud"`, `INSTALL_WORKER=True`. Set `BLIND_BATCH` to the actual mounted JSONL path and `RELEASE_SHA256` to the shard's SHA-256. Run all cells. The worker pins `Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c`. Heavy execution remains unverified on hosted Kaggle for this stage.
4. Save private outputs. The notebook writes individual receipts and an import file under `/kaggle/working/sada-ai-reviews/<shard-sha256>/`. On restart, mount the saved receipt directory and put its exact mounted path in `PREVIOUS_ROOTS`. Invalid schema or quotations leave rows pending. Import the downloaded `import.jsonl` with its actual pass and model ID, then regenerate the snapshot. Safe retries preserve matching records and reject conflicting replacements.

```powershell
& $py kaggle/ai_review.py batch --pass B --limit 16 --file "$root/pilot-b-16.jsonl"
(Get-FileHash "$root/pilot-b-16.jsonl" -Algorithm SHA256).Hash.ToLowerInvariant()
& $py kaggle/ai_review.py batches --pass B --limit 128
& $py kaggle/ai_review.py batches --pass A --limit 128
& $py kaggle/training_bundle.py bundle
# Set $returned to the actual downloaded private import.jsonl.
$model = 'Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c'
& $py kaggle/ai_review.py import --pass B --model $model --file $returned
& $py kaggle/ai_review.py report --audit-size 150
```

## Launching CAMeLBERT-DA

**Experimental weak supervision.** Complete the human audit, record actual training and private Kaggle permissions in the existing source grants format, and obtain usable examples of both binary classes. The present inventory lacks admissible live attempts. Author new fictional, non-operational conversations in a versioned packet, or acquire a licensed source with direct attempts that can pass safety, quality and leakage review. Retrospective reports and warnings retain their own class. Keep them out of the binary weak export. Re-review any edited text at its new hash.

1. Publish a fresh local snapshot. Inspect `weak_classes`, `expand_audit`, source credits and all exclusions. The fitter requires at least one eligible example from each class, verified A and B agreement and current rights. Passing this minimum establishes executable inputs only. The historical ASLC partition is withheld in this experimental mode.
2. Attach the matching `sada-training-source.b64.txt` and two private input directories. Set `DATA` to a packet containing `candidates.jsonl`, `reserved.jsonl`, `additional_frozen.jsonl`, `independent.jsonl`, `provenance.json` and `grants.json`. Set `AI_SNAPSHOT` to a directory containing `manifest.json`, `summary.json`, `weak-train.jsonl`, `provenance.json` and `independent-exclusions.jsonl` from one snapshot. Select only material cleared for private Kaggle processing. The human SQLite ledger stays local.
3. Select `MODE="train_weak_fraud"`, `TASK="fraud"`, `INSTALL_WORKER=True`, `OPEN_HELD_OUT_TEST=False` and set `RELEASE_SHA256` to `manifest.json`'s `sha256`. Run all cells on a free Kaggle GPU. The worker checks source, rights and split fingerprints, excludes protected groups and performs lexical and multilingual overlap checks before fitting `CAMeL-Lab/bert-base-arabic-camelbert-da@231698eab9ebf0ae7b518a64277b81b2fe829f2d`. It saves research weights, tokenizer, model card and provenance under `/kaggle/working/sada-training/train_weak_fraud/`. It has no validated threshold or measured task performance.

**Official release.** Collect independently human-authored and reviewed validation and test sets, targeting 200 and 300 respectively. Freeze their membership before training. Use `review_tools.py freeze`, privately mount the approved release and trusted TF-IDF baseline, and run the notebook stages `prepare_text`, `train_fraud`, `evaluate` and `export` with the recorded hashes. Tune thresholds on validation only. Compare both models on the identical frozen test set only after the evaluation custodian authorizes access. The human release, freeze and production-selection gates remain in force. [Authoring and freeze commands](phase-3b-review.md#author-check-and-freeze-independent-evaluation) · [Official notebook settings](phase-3b.md#run-the-unified-notebook-on-kaggle)

## Verification

117 distinct lightweight tests passed on December 11, 2026. The project environment passed 71 Kaggle, review and training regressions. The five optional Streamlit tests passed in the separate local review environment. The API passed 23 tests, isolated audio passed six and the frontend passed 12. Both contracts, frontend typecheck, production build, official notebook schema, offline notebook preview and deterministic code-only ZIP checks passed. The ZIP SHA-256 for that run was `f133215f8b8d097976d10c84d2f579ed438bce780c4835778e14f739afcbfeae`. The checks exercised the staging and release boundaries locally. No hosted annotation, training, deployment or performance comparison ran.
