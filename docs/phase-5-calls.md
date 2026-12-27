# Independent call evaluation · acquisition and admission

**Update** — [Phase 6](phase-6.md#external-text-evaluation) completed the authorized 24-script VISHGUARD acquisition and TF-IDF check. The initial acquisition status below is historical. Independent real-call requirements remain in force.

13 December 2026. Zero new external transcripts or audio files acquired, zero independent calls admitted, zero comparisons of CAMeLBERT on this cohort. Only public catalog metadata, research publications and documentation were inspected. No payment, private call access, production model changes or training occurred. See [local diagnostics](phase-5.md#measurements) for separate results.

## Source decisions

| Source and access | Verified scope | Decision |
|---|---|---|
| [VISHGUARD v3](https://zenodo.org/records/20429763) · open, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), `vishguard_dataset.zip` 6,454,015,665 bytes, publisher MD5 `b6bf4c29812159ddecf7e6042fe0958f` | Synthetic multilingual calls, plain-text scripts, annotations, final mixes. The [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC13683328/) reports 450 fraud and 450 legitimate Arabic scripts in MSA, using a single TTS voice per sample. Counts and actual paths inside v3 remain unverified. | First choice for a separate publisher-task transcript stress test. Retain attribution, source DOI, license and changes. Inspect third-party terms before considering audio. No held-out script or family may enter training. |
| [MagicHub ArbCSC](https://magichub.com/datasets/egyptian-arabic-conversational-speech-corpus/) · sign-in, 254 MB, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) | 5.5 hours of transcribed Egyptian conversational speech, nine conversations between two pairs. No verified fraud labels. | Potential private noncommercial ASR or conversation study. Confirm access terms, authority for processing and competition use first. Keep adaptations private. Do not assume rights to publish clips, transcripts, derivatives or trained outputs. Two speaker pairs limit independence. |
| [BOLT LDC2025S09](https://catalog.ldc.upenn.edu/LDC2025S09) · licensing page under maintenance at inspection | [Official README](https://catalog.ldc.upenn.edu/docs/LDC2025S09/README.txt) confirms 274 two-channel 8 kHz FLAC calls, 116.32 h. Train, dev and eval contain 203, 16 and 55 files. Transcriptions are a separate LDC2025T14 release. Redaction may be incomplete. | Access fee, download bytes and grant unavailable for verification. Exclude unless the institution already holds appropriate permissions for both releases. Honor publisher splits. No fraud labels established. |
| [International Robocalls](https://zenodo.org/records/21066049) · open, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | Publisher metadata lists 155,121,195 audio ZIP bytes, 153,799,226 metadata ZIP bytes and 14,779 text ZIP bytes. 677 honeypot recordings in English, Spanish, Chinese and Polish. 724 US and 115 international ASR transcripts with clusters. | Exclude. Arabic coverage and independent binary intent labels are unverified. Do not repurpose intercepted speech, identifiers or clusters as labels. |

The Zenodo [VISHGUARD record API](https://zenodo.org/api/records/20429763) and [robocalls record API](https://zenodo.org/api/records/21066049) returned HTTP 200. Open access alone does not establish all necessary permissions. For any future expansion use a separately authorized, disjoint training pool and keep a permanent exclusion register of all evaluated material.

## VISHGUARD bounded request

```powershell
.\.venv\Scripts\python kaggle/call_domain.py preview
# Only after explicit permission for up to 8,000,000 ZIP bytes plus record metadata
.\.venv\Scripts\python kaggle/call_domain.py acquire --approve-vishguard
```

This private acquisition attempts a deterministic 12+12 text sample from the pinned Zenodo record. The script checks metadata, exact HTTP 206 ranges, budget, ZIP member CRC, size, Arabic text, obvious identifiers and distinct text, then stores immutable source references, member hashes and publisher labels in ignored `apps/api/data/calls/vishguard.json`. It never unpacks archive paths. The full MD5 is publisher-declared. Partial reads cannot verify the entire ZIP. Matching uses the paper’s `lot<digits>_ar_fraud_<digits>` or `legit` stems with a TXT suffix. The real server's range capability, naming and completeness remain untested. The sampler stops on mismatches or blocked ranges. Do not switch to a full local download. No automatic promotion or human approval occurs. Review labels, license notices, privacy and scenario duplication before using any text.

## Minimum practical pilot

The following is a target for error discovery. It does not replace the project’s release or human annotation requirements.

1. Request authorized public Egyptian everyday calls or transcriptions. With MagicHub, keep each speaker pair in a single partition and verify speakers do not recur across pairs. If that is impossible, keep the entire collection as a separate descriptive study. Never label speech legitimate only because the source is conversational.
2. Separately collect consented, scripted defensive role plays with fictional entities, independently written dialogue and different speakers and families from the training set, probes, validation and test. No instructions for deception, secrets, contact details, voice clones or genuine transactions. Aim for at least two unrelated cases per stratum per split for a smoke test. Cover ordinary conversations, banking, service, news, warnings and direct attempts. Include separate ambiguous cases. Preserve human, scripted, read and synthetic origin. Report per stratum and source, with no population-level estimates from such small samples.
3. Blind two Arabic-speaking reviewers to model output and each other. Confirm the complete context with independent adjudication on disagreement. Only an in-progress deceptive request belongs in `attempt`. Clearly defensive education, warnings or past incident descriptions belong in `warning`. Use `ambiguous` for unresolved intent. Preserve the original publisher label separately in the review record. Remove PII locally under the source terms. Retain no personal data in Git.
4. Freeze the redacted reference, any exact ASR transcript, channel, source, rights references, speaker IDs, script family, recording IDs and review record before scoring. Group speakers, role-play authors, paraphrases, scripts, recording variants and all related sources together. Compare against the existing ASLC, 6,339 candidates, frozen manifests and both test and training families. Manually resolve semantic matches. Use original validation/test partitions when provided. Retain the signed-off manifest digest outside the working directory. The evaluator additionally checks exact and near-duplicate character 4-gram Jaccard at 0.70 against the pinned ASLC workbook and other rows. It cannot verify legal scope, semantic independence or human signatures.
5. Use validation only for any future threshold decision. The supplied evaluator does no fitting or threshold search. Compare both frozen models on identical inputs, and report each model’s coverage plus the shared scored subset. Do not select the winner or tune on test. Analyze noisy/telephone recordings against exact clean references under the same recording ID. Preserve raw outputs in private storage and never feed them into training.

## Private input format and execution

Store an array of reviewed records in `apps/api/data/calls/cohort.json`. The source of truth is `scripts.evaluate_calls.Case`. Create no dummy approvals. Each record requires the following fields.

| Fields | Contents |
|---|---|
| `id`, `source`, `recording`, `speakers`, `family` | Unique redacted case ID, pinned DOI or release, one recording group, nonempty array of stable pseudonyms and independent scenario-family ID. For text-only scripts use stable source script and author or voice groups. Unknown grouping prevents an independence claim. |
| `origin` | `Egyptian conversation`, `defensive simulation`, `synthetic script` or `read speech` |
| `category` | `banking`, `service`, `everyday`, `information`, `warning`, `attempt` or `ambiguous` |
| `split`, `channel` | `validation` or `test` and one of `clean`, `noisy`, `telephone` or `text` |
| `reference`, `asr` | Authorized Arabic reference, optional exact transcription including mistakes. An empty ASR string represents abstention. Omission means ASR evaluation is unavailable. |
| `rights_receipt`, `review_receipt` | Separate lowercase SHA-256 digests of actual redacted permission and adjudication records. Each corresponding file is stored by its digest in `apps/api/data/calls/receipts/`. Keep originals and consent off-repo. |

From the repository root after private checkpoint provisioning, review and freeze, run the following. The `--both` path fails closed if CAMeLBERT cannot start. Omitting it runs only the original TF-IDF diagnostic.

```powershell
Push-Location apps/api
$py = '..\..\.venv\Scripts\python.exe'
$pin = Read-Host 'Previously recorded cohort SHA-256'
& $py -m scripts.evaluate_calls validation --sha256 $pin --both
& $py -m scripts.evaluate_calls validation --sha256 $pin --both --asr
# Only when the protocol and thresholds are locked
& $py -m scripts.evaluate_calls test --sha256 $pin --both
& $py -m scripts.evaluate_calls test --sha256 $pin --both --asr
Pop-Location
```

The ignored report directory is `apps/api/data/calls/`. Missing scores stay null. Unresolved labels are excluded from binary metrics. Coverage includes all resolved labels in the denominator. Precision and recall use the positive attempt class. PR-AUC uses average precision. A metric lacking its denominator or both classes where required is null. A score is never interpreted as certainty. These diagnostic files are isolated from the training notebook and the release ledger.
