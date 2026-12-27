# Egyptian Arabic dataset review

The private packet is `kaggle/dist/phase-3b/quality-v2/`. It started with 6,339 candidates and zero human votes. Review opens on the 972 new Egyptian drafts. Selecting all sources gives 1,399 items, including the 60 original event/outcome representatives, 100 MASSIVE utterances and 267 original ASLC training records. Reviewers can opt into the other 4,940 old wording variants. For the December 11 counts, blind audit queue and experimental training instructions, see the [AI-assisted review report](ai-assisted-review.md).

## What the diversity audit measured

| Measure | Original drafts | Added drafts | Combined |
| --- | ---: | ---: | ---: |
| Conversations with distinct normalized text | 5,000 | 972 | 5,972 |
| Scenario families | 20 | 81 | 101 |
| Designed event/outcome pairs | 60 | 972 | 1,032 |
| Distinct turn patterns by question-mark placement | 4 | 7 | 9 |
| Unordered conversation pairs compared | 12,497,500 | 471,906 | 17,829,406 |
| Character TF-IDF pairs with cosine ≥ 0.90 | 8,409 | 0 | 7,965 |
| Latent semantic analysis pairs with cosine ≥ 0.90 | 88,253 | 2,804 | 69,578 |

The 5,000 original texts contain 205,840 pairs sharing exactly the same underlying event and outcome. Changing a greeting, closing or number adds no new event. Each new family has four original opening situations and three family-specific possible resolutions. This yields 324 openings and 243 resolutions. For example, an ATM can return a card without dispensing cash or show a debit after a power interruption. The subsequent dialogue can establish a verified reversal or leave the discrepancy unresolved. Each pairing still needs a reader to check that its evidence supports the outcome and sounds like something people would say.

The 972 new drafts have 196 proposed fraud, 144 proposed legitimate financial, 308 ordinary and 324 ambiguous cases. They include defensive accounts of suspected fraud, banking documentation errors and everyday conversations. In 468 drafts both turns lack a question mark. Another 462 share a statement/question/statement/statement structure. These concentrations and recurring resolution phrases can let a classifier recognize the template. Independently written calls are essential for measuring model quality.

The CPU audit scores **every pair**. It uses character 3–4 gram TF-IDF and a 64-component latent semantic analysis of word unigrams/bigrams, with seed 42. Each column fits its own corpus, so counts need not add across columns. Latent semantic similarity is an approximate screening measure. In the combined run, 703 flagged LSA pairs crossed designed event/outcome boundaries and 41 crossed families. The per-row warnings identify candidates for inspection. They establish neither duplication nor human-confirmed meaning. Re-run the audit with `review_tools.py audit` and read `diversity-audit.json` and `quality-warnings.json` in the packet.

## Start local review

Run from the repository root in PowerShell. The verified local Python 3.11 interpreter already has Streamlit 1.50.0 and scikit-learn 1.7.1. A fresh optional review environment can install `kaggle/requirements-review.txt` and `apps/api/requirements-dev.txt`. Keep reviewer identifiers pseudonymous and stable. The UI runs on the loopback interface and trusts the identifiers entered by this team. Use separate browser sessions for independent votes.

```powershell
$packet = 'kaggle/dist/phase-3b/quality-v2'
.\.venv\Scripts\python kaggle/review_tools.py init $packet
$env:SADA_REVIEW_PACKET = (Resolve-Path $packet).Path
py -3.11 -m streamlit run kaggle/review_app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Open `http://127.0.0.1:8501`. The **Review Dashboard** shows the entire packet. Reviewed samples have at least one vote on the current revision. Completion counts approved, rejected and jointly identified discussion/warning samples. Agreement compares the first paired votes on each current revision so reconciliation cannot inflate the rate. An empty denominator displays N/A.

Enter your stable reviewer ID, select your role and open **Conversation Review**. On a narrow screen, use the native sidebar opener at the top left. **Filter review queue** selects the split, source, family, proposed classification, status and work queue. The default training source is the new Egyptian scenarios when present. Choose **All** sources and **New reviews · all candidates** to include older wording variants. **Queue preferences** can prioritize audit flags or include your skipped samples.

Read the original Arabic turns. Choose **Fraud Attempt**, **Legitimate Conversation**, **Fraud Discussion or Warning**, or **Uncertain**. Classification starts blank. Assign the same semantic group to paraphrases that share substantive evidence. Open **Quality assessment** and mark the properties you verified. Write any concerns in **Reviewer notes**. Checks and notes are recorded with the submitted action. Use Tab and Shift+Tab to move between controls, arrows for radio choices, and Space or Enter on a focused button. **Previous Sample** and **Next Sample** navigate without casting a vote.

An annotation goes to a different reviewer for a blind second decision. Proposed labels and prior votes are withheld during independent review. **Disagreements** opens conflicted revisions for the assigned participants. The reconciliation queue also includes uncertain cases. Approval for binary export requires matching fraud or legitimate labels, matching semantic groups and two distinct identities on the same revision. A jointly approved discussion/warning remains research-only. To retire an ambiguous independent example, both participants record rejection and the coordinator commissions a replacement. Skips are per person. Editable generated training transcripts autosave a private text draft when the field loses focus. Saving a changed revision invalidates earlier approvals and keeps their history. Publisher and independent originals remain immutable.

**Quality Analytics** separates current normalized duplicates and approved training labels from the original generated-input semantic audit. A missing or mismatched audit displays N/A. **Export Center** downloads approved CSV and JSONL for a split, a CSV of the signed-in identity's own actions in the selected role, and a dataset-wide JSON quality report. Training eligibility still requires the separate freeze and Kaggle checks below. Choose a fresh directory for each CLI snapshot. Back up the working packet including its SQLite database locally. Only the exported reviewed release belongs in the authorized Kaggle input.

```powershell
.\.venv\Scripts\python kaggle/review_tools.py export $packet kaggle/dist/phase-3b/review-export-01
```

## Console verification on December 10, 2026

The local run passed 109 distinct tests across five suites (64 Kaggle and review regressions, four Streamlit integration tests, 23 API tests, six audio tests and 12 frontend tests). The four optional Streamlit cases ran in the Python 3.11 review environment. Both contract checks, TypeScript, the production frontend build and the CPU model-code smoke check also passed.

Chrome rendered the dashboard and conversation at desktop and phone sizes and checked the tablet layout. The displayed Arabic turns matched the SQLite transcript character for character. Screenshots in `kaggle/dist/review-console/` came from a private working copy. The original ledger had 6,339 pending candidates and zero review events after verification.

## Author, check and freeze independent evaluation

Give the authors only the blank authoring sheet and instructions. Target 200 accepted validation and 300 accepted test conversations. Register disjoint contributors and scenario families before writing. Editors who saw the training pool belong to the training group. The coordinator retains authorship and permission records and adds scoped rights entries to the private `grants.json`. Use the reviewed 448-row ASLC family mapping if admitting original ASLC training examples. [Authoring guide](phase-3b-kit/authoring.md) · [Blank intake CSV](phase-3b-kit/independent.csv)

```powershell
# Set $submission to the actual path of a completed private authoring sheet.
.\.venv\Scripts\python kaggle/review_tools.py import-independent $packet $submission
# After both roles finish the evaluation decisions and the training set covers both classes:
.\.venv\Scripts\python kaggle/review_tools.py freeze $packet kaggle/dist/phase-3b/release-01
```

Import is idempotent for identical IDs and content. The freeze checks the human decisions, rights, required classes, author/editor groups, scenario families, normalized text and lexical similarity. The coordinator records the printed `FROZEN_TEST_SHA256` separately from the training artifacts. Target counts guide acquisition. Compare the actual counts in `local-quality.json` against both targets before reporting results. Both sets currently contain zero accepted calls, so a real test manifest cannot yet be frozen.

The current comparison pool has 21,606 distinct normalized reference texts. It includes the original 448 ASLC texts, all 11,514 pinned MASSIVE training utterances, the Phase 2B scripts/turns, FLEURS test references, all generated drafts, prior acquisition snapshots and measured Phase 2A ASR outputs. Rejected candidates, edited versions and any further private frozen material also participate in exclusion. Add newly acquired historical text using `review_tools.py history $packet <manifest.jsonl>`. Keep the initial 9,668-entry `history.jsonl` register intact. A fresh packet can copy this private file from the current packet or its backup. The initial register SHA-256 is `0a0199aabc775cc6c5ee338cdeaec3f85e0cf755762d2a5e434bb2f4742599b5`.

Attach the frozen private release, the matching `sada-training-source.b64.txt` and the trusted baseline to the existing unified notebook. Start in offline preview. Set `DATA`, `RELEASE_SHA256` and the custodian's `FROZEN_TEST_SHA256` before `prepare_text`. Kaggle verifies the manifest and both votes and runs the pinned multilingual MiniLM comparison before fitting. The existing validation-only threshold and explicit held-out evaluation stages still apply. Cross-split semantic comparison awaits actual independent text and an explicitly started Kaggle session. [Training notebook](../kaggle/SADA_Shield_Model_Training.ipynb) · [Model and runtime settings](phase-3b.md)

## Arabic audio acquisition

**Admitted locally for training, validation and test: 0 / 0 / 0 clips.** This investigation read metadata and terms. No audio collection or model download was needed. The following sources illustrate the difference between published recording counts and a documented, groupable training release.

| Pinned source | Coverage, rights and decision |
| --- | --- |
| ArVoice, `98ade23b24851329f0a528dac4edc0f453f71121` | The public Arabic Speech Corpus subset and synthetic recordings are CC BY 4.0. The public human subset has one speaker. The six other professional voices require a DUA. The synthetic recordings use Google Standard and WaveNet with four stock voices. Join each clip to speaker, script, parent and engine, and collapse normalized/original copies. The public release alone cannot provide the planned independent speaker and generator partitions. [Publisher](https://huggingface.co/datasets/MBZUAI/ArVoice/tree/98ade23b24851329f0a528dac4edc0f453f71121) · [Authors' methods](https://www.isca-archive.org/interspeech_2025/toyin25_interspeech.pdf) |
| Egyptian Masri 100h, `03e4938f4c53b2ed6d2d36ca4dbf73175b1c43ee` | 15,653 published segments from one narrator. The CC BY-NC 4.0 release identifies third-party YouTube recordings and reserves underlying rights. Group by narrator and source video. Obtain permission for the original recordings and intended processing before admission. [Publisher's rights statement](https://huggingface.co/datasets/ehabnegm/100-hour-Egyptian-dataset-single-speaker/blob/03e4938f4c53b2ed6d2d36ca4dbf73175b1c43ee/README.md) |
| Egyptian multispeaker, `69d2f2afa445690deae46b1a7de59cb8d17faa78` | Its first speaker is derived from the same Masri collection. Count that speaker and those clips once across sources. The small second-speaker subset is a maintainer recording. Verify recording and script rights and the scope of its noncommercial license for the intended use. [Publisher and speaker provenance](https://huggingface.co/datasets/Ab00D/egyptian-multispeaker-tts/blob/69d2f2afa445690deae46b1a7de59cb8d17faa78/README.md) |
| NAUSS-Spoof50, `1bc0048ee8ccabc9df33c36733dbc6d3a616c4b5` | Public metadata describes 50 speakers and six generation methods. Audio requires institutional access for noncommercial academic research under a DUA. Some attacks are voice cloning or vocoder reconstructions. Keep them outside the stock-voice cohort. Confirm Kaggle processing rights and per-recording parent/speaker joins before requesting a bounded subset. [Publisher's access and split protocol](https://huggingface.co/datasets/Mostafa-Moallim/nauss-spoof50/blob/1bc0048ee8ccabc9df33c36733dbc6d3a616c4b5/README.md) |
| AFAD-MSA and ArA-DF-2026 | AFAD-MSA has incomplete per-asset rights and speaker evidence. ArA-DF restricts material to the official competition. Both stay outside this release. FLEURS and ASLC synthetic audio remain historical controls. [AFAD-MSA paper](https://www.mdpi.com/2079-3197/14/1/20) · [Challenge licensing audit](phase-2b-acquisition.md) |

For a bounded **10,000 training-clip target**, first assemble a rights ledger and a metadata-only manifest on Kaggle. Aim for up to 5,000 bona fide and 5,000 licensed stock-TTS clips. Partition by connected speaker, source recording, script and derivative groups before sampling. Reserve independent speakers and whole generator families for testing. Use at least two different engine families for training. Treat voices, normalized copies and different versions of one engine as related. Limit any dominant speaker, engine or domain and report the shortfall if the available independent groups run out. Within eligible groups, order by a stable, seeded hash of the clip ID and cap selection before downloading audio. Verify bytes, per-clip SHA, generator provenance, recording permissions and independent review before admission. Select only rights-cleared public files in an explicitly started Kaggle session.

## Verification

Use the existing API, isolated audio, web and Kaggle regression commands. The optional Streamlit integration suite runs with `py -3.11 -m unittest discover -s kaggle -p test_review_streamlit.py -v`. It uses two sessions and a temporary database. The real review database has zero vote events. The preview and code ZIP fingerprint can be checked offline by the existing notebook tests.

On December 6, 2026, 103 distinct tests passed. These comprised 62 Kaggle and review tests, 23 API tests, 6 isolated audio tests and 12 web tests. The base environment skipped the optional Streamlit test, which passed separately with Streamlit 1.50.0. Both contract checks, TypeScript, the web production build and the CPU model smoke check also passed. The local review server returned HTTP 200 on its health endpoint. The real packet exported zero approved rows and refused to freeze. The unified notebook passed the official nbformat 4.5 schema, offline preview and import checks against its 25-file code ZIP.
