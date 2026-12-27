# Phase 2B · Egyptian Arabic call evaluation

The [December 4 acquisition audit, recording kit and runbook](phase-2b-acquisition.md) define the current 200-clean-clip pilot and the notebook's acquisition modes. Twenty matched script families replace the larger recruitment target for this first batch.

**Decision to make.** Measure whether Whisper Small preserves enough Egyptian Arabic speech for the existing transcript classifier, and whether ArA-DF distinguishes voice origins when people and generators say the same things. The December 3 feasibility run used three read-speech clips and three TTS clips. Phase 2B requires an independently licensed, annotated cohort before it can produce results. [Phase 2A evidence](phase-2a-closeout.md)

## Acquisition and licensing

| Material | Acquisition and release decision |
| --- | --- |
| Egyptian conversational speech | Commission Egyptian Arabic speakers to role-play original two-party calls with natural interruptions, colloquial wording, numbers and negation. Use fictional identities. Obtain recorded-performance and script rights for publication, derivatives, cloud evaluation and reporting. Only mount the resulting public release. Keep signed releases and contact details with the custodian. |
| Simulated fraud and legitimate banking | Have a dialect reviewer and a fraud-domain reviewer independently label complete conversations. Include routine card replacement, balance enquiries and scam warnings containing the same banking vocabulary as the simulated fraud calls. Resolve disagreements before assigning splits. Record intent independently of the voice origin. |
| Matched synthetic speech | Render the approved script and turn order using at least two independent engines across both intent classes. Record engine, model/version or service date, voice, dialect review and settings. Egyptian Azure voices are one candidate. A second Arabic engine such as Polly requires a listening pilot for Egyptian-script pronunciation. Two voices of one engine count as one generator. Verify each provider's grant for publishing audio, derivative channels and cloud benchmarking before generating the release. [Azure voices](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=text-to-speech) · [Polly voices](https://docs.aws.amazon.com/polly/latest/dg/available-voices.html) |
| Reference corpora | FLEURS provides a separately attributable read-speech control. ASLC-448 v5 provided the Phase 1A training source and synthetic Phase 2A audio. Exclude both from the new primary evaluation. LDC CALLHOME Egyptian Arabic offers conversational telephone speech; audio and transcripts are separate licensed products. The public batch excludes private calls and material without explicit cloud and release rights. [FLEURS](https://huggingface.co/datasets/google/fleurs) · [ASLC-448 v5](https://data.mendeley.com/datasets/p384bgyzz3/5) · [LDC97S45 and linked transcripts](https://catalog.ldc.upenn.edu/LDC97S45) |
| Phone and noise conditions | Preserve a clean master per rendition. Create an 8 kHz G.711 μ-law telephone version and a telephone version with released, non-speech background noise mixed at a preassigned SNR. Balance conditions across origin and intent. Record encoder version, operation order, noise asset SHA-256, interval, SNR and seed in the recipe ledger. Use the same recipe distribution across classes. Retain attribution and record transformations for licensed derivatives. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

For each asset the curator records the publisher, immutable source/release, acquisition date, exact license and grant, attribution, allowed transformations, voice consent, cloud-use decision and byte hash. A second reviewer checks the ledger before marking an item eligible. Speech, scripts, TTS renders and noise each need an entry. Publish only the cleared material and non-identifying attribution ledger. A public download URL or notebook boolean alone cannot establish rights.

## Cohort and split

1. Use **conversation** as the fraud unit and **spoken turn** as the ASR and authenticity unit. Capture speaker IDs, time-aligned turn boundaries and verbatim references. Keep hesitation, negation, code-switching and numbers in the reference policy. Have a second Egyptian Arabic annotator adjudicate transcripts and critical phrases such as a negated request, a number, or a banking action. Mark the expected phrase on the turn where it is spoken.
2. Before acquisition, specify the false-alarm budget on legitimate banking calls, acceptable missed-keyword rate, latency budget and desired uncertainty. A planning target for the first pass is 20 validation and 40 held-out independent dialogue families, balanced by intent, with multiple people per class. These are recruitment targets. Report achieved family and speaker counts and widen the cohort if the decision needs tighter intervals.
3. Allocate people and script families to one split before recording. Assign stable IDs to TTS voices too. Keep every rendering of a script, speaker, conversation, channel and derivative with its parent. Re-record using different speakers/voices for the other split. Compare all scripts against the Phase 1A ASLC workbook and prior benchmarks using the documented normalized four-gram similarity and manual paraphrase review. Exclude copied scenarios and shared templates. Retain the overlap audit alongside the dataset version. [Phase 1A training provenance](phase-1a.md)
4. Within each split, cross human/synthetic with scam/legitimate and pair each rendition across clean, phone and noisy-phone. Vary generator independently of intent. If sufficient voices are available, reserve an additional unseen engine for a separately reported test slice. The notebook checks both shared generators across intents within each split, group separation, audio hashes, exact matched references and cross-split near-duplicate dialogue. A curator must review latent speaker aliases and semantic paraphrases.

### Manifest contract

Supply a UTF-8 JSON Lines file with one object per turn, rendition and condition. Put WAV/MP3 files below its directory. Empty templates and fixture transcripts are excluded from the benchmark.

| Fields | Meaning |
| --- | --- |
| `id`, `path`, `sha256` | Unique row ID, relative audio path and lowercase SHA-256 of its exact bytes. |
| `split`, `dialect`, `speaker`, `family`, `conversation`, `rendition`, `turn` | `validation` or `test`, `arz`, stable deidentified speaker/voice, script family, conversation ID, rendition ID and consecutive one-based integer turn. Each human rendition has at least two speakers. |
| `reference`, `keywords` | Adjudicated verbatim turn text and a list of distinct annotated reference phrases. Supply an empty list for an unmarked turn. Use identical references/phrases for paired turns. |
| `authenticity`, `generator` | `bonafide` with null generator for human speech, or `spoof` with a stable engine/version identifier. |
| `fraud`, `scenario` | `scam` or `not_scam` for the whole dialogue. Use `banking` for legitimate banking hard negatives. |
| `condition`, `recipe` | `clean`, `phone`, or `noisy_phone` and a versioned ledger entry linking the transform to its parent and parameters. |
| `source`, `license`, `rights_ref`, `public_cloud_ok` | Release/source identity, license ID or grant, reviewed ledger reference, and boolean true only for publicly released audio cleared for Kaggle evaluation. |

## Run the unified evaluation

1. At the repository root run `python kaggle/phase2b_bundle.py` and `python -m unittest discover -s kaggle -v`. Upload the resulting **code-only** `kaggle/dist/sada-phase2b-source.zip` as a Kaggle input with the archive intact. The notebook verifies its content fingerprint. The builder verifies the historical Phase 2A fingerprint before including its loaders.
2. Import the [Phase 2B notebook](../kaggle/Phase_2B_Egyptian_Audio_Evaluation.ipynb). Attach the code bundle, approved evaluation release, and the operator-controlled Phase 1A classifier. The existing local artifact is 125,782 bytes; its verified SHA-256 is `ce8a7162dd6fcad07219720fbff61ebc3440308188c8e05bcedb0037e67622c0`. Supply the actual mounted paths in `MANIFEST` and `FRAUD_MODEL`. A joblib file can execute Python. Obtain it directly from the trusted trainer and compare its digest through a separate trusted channel before attaching it as a private model input.
3. The default `preview` runs offline. Set `MODE="check_inputs"` and Run All to validate the model digest, manifest, rights declarations, file hashes, split isolation and paired coverage before allocating a GPU. A missing or invalid input stops the run.
4. Choose a Kaggle GPU session, enable Internet and set `MODE="validation"`. The frozen worker logic checks CUDA, free RAM/VRAM and scratch. Whisper Small downloads about 484 MB; ArA-DF checks the 7.60 GB checkpoint pair, bounded headers, publisher config, tensor dimensions and full file hashes. Whisper and the Python 3.10.19 detector use separate workers. The CPU fraud worker uses Python 3.12.12 with the Phase 1A scikit-learn 1.7.1 stack. Kaggle scratch can expire between sessions. [Worker requirements and storage checks](../kaggle/README.md)
5. Save the validation output and record the run ID and threshold file digest before examining test predictions. Set `MODE="test"` and Run All. In another session, attach the saved output and set `PREVIOUS_RUN` to its exact run directory. The notebook validates completed stage hashes and restores them. A test run requires all three completed validation stages and their matching threshold record. An interruption reruns only the unfinished worker stage, at model/split granularity.
6. Download the compact outputs under `/kaggle/working/sada-results/phase-2b/<run-id>/`. Each split emits worker JSON, evaluation JSON, a subgroup metrics CSV and a Markdown report. The run ID binds the manifest, model artifact and reviewed source. Stage records also bind their upstream results. Preserve attribution and access controls with exported transcripts. Keep raw outputs and model caches outside Git.

## Measures and limits

| Question | Measurement and interpretation |
| --- | --- |
| Did ASR preserve the words and critical content? | Pool word and character edit counts over reference denominators. The Phase 2A normalizer removes diacritics, tatweel and punctuation; CER excludes spaces. Count exact normalized annotated phrase occurrences retained, capped by the reference count. Review substitutions, insertions of sensitive phrases, lost negation, number changes and dialect variants separately. |
| Did ASR change the fraud decision? | Run the existing TF-IDF/logistic model on ordered reference turns and on ordered Whisper turns for the same conversation rendition. Select the scam-probability threshold on validation ASR text. Apply the same frozen value to both text paths. Report TP/TN/FP/FN, precision, recall, F1 and scoreable coverage. Empty/OOV inputs abstain. Undefined quantities are null. Inspect the legitimate banking slice for false alarms. |
| Did the detector distinguish origin under matched conditions? | Use the negative of the publisher's bona fide logit as the spoof score. Select a threshold on validation. Report test confusion, F1, ROC-AUC (ties grouped) and linearly interpolated EER. The EER is a curve statistic. The runtime decision uses the frozen threshold. The publisher crops/repeats to 64,600 samples; report cropped-turn counts and avoid conclusions about the rest of long clips. |
| What resources did the run consume? | Export per-item inference and model-load time, median, nearest-rank p95, ASR RTF, worker peak RSS and sampled device-wide VRAM on audio stages. Include hardware, interpreter and installed packages with the stage output. Timers exclude queueing and network transfer. Sampling can miss transient peaks. |

Both thresholds maximize validation F1, selecting the highest score threshold on ties. Missing positive or negative scoreable validation examples block threshold selection. The notebook exports class and subgroup denominators by channel, generator, scenario and voice origin. Count independent speakers and script families when interpreting rates. For promotion review, resample independent families or connected speaker groups together for uncertainty estimates. Repeated TTS/channel variants cannot supply independent confidence bounds. A protocol change after opening test requires a fresh held-out cohort.

## Historical Phase 2B implementation plan (original three-contributor scope)

| Owner | Work before the evaluation decision |
| --- | --- |
| Data and rights | Release the approved scripts/audio/recipes, adjudicate labels and keywords, audit overlap and deliver the frozen manifest plus attribution ledger. |
| Audio and evaluation | Review the cohort in `check_inputs`, run validation on Kaggle, freeze thresholds, save outputs, score the held-out split once and review failure slices and resource use. |
| API and experience | Review the proposed provider contract, edit semantics and independent result states with the other owners. Prototype integration only after a separate implementation decision. |

The notebook has lightweight offline coverage for metrics, leakage checks, held-out gating, exact worker bootstrap, interrupted-session restoration, and damaged cache rejection. A real Phase 2B GPU run awaits the approved cohort. Review false alarms on legitimate calls, generator-specific failures, keyword loss and memory before adopting either provisional audio model. [Proposed integration architecture](phase-2b-architecture.md)

### Verification on 3 December 2026

All 57 lightweight tests passed: 31 Kaggle workflow tests, 11 API tests, six local audio tests and nine frontend tests. Both contract checks and TypeScript typechecking passed. All five repository notebooks validated against the nbformat 4.5 schema and ran in offline preview. The Phase 2B bundle fingerprint is `75c87e9973f08aec3c0345228a452cee7d2fa22910a8baaae11975076272d64a`. The original unified notebook retained its file SHA-256 `62165c55d16b2caec68739444b945fe538fb278bbf1271187e3b5d40ccca095a`.
