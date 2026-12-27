# Phase 1A · Arabic fraud text baseline

The Fraud NLP page accepts an Arabic transcript, calls `POST /api/v1/fraud/predict`, and displays the fitted model's label, scam-class probability and strongest supporting terms. The model runs in the existing FastAPI process. Training is an explicit offline command. The API can start on a clean checkout without a trained artifact.

## Dataset and license

Mohammed Tawfik published the **Arabic Scam and Legitimate Call Conversation Dataset (ASLC-448)**, Mendeley Data, version 5, DOI `10.17632/p384bgyzz3.5`, under CC BY 4.0. The release contains simulated, multi-turn conversations across nine Arabic dialects. This baseline uses the text workbook. Adaptations consist of text normalization, duplicate grouping and feature extraction. [Publisher record](https://data.mendeley.com/datasets/p384bgyzz3/5) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Dataset methodology](https://doi.org/10.7717/peerj-cs.3985)

Verified file `arabic_scam_dataset_complete.xlsx` is **138,155 bytes**, SHA-256 `c797ac903e06834ed2b4bbbd71463bdfa2cac1529a2e4b50b89fb2c47f996ee6`. Local inspection found 448 data rows and 18 columns in `Sheet1`. The loader checks the pinned file hash, unique conversation IDs, usable Arabic text, labels and agreement with the binary encoding. Only `full_conversation` enters the vectorizer. The label is `label`; `label_binary` is used only for validation. IDs, dialect, category, risk scores and all other metadata are excluded from model inputs.

## Reproduce training

Use Python 3.11 and the root README's virtual environment. Install the API development requirements for the trainer and Excel reader. From the repository root in PowerShell, download just the verified workbook. The audio archive is unnecessary.

```powershell
.\.venv\Scripts\python -m pip install -r apps/api/requirements-dev.txt
$folder = 'apps/api/data/aslc448'
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$workbook = Join-Path $folder 'arabic_scam_dataset_complete.xlsx'
$url = 'https://data.mendeley.com/public-files/datasets/p384bgyzz3/files/06b7b823-d3e9-4595-8c0a-3267fc512104/file_downloaded'
if (!(Test-Path -LiteralPath $workbook)) { Invoke-WebRequest -UseBasicParsing $url -OutFile $workbook }
Get-FileHash -Algorithm SHA256 -LiteralPath $workbook
Set-Location apps/api
..\..\.venv\Scripts\python -m sada.modules.fraud_nlp.train --dataset data/aslc448/arabic_scam_dataset_complete.xlsx
Set-Location ../..
```

On macOS or Linux, download that same workbook into `apps/api/data/aslc448/` and run the training command from `apps/api` with the activated virtual environment's `python`.

The CLI prints JSON evaluation results and atomically publishes the fitted preprocessing, TF-IDF vocabulary and IDF weights, logistic regression coefficients, evaluation report and split IDs in `apps/api/data/models/fraud-baseline.joblib`. The configured path can be changed with `SADA_FRAUD_MODEL_PATH`; the CLI also accepts `--output`. Both dataset and model are ignored by Git. Joblib uses Python object deserialization. Load only a locally trained, operator-controlled artifact. Restart a running API after replacing an already-loaded model.

## Preprocessing and split

1. Apply Unicode NFKC and case folding. Remove Arabic vowel marks, tatweel and the corpus's line-initial speaker tags. Normalize alef and selected yeh/kaf variants, replace digit runs with `num`, and standardize punctuation and whitespace. Keep dialect words, stopwords and negation.
2. Sort by conversation ID and collapse exact normalized duplicates. Conflicting labels on identical normalized text stop training.
3. Compare all normalized transcripts using sets of character four-grams. Join every pair with Jaccard similarity ≥ 0.70 and group transitive matches. Perform this check before splitting, without fitting a vocabulary.
4. Use shuffled stratified group folds with seed 42. Test takes fold 0, validation fold 1, and training the remaining folds. For independent rows the splitter uses ordinary stratification. Fewer than three independent groups per class, or losing a class from a partition, stops training.
5. Fit word unigram/bigram TF-IDF with sublinear term frequency and class-balanced logistic regression on the training partition only. The solver is `liblinear`, with `C=1`, seed 42 and a maximum of 1,000 iterations. The classifier uses its default binary decision boundary. Validation and test rows do not fit features, coefficients or thresholds.

## Observed evaluation · 29 November 2026

| Partition | Non-scam | Scam | Total |
| --- | ---: | ---: | ---: |
| Training | 112 | 155 | 267 |
| Validation | 45 | 45 | 90 |
| Test | 45 | 46 | 91 |

There were zero normalized exact duplicates and five near-duplicate families, leaving 443 independent groups. An independent post-fit check compared every pair across partitions. Maximum four-gram Jaccard similarity was 0.6795 between training and validation, 0.6186 between training and test, and 0.6228 between validation and test. Every conversation ID occurred in exactly one partition.

| Partition | Scam precision | Scam recall | Scam F1 | Confusion matrix | Abstained |
| --- | ---: | ---: | ---: | --- | ---: |
| Validation | 1.000 | 1.000 | 1.000 | `[[45, 0], [0, 45]]` | 0 |
| Test | 1.000 | 1.000 | 1.000 | `[[45, 0], [0, 46]]` | 0 |

Matrix rows are actual classes and columns are predicted classes. Both axes use `[not_scam, scam]`. An input with zero known features abstains. Metrics cover supported transcripts, with abstentions reported separately. All 181 held-out transcripts had vocabulary coverage. A second run with the same dependency versions reproduced split IDs, metrics and all 91 test probabilities exactly.

The small evaluation partitions come from the same simulated corpus as training. Strong contributor terms include conversational cues such as “تمام” and “الساعة” on the non-scam side and “رسوم” and “حول” on the scam side. These associations can reflect writing style or scenario templates. Lexical grouping can miss paraphrases. Performance on independently collected calls, noisy speech-recognition output and individual dialects remains unmeasured. The logistic probabilities have no external calibration.

## Run inference

Start both processes using the [root README](../README.md). Open `/modules/fraud-nlp` in the dashboard or send a JSON request from PowerShell. The following command submits user-entered text and prints the actual response.

```powershell
$transcript = Read-Host 'Enter an Arabic transcript'
$body = @{ text = $transcript } | ConvertTo-Json -Compress
Invoke-RestMethod -Uri 'http://127.0.0.1:3000/api/v1/fraud/predict' -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body))
```

The POST route accepts up to 8,000 characters. HTTP 200 includes `label`, `scam_probability`, `model_id` and up to five normalized terms. Terms are ranked by their TF-IDF value times their logistic coefficient in the direction of the predicted class. HTTP 400 covers unsupported text or an empty feature vector. HTTP 422 covers request-schema errors. Missing, unreadable and incompatible local artifacts return HTTP 503. The health endpoint continues to check SQLite independently.

| Held-out conversation | Actual | Predicted | P(scam) |
| --- | --- | --- | ---: |
| `CONV_0001` | not_scam | not_scam | 0.294841 |
| `CONV_0006` | scam | scam | 0.674440 |

The direct API and Next.js proxy returned identical output for `CONV_0006`. The rendered desktop and 320-pixel mobile form both showed 67.4%. The original health page showed reachable API and SQLite services during this check.

## Verification and handoff

From `apps/api`, run `python -m unittest discover -s tests -v` and `python -m scripts.export_openapi --check` with the virtual environment active. From the repository root, run `npm test`, `npm run contracts:check`, `npm run typecheck` and `npm run build`.

The local run passed 11 backend tests, 9 frontend tests, both contract drift checks, the Python dependency check, strict TypeScript checking and the production build. CI uses temporary test workbooks and fitted test models. A first test run exposed a class missing from a small fixture's holdout when every row formed its own group. Using ordinary stratification for independent rows fixed that case. The published corpus uses the group-aware path.

### Files created

- `apps/api/sada/modules/fraud_nlp/` — `dataset.py`, `preprocessing.py`, `model.py`, `train.py`, `routes.py`
- `apps/api/tests/test_fraud.py`
- `apps/web/components/fraud-form.tsx`, `apps/web/lib/fraud.ts`, `apps/web/tests/fraud.test.tsx`
- `docs/phase-1a.md`

### Files modified

- `.github/workflows/ci.yml`, `.gitignore`, `README.md`, `docs/architecture.md`
- `apps/api/.env.example`, `apps/api/requirements.txt`, `apps/api/requirements-dev.txt`
- `apps/api/sada/config.py`, `apps/api/sada/main.py`, `apps/api/sada/schemas.py`, `apps/api/sada/modules/fraud_nlp/__init__.py`, `apps/api/tests/test_health.py`
- `apps/web/app/page.tsx`, `apps/web/app/modules/[slug]/page.tsx`, `apps/web/components/module-grid.tsx`, `apps/web/lib/modules.ts`, `apps/web/next.config.ts`, `apps/web/tests/dashboard.test.tsx`
- `packages/contracts/openapi.json`, `packages/contracts/api.d.ts`
