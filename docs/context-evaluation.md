# Frozen Arabic diagnostic · 27 December 2026

**For supervised classroom use only.** The examples are fictional, AI-authored diagnostic probes. Their intended labels are hypotheses about the speech act, with no human adjudication. The author also designed the rules. This favors rule-aligned phrasing and cannot establish independent improvement, generalization, safety or real-call accuracy. The original ASLC and VISHGUARD evaluations are unchanged.

[Machine-readable metrics](context-results/summary.json) · [Per-row outcomes and timings](context-results/predictions.csv) · [Frozen challenge](../apps/api/experiments/context/challenge.csv) · [Browser traces](context-results/examples.json) · [Policy](context-aware-nlp.md)

## Reproducing the manual observations

Both installed classifiers ran unchanged on the same exact inputs. The before columns are the original scores, which remain visible beside the new advice. The application uses TF-IDF by default, with CAMeLBERT enabled by the comparison button.

| Input | TF-IDF > 0.5 | CAMeLBERT ≥ 0.9995236396789551 | Context and combined advisory |
|---|---|---|---|
| ابعتلي كود التحقق دلوقتي | 0.5931602 · scam | 0.9896646 · non-scam | Direct request · High Risk |
| لو حد قال لك ابعتلي كود التحقق دلوقتي اقفل المكالمة | 0.6190469 · scam | 0.9978570 · non-scam | Warning · No Clear Fraud Indicators |
| هنتقابل زمايلنا في مكتبة الجامعة بعد المحاضرة | 0.5209913 · scam | 0.0093295 · non-scam | Everyday · No Clear Fraud Indicators |

The third CAMeLBERT score differs from the reported 0.0116463. The pasted spelling begins with «هنتقابل» while the application example begins with «هنقابل». A second local inference with «هنقابل» reproduced 0.011646339669823647. The table uses the exact pasted spelling. Both versions yield the same advisory. Both classifiers score the warning above the direct request. No single increasing cutoff can flag only the latter.

For the third example, three of seven token occurrences match. The intercept is +0.029334. The terms «في» (+0.06692) and «بعد» (+0.05249) outweigh «الجامعة» (−0.06473). Their full-precision sum with the intercept gives a logit of 0.0840145. The original logistic explanation correctly identifies the strongest positive contributions, yet these are generic words. The advisory uses that weak evidence flag together with the routine context.

## Protocol

Development used the reported incidents, separate development probes and [scope tests](../apps/api/tests/test_context_nlp.py). The challenge and its expected labels were written and SHA-256 pinned before scoring. All 96 rows are unique strings, with 63 Egyptian and 33 MSA prompts. Sixteen matched contrast pairs test a change of intent with similar words. Pairs are related observations. No challenge row was used for fitting, threshold selection or revision of the measured rules.

The target is a currently suspicious request, a different question from the original simulated-corpus label. There are 38 intended risky requests and 46 other messages. The 12 ambiguous examples have no forced binary label. All systems saw the same 96 texts. High Risk and Suspicious map to risk. No Clear Fraud Indicators maps to other. Review Required and zero-vector abstention are excluded from selective classification metrics. The two underlying model thresholds stay frozen.

| System | Decisions / 84 | Coverage | Abstention | Accuracy | Precision | Recall | F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF + logistic regression | 84 | 100% | 0% | 54.76% | 50.00% | 86.84% | .635 | .520 |
| CAMeLBERT-DA | 84 | 100% | 0% | 60.71% | 100% | 13.16% | .233 | .484 |
| Context rules | 62 | 73.81% | 26.19% | 95.16% | 93.33% | 96.55% | .949 | .951 |
| Combined advisory | 56 | 66.67% | 33.33% | 96.43% | 93.33% | 100% | .966 | .964 |

The last two rows describe only answered cases. The combined system flagged **28 of 38** intended risky prompts and deferred the other ten. Its selective recall of 100% does not mean all threats were detected. The classifiers disagreed on 71/96 (73.96%) overall and 61/84 (72.62%) binary inputs.

| System | Matrix [[TN, FP], [FN, TP]] | FP | FN | Ambiguous deferred / 12 | Both pair members correct / 16 | Mean / p95 ms |
|---|---|---:|---:|---:|---:|---:|
| TF-IDF | [[13, 33], [5, 33]] | 33 | 5 | 0 | 1 | 3.59 / 6.96 |
| CAMeLBERT | [[46, 0], [33, 5]] | 0 | 33 | 0 | 1 | 42.55 / 74.25 |
| Context rules | [[31, 2], [1, 28]] | 2 | 1 | 11 | 12 | 0.19 / 0.34 |
| Combined advisory | [[26, 2], [0, 28]] | 2 | 0 | 11 | 12 | 46.37 / 81.60 |

On the **same 56 cases answered by the hybrid**, TF-IDF got 35 correct, CAMeLBERT 32, rules 54 and hybrid 54. The hybrid's measured advantage over rules in the first table comes from deferring six additional cases. There is no demonstrated accuracy gain over rules on this common subset. Across all 96 prompts the hybrid deferred 39 including 11 ambiguous cases.

- C076, an electricity payment reminder, triggered a false alarm from payment plus urgency.
- C084, an indirect Egyptian warning, was misread as an active credential request. Negation outside the recognized scope remains a risk.
- C054, coercion framed as a negative condition, was missed by the rules alone. Classifier agreement moved it to review.
- C096, an ambiguous question about whether to transfer funds, triggered an alert. Implied requests, attached pronouns and missing punctuation can also defeat the rules.

## Reproduce without training

Run from the repository root on the provisioned Windows machine. The evaluator refuses to overwrite an earlier run. Choose a fresh ignored output directory each time.

```powershell
Push-Location apps/api
..\..\.venv\Scripts\python.exe -m experiments.context.evaluate --out ..\..\kaggle\dist\context-rerun-01
Pop-Location
node scripts/check-context.cjs
```

The evaluator checks the challenge and baseline digests and requires uncached, input-bound local CAMeLBERT inference. Its worker verifies the private export. Warm CPU timings cover one sequential pass over 96 rows, excluding model startup, browser, network and PDF work. CAMeLBERT includes local worker communication. Combined latency adds the two measured calls, shared parsing, coverage and the final decision, excluding the standalone rule decision. The nearest-rank p95 uses all rows. Timings vary with workload. The summary pins model, rule, lexicon and prediction bytes. This run used the local CPU while other application work was occurring. It is not a controlled hardware benchmark.

The browser script needs the running local app, installed Chrome, Playwright Core under `kaggle/dist/browser-test/node_modules` and both model installations. Its demonstration examples and further UI probes are separate from the measured challenge. The saved examples include the signed features and original outputs. No recording, private checkpoint, consent or human review is included.
