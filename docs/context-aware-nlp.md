# Arabic context and decision support

SADA Shield now interprets the role of a request separately from its similarity to historical ASLC labels. The advisory is an **explainable heuristic**. Neither a score nor an advisory establishes the identity or intent of a caller.

[Diagnostic measurements](context-evaluation.md) · [دليل العرض](context-demo-ar.md) · [Source](../apps/api/sada/modules/fraud_nlp/context_nlp.py) · [Desktop comparison](context-results/comparison.png) · [Mobile warning](context-results/warning-mobile.png)

## Connection to the four-part course submission

The original `nlp.py`, `nlp.ipynb` and study-guide line numbers are unchanged. The course examples and fixed teaching calculations stay separate from application inference. Present the work in four parts.

1. **Preparation**. Use authorized, redacted Arabic. The fitted preprocessor normalizes letter variants, vocalization and digits. The contextual tokenizer separately maps normalized words to the original text.
2. **Representation**. Inspect unigrams, adjacent bigrams and the nonzero columns of the saved 9,224-dimensional vector. The Explorer also illustrates context windows, term similarity and attention. Those illustrations never enter the decision.
3. **Decision**. Inspect the signed weights and intercept, compare the two actual classifiers and walk through the scope policy below.
4. **Evaluation**. Explain selective performance, coverage, the ambiguous cases and the failure examples. Demonstrate the same output on finalized speech.

## Data path

```mermaid
flowchart TD
  A[Arabic text or finalized ASR transcript] --> B[Original TF-IDF and logistic regression]
  A --> C[Optional verified CAMeLBERT-DA]
  A --> D[Arabic scope and supporting spans]
  B --> E[Token coverage and general supporting terms]
  B --> F[Agreement check]
  C --> F
  E --> G[Ordered advisory policy]
  F --> G
  D --> G
  G --> H[Explanation, review state and protective action]
  B --> I[Independent model results]
  C --> I
  H --> J[Explorer, text, audio, live, history and PDF]
  I --> J
  K[Original recording] --> L[Separate experimental voice diagnostic]
  L --> J
  D --> M[Short-lived verified finding for constrained Qwen]
```

## Reading the model

For every active column, `contribution = TF-IDF × coefficient`. The logit is the intercept plus **all** signed contributions. The sigmoid is `1 / (1 + exp(-logit))`. Positive terms push toward scam and negative terms push away. The top supporting terms are up to five positive effects in the direction of the predicted class. The Explorer can expand every term. A zero vector causes baseline abstention. TF-IDF uses a strict score above 0.5. CAMeLBERT uses its own frozen cutoff of 0.9995236396789551, inclusive. They were trained for simulated labels. Neither score is calibrated on real calls.

Common words can acquire positive weights through correlations in the small training split. IDF downweights common terms but does not set them to zero. L2 normalization redistributes weight when few features match. No stop words have been removed or coefficients changed. The separate `lexical` function counts known **unigram occurrences** among fitted tokens. It flags weak support if fewer than two tokens are known, fewer than half are known, or all returned supporting terms consist only of general words (including an empty support list). This flag is qualitative.

## Scope and spans

`scan` tokenizes each clause, preserving source offsets in Unicode code points. Each evidence record includes a rule, inclusive start, exclusive end and exact substring. The browser validates slices with `Array.from`, including when an emoji precedes Arabic. Red underlining identifies a resolved request, dashed underlining marks scope cues, and the cue list gives explicit text labels without relying on color.

`analyze_context` reuses the Egyptian and MSA lexicons from `context.py`. It splits on strong punctuation, newlines and contrastive connectors. It searches from each candidate directive to the next directive, up to seven words after its end, with limited backward reference for attached pronouns. Bare payment nouns do not suffice. Credential, transfer, remote-access, pressure, role-claim and reassurance cues have separate meanings. Negation must govern the directive. Attribution looks back ten tokens, conditionals twelve. Quoted or reported instructions are considered separately from direct commands. An unframed quotation or unfinished hypothetical can require review. A new active request can outweigh a preceding disclaimer. Mixed messages preserve both kinds of evidence. These are bounded approximations, with no speaker diarization or full syntactic parsing.

## Decision order for ar-scope-1

The first applicable row wins. No averaging or threshold changes occur. The context-only comparator uses the same function without either model.

| Evidence | Advisory |
|---|---|
| Resolved active request for private information, including mixed speech | High Risk |
| Resolved payment or access request with nearby urgency, pressure or claimed affiliation | Suspicious |
| Other payment/access request or incomplete directive | Review Required |
| Protective warning or attributed report | Review Required if both models flag scam, otherwise No Clear Fraud Indicators |
| Service or everyday context | Review Required if CAMeLBERT flags scam or TF-IDF flags scam with nonweak support, otherwise No Clear Fraud Indicators |
| Unresolved context, two scam labels, nonweak support and no quotation, conditional or negation span | Suspicious |
| Anything else | Review Required |

Agreement requires both decisions. Disagreement alone neither suppresses a direct warning nor forces a binary answer. “No Clear Fraud Indicators” describes the current message and never establishes safety. Treat Review Required as abstention.

## Application behavior

- `POST /api/v1/fraud/predict` preserves the original response by default. The text form requests the advisory with `X-SADA-Context: true`. `/explain` includes it alongside the original trace. `/assessment` accepts text alone, including when the baseline abstains. No client-supplied model label is accepted.
- **Compare CAMeLBERT-DA** explicitly requests `/experimental`. Its response includes the combined assessment using the verified comparison. Baseline latency in that panel is measured during the comparison pass. Cached or saved CAMeLBERT displays original processing time and execution type. Until this step the text advisory uses rules and the baseline only.
- Corrections invalidate the old assessment and comparison. The advanced demo still requires exact audio and transcript identity. The lightweight upload profile uses Tiny and TF-IDF. Whisper Small remains the live model. AASIST-L stays independent and can misclassify real human speech.
- Only finalized turns enter the running transcript. The live view retains the overall concern, but an audible alert needs a newly completed credential request. Repeated adjacent captions suppress duplicate alerts. The original overlap handling, preview separation and within-window loop rejection remain. Long calls can retain old evidence. Confirm the transcript before acting.
- The grounded Arabic explanation is deterministic. Optional Qwen selects bounded Egyptian paraphrases and follow-ups. A signed ten-minute receipt identifies a server-derived finding. After expiry or restart the assistant uses generic bounded follow-ups. No call transcript, score or session credential enters the generation request. Both worker and API validate generated prefixes. Qwen cannot change a verdict.
- Tab history retains submitted text and explanations for up to one hour. Clear it between sessions. Live audio is transient. PDF files contain sensitive text if supplied and must be handled privately.
