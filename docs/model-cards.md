# SADA Shield model cards · 13 December 2026

These are supervised research tools. No output proves a person's identity, safety or intent. The live baseline and saved classifier can disagree. Review the transcript and context before taking action. No model was trained in this integration.

## How the competition demo works

| Stage | Live Local | Advanced Demo |
| --- | --- | --- |
| Recognition | Live multilingual Whisper Tiny | Saved Whisper Small on the verified WAV |
| Fraud | Live TF-IDF + Logistic Regression | Same live TF-IDF on the current revision |
| Voice | Live AASIST-L | Saved ArA-DF on the original WAV |
| Experimental text comparison | No automatic comparison | Saved CAMeLBERT-DA only when the exact text matches |

The separate text page always scores the submitted text with the live baseline. The launcher enables **Compare CAMeLBERT-DA** for the exact saved transcript. An extra space changes the input hash. The ordinary configurable API continues to support independently selected providers.

### Fraud language · default

`aslc448-v5-tfidf-lr-v1` uses normalized Arabic text, a TF-IDF vectorizer and logistic regression. Terms show features contributing to the chosen label. Original file SHA-256 `ce8a7162dd6fcad07219720fbff61ebc3440308188c8e05bcedb0037e67622c0`. Treat its scam score as uncalibrated for real calls. ASR errors, quoted speech and warnings can change a decision. The [training guide](phase-1a.md) describes preprocessing.

### Fraud language · experimental

CAMeLBERT-DA, ASLC-448 v5 epoch 3, checkpoint SHA-256 `9e0145232707c122798662e8f45543646b8e6d619d0d301ca1b69db975b60fe6`. The raw-text classifier selects up to three 256-token windows, averages logits and applies softmax. Its uncalibrated scam-class score is compared to the validation threshold `0.9995236396789551`. Text outside the selected windows may be missed. No automatic promotion or override of TF-IDF.

Both models used the historical [ASLC-448 v5](https://doi.org/10.17632/p384bgyzz3.5) simulated labels by Mohammed Tawfik, CC BY 4.0, with 267 training, 90 validation and 91 test examples. Both matched all 91 labels on that split. The [verified report](aslc-legacy-benchmark.md) gives the confusion matrices, latency, original experiment source and evidence limits. Reused simulated scenarios and historical labels do not measure live fraud prevention.

### Arabic transcription

| Model | Revision | Scope |
| --- | --- | --- |
| Systran/faster-whisper-tiny | `d90ca5fe260221311c53c58e660288d3deb8d356` | CPU demonstration on authorized recordings |
| Systran/faster-whisper-small | `536b0662742c02347bc0e980a01041f333bce120` | Saved GPU output or provisioned worker |

On three FLEURS Arabic read-speech clips with 69 reference words, Small made 20 word errors (28.99% WER). This is the [earlier feasibility run](phase-2a-closeout.md). There is no new comparative WER measurement from the demo. Review negation, amounts and names, especially on dialectal or noisy calls.

### Voice authenticity

| Model | Revision | Scope |
| --- | --- | --- |
| NAVER/AASIST-L | `a04c9863f63d44471dde8a6abcb3b082b07cd1d1` | General anti-spoofing CPU demonstration |
| ArabicSpeech/ArA-DF-Baseline | `31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37` | Provisional, permitted inputs and uses only |

Each detector observes at most the first 4.0375 seconds. Raw logits determine a class by ordering. They do not measure the probability of synthesis or authenticate a speaker. The earlier ArA-DF run separated three FLEURS and three synthetic ASLC clips. Recording source and class were confounded. [Voice v2 screening](phase-4.md#voice-v2-diagnostic-closeout) remains a separate blocked research track with zero admissions.

## Verified hosted product evidence

On 13 December the application reverified the original `sada-batch-v1` files already present under ignored `apps/api/data/`. All three original result hashes, envelope fields, inputs and model revisions matched. The [adapter](../kaggle/product_batch.py) and [pinned configuration](../apps/api/sada/audio/demo.py) identify the code and allowed files. No JSON was reconstructed or edited.

- Source ZIP SHA-256 `466510f80e066e1c026ff1195a9d24224746035c42b92580c49d0f03c0eafa12`.
- Audio `phase-2a/samples/human-0.wav`, 522,298 bytes, SHA-256 `40d979a6239fc08951f387c671fb5fc46fffdc5df823ed1dbdb809bc75e26620`. Google FLEURS `ar_eg/test`, recording `10019390257075855641.wav`, CC BY 4.0. [Attribution, revision and local processing](phase-2a.md). Public read speech, 8.16 seconds, no fraud annotation.
- Whisper text encoded as UTF-8, 175 bytes, SHA-256 `366f84fddd72fc11c5aaaacd36b312c0b6d03444c80db045e54e0dda1e697f81`. Exact byte match to the downloaded `sada-demo-transcript.txt` and both CAMeLBERT input hashes. No normalization is performed for this comparison.

| Original artifact | Result SHA-256 | Saved processing seconds |
| --- | --- | ---: |
| `sada-small-<audio hash>.json` | `0b9c07c352a0212758875ae3f290a2a543426f8539bdc48e874222adb438546f` | 0.9222931790000075 |
| `sada-aradf-<audio hash>.json` | `81e046cd40534f1ab82908aa222e9b637ada484a7d1ba8d23ea2eb0950079276` | 1.2059934729999213 |
| `sada-camel-<text hash>.json` | `ceef2f0ac7c692586e748529885f4d7492e0f44011ae8209be41a2916610c8f6` | 8.148258718000022 |

Small produced Arabic text. ArA-DF returned `bonafide` with logits `2.133864164352417` for bona fide and `-2.2596426010131836` for spoof. The live baseline returned `scam` on this transcript with score `0.5829289796679399`. CAMeLBERT returned `not_scam` because `0.9593603014945984` is below its threshold. This is an observed disagreement on a single sample without a fraud reference label. Neither classifier can be declared the winner.

The adapter uses per-clip inference time for Small and ArA-DF. CAMeLBERT includes checkpoint verification and loading. Saved durations do not measure local request times or typical throughput.

## Private export verification boundary

The private notebook reference supplied by the owner is retained separately in ignored operator notes. The legacy evidence ZIP, SHA-256 `56d3048739175724f6b7997fc195519659861dda6763d3a8095c6c8d4b9694dc`, contains a receipt for `sada-legacy-aslc/legacy_export/563fc459e76612331c14ec60f1b1282df99881b418024c3a18cb11214e9561b5/model/`. All six hashes in the pinned loader agree with that receipt. The five included non-weight files were rehashed successfully. The batch result identifies the same weight digest. The private saved version number and continued availability of the remote model directory could not be verified from the available files or unauthenticated access. Leave the checkpoint private.

To confirm storage without downloading weights locally, select the saved version in the owner's Kaggle account, record its version number and attach its output to a private session. Run this read-only check in a temporary cell with `root` set to that mounted output. The check needs neither GPU nor Internet. Retain the version and printed directory privately.

```python
from pathlib import Path
from hashlib import sha256
import json
root = Path("/kaggle/input/<selected-private-notebook-output>").resolve(strict=True)
assert root.is_relative_to(Path("/kaggle/input")) and root != Path("/kaggle/input")
key = "563fc459e76612331c14ec60f1b1282df99881b418024c3a18cb11214e9561b5"
folder, = root.glob(f"**/legacy_export/{key}/model")
raw = (folder.parent / "receipt.json").read_bytes()
assert sha256(raw).hexdigest() == "7f92b8a5371b58d92bea907d3c4709a3e9b76d52bc55bed82628e2f12614b82a"
files = json.loads(raw)["files"]
names = {n for n in files if n.startswith("model/")}
assert len(names) == 6 and names == {"model/" + f.name for f in folder.iterdir()}
for name in sorted(names):
    digest = sha256()
    with (folder.parent / name).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    assert digest.hexdigest() == files[name], name
print("Verified six files", folder)
```
