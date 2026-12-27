# Phase 8 research and download decisions

**14 December 2026 · Preview verified, candidate runs pending.** No new weights or datasets were acquired. Bytes below are the selected files at pinned Hub revisions, excluding packages, caches and conversion outputs. The exact allowlists and weight hashes are in [phase8_models.json](../kaggle/phase8_models.json). Repository licenses describe the released artifacts. Underlying recording permissions, independence and evaluation scope require their own review.

## Approval order

| Priority | Artifact and provenance | Bytes | Decision |
|---|---|---:|---|
| Already installed | [Systran Small](https://huggingface.co/Systran/faster-whisper-small/tree/536b0662742c02347bc0e980a01041f333bce120), MIT | 486,212,372 | Reference model. A new Kaggle download still needs approval. Compare on the same GPU, data, decoding and conditions as each challenger. |
| 1 | [MAdel121 Egyptian Whisper Small](https://huggingface.co/MAdel121/whisper-small-egyptian-arabic/tree/1388a7fd51d8f8ca7dccb58a927ce357a3fddd83), MIT | 969,020,317 | First Kaggle conversion and paired trial. Whisper architecture with 80 mel bands and 51,865 vocabulary entries. Convert Transformers weights to CTranslate2 FP16, materialize the tokenizer, check Arabic output before considering a separate local transfer. Similar architecture to the installed Small makes the 4 GiB GPU plausible. Actual converted size, quality and memory still unknown. |
| 2 | [H2O faster-whisper large-v3-turbo](https://huggingface.co/h2oai/faster-whisper-large-v3-turbo/tree/0d50161d23807098c6b7ed53bbb70c7ce02702b9), MIT | 1,621,665,983 | Already CTranslate2. Prefer Kaggle T4 FP16. Verify tokenizer and 128-band frontend. Assess after Small. |
| 3 | [Qwen2.5-1.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9), Apache 2.0 | 1,117,320,736 | Optional Q4_K_M assistant comparison. Estimate 1.5–2.5 GiB process RAM at short context, CPU llama.cpp. Test before considering replacement of the 491,400,032-byte 0.5B. A larger model cannot fix ASR or evidence routing and may slow replies. |
| 4 | [QwenCleo-ASR](https://huggingface.co/mohammedaly22/QwenCleo-ASR/tree/50f6b901a3b882bdf28e71efd91f9f561510fc6f), Apache 2.0 | 4,092,092,269 | Native Qwen3-ASR via `qwen-asr`. Prefer a BF16-capable Kaggle GPU if available. FP16 compatibility on T4 needs testing. Podcast training makes content overlap a concern. |
| 5 | [Cohere Transcribe Arabic, July 2026](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026/tree/b4ed00974b7adaf3089eb34eaecb9c7f955b49e7), Apache 2.0, gated | 4,134,280,796 | Require accepted access terms and a private read token supplied through Kaggle Secrets. Native Transformers 5.4+ according to the [publisher](https://huggingface.co/blog/CohereLabs/cohere-transcribe-arabic-07-2026-release). Verify language handling and code switching. Neither 4 GB package leaves credible activation headroom on the laptop. |
| Separate detector experiment | [ArabicSpeech ArA-DF](https://huggingface.co/ArabicSpeech/ArA-DF-Baseline/tree/31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37), Apache 2.0 | 7,600,267,371 | Kaggle only after matched, authorized inputs and permission to download. Preserve the original Phase 2B worker and thresholds procedure. |

For voice-assistant comparison, keep the same ASR transcripts, grammar, memory length, CPU threads and deterministic evidence. Blind two Egyptian speakers to randomized paired replies across follow-ups, topic changes, missing evidence, warnings, sensitive requests and misunderstood ASR. Score relevance, dialect, repetition, factual support, first token, full reply, speech start and RSS. Reject any unsupported verdict or request for secrets. Report ties and disagreement. No paired comparison yet. Grammar constraints limit the gains possible solely from changing weights.

## Dataset hold

[Casablanca Egypt](https://huggingface.co/datasets/UBC-NLP/Casablanca/tree/8951b1b88e28c1107142ced57967b8d16350951d/Egypt) has 846 validation and 846 test segments. Four Parquet shards total 1,157,255,309 bytes. Even the smallest validation shard is 284,718,756 bytes. [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/) limits use to noncommercial purposes and restricts sharing adaptations. Resolve competition, private cloud processing and derived-audio rights before acquisition. Audio, segment ID, transcript, gender and duration do not establish independent speaker IDs. Obtain the upstream recording map, speaker and episode groups and source permissions. Compare against known public training material including the [Egyptian adaptation data](https://huggingface.co/datasets/MAdel121/arabic-egy-cleaned/tree/e7d410a193e90eabfab6e839589cfa2b209df315), whose source labels and licensing are incomplete. Account for possible reuse of broadcast and podcast material. No evidence of guaranteed exclusion from broad pretraining. Keep Casablanca on hold as a possible standalone descriptive benchmark. Do not use it as independently verified Egyptian telephone fraud data.

## Reproducible ASR comparison

Use the [private intake kit](phase-8-kit/README.md). The local evaluation grant never automatically grants permission for Kaggle. Prefer new unpublished, authorized Egyptian excerpts recorded after all pinned checkpoints. Check possible overlap by speaker, recording, script, source and author. A signed exclusion record requires positive evidence for all five revisions. If this cannot be established, stop.

1. Produce a private `manifest.json` array of 1–48 independent test excerpts. Required fields are `recording`, `family`, `speakers` (pseudonym array), `reviewers` (at least two distinct independent pseudonyms), `split` = `test`, `origin` in `natural_call`, `defensive_simulation`, `synthetic`, `read`, `channel` in `native` or `telephone`, `reference`, `critical` (array of exact phrases present in the reference, possibly empty), `wav` (relative path), `sha256` (audio bytes), `rights`, `review` and `overlap`. One excerpt per recording, family and speaker. Mono 16 kHz WAV, 0.5 to 15 s. Do not put credentials or personal identifiers in any field. Freeze the file before running any models. Retain the full original channel and recording ledger offline.
2. Each of the last three fields is the SHA-256 of an authorized, redacted receipt at `receipts/<digest>.json` relative to the manifest. Each requires `kind` matching the field, `recording_sha256` and a real `approved` decision. Rights must explicitly grant `private_kaggle_evaluation` and `allow_noise_and_phone`. Review must bind `reviewers` and `text_sha256` of the exact reference in UTF-8. Overlap must attest `excluded_training_overlap` and list `revisions`. Keep original consent records offline. Never post unapproved recordings. Get the frozen manifest hash via a separate trusted channel.
3. Upload the **code-only** `kaggle/dist/sada-phase8-source.zip` privately. ZIP SHA-256 `37d83604613ac21c48658bb5038ecef21fd0bf370edcdb2f0be6a53561d92704`. Kaggle may extract it. In an existing private Kaggle session use the exact extracted directory, independent of other attached outputs. Verify before executing. No new project notebook is needed.

```python
from pathlib import Path
from hashlib import sha256
import sys, subprocess
src = Path(input("Exact extracted code directory under /kaggle/input: ")).resolve()
assert src.is_relative_to(Path("/kaggle/input"))
pins = {
    "phase8_asr.py": "787e494f53d7c6fcd0b836a572ac383ff8e49e698ba77c75d4b215d5df6197a4",
    "phase8_models.json": "7f23e232fa24c39c608abbdf5eb21da2a1f72acb1f679996e2ac8659e874520a",
    "signal_checks.py": "39cdb7edd7355a38f8e5b160c9a5defa107bf3c8962dc4260e735445b8adab4c",
}
assert {p.name for p in src.iterdir()} == set(pins)
for name, pin in pins.items():
    assert not (src/name).is_symlink() and sha256((src/name).read_bytes()).hexdigest() == pin
cmd = [sys.executable, str(src/"phase8_asr.py")]
subprocess.run(cmd, check=True)  # offline preview
```

4. Use one fresh GPU session per approved revision, with Python 3.11+ and the image's CUDA PyTorch. Use an isolated environment per runtime. Common packages are `huggingface_hub`, `numpy`, `soundfile`, `scipy` and `psutil`. For the first three Whisper candidates use the installed local reference versions `ctranslate2==4.6.0` and `faster-whisper==1.2.1` with CUDA 12 and cuDNN 9, plus Transformers 4.x and safetensors for conversion. [CTranslate2 conversion](https://opennmt.net/CTranslate2/guides/transformers.html) and [faster-whisper GPU requirements](https://github.com/SYSTRAN/faster-whisper#gpu). Use a separate `qwen-asr` environment for Cleo. For Cohere use Transformers 5.4+, librosa, sentencepiece, protobuf and accelerate. Check package resolution and download sizes before installation. No additional packages or hosted GPU integrations were tested here. Use Kaggle's free allocation only. The script requires 6,000 MiB free GPU memory for Whisper or 11,000 for Cleo/Cohere and disk above twice the selected bytes plus 1 GiB. These are conservative preflight limits, not measured peaks.
5. Only after approval for that exact download, enable Internet for retrieval and run the following in the verified session. The script refuses local inference, unreviewed receipts, invalid digests, duplicates, missing conditions and overwritten results. Preserve the private outputs before ending each session.

```python
model = input("Approved key (small, egypt, turbo, cleo or cohere): ")
revision = input("Approved pinned model revision: ")
manifest = input("Exact approved /kaggle/input manifest path: ")
digest = input("Independent manifest SHA-256: ")
subprocess.run(cmd + ["--model", model, "--approve-revision", revision,
                      "--manifest", manifest, "--sha256", digest], check=True)
```

6. Collect `/kaggle/working/sada-results/<digest>/<key>.json`. Require identical manifest, recording and transformed input hashes across models and identical hardware. Report pooled word and character errors divided by reference lengths, exact phrase hits over annotated phrases, warm decode time, peak process RSS and sampled whole-device VRAM. Report native and telephone sources separately within each origin. Noise is seeded 12 dB white noise. Phone simulation is 300–3,400 Hz bandpass, 8 kHz and 8-bit mu-law round-trip. These conditions are paired derivatives. They add no independent speakers. Freeze candidate selection in validation before one final test pass. The comparison script accepts frozen test excerpts only. No training or threshold search occurs.

## Voice authenticity

Retain abstention in Live Protection. The [publisher](https://huggingface.co/ArabicSpeech/ArA-DF-Baseline) reports 14.54% and 27.11% EER on its two challenge test tracks for XLS-R 300M plus AASIST. These figures do not estimate Egyptian call performance. The six-clip Phase 2A check was a feasibility test. The ArA-DF competition data have [separate usage restrictions](phase-2b-acquisition.md). Do not acquire or upload them under the model license.

Use [Phase 2B](phase-2b.md) with its trusted code and classifier, `MODE="check_inputs"`, then `validation`, freeze the validation threshold digest and run `test` once. Require independent speakers, source recordings, script families and synthesis systems, matched content across labels and balanced codec, device, noise and telephone conditions. Keep every transformation in its parent split. Audit generator **families**, since voice IDs alone are insufficient. Include held-out codec and generator strata, retain abstention denominators and report EER, ROC-AUC, F1, confusion matrices and false alarms by subgroup. Do not compare models on unmatched windows.

[NAUSS-Spoof50](https://huggingface.co/datasets/Mostafa-Moallim/nauss-spoof50/tree/1bc0048ee8ccabc9df33c36733dbc6d3a616c4b5) advertises speaker-disjoint Arabic data, CC BY-NC 4.0 and audio by request. Confirm generator separation, participant grants, channel derivatives, access size and cloud rights first. [MelodyMachine V2](https://huggingface.co/MelodyMachine/Deepfake-audio-detection-V2/tree/de3cde5a29c449bb5268814e421b46bf6ebdcd72) lists Apache 2.0 and a 378,302,360-byte weight file. No sufficient evidence of an independent Egyptian evaluation or source controls. Defer it. Custom XLS-R training remains blocked.
