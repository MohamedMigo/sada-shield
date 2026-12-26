# Voice v2 acquisition closeout and control packet

**Historical acquisition report.** Screening is now complete. See the [screening closeout](voice-screening.md) for the updated bundle, paired exclusions and training decision.

| Candidate partition | Recorded | Stock synthesis | Admitted |
| --- | ---: | ---: | ---: |
| Training, hosted ArVoice | 64 | 64 | 0 |
| Validation controls, Lingua Libre and eSpeak NG | 16 | 16 | 0 |
| Test controls, Lingua Libre and MBROLA AR1 | 16 | 16 | 0 |
| Total | 96 | 96 | 0 |

## Original acquisition

The [verified summary](evidence/arvoice-hosted.json) records 1,669 inspected rows, 375 three-way matches and 64 scripts paired with 32 Google Standard-A and 32 WaveNet-B tracks. [ArVoice](https://huggingface.co/datasets/MBZUAI/ArVoice/tree/98ade23b24851329f0a528dac4edc0f453f71121) revision `98ade23b24851329f0a528dac4edc0f453f71121` supplied all 128 records.

The operator reported a temporary `pathlib.Path` injection into `training.arvoice` in the hosted session. The ZIP hash identifies the original source before that runtime adjustment. The module now imports Path directly. The download regression tests exercise a fresh temporary file, reuse, premature EOF, excess bytes, checksum failure and cleanup.

- Original source SHA-256 `88f397cfd60ba09f699dd978da13a7612eb56f71621881eb6829a1dac552e5f4`. Its ZIP and TXT are preserved under `kaggle/dist/source-archive/<source-sha256>/`.
- Evidence ZIP SHA-256 `c221dfcfe1ae24baeaf575deb1524706a210610a7960217a916c4ea76d14abbb`. The byte-exact private copy, including the original receipt, is under `kaggle/dist/voice-v2/evidence/<archive-sha256>/`.
- Receipt SHA-256 `4cd9ebc7aad1decb7d579f9660d127ed951b1ac0db60f3629d275fe08011bde1`. The verifier reconstructed the stable stage key, validated all three metadata payloads, checked the selected row fingerprint and matched each of the 128 audio path/hash pairs. The evidence ZIP contains no audio. Independent waveform verification of those 128 recordings must run on the saved Kaggle output. No permissions were inferred from the blank grants template.

## Expansion and rights

The [control audit](evidence/voice-controls.json) covers actual files. I checked 32 public WAV files against the Commons byte lengths and SHA-1 values and recorded SHA-256 digests. The source recordings total 4,490,624 bytes. There are four speaker credits, each with eight recordings. Three are tagged Egyptian Arabic and one Arabic. Speaker credits are publisher metadata, without biometric verification. Some pages lack stable Lingua Libre speaker IDs. Each credit is assigned to one partition only.

- The source file descriptions include the [first Egyptian speaker](https://commons.wikimedia.org/w/index.php?oldid=1068427967), [second Egyptian speaker](https://commons.wikimedia.org/w/index.php?oldid=1129110661), [third Egyptian speaker](https://commons.wikimedia.org/w/index.php?oldid=1176200448) and [Arabic speaker](https://commons.wikimedia.org/w/index.php?oldid=1267736273). Sixteen recordings carry [CC0](https://creativecommons.org/publicdomain/zero/1.0/) and sixteen carry [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain the file-level credits, revision links, change descriptions and license notices in `attribution.json`. These terms allow copyright reuse subject to their conditions. Verify applicable privacy, speaker and hosted-processing permissions separately. No consent documents or authorizations were created.
- I excluded all 483 Arabic and three Egyptian Arabic entries found in the [Tatoeba audio export](https://tatoeba.org/en/downloads) because the individual audio-license field was empty. Text rights alone do not establish recording rights.
- Sixteen validation clips were synthesized with [eSpeak NG](https://github.com/espeak-ng/espeak-ng) 1.52.0 Arabic, using the stock formant voice in [espeakng-loader 0.2.4](https://pypi.org/project/espeakng-loader/0.2.4/). Sixteen test clips used the official [MBROLA engine](https://github.com/numediart/MBROLA/tree/274dead162f2826dc38c208fba92efeddb724c33) with the [AR1 diphone database](https://github.com/numediart/MBROLA-voices/tree/fe05a0ccef6a941207fd6aaad0b31294a1f93a51/data/ar1) and manually specified phonemes. The [AR1 terms](https://github.com/numediart/MBROLA-voices/blob/fe05a0ccef6a941207fd6aaad0b31294a1f93a51/data/ar1/license.txt) authorize synthesis with MBROLA and restrict database distribution and sale. The packet contains no database or executable. Preserve the notice. Check output use and hosted processing before uploading or evaluating. The tools' software licenses alone do not confer every right to the output.
- The synthesizers received written prompts or phones only. No audio was used to copy a voice. The synthetic labels record the actual generation process. The recorded label is derived from the publisher's speaker and recording metadata and remains subject to review. Raw recordings stay in ignored storage. Controls were converted to 16 kHz mono PCM16. The cached local research build is described by `kaggle/voice_controls.py`; it uses the ignored frozen metadata and verified local tools. Use the existing verified packet to reproduce these exact controls.

## What the checks establish

The combined candidate manifests have 96 distinct normalized scripts and 192 unique recording SHA-256 values. No normalized transcript matched the 996-row local exclusion registry. Speaker credits, generator names, parent recordings, families, semantic groups and normalized scripts do not cross partitions. This does not rule out aliases or hidden upstream overlap.

All 64 controls passed decode, finite-signal and duplicate checks. **Sixteen short clips need attention**. One validation synthesis, three test recordings and twelve test syntheses are under one second. None crossed the clipping or silence warning thresholds. Only the control packet has had waveform screening locally.

The automatic screen checks duration, sample rate, channels, file integrity, silence, clipping, resampled PCM and repeated four-second model inputs. Invalid audio and duplicates block release. Warning thresholds are under 1 or over 20 seconds, rates below 16 kHz, at least 0.1% near-full-scale samples or at least 50% quiet 20 ms frames below −45 dBFS. Duration outside 0.2–60 seconds and constant or silent input fail validation. These engineering checks do not determine authenticity.

**Scientific limitation.** The test syntheses are disproportionately short. Repeated padding, source acoustics, dialect, generator type and speaker count can dominate an experiment. Use the fixed short controls as a diagnostic. Do not tune preprocessing or thresholds on their test outcomes. Obtain longer, independently sourced conversational pairs with matched channel and duration distributions and multiple human training speakers for a defensible broader comparison. Do not treat these controls as evidence of robustness to unfamiliar neural voices.

## Kaggle execution

These are the original acquisition-to-screen steps for the archived bundle. Use the [current hosted instructions](voice-screening.md#kaggle-execution) for a saved screen.

1. Use the existing `kaggle/SADA_Shield_Model_Training.ipynb` in a fresh private session. Attach `kaggle/dist/sada-training-source.b64.txt` uncompressed as the only source version. The decoded ZIP SHA-256 is `f19450ee36f780ad65269b3ebd98dbf981892a0bb0eb0d6776b93d8be24966ab`. No manual import injection is needed.
2. Attach the original saved **notebook output**. In the input browser copy the full directory path ending in `sada-training/acquire_audio/2f63a38fd1a4d20c229296e8764544c4043bdbfc04139af5261a880b7e51dcbb`. It must contain `audio/`, `receipt.json`, `selection.json`, `review.jsonl` and `grants.template.json`. The small evidence ZIP cannot substitute for this directory.
3. After verifying permitted hosted processing, attach `kaggle/dist/voice-v2/sada-voice-controls.zip` as a separate private input. Kaggle can extract this media ZIP. Point `CONTROL_INPUT` at the directory containing `controls/` and `review.jsonl`. For ArVoice alone leave it empty. Control ZIP SHA-256 is `e7b81662be588e0e82fe9fffc40ecdeb7c09fd3862da70f8b75091455564feec`.
4. Edit **cell 2** with the following settings, then run **cells 2 and 4**. The input paths are the ones copied above. Leave other settings at their defaults. This stage uses NumPy and SciPy in the notebook kernel. No GPU or model download is needed.

```python
MODE = "screen_audio"
TASK = "deepfake"
DATA = "<mounted acquisition directory>"
CONTROL_INPUT = "<mounted controls directory>"
ACQUIRE_ARVOICE = False
INSTALL_WORKER = False
OPEN_HELD_OUT_TEST = False
BUILD_REVIEW_PACKET = False
RELEASE_SHA256 = ""
PREVIOUS_ROOTS = []
```

5. The screen checks the saved files against the original receipt and verifies the control manifest before copying candidates into a new stage. Keep `sada-training/screen_audio/<key>/` private. Preserve the immutable inputs and receipt. If the saved WAVs are genuinely unavailable, use `MODE="acquire_audio"`, `ACQUIRE_ARVOICE=True`, empty data paths and Internet to retrieve the same three training shards (1,031,488,194 bytes). Save and mount the result. Disable acquisition again before screening. The new stage key is allowed only if all original payload hashes match.
6. Review `quality-summary.json` and `exceptions.jsonl` first. Exclude out-of-range pairs. Verify stock phonetics and original recording provenance, establish applicable permissions and make required per-row decisions on retained tracks. Do not infer a Google engine build from the dataset revision. Verified engine revision evidence or replacement recordings are still required. Only real reviewers may enter their distinct identities, decision and any quality note in `review.csv`. Do not edit the original `review.jsonl`. Working from a separate copy of the metadata, run `.\.venv\Scripts\python kaggle/voice_review.py <review-directory>` with `review.csv`, `review.jsonl` and `quality.jsonl` together. This produces `audio.jsonl` only for complete explicitly approved pairs. It does not authorize training.
7. Assemble a new private input using the approved media at the same relative paths, `audio.jsonl`, unchanged `review.jsonl`, reviewed `grants.json`, original `reserved.jsonl` and complete `additional_frozen.jsonl`. Do not upload private consent forms or private recordings. Set `DATA` to that release, clear `CONTROL_INPUT` and run `audit_audio`. Record the reviewed lock before `prepare_audio`. Follow the [T4 training sequence](voice-v2.md#frozen-training-run) only after admission. Run `extract_audio`, `train_deepfake`, inspect the validation threshold, enable held-out scoring for `evaluate`, optionally run `compare_aasist` and `compare_aradf` under their separate permissions, then disable testing for `export`. Never train on these control prompts.

## Verification

Run `.\.venv\Scripts\python kaggle/verify_voice_acquisition.py "$HOME/Downloads/sada-voice-acquisition-evidence.zip"` with the archived original code ZIP in place. Rebuild the current notebook transports with `.\.venv\Scripts\python kaggle/training_bundle.py bundle`.

154 distinct regressions passed locally. The project environment passed 108 Kaggle and research tests. Five optional Streamlit cases passed separately. API, isolated audio and frontend suites passed 23, six and 12 tests respectively. The nbformat 4.5 schema, offline preview, both legacy source transports and real ASLC preparation passed. No hosted combined screen, XLS-R training, independent evaluation or comparison was run.
