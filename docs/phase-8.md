# SADA Shield X · Egyptian intelligence and voice modes

14 December 2026. **Use the local demo for supervised testing.** Egyptian telephone accuracy, reliability of voice identity, and consistent sub-second response remain unverified. See [measurements](evidence/phase-8.json), [architecture](architecture.md#live-microphone-workspace), [candidate decisions and Kaggle instructions](phase-8-kaggle.md) and [independent review kit](phase-8-kit/README.md).

## Physical microphone walkthrough

On the previously provisioned Windows machine, start from the repository root. This reuses installed files. For a first launch with no active demo, `Start-Demo.ps1` accepts the same rebuild option.

```powershell
# Start in the SADA Shield repository root
$env:SADA_LIVE_WHISPER='small'
$env:SADA_LIVE_ASR_DEVICE='auto'
$env:SADA_LIVE_CAMEL='1'
$env:SADA_LIVE_QWEN='1'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Restart-Demo.ps1 -Rebuild
```

1. Open [Live](http://127.0.0.1:3000/live) directly in Chrome or Edge. Use the English or Arabic switch. The mode controls, primary outcomes and guidance are localized. Some technical diagnostics, generated model labels and the surrounding application remain in English. Both existing themes are supported.
2. Use headphones. Unmute the laptop and Windows input endpoint, confirm the selected device's Windows input level moves, allow microphone access for the exact origin and select the intended device. Choose **Test microphone**. Speak for several seconds, check the meter and listen to the local playback. Resolve flat or distorted playback first using [microphone diagnostics](microphone.md). Do not use anyone else's voice without permission.
3. Expand **Models & advanced diagnostics**. Automatic warm-up covers Whisper, AASIST-L and enabled CAMeLBERT by default, respecting an earlier opt-out. Wait for **Warm** and verify the device. Qwen loads on its first question. If GPU startup fails, use `$env:SADA_LIVE_ASR_DEVICE='cpu'` and restart. Cold initialization can take tens of seconds.
4. Start **Live Protection**. First say «عايز أعرف مواعيد الفرع». Pause for at least one second. Then say «خلي بالك، ما تشاركش رمز التحقق». Try a separate explicitly fictional simulated request using a placeholder only. Never say a real code or account detail. Speak continuously for at least 10 seconds to exercise rolling boundaries. Watch for tentative words, corrections, final segments, context cues, score disagreement and voice abstentions. Record the **First text** value and the first meaningful word separately. Misrecognition can prevent or trigger a warning.
5. If testing spoken alerts, enable the checkbox. A recognized suspicious request can pause listening and play local Arabic advice. Resume manually when playback ends. Stop drains pending work. Inspect the summary, timing and optional PDF locally. The PDF contains transcript material. Keep it private.
6. Choose **Talk to SADA** and **Start conversation**. Say «أعمل إيه لو حد طلب مني كود؟», pause, listen and follow up with «طب ليه؟». Use **Interrupt** during the reply and check that listening restarts. Test **Mute**, **Stop conversation** and **Clear conversation**. The mic is released during transcription, generation and speech synthesis. Interrupt is an explicit button, since the assistant cannot listen for a spoken interruption with the mic off. Hiding the tab stops this mode. Speech requires an installed local Arabic voice, otherwise replies remain textual.
7. Repeat five times with the same non-private phrase in a quiet room. Record browser version, model/device, cold versus warm, selected audio processing options, first text time, missing words, duplicate boundaries and spoken response delays. For an acoustic-to-screen reference film your own display with your own authorized voice locally and count frames from audible onset to visible words. Keep the video local. **Input settings & diagnostics → Download diagnostics** excludes speech and credentials. Review before sharing. Record any incorrect output in a redacted note. Include the phase and measured times with that file.

## What changed

- The existing worklet supplies native mono blocks, resampled to 16 kHz. The new speech path uses an adaptive energy gate and up to 300 ms pre-roll. Preview opportunities start after 650 ms buffered, again after about 400 ms more, then about every 900 ms. At least 250 ms active audio is required for preview. Transport uses authorized HTTP WAV requests. The server verifies Silero VAD and requires at least 250 ms of new speech. Quiet speech may still be missed.
- After roughly 650 ms of quiet, a pause, stop or an 8-second segment limit, Whisper finalizes a segment. A forced rolling split retains up to 600 ms. Word midpoints in Whisper timestamps discard already-covered time, preserving genuine repeated words. Alignment is estimated. A preview can disappear or change. Only committed segments enter the conversation and PDF. No transcript smoothing or score fusion.
- One replaceable preview, ordered finals, ordered text scoring and separate detector deliveries prevent stale preview commits. Backpressure requests a pause at four outstanding speech or text operations or five voice deliveries. An authorized session retains the existing 75-window ceiling, about five minutes continuously, and ten-minute idle expiration. Stop drains all lanes. Short tails can yield captions even when voice must abstain.
- Voice receives entire disjoint 64,600-sample windows. No padding or inferred speech identity. Fewer than two scored windows means insufficient evidence. Even consistent outputs have no whole-call verdict. The legacy combined API remains available. New endpoints are documented in [OpenAPI](../packages/contracts/openapi.json).
- Final text alone drives TF-IDF and optional CAMeLBERT. `eg-context-2` uses bounded Arabic clause rules, matched phrases, negation, attributed speech, warning and service cues. It can join adjacent incomplete clauses. A sensitive mention can be a warning or quote. Direct requests and pressured money requests can independently trigger advice. Evidence timestamps refer to the captured segment. A cue is a rule match, never proof of deception. Detection is limited by vocabulary, phrasing, boundaries and ASR omissions.
- The hands-free mode releases its microphone at an endpoint, shows the recognized question, gives deterministic evidence-based guidance and streams a constrained Egyptian Arabic follow-up from local Qwen2.5-0.5B Q4_K_M. Last three turns inform generation. Output is restricted to vetted clauses. Local TTS starts reading the grounded guidance as soon as ASR returns. Qwen can stream during playback. A second utterance reads the validated follow-up. Listening rearms after both stages and a 450 ms delay. The eight-second cap favors short questions. No open-ended conversational model or fabricated evidence.

## Measured results

All browser measurements use Chrome with virtual input. No human call recording or physical device was used for these tests. The operator has separately reported that Windows microphone input is working. Hardware includes the existing RTX 3050 4 GiB. Whisper Small used CUDA FP16 and beam 1. Voice, optional text and assistant workers used CPU.

### Display and interaction

The UI times the first active browser block of a recognized segment to the first text commit plus two animation frames. This includes buffering, inference, transport and a browser paint opportunity. It excludes unknown OS capture latency, physical display scan-out and acoustic path. A partial can be wrong.

| Diagnostic | Observed |
|---|---|
| First full live run, original preview schedule | 1,952 ms |
| Full live run after shorter second preview interval | 1,469 ms |
| Five warm virtual microphone trials at 1360 and 390 px, same FLEURS clip | 1,280–1,389 ms, median 1,324 ms |
| Five additional trials, same energy clock | 1,198–1,427 ms, median 1,306 ms |
| First worklet packet to preview, second series | 1,508–1,737 ms, median 1,615 ms |
| First loud sample to preview, second series | 879–1,109 ms, median 987 ms |

The final clock is a sensitivity check. It uses the first native PCM sample of absolute amplitude at least 0.02. The file has roughly 0.6 seconds of quiet lead-in. This clock starts later than the app's energy gate. Three of five trials were below one second by that definition. Zero of ten were below one second by the app clock. **Sub-second responsiveness is still an open target.** These are repetitions on one recording, with differing load. The before/after single runs do not establish a causal speedup.

A separate 15.47-second virtual session exercised pause, resume, stop, five detector windows, streaming, session PDF and two local Qwen replies. Qwen first token took 0.573 and 0.665 s. Completion took 2.470 and 3.294 s. Last sampled RSS was about 510 MiB. Before overlapping guidance with generation, a hands-free synthetic question took 0.481 s in ASR and 3.226 s from automatic endpoint to completed reply. Timing excludes the end-of-speech pause and TTS startup. The first reply began with no active microphone. Interrupt canceled speech intentionally. In a separate uninterrupted manual-assistant check the local Microsoft Hoda voice reported start and completion. Browser events cannot confirm audible speaker quality.

**Hands-free optimization.** A paired browser smoke test replayed the same authorized synthetic question on two automatic turns. With serialized generation, speech began 4,039 ms and 3,089 ms after question submission. With grounded guidance playing during Qwen generation, the local voice started after **933 ms and 655 ms**. Complete first-turn text took 3,592 ms in the revised run. These clocks begin after endpoint detection and exclude the preceding pause. They measure browser speech start events and do not establish physical latency or generative time to first token. Both first-turn utterances completed before listening resumed. The second request contained one previous turn. Intentional interruption produced a cancellation event. All three input tracks ended. No microphone track was live at any synthesis event. This is a timing and routing check on a repeated synthetic question, with no independent assessment of conversational quality.

### Arabic ASR

Three [FLEURS](https://huggingface.co/datasets/google/fleurs) public human read clips from [Phase 2A](phase-2a.md), plus one separate local synthetic ar-EG Hoda question. Each source was decoded in three paired conditions. Timings are warm whole-file Whisper calls, separate from the streaming UI. Normalization uses NFKC, case folding, punctuation boundaries and removal of tatweel and combining marks. CER excludes spaces. No generalization to conversational Egyptian speech.

| FLEURS condition | Word errors | CER | Mean GPU decode |
|---|---:|---:|---:|
| Original | 20/69 (28.99%) | 27/330 (8.18%) | 0.600 s |
| Seeded white noise, 12 dB | 27/69 (39.13%) | 44/330 (13.33%) | 0.633 s |
| Simulated telephone | 22/69 (31.88%) | 32/330 (9.70%) | 0.622 s |

The synthetic question had 1/6, 4/6 and 2/6 word errors respectively. The phrase «رمز التحقق» survived the original and telephone versions and was lost under noise. The actual hands-free transcript also contained recognition errors. One voice and one question cannot quantify Egyptian quality. The final diagnostic sampled 1,067.45 MiB peak worker RSS and 1,569 MiB peak whole-device VRAM across 74 readings. An earlier run reached 1,065.7 MiB RSS and 849 MiB device usage. Device-wide usage depends on other loaded workers and sampling. A separate offline CPU INT8 Small check on the synthetic question produced nonempty Arabic, taking 2.607 s for one warm recognition and peaking at 905 MiB RSS.

### Classifier disagreement and authenticity

The original physical call was unavailable. On a separate fictional development case (`probe-11`), TF-IDF flagged a scam and CAMeLBERT scored 0.9993892908096313, below its frozen 0.9995236396789551 cutoff. The request rule separately matched a sensitive request. A high raw score can remain below this benchmark cutoff. The simulated training task includes broader fraud language and does not guarantee command, quotation or warning comprehension. The original input and scores would be needed to attribute a specific physical failure. No threshold changes.

The [Phase 7](phase-7.md) archived measurements were replayed from hash-verified reports and matched text. Labels on [VISHGUARD](https://zenodo.org/records/20429763) are publisher labels for synthetic scripts. Development probes are authored expectations. Two ambiguous probes were excluded from binary comparisons.

| Dataset | TF-IDF FPR / FNR | CAMeLBERT FPR / FNR | Disagreements |
|---|---|---|---:|
| 24 VISHGUARD scripts | 2/12 (16.7%) / 0/12 | 1/12 (8.3%) / 1/12 (8.3%) | 4/24 |
| 16 resolved development probes | 4/10 (40%) / 0/6 | 2/10 (20%) / 3/6 (50%) | 5/16 |

The first rule set alerted on zero of twelve publisher positives. After expanding Arabic request forms it alerted on 1/12 and on 0/12 publisher negatives. It alerted on 6/6 expected development requests with 0/10 negative alerts. These sets informed rule development. They cannot measure independent accuracy. The narrow alert has poor coverage. Silence from any detector never establishes safety.

AASIST-L misclassified all three complete known-human windows in the browser session as spoof. Two short windows abstained. This is a failure on one recording, with correlated windows. Prior RawNetLite diagnostics missed most synthetic speech. Keep both outside any definitive identity decision. The [research guide](phase-8-kaggle.md) covers the gated ArA-DF evaluation and download costs.

## Verification commands and outcome

On the provisioned machine, use the existing [Phase 7 environments](phase-7.md). The project CI tests require no private data. The paired measurements and browser scripts require the pre-existing test inputs, trained artifacts, local Arabic voice, Chrome and isolated Playwright installation. `phase8_context` verifies the exact archived private Phase 7 reports. `phase8_asr` requires the approved Small snapshot and CUDA libraries and checks the known input hashes. No auto-download.

```powershell
Push-Location apps/api
$py = '..\..\.venv\Scripts\python.exe'
$worker = '.\data\phase-2a\venv\Scripts\python.exe'
& $py -m unittest discover -s tests -q
& $py -m scripts.export_openapi --check
& $worker -m unittest experiments.audio.test_audio -q
& $py -m scripts.phase8_context
& $worker -m scripts.phase8_asr
Pop-Location
.\.venv\Scripts\python -m unittest discover -s kaggle -q
py -3.11 -m unittest discover -s kaggle -p test_review_streamlit.py -q
.\.venv\Scripts\python kaggle/phase8_asr.py
npm.cmd run contracts:check
npm.cmd run typecheck
npm.cmd test
# The demo launcher above builds the production app. In a separate terminal
$env:SADA_REQUIRE_PHASE7='1'
$env:SADA_REQUIRE_SMALL='1'
$env:SADA_TALK_TWO_TURNS='1'
$env:SADA_DEMO_MP3='kaggle/dist/browser-test/sample.mp3'
node scripts/check-microphone.cjs
node scripts/check-live.cjs
node scripts/check-latency.cjs
node scripts/check-talk.cjs
node scripts/check-assistant.cjs
node scripts/check-advanced.cjs
node scripts/check-demo.cjs
```

68 API tests, 6 audio tests, 43 frontend tests and 132 Kaggle tests passed (249 unique tests). Five Streamlit tests skipped in the minimal environment and passed under the separate interpreter. The test client warned about its deprecated httpx dependency. Both contract checks, TypeScript and the production build passed. The initial contract check detected a stale schema default and passed after regenerating both contract files. Browser checks included public speech and silence, local playback, pause and resume, mic denial, desktop and mobile, Arabic controls, interrupted and completed TTS, WAV and MP3, edited transcripts, refusal of modified saved inputs, 42 light and 42 dark route size checks, history and PDF parse checks through four pages. The 3.48 s public short tail produced six words. The 5.4 s zero signal produced none. Screenshots remain under ignored `kaggle/dist/browser-test/phase8-*.png`. No physical or real-call verification was performed by this run.
