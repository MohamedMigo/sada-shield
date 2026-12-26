# Microphone troubleshooting on Windows

## Findings on 13 December 2026

Windows reported the Realtek Microphone Array as the default capture endpoint for console, multimedia and communications. Its volume was 100% and **mute was on**. System, current-user and desktop-app microphone access flags were Allow. These settings are independent of site permission. No physical audio stream was opened during diagnosis. The original browser tab, its chosen device and the cause of the reported three-second Stop could not be observed retrospectively.

A flat waveform after Stop previously reflected a UI reset. The page now retains the last waveform. A full voice-authenticity window requires 64,600 samples at 16 kHz. A final three-second window can be transcribed, with no voice decision. Silence never calls Finish. Digital silence bypasses inference, so an unopened model can correctly remain on disk. Idle workers can also expire. The app shows interruption, queue pause and session length limits separately.

## Test the laptop

1. Open **Settings → System → Sound → Input → Microphone Array**. Use the microphone key or the input mute button to unmute. Check the input meter in Windows. A high volume setting alone cannot override mute.
2. In **Settings → Privacy & security → Microphone**, check microphone access and desktop-app access. In the browser address bar, allow microphone access for the exact origin **http://127.0.0.1:3000**. Another host, including localhost, can have a separate permission.
3. Open [Live](http://127.0.0.1:3000/live) in an active Chrome or Edge tab and press Ctrl+Shift+R. Select **Check again** if the mute warning remains. The Windows warning describes the default endpoint. The selected browser microphone can be different.
4. Choose **Test microphone**. Grant permission, then choose **Microphone Array (Realtek(R) Audio)** in the input menu and repeat the test if device names were hidden. Speak a harmless phrase, for example **صباح الخير، أنا بجرب الميكروفون على اللابتوب النهارده**. Only record with permission. The test records up to six seconds in memory and plays the same mono 16 kHz PCM conversion as the live path. It does not post a WAV, create a session or run inference. Select Play. Check the meter and listen for your voice. **Discard test** clears playback. Changing devices, leaving the page or starting live capture also releases it.
5. If silent, check the mic key, Windows input, microphone privacy settings and input selector. If quiet, move closer and test **Browser noise suppression, echo cancellation and gain control** both off and on. Browser constraints are requests. Inspect the actual settings below the selector.
6. Choose **Warm up live models** and wait for each worker. The optional **Warm automatically when Live opens** preference is saved only in this browser and does not open the microphone. Check the Whisper device and any CPU fallback. If CUDA cannot initialize, set `$env:SADA_LIVE_ASR_DEVICE='cpu'` before restarting.
7. Select **Start microphone** and speak continuously for 8–12 seconds. Wait for two full windows, then select **Stop** once. Allow the last partial window and queue to finish. Check the transcript, session summary, last waveform and per-window notes.
8. Open **Input settings & diagnostics → Download diagnostics** before starting a new session. The file `sada-microphone-diagnostics.json` contains rates, levels, permission, mute status, window counts, activity, worker status and stop reason. It excludes device names and IDs, speech audio, transcript, scores, tokens and session IDs. Review the JSON before sharing. Send only that file and a note on whether playback was clear. Do not send the call, PDFs or a browser network export.

### Interpreting the evidence

| Observation | Action |
|---|---|
| Permission denied | Enable access for this origin and Windows desktop apps, then reload. |
| No packets | Bring the tab to the foreground, reconnect the device or reload. The app reports a five-second processing gap as an interruption. |
| Peak silent or received nonzero count zero | Check mute, device routing, system audio enhancements and the local playback test. No risk prediction is made from zero samples. |
| Nonzero PCM with low RMS and no speech | Check input level and processing settings. A small signal can fail voice detection. |
| Local playback works but received count remains zero | Confirm a live session was started, wait for a full frame or stop to flush, and check the API terminal. Local tests alone never send audio. |
| Speech reported without transcript | Check ASR availability and window notes. Repeated decoding output can be declined. |
| One short tail | Below 0.5 seconds all inference abstains. Otherwise ASR can run, while AASIST-L requires a complete 4.0375 seconds. |
| Queue pause or window limit | Five outstanding windows cause a pause. Resume after processing. A session ends at 75 windows, including flushed partial windows. |

### Transport and measurement

The microphone graph uses the selected input, the browser's native AudioContext, an AudioWorklet, approximately 50 ms packets and stateful band-limited resampling to 16 kHz. A muted output prevents live monitoring feedback. Zero-valued packets are distinct from missing packets. The API receives mono signed PCM16 little-endian WAV via ordered HTTP POST requests to `/api/v1/live/sessions/{key}/chunks?index=N`. There is no WebSocket transport. The server measures the received PCM and acknowledges sample counts. A repeated upload of the same bytes at the same index is idempotent. Only a matching response is accepted.

Silero VAD uses threshold 0.5, at least 250 ms of speech and a 500 ms silence interval. In a controlled three-second test of the licensed FLEURS human-1 recording, measured detected speech was 2.392 s at full amplitude, 2.392 s at 10%, 2.360 s at 1%, and 0 s at 0.1%, 0.01% and digital silence. These are clip-specific diagnostics. The detector threshold was preserved. The low-input message is advisory.

The Windows demo reads the [default capture endpoint](https://learn.microsoft.com/en-us/windows/win32/api/mmdeviceapi/nf-mmdeviceapi-immdeviceenumerator-getdefaultaudioendpoint) using Core Audio [GetMute](https://learn.microsoft.com/en-us/windows/win32/api/endpointvolume/nf-endpointvolume-iaudioendpointvolume-getmute) and [GetMasterVolumeLevelScalar](https://learn.microsoft.com/en-us/windows/win32/api/endpointvolume/nf-endpointvolume-iaudioendpointvolume-getmastervolumelevelscalar). The general API leaves this disabled. Missing endpoint information is unknown. To disable it in the demo use `$env:SADA_DEMO_INPUT_STATUS='0'` before launch.

## Safe startup and shutdown

Run each command separately in PowerShell from the repository root. The launcher stays in the foreground. Use another terminal for Stop or Restart. Allow any in-progress work to finish first.

```powershell
# Start in the SADA Shield repository root
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start-Demo.ps1 -Rebuild
# In a second terminal, choose one operation
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Stop-Demo.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Restart-Demo.ps1 -Rebuild
```

The launcher creates a Windows local-session event scoped by checkout and Windows user. Stop requests graceful API shutdown through that event. The launcher owns and closes the specific Next.js process it started. Stop never kills an arbitrary port owner, browser or Python interpreter. Restart waits for shutdown and checks for occupied ports before relaunch. Both accept `-WhatIf`. For an unmanaged older demo use Ctrl+C in its original terminal. Omit `-Rebuild` when the build is current.

Read the Windows default input state even with the web server stopped.

```powershell
Push-Location apps/api
..\..\.venv\Scripts\python -m sada.audio.windows_input
Pop-Location
```

Run the file-backed checks with the provisioned demo and the existing local Playwright and FLEURS assets.

```powershell
node scripts/check-microphone.cjs
$env:SADA_REQUIRE_SMALL='1'
$env:SADA_REQUIRE_PHASE7='1'
node scripts/check-live.cjs
node scripts/check-assistant.cjs
```

## Verification record

- 64 API tests, six audio tests, 40 frontend tests and 129 research tests passed. Five of the 129 were rerun with the Streamlit interpreter. Both contract checks, TypeScript and the 13-page production build passed. FastAPI's test client emitted the existing httpx deprecation warning.
- The Chrome virtual device supplied a 44.1 kHz track to a 48 kHz audio context. The live pipeline delivered 50,560 16 kHz samples, including 48,186 nonzero samples, in one 3.16 s partial window. Whisper Small generated six Arabic words. The voice detector abstained correctly. The earlier playback-only test lasted six seconds, played successfully and sent zero POST requests.
- The digital-silence test stayed active until explicit Stop at 5.4 s. The API received all 86,400 zero samples in two windows, produced no transcript and made no fraud or authenticity predictions. Automatic warm-up ran in order on activation and reload. Both manual and automatic warm-up left Whisper on CUDA.
- The extended Chrome test processed 14.29 seconds across five windows, including a pause and resume, generated a valid one-page PDF and tested denial of microphone access. AASIST-L still misclassified the three full windows of genuine FLEURS speech. Do not rely on its labels for identity. The synthetic Arabic assistant question was recognized imperfectly but routed to the correct guidance. Local Microsoft Hoda speech started and finished successfully.
- Restart and restart with rebuild signaled only the running checkout. The prior API process completed graceful shutdown with exit code 0 in both cases. Stop without a managed event and both commands in WhatIf mode left listeners intact.
- No physical microphone recording, physical handset test or new model download occurred. The Windows default endpoint remained muted at the last check. A user-controlled unmute and local playback test are still required.
