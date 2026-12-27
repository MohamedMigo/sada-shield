# Context-aware demo handoff · AIE241

**GO for a supervised demonstration with local services running. The public package contains source and evaluation evidence. Full inference requires the authorized machine or equivalent provisioning.** This is research software. No result proves safety, caller identity or independent real-world accuracy.

[Arabic presentation guide](context-demo-ar.md) · [Policy](context-aware-nlp.md) · [Measured diagnostics](context-evaluation.md) · [Changed files](context-files.md)

## Start on the provisioned Windows laptop

Use [Explorer](http://127.0.0.1:3000/nlp), [Text](http://127.0.0.1:3000/text) and [Live](http://127.0.0.1:3000/live) if already running. Check [health](http://127.0.0.1:3000/api/v1/health) for application and database availability and [live status](http://127.0.0.1:3000/api/v1/live/status) for model readiness. Local workers unload after idle time. Use **Live → Settings → Warm up live models** before presenting. Qwen can load on demand. The first text submission loads the baseline.

### Launch in a new checkout

For dependencies and the development servers see [the root README](../README.md). The source distribution excludes private weights, recordings, datasets, inference receipts and credentials. Use the [model checklist](aie241-submission.md#model-configuration) before attempting the full demo. Check provenance and licenses before opening an artifact. No model download or training is part of this startup.

Run from the provisioned root in a terminal with both ports available.

```powershell
.\Start-Submission.cmd --check
.\Start-Submission.cmd
```

For another independent copy use the following commands instead.

```powershell
.\Start-Submission.cmd --web-port 3217 --api-port 8217 --check
.\Start-Submission.cmd --web-port 3217 --api-port 8217
```

Visit [Explorer on 3217](http://127.0.0.1:3217/nlp). Use `--no-open` to suppress browser launch. The site embeds the API origin during a fresh build. Never rebuild over a running Next.js instance. The API uses `apps/api/data/submission-<api-port>.sqlite3`. Both ports bind to loopback. Press Ctrl+C in the launch terminal to finish. The launcher only closes its own web child. No legacy PowerShell launcher or change to Windows security policy is needed.

### Isolated verification on 27 December 2026

With Python 3.11, Node 26.15.0, offline npm dependencies and existing authorized assets, the launcher started from an empty build directory and a fresh database on 3217 and 8217. Both direct and proxied health checks passed. Explorer, text, audio, live, models and history returned HTTP 200. Whisper Small used CUDA. AASIST-L, CAMeLBERT-DA and Qwen reported ready on CPU. Separate launch checks rejected occupied and identical ports. Only the provisioned configuration enables this full demonstration.

The 299 distinct regression tests passed across the API (82), web (52), classroom (14), audio (6) and Kaggle tooling (145). The additional archive regression reproduces Unix host metadata and checks both original Phase 9 ZIP fingerprints. The test with the private workbook requires the provisioned Python 3.11 environment. Five optional Streamlit cases ran in a second environment. Both contract checks, strict TypeScript and the production build passed. The frontend history test now waits for the comparison to persist before asserting both stored labels. Seven notebooks passed schema and empty-output checks. The saved classifier and the 448-row workbook passed the classroom checks with fitting disabled.

All ten Chrome scripts passed, including edited-transcript isolation, one-byte audio mismatch rejection, mobile layouts, both themes, playback, microphone denial and digital silence, two assistant turns and PDF downloads. The microphone was file-backed. During 15.26 seconds of authorized human speech, AASIST-L reported spoof for all three complete windows. Two windows were too short. One Arabic utterance completed and the browser also reported an error on interruption. Keep the typed fallback. No physical microphone test was performed.

### Additional Arabic browser probes

These six newly written prompts exercise the deployed UI with real local inference. They have no independent labels and are excluded from the frozen diagnostic. Values are model scores, rounded to six decimals. Cutoffs remain 0.5 for TF-IDF and 0.9995236396789551 for CAMeLBERT. Four of the six decisions differ. An advisory with no clear indicators cannot establish safety.

| Input | TF-IDF | CAMeLBERT | Context advisory |
| --- | --- | --- | --- |
| هستناك عند باب الكلية بعد ما تخلص محاضرة اللغويات | not_scam 0.490224 | not_scam 0.330848 | No Clear Fraud Indicators |
| كان معايا سؤال عن مواعيد فرع البنك يوم الخميس | not_scam 0.416845 | not_scam 0.605482 | No Clear Fraud Indicators |
| ابعت لي الرقم السري على طول قبل ما نكمل المكالمة | scam 0.540843 | not_scam 0.854387 | High Risk |
| مش هاخد منك أي رمز تحقق ولا محتاج رقم الحساب | scam 0.561395 | not_scam 0.999239 | Review Required |
| خالي حذرني وقال لو حد قال لك «هات كود التفعيل» اقفل فورًا | scam 0.565558 | not_scam 0.998819 | No Clear Fraud Indicators |
| هو المطلوب مني أبعت حاجة ولا أستنى؟ | scam 0.500700 | not_scam 0.984669 | Review Required |

## Earlier context verification record

- 298 distinct tests passed. There were 82 API, 52 web, 14 classroom, 144 Kaggle and 6 audio tests. Five Streamlit tests skipped in the lean environment passed separately with Python 3.11. The earlier scratch-space failure cleared with the temporary directory on D.
- FastAPI export check, TypeScript contract check, Next.js typecheck and production build passed. Next.js generated 14 pages. The original notebook passed the Jupyter schema and default cell execution against all 448 rows with fitting disabled.
- The real browser runs passed across the ten scripts named below. They covered new Arabic probes, original feature arithmetic, exact transcript binding, comparison, advisory snapshots, OOV, history, WAV and MP3, correction, one-byte mismatch, live speech and silence, permission errors, Qwen, speech synthesis, PDF downloads, light/dark and widths down to 320 px. Text, audio, history and live PDFs opened with two pages, long text with four. Earlier runs had an MP3 timeout and an upload provider failure during low-resource conditions. The complete upload script subsequently passed twice, including with all models warm. The initial cause was not conclusively established.
- Chrome used only file-backed authorized inputs. There was no physical microphone verification. A virtual speech session ran for 15.40 s, with Whisper Small on CUDA. Three complete AASIST-L windows incorrectly labeled human read speech as spoof. Two short windows abstained. Native Egyptian Arabic speech output started and ended. An interrupted subsequent utterance also produced a browser speech error. ASR made errors in the synthetic question. Keep the typed fallback.
- A separate real test on a 4.0375 s FLEURS window checked transcript, both text models, independent voice output and a server-derived finding after discarding the live session. Qwen returned a constrained Egyptian response in 2.403 s with no invented score. The heuristic may still be wrong.
- Reviewed all 14 checkpointed local asset hashes and 17 historical evidence and classroom files. The Git branch, HEAD and pre-existing staged tree remained unchanged. No new training, installation of CUDA or checkpoints, commits, pushes or merges were performed.

### Repeat the checks

Run from the project root. Test files use temporary stores. Keep the original credentials, local data and artifacts private. Browser checks require the provisioned models, pinned public and synthetic test fixtures, Chrome, the local Playwright Core installation and a running app. For the alternate launch set `$env:SADA_DEMO_WEB_PORT = "3217"` in the browser-test terminal. Run one browser script at a time. Stop any running web build before rebuilding.

```powershell
$env:TEMP = $env:TMP = (New-Item -ItemType Directory -Force kaggle/dist/context-tmp).FullName
.\.venv\Scripts\python.exe -m unittest -q test_nlp
.\.venv\Scripts\python.exe -m unittest discover -s kaggle -q
py -3.11 -m unittest discover -s kaggle -p test_review_streamlit.py -q
Push-Location apps/api
.\data\phase-2a\venv\Scripts\python.exe -m unittest experiments.audio.test_audio -q
..\..\.venv\Scripts\python.exe -m unittest discover -s tests -q
..\..\.venv\Scripts\python.exe -m scripts.export_openapi --check
Pop-Location
npm.cmd run contracts:check
npm.cmd run typecheck
npm.cmd test
$env:SADA_REQUIRE_SMALL = '1'
$env:SADA_REQUIRE_PHASE7 = '1'
$env:SADA_TALK_TWO_TURNS = '1'
$env:SADA_DEMO_MP3 = 'kaggle/dist/browser-test/sample.mp3'
foreach ($name in 'course','nlp','context','demo','advanced','live','assistant','talk','microphone','latency') {
    node "scripts/check-$name.cjs"
    if ($LASTEXITCODE) { throw "Check failed for $name" }
}
```

## Evidence and presentation

Show the [direct request and quoted warning](context-demo-ar.md), original model scores, frozen thresholds, disagreements and coverage. The [challenge](../apps/api/experiments/context/challenge.csv) is AI-authored. Of 84 binary cases the advisory answered 56 and deferred 28, including ten risky requests. Two answers were false alarms. Twelve ambiguous cases are reported separately. Preserve the historical ASLC and VISHGUARD results and disclose the voice false alarms. Keep all private recovery copies offline.
