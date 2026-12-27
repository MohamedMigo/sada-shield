# Context upgrade file inventory

Relative to the staged pre-upgrade index on integration/aie241-submission. This inventory describes the original context upgrade before release packaging. Private runtime logs, ignored browser test output, build cache and backup ZIPs are excluded.

## Modified (27)

- `README.md`
- `Start-Submission.cmd`
- `apps/api/sada/audio/assistant.py`
- `apps/api/sada/audio/contracts.py`
- `apps/api/sada/audio/jobs.py`
- `apps/api/sada/audio/live.py`
- `apps/api/sada/audio/streaming.py`
- `apps/api/sada/modules/fraud_nlp/explorer.py`
- `apps/api/sada/modules/fraud_nlp/routes.py`
- `apps/api/scripts/qwen_worker.py`
- `apps/web/app/demo.css`
- `apps/web/components/analysis-tools.tsx`
- `apps/web/components/audio-analysis.tsx`
- `apps/web/components/fraud-form.tsx`
- `apps/web/components/history.tsx`
- `apps/web/components/lecture-exercises.tsx`
- `apps/web/components/live-console.tsx`
- `apps/web/components/nlp-explorer.tsx`
- `apps/web/components/sada-assistant.tsx`
- `apps/web/components/talk-mode.tsx`
- `apps/web/lib/assistant.ts`
- `apps/web/lib/fraud.ts`
- `apps/web/lib/records.ts`
- `apps/web/lib/report.ts`
- `apps/web/next.config.ts`
- `packages/contracts/api.d.ts`
- `packages/contracts/openapi.json`

## New (20)

- `apps/api/experiments/context/challenge.csv`
- `apps/api/experiments/context/evaluate.py`
- `apps/api/sada/audio/grounding.py`
- `apps/api/sada/modules/fraud_nlp/context_nlp.py`
- `apps/api/tests/test_context_nlp.py`
- `apps/web/components/assessment.tsx`
- `apps/web/tests/context.test.tsx`
- `docs/context-aware-nlp.md`
- `docs/context-demo-ar.md`
- `docs/context-evaluation.md`
- `docs/context-files.md`
- `docs/context-handoff.md`
- `docs/context-results/comparison.png`
- `docs/context-results/examples.json`
- `docs/context-results/predictions.csv`
- `docs/context-results/routine-light.png`
- `docs/context-results/summary.json`
- `docs/context-results/warning-dark.png`
- `docs/context-results/warning-mobile.png`
- `scripts/check-context.cjs`

## Submission packaging

The submission uses `Start-Submission.cmd` and `scripts/launch_submission.py`. The old PowerShell launch, stop, restart and control files are excluded. The launch path supports alternate loopback ports, isolates the database by API port and compiles the web target for that API. The ten browser checks use `scripts/demo-url.cjs`. The comparison history test waits for storage persistence. The help text and runbooks follow the new launch path. Original course and evaluation files are preserved.
