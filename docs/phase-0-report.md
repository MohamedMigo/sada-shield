# Phase 0 handoff

Verified locally on 27 November 2026 in Windows PowerShell. The workspace started empty. The resulting monorepo contains 43 source, configuration, generated-contract and documentation files.

## Current checkout verification

Both documented development commands started successfully. All six dashboard routes returned HTTP 200. FastAPI on port 8000 and the Next.js proxy on port 3000 returned the same health payload and `Cache-Control: no-store`. Chrome rendered both services as reachable at widths of 320, 390, 768 and 1440 pixels. Mobile navigation and refresh worked.

The repeat run passed all four backend tests, all five frontend tests, both contract checks, strict TypeScript checking and the production build. All eight backend Python packages and modules imported. The five pinned Python dependencies matched the installed versions, `pip check` passed, and `npm ls --all` reported zero dependency problems.

Git has zero tracked files and zero commits. A local scan of all 43 commit-eligible files found zero matches for credential signatures, credential filenames, model artifacts or Git LFS pointers. The largest file was `package-lock.json` at 128,340 bytes. Ignore rules covered local environment files, private keys, databases and checkpoints. The GitHub Actions workflow awaits its first hosted run.

## Delivered

The dashboard has an overview, a module directory, three module detail routes and a system health page. The FastAPI application exposes a single product endpoint. Its SQLite check drives the dashboard, including its disconnected state. The three independent Python module packages reserve the boundaries for later real inference. Phase 0 performed zero model runs, training jobs, dataset downloads or checkpoint downloads.

## Verification results

| Check | Observed result |
| --- | --- |
| Clean installation | `npm ci` succeeded using the root lockfile. A new Python virtual environment installed both requirements files. `pip check` reported no broken requirements. |
| Backend suite | 4 passed. Covered repeat probes and file creation, an unreadable SQLite file and HTTP 503, route/schema exposure, and relative configuration paths. |
| Frontend suite | 5 passed. Covered active navigation, all three module destinations, disconnected API and retry, degraded storage, and a malformed success response. |
| Contract drift | The FastAPI OpenAPI snapshot and generated TypeScript declarations each passed their drift check. |
| TypeScript and build | Strict typechecking passed. Next.js generated the overview, module directory, all three detail pages, health page and framework fallback. |
| Live HTTP | All six dashboard routes returned HTTP 200 from the production server. The direct API and the Next.js proxy returned the same healthy SQLite result. |
| Browser | Headless Chrome checked the overview at 1440×980, 768×1024, 390×844 and 320×720. Each displayed both live health checks with zero horizontal overflow. Phone navigation opened a module detail and the health page. Refresh completed. |
| Live outage | After stopping FastAPI, Chrome showed the backend as unavailable and database state as unknown. |
| Git | Local branch `main` initialized. Ignore checks covered both env files, local storage, dependencies, virtual environment and generated Next.js files. |

The local backend returned this response to `GET /api/v1/health`.

```json
{"service":"sada-api","status":"healthy","database":"reachable"}
```

The first responsive pass found an 18-pixel header overflow at 320 pixels. Compact navigation and environment labels fixed it. A separate tablet assertion was corrected to account for the vertical scrollbar when measuring content width. The final four-viewport pass used the browser's actual layout width.

Verified versions included Node.js 24.22.3, npm 11.19.1, Next.js 16.4.6, React 19.3.1, TypeScript 5.9.3, Tailwind CSS 4.3.5, Vitest 4.1.12, Python 3.11.0, FastAPI 0.139.0, Pydantic 2.12.4 and Uvicorn 0.38.0.

## Command record

These are the project setup, generation, verification and startup commands used during the work. The project files were authored directly in the empty workspace. Run frontend commands from the repository root.

```powershell
git init -b main
python -m venv .venv
$env:NODE_USE_SYSTEM_CA = '1'
npm.cmd view next dist-tags.latest --fetch-retries=0 --fetch-timeout=15000
npm.cmd install --no-audit --no-fund
python -m pip --python .venv --disable-pip-version-check install -r apps/api/requirements-dev.txt
npm.cmd ci --no-audit --no-fund
.\.venv\Scripts\python -m pip check
```

The npm metadata check initially hit sandbox network restrictions. Registry access then required the Windows system certificate store. The initial `.\.venv\Scripts\python -m pip install --disable-pip-version-check -r apps/api/requirements-dev.txt` also encountered certificate verification errors. The successful command above used host pip 26.0.1 to install into the isolated environment with system trust. These are host-specific setup steps.

```powershell
Set-Location apps/api
python -m scripts.export_openapi
python -m unittest discover -s tests -v
python -m scripts.export_openapi --check
..\..\.venv\Scripts\python -m unittest discover -s tests -v
..\..\.venv\Scripts\python -m scripts.export_openapi --check
Set-Location ../..
npm.cmd run contracts:types
npm.cmd run contracts:check
npm.cmd test
$env:NEXT_TELEMETRY_DISABLED = '1'
npm.cmd run typecheck
npm.cmd run build
```

The API, production frontend and development frontend were exercised using these entry points. Each frontend ran separately on the same port. The temporary verification servers were stopped after testing.

```powershell
.\.venv\Scripts\python -m uvicorn sada.main:app --app-dir apps/api --host 127.0.0.1 --port 8000
npm.cmd run start --workspace @sada/web -- --hostname 127.0.0.1 --port 3000
npm.cmd run dev --workspace @sada/web -- --hostname 127.0.0.1 --port 3000
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/api/v1/health
```

Browser smoke checks used a temporary Python script supplied to `python -`, the installed Chrome executable in headless mode, and the Chrome DevTools Protocol. The script visited each route, measured page and viewport widths, clicked navigation and refresh controls, and read the rendered service statuses. Screenshots and browser profiles were local QA artifacts.

Repository checks included the following commands.

```powershell
git status --short --branch
git remote -v
git ls-files --cached --others --exclude-standard
git check-ignore apps/api/.env apps/web/.env.local apps/api/data/sada.sqlite3 .venv/ node_modules/ apps/web/.next/ apps/web/next-env.d.ts
```

On this Windows host, Git initialized the metadata directory under the sandbox identity. Direct status checks from the normal account encountered Git's ownership check. Assigning ownership with `icacls` was denied. The scoped command `git config --global --add safe.directory <absolute-path-to-this-checkout>` made this specific checkout usable by the workspace owner. Ordinary status and inventory checks then passed.

## File inventory

```text
.gitattributes
.github/workflows/ci.yml
.gitignore
AGENTS.md
README.md
apps/api/.env.example
apps/api/requirements-dev.txt
apps/api/requirements.txt
apps/api/sada/__init__.py
apps/api/sada/config.py
apps/api/sada/main.py
apps/api/sada/modules/__init__.py
apps/api/sada/modules/audio_deepfake/__init__.py
apps/api/sada/modules/fraud_nlp/__init__.py
apps/api/sada/modules/speech_recognition/__init__.py
apps/api/sada/schemas.py
apps/api/scripts/export_openapi.py
apps/api/tests/test_health.py
apps/web/.env.example
apps/web/app/globals.css
apps/web/app/health/page.tsx
apps/web/app/layout.tsx
apps/web/app/modules/[slug]/page.tsx
apps/web/app/modules/page.tsx
apps/web/app/page.tsx
apps/web/components/health-panel.tsx
apps/web/components/module-grid.tsx
apps/web/components/shell.tsx
apps/web/components/signal-banner.tsx
apps/web/lib/health.ts
apps/web/lib/modules.ts
apps/web/next.config.ts
apps/web/package.json
apps/web/postcss.config.mjs
apps/web/tests/dashboard.test.tsx
apps/web/tsconfig.json
apps/web/vitest.config.mts
docs/architecture.md
docs/phase-0-report.md
package-lock.json
package.json
packages/contracts/api.d.ts
packages/contracts/openapi.json
```

Local tooling also created Git metadata, the ignored virtual environment, npm dependency directories, Python bytecode, TypeScript build metadata, `apps/web/.next/`, `apps/web/next-env.d.ts` and the probe's `apps/api/data/sada.sqlite3`. Their contents are generated on each development machine.

## Remaining verification

The GitHub Actions workflow is ready for pushes and pull requests. This workspace has no configured GitHub remote, so a hosted runner result is pending. The local tests, build and browser checks passed. Model integration belongs to a subsequent phase.
