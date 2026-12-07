# EXOGEN Phase 7 Observatory

The observatory runs on the local machine. React handles the workspace and FastAPI adapts requests to the existing EXOGEN acquisition, preprocessing, weighted BLS, verification, LangGraph agent, evidence ledger and SQLite checkpoint code. Live jobs write to `reports/dashboard/live/`. The dashboard opens existing published reports from `reports/agent/` and `reports/ml_v2/agent/` in archived mode. It reads the V1 and V2 outputs from their existing report directories.

## Windows PowerShell setup

Use Python 3.12 or later and Node.js 22. From the repository root, install the dashboard and ML extras in the existing virtual environment.

```powershell
Set-Location C:\Users\sasuu\EXOGEN
.\.venv\Scripts\python.exe -m pip install -e ".[dashboard,dev,gemini,ml]"
Set-Location .\app\observatory
npm.cmd ci
```

If the machine has no virtual environment, create it first with `py -3.12 -m venv .venv`. The local Phase 7 validation also used a standalone Node distribution. To use that copy from `app/observatory`, run this before the npm commands.

```powershell
$nodeDir = (Resolve-Path ..\..\data\cache\phase7-tools\node-v22.16.0-win-x64).Path
$env:Path = "$nodeDir;$env:Path"
```

Terminal 1 starts the API from the repository root.

```powershell
Set-Location C:\Users\sasuu\EXOGEN
.\.venv\Scripts\python.exe -m uvicorn exogen.dashboard.api:app --host 127.0.0.1 --port 8000
```

Terminal 2 serves the browser workspace.

```powershell
Set-Location C:\Users\sasuu\EXOGEN\app\observatory
npm.cmd run dev
```

Open [the observatory](http://127.0.0.1:5173/). Vite proxies the API through the same browser origin. To serve the production bundle locally, run `npm.cmd run build` followed by `npm.cmd run preview` in terminal 2. Both commands use port 5173 for preview and development. The application is a single-operator, loopback deployment.

Gemini availability is shown as configured when the server has a Gemini model and key. Set these in the repository's server-side `.env` using the existing `.env.example`. The browser receives neither the credential nor the contents of the dotenv file. The deterministic policy works without a key.

## Workspace

| Page | Function |
| --- | --- |
| Mission Control | Target search, survey viewer, measured status, experiment controls, activity and orbital preview |
| Sky Explorer | Aladin Lite HiPS, CDS/MAST resolution, target marker, equatorial grid, pan, zoom, survey and FOV selection |
| Research Missions | Validated live jobs, tool budgets, checkpoint progress, cancellation, and resumable jobs |
| Scientific Laboratory | Plotly photometry and measured diagnostics, axis reset, fullscreen, PNG/CSV, recorded uncertainty, and available legacy figures |
| AI Scientist | Recorded plans and revisions, chronological clickable decision graph, evidence links, provider attempts, hypotheses and assessment |
| Machine Learning | V1 catalog provenance, evaluation, calibration, SHAP and uncertainty, plus the measured Photometric V2 pilot |
| Research Archive | Report search and filters, compatible same-TIC and same-sector comparisons, ledgers and downloads |
| Planetary Explorer | Lazy R3F/Three.js schematic orbit, optional 2D rendering, and a synchronized illustrative light curve using measured transit depth and duration |
| System Settings / About | Measurement error-bar preference, archived demo reset, and provenance/context |

The default archive uses WASP-18 session `4d17e08aa2df`. This is recorded Gemini-assisted research. Starting a live cached WASP-18 investigation reuses sector 2 Phase 2 photometry, records its hashes, and runs the scientific search again. Live research on uncached targets requires MAST. CDS Sesame resolves names and the MAST TIC service resolves numeric identifiers. WASP-18 can resolve offline through a documented coordinate record. The cached WASP-18 DSS2 image is a CDS HiPS2FITS cutout at 1.65° centered at the documented target coordinates. Neither survey mode controls a telescope. [Aladin Lite documentation](https://cds-astro.github.io/aladin-lite/) · [STScI coordinate record](https://www.stsci.edu/jwst-program-info/download/jwst/pdf/1541/#page=7)

## API

All routes below are prefixed with `/api`. FastAPI also exposes OpenAPI documentation at `/docs` on port 8000.

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/health` | API and engine readiness, Gemini configuration, archive availability |
| GET | `/targets/resolve?query=...` | Validated astronomical target lookup |
| GET | `/targets/observations?query=...` | Resolve the target and list MAST TESS light-curve sectors and compatible products |
| POST | `/jobs` | Create a live job with bounded budgets |
| GET | `/jobs/{id}` | Read a live job checkpoint and resumability |
| GET | `/jobs/{id}/events` | SSE activity and scientific state |
| POST | `/jobs/{id}/cancel` | Request cancellation at the next safe graph checkpoint |
| POST | `/jobs/{id}/resume` | Resume an interrupted, unfrozen checkpoint |
| GET | `/sessions` | List published research reports |
| GET | `/sessions/{id}` | Read report, event trace and available artifacts |
| GET | `/sessions/{id}/artifacts/{name}` | Access a session-scoped artifact; use `?download=true` to download |
| GET | `/sessions/{id}/charts/{kind}` | Read measured samples and plot provenance |
| GET | `/ml` | Read archived V1 evaluation and V2 pilot summaries |
| GET | `/ml/figures/{name}` | Read an allowlisted archived ML figure |

Cancellation completes at a checkpoint boundary. A bounded tool or provider call may finish first. A frozen assessment cannot be cancelled or resumed through the dashboard. Job capacity is limited to two active investigations. Published artifacts are indexed by known session roots and names. This loopback app has no application-level account management.

## Verification commands

```powershell
# From the repository root
.\.venv\Scripts\python.exe -m pytest -q --tb=short --basetemp .pytest_cache/phase7
.\.venv\Scripts\python.exe -m pip check

# From app\observatory, with both servers running for the browser tests
npm.cmd run typecheck
npm.cmd run lint
npm.cmd test
npm.cmd run build
$env:EXOGEN_CHROME = "C:\Program Files\Google\Chrome\Application\chrome.exe"
$env:EXOGEN_E2E_LIVE = "1"
npm.cmd run test:browser
```

Omit `EXOGEN_E2E_LIVE` for a browser run that only reads archived products. When `EXOGEN_CHROME` is unset, install the Playwright Chromium runtime first with `npx.cmd playwright install chromium`.

## Validation results

- Python suite passed with **86 passed and 2 skipped**, including the four new API tests. `pip check` found no broken requirements.
- TypeScript, ESLint, two Vitest tests and the Vite production build passed. Vite reported large lazy-loaded visualization bundles.
- Six Chrome tests passed. They exercised live survey interaction, archived science with survey requests blocked, scientific chart and CSV access, workflow evidence, the ML and archive views, mobile navigation, the planetary controls, and a live investigation through completion.
- Live deterministic session `795d0e9dc93e` recovered a **0.94145852-day** period from the actual WASP-18 sector 2 photometry and produced an interactive BLS periodogram. The test deliberately capped the job at four scientific tools, yielding the recorded `inconclusive` assessment. [Live report](../reports/dashboard/live/795d0e9dc93e/research_report.md)
- A second real job, `1487c6c5d6e7`, reached `cancelled` with a resumable checkpoint, then completed after resumption. External resolution returned Sirius from CDS Sesame and TIC 150428135 from MAST.

[Desktop Mission Control](../reports/dashboard/screenshots/mission-control.png) · [Scientific Laboratory](../reports/dashboard/screenshots/scientific-laboratory.png) · [Live investigation](../reports/dashboard/screenshots/live-investigation.png) · [Planetary Explorer](../reports/dashboard/screenshots/planetary-explorer.png) · [Mobile Sky Explorer](../reports/dashboard/screenshots/mobile-sky.png)

## Target and sector selection

The sector selector defaults to **Automatic selection (recommended)**. The form sends `null` for Automatic. API callers can also omit the sector. The acquisition engine retains its product priority, preferring SPOC and then 120-second cadence, with sector number used to break ties. Manual choices are limited to sectors with a compatible SPOC or TESS-SPOC FITS light curve. Changing the target clears the selected sector. CDS sky coordinates and TESS product availability are separate.

Before launch, the dashboard displays the resolved TIC when MAST identifies one, MAST sectors, and the compatible product list. The backend repeats the compatibility check before creating a job. Invalid sector requests and targets without compatible data return a structured error before the Gemini planner can run. A completed scientific investigation can still report insufficient evidence. Live status shows the recorded stopping reason and assessment.

The original WASP-19 jobs for sectors 1 and 2 each stopped during acquisition before photometry or BLS. MAST verification and fresh automatic runs found:

| Target | TIC | Compatible sectors | Automatic run |
| --- | --- | --- | --- |
| WASP-18 | 100100827 | 2, 3, 29, 30, 69, 96, 103, 104, 105, 106 | Sector 2, 18,299 retained observations, 0.94145852 d, `planet_like_candidate` |
| WASP-19 | 35516889 | 9, 36, 62, 63, 89, 90, 99 | Sector 9, 15,846 retained observations, 0.78884526 d, `planet_like_candidate` |

Both automatic runs stopped with `sufficient_evidence` under deterministic scientific policy. MAST reported sectors 8, 34, 35, 61, 62, 88 and 89 for TIC 185482513, with zero compatible products. The Gemini launch request for that target was rejected before job creation, as were the WASP-19 launch requests for sectors 1 and 2. [WASP-18 report](../reports/dashboard/live/29eb4981653a/research_report.md) · [WASP-19 report](../reports/dashboard/live/4c61e6cacc70/research_report.md)

The selection fix changed `src/exogen/astronomy/data_loader.py`, `src/exogen/dashboard/{api,jobs,observations}.py`, `src/exogen/tools/{science,worker}.py`, `app/observatory/src/{api.ts,main.tsx,Mission.tsx,SkyViewer.tsx,styles.css}`, `tests/test_dashboard_api.py` and `app/observatory/e2e/observatory.spec.ts`. Validation passed with 88 Python tests, 2 skipped, 2 frontend unit tests and all 7 Chrome tests. TypeScript, lint, the production build and dependency checks also passed. Chrome separately verified the actual WASP-19 sector menu with Automatic selected. [WASP-19 sector selection](../reports/dashboard/screenshots/wasp19-sector-selection.png)

## Files and limits

- `app/observatory/` contains the React app, visualizations, styling, package lock and frontend tests.
- `src/exogen/dashboard/` contains the FastAPI service, target resolution, jobs and archive adapters.
- The existing agent now accepts a cooperative cancellation signal and exports numeric BLS grids for newly computed searches. Existing saved reports and model artifacts retain their paths.
- `tests/test_dashboard_api.py` exercises lifecycle, validation, archive access and security.
- Some historical diagnostics contain only a figure or compact numerical summary. The laboratory identifies these artifacts and only enables interactive chart controls when source samples are available.
- Live providers, name resolution and HiPS tile availability depend on their external services. The WASP-18 archive uses existing local artifacts. A clean checkout without those ignored artifacts displays an explicit unavailable state.
- The Titan screenshot was absent from the supplied attachment directory. Desktop screenshots were reviewed against the written layout and palette.
