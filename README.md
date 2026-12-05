# EXOGEN

EXOGEN is a Python project for investigating exoplanet candidates using public NASA TESS and Kepler observations. It is being developed for the HackerRank Orchestrate December 2026 hackathon.

## Project status

Phase 1 provides an installable Python package, module boundaries, runtime settings, logging, and local smoke tests. The application and scientific work directories are reserved for later phases.

The planned workflow retrieves public light curves, records observation provenance, cleans and normalizes the photometry, and searches for periodic transits using Box Least Squares. Later stages will estimate transit parameters and uncertainties, vet false positives, and present the underlying evidence through reports and a Streamlit dashboard. LangGraph will coordinate scientific tools once those tools have been implemented and validated.

## Setup on Windows

Run these commands in PowerShell from the repository root. EXOGEN requires Python 3.12 or newer. The commands use the existing virtual environment directly.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest
```

For local configuration, copy `.env.example` to `.env` if you need to override the defaults. Process environment variables take precedence over `.env`. Relative paths resolve from the working directory.

| Setting | Default | Purpose |
| --- | --- | --- |
| `EXOGEN_LOG_LEVEL` | `INFO` | Log level for the `exogen` logger |
| `EXOGEN_DATA_DIR` | `data` | Root for local observation data |
| `EXOGEN_REPORTS_DIR` | `reports` | Root for generated reports |

Entry points can call `configure_logging(Settings())` to enable UTC timestamps and use `logging.getLogger(__name__)` inside package modules. Phase 1 setup requires no credentials.

## Repository layout

| Path | Responsibility |
| --- | --- |
| `src/exogen/astronomy/` | Observation retrieval, preprocessing, and transit searches |
| `src/exogen/agents/` | Scientific workflow orchestration |
| `src/exogen/ml/` | Machine learning for candidate assessment |
| `src/exogen/tools/` | Scientific tool interfaces |
| `src/exogen/verification/` | Candidate vetting and uncertainty assessment |
| `src/exogen/reporting/` | Evidence-based scientific reports |
| `app/` | Dashboard entry point |
| `data/` | Local observation data |
| `notebooks/` | Exploratory research |
| `models/` | Model artifacts |
| `tests/` | Automated tests |
| `reports/` | Generated scientific reports |
| `assets/` | Project assets |
| `docs/` | Project documentation |

## Next phase

Build a single-target ingestion and preprocessing workflow. Retrieve a public archival light curve for a known transiting system and record the target identifier, mission, observation segment, archive product, quality mask, and time system. Verify the cleaned light curve against the archived product before introducing a transit search.
