# EXOGEN

EXOGEN is a Python project for investigating exoplanet candidates using public NASA TESS and Kepler observations. It is being developed for the HackerRank Orchestrate December 2026 hackathon.

## Project status

Phase 2 retrieves single-sector TESS light curves from public MAST, preserves their FITS time reference and provenance, and produces cleaned photometry, a quality report, and six diagnostic figures. The installable package, runtime settings, logging, and Phase 1 smoke tests remain in place.

Phase 3 performs a blind weighted Box Least Squares search and estimates local timing uncertainty. Phase 4 evaluates competing explanations with seven callable photometric diagnostics. Phase 5 adds adaptive investigation with LangGraph, local research memory, and optional Gemini or Ollama decision support.

Phase 7 provides a local React and FastAPI observatory for archival sky exploration, live research, and inspection of scientific and ML artifacts. [Windows setup and observatory documentation](docs/scientific_dashboard.md)

## Setup on Windows

Run these commands in PowerShell from the repository root. EXOGEN requires Python 3.12 or newer. The commands use the existing virtual environment directly.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider
```

For local configuration, copy `.env.example` to `.env` if you need to override the defaults. Process environment variables take precedence over `.env`. Relative paths resolve from the working directory.

| Setting | Default | Purpose |
| --- | --- | --- |
| `EXOGEN_LOG_LEVEL` | `INFO` | Log level for the `exogen` logger |
| `EXOGEN_DATA_DIR` | `data` | Root for local observation data |
| `EXOGEN_REPORTS_DIR` | `reports` | Root for generated reports |

Entry points can call `configure_logging(Settings())` to enable UTC timestamps. Public archive access requires no credentials.

## WASP-18 benchmark

```powershell
.\.venv\Scripts\python.exe -m exogen.astronomy.data_loader --target "WASP-18" --list-sectors
.\.venv\Scripts\python.exe -m exogen.astronomy.data_loader --target "WASP-18" --sector 2
```

Lightkurve finds SPOC and TESS-SPOC products and Astroquery fetches the selected FITS file from MAST. Astropy reads the archive's native time, flux, uncertainty, and quality columns. The pipeline prefers usable PDCSAP flux, filters invalid and flagged rows, resolves exact duplicates, normalizes flux and uncertainty, and estimates a broad baseline independently across observation gaps. It applies no clipping by default and uses no orbital period in preprocessing.

The workspace cache retains the original FITS file. The CSV in `data/processed/` preserves native time, and the JSON in `reports/` records the time reference, archive product, checksum, and processing rules. The diagnostic PNGs are in `reports/figures/`.

The baseline may attenuate broad signals and its uncertainty is excluded from the exported errors. See the [pipeline documentation](docs/astronomical_data_pipeline.md) for quality rules, time conventions, opt-in archive testing, and the notebook setup. The [benchmark notebook](notebooks/01_astronomical_data_acquisition.ipynb) uses the same Python modules.

### Blind transit search

```powershell
.\.venv\Scripts\python.exe -m exogen.astronomy.transit_detection --target "WASP-18" --input data/processed/tic100100827_sector02.csv
```

The sector 2 benchmark recovered a period of **0.9414585238 days**, with a **95% local bootstrap interval of 0.9414493717–0.9414687092 days**. The post-fit catalog comparison differed by **0.544 seconds**. Results are written to `reports/detection/` and figures to `reports/figures/detection/`. The detection score ranks trial fits and does not establish a discovery probability. See the [detection engine documentation](docs/transit_detection_engine.md) for inputs, configuration, validation and scientific limitations. The [detection notebook](notebooks/02_exoplanet_transit_detection.ipynb) uses the same processing functions.

### Scientific verification

```powershell
.\.venv\Scripts\python.exe -m exogen.verification.pipeline --target "WASP-18" --input data/processed/tic100100827_sector02.csv --detection reports/detection/wasp18_detection.json
```

The local run checks input provenance, then compares odd/even events, scans for secondary dips, measures event consistency, searches off-eclipse variability, ranks harmonics, estimates correlated noise, and refits controlled perturbations. It produces a hypothesis matrix and qualitative disposition. Reports and figures are written to `reports/verification/` and `reports/figures/verification/`. The [verification documentation](docs/scientific_verification.md) and [notebook](notebooks/03_scientific_verification.ipynb) explain the methods and follow-up evidence needed for confirmation.

### Autonomous investigation

```powershell
.\.venv\Scripts\python.exe -m exogen.agents.runner --provider deterministic --target "WASP-18" --objective "Investigate WASP-18 for planetary transit signals" --input data/processed/tic100100827_sector02.csv --detection reports/detection/wasp18_detection.json
```

The agent chooses and revises investigations from numerical evidence. It preserves the blind disposition before any catalog comparison. Reports, the decision trace, and SQLite checkpoints are saved in `reports/agent/`. Use `--inspect <research-id>` to inspect a session and `--resume <research-id>` to continue an interrupted one. See [agent architecture](docs/autonomous_agent_architecture.md) for provider configuration, budgets, fresh MAST acquisition, and limitations. The [agent notebook](notebooks/04_autonomous_ai_scientist.ipynb) runs the local deterministic workflow.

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
