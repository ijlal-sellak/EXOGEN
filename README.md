# EXOGEN

EXOGEN is a Python project for investigating exoplanet candidates using public NASA TESS and Kepler observations. It is being developed for the HackerRank Orchestrate December 2026 hackathon.

## Project status

Phase 2 retrieves single-sector TESS light curves from public MAST, preserves their FITS time reference and provenance, and produces cleaned photometry, a quality report, and six diagnostic figures. The installable package, runtime settings, logging, and Phase 1 smoke tests remain in place.

Future phases will add Box Least Squares transit searches, transit parameter and uncertainty estimation, false-positive vetting, LangGraph orchestration, and a Streamlit dashboard.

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
