# TESS light-curve acquisition and preprocessing

## Reproduce the WASP-18 benchmark

Run from the repository root in PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider
.\.venv\Scripts\python.exe -m exogen.astronomy.data_loader --target "WASP-18" --list-sectors
.\.venv\Scripts\python.exe -m exogen.astronomy.data_loader --target "WASP-18" --sector 2
```

For the notebook, install the optional kernel with `pip install -e ".[notebook]"` using the workspace interpreter, then select that environment as the VS Code kernel. The ordinary test run skips the live MAST test. Set `$env:EXOGEN_RUN_MAST_TEST = "1"` and run `python -m pytest tests/test_mast_integration.py -v -p no:cacheprovider` to enable it.

## Archive and provenance

Lightkurve searches MAST by stellar name or TIC ID. The search includes SPOC and TESS-SPOC FITS light curves and lists their distinct sectors. Product selection prefers SPOC, then two-minute products, then the earliest sector unless a sector is given. Astroquery downloads the selected file directly from MAST. The FITS file is validated before it enters the workspace cache, and the report includes its SHA-256, TIC, product URI, filename, processing version, source cadence and sector. Cached FITS bytes are reused after resolving the target. A failed archive request exits with a diagnostic.

The FITS time column is exported without converting or rounding it to a full Julian date. Add the separate integer and fractional BJD reference in the JSON using a split-precision time representation when constructing absolute timestamps. The time scale is TDB, the time unit is days, and quality is the original TESS integer bit field. The flux units come from the FITS columns. MAST describes the archive products and the difference between SAP and PDCSAP in its mission documentation and FITS tutorial. [TESS archive](https://archive.stsci.edu/missions/tess/) · [MAST light-curve tutorial](https://spacetelescope.github.io/mast_notebooks/notebooks/TESS/beginner_how_to_use_lc/beginner_how_to_use_lc.html)

## Processing rules

1. Reject nonfinite time, flux or uncertainty and nonpositive uncertainty. Missing-value counters are per column and can overlap.
2. Apply the configured TESS quality bitmask. The CLI uses the installed Lightkurve default and records the numeric value in the JSON. Set `--quality-bitmask 0` to retain all flags.
3. Sort increasing by time. For exact duplicate timestamps, keep the lowest-uncertainty observation and break ties by original row order. Removal reasons are counted in stage order.
4. Divide retained flux and uncertainty by the median retained flux. Optional clipping checks for isolated upward spikes against the preliminary baseline and both neighboring cadences, with an uncertainty floor on the MAD threshold. The CLI and benchmark leave it disabled.
5. Detect gaps greater than ten nominal cadences and fit a broad piecewise-linear baseline to one-day bin medians within each sufficiently sampled segment. Edge values use the nearest supported median. Short or unsupported segments keep their normalized values. Divide flux and its normalized uncertainty by the same baseline. The pipeline creates no new cadences and does not interpolate across detected gaps. Use `--no-detrend` to retain the normalization alone.

Median cadence uses retained adjacent samples within contiguous segments. Duration is the elapsed time from the first to the last retained timestamp and includes gaps. The FITS stays unchanged. The JSON report records the configuration, operation sequence, counts and stage flux statistics.

## Outputs and limitations

The CSV in `data/processed/` includes native time, normalized flux and its paired `flux_error`, quality and sector, plus detrended flux and its separately scaled error. The sector-specific quality JSON is saved under `reports/`. The six PNGs in `reports/figures/` show the most recent completed run using the requested fixed names. Generated products and cached FITS are ignored by Git.

The pipeline handles one TESS sector per run and supports the SPOC/TESS-SPOC FITS schema used here. Masking may exclude genuine transit cadences, and the baseline may attenuate long or high-duty-cycle signals. Photometric errors are scaled conditional on the fitted median and trend and do not model trend uncertainty or time-correlated noise. The benchmark uses no known orbital parameters. Transit detection, false-positive vetting, discovery claims and agent orchestration belong outside this phase.

