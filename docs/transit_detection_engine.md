# Transit detection engine

## Run the WASP-18 benchmark

Run from the repository root with the existing Python 3.12 virtual environment. The detection command uses the Phase 2 CSV and locates its companion quality report under the configured reports directory.

```powershell
.\.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider
.\.venv\Scripts\python.exe -m exogen.astronomy.transit_detection --target "WASP-18" --input data/processed/tic100100827_sector02.csv
```

Use `--quality-report` to select a different provenance file. Configure trial periods with `--min-period`, `--max-period` and `--grid-samples-per-drift`, and durations with `--durations-hours 1 2 3 4`. Configure the bootstrap with `--bootstrap-iterations`, `--block-hours`, and `--seed`. Use `--output-dir` and `--figures-dir` to retain separate runs. `--skip-validation` runs the blind analysis offline. A failed archive request leaves validation pending. The notebook reuses the same modules and can be opened with the Phase 2 notebook kernel.

## How the search works

1. Load native offset-BJD timestamps in TDB, detrended flux and its paired detrended uncertainty. Validate finite, aligned, increasing observations, and verify sector and row count against the Phase 2 metadata. Use a local time origin internally. Reports also give the fitted box epoch in BTJD and full BJD TDB.
2. Run weighted Astropy BLS with likelihood objective. For a fixed box, the best inside and outside fluxes are inverse-variance-weighted means. The objective is half the reduction in weighted squared residuals relative to a constant model. Fit period, box duration and epoch by comparing candidate boxes. The depth is the outside mean minus the inside mean, its formal error is the square root of the sum of the two mean variances, and depth SNR is depth divided by this error.
3. Search a geometric period grid from 0.4 days to half the time span by default. With baseline T and shortest duration d, a step in log period of approximately d / (4T) limits the end-to-end timing slip to about a quarter of the shortest duration. Refine distinct peaks around their broad-grid maxima. Inspect low-order period ratios, timestamp sampling-window power at the trial frequency and odd/even depth consistency. The default screen requires positive depth, depth SNR of at least 8, and three observed transit events. This is a heuristic screen across trial periods. [Astropy BLS documentation](https://docs.astropy.org/en/stable/timeseries/bls.html)
4. Refine the selected period continuously with a locally bounded trapezoid, including ingress and egress. This prevents discrete box phase bins from setting the timing resolution. Re-evaluate the BLS box at the refined period for the reported epoch, duration, depth, power and coverage. Report the first modeled box center at or after the first retained observation. Coverage is the fraction of predicted event centers inside the observed span with at least two in-transit samples. Phase bins use inverse-variance means with formal errors.
5. For each bootstrap draw, sample blocks of standardized residuals from contiguous segments, restore the original local error scale and add them to the fitted trapezoid. The default block is two hours, or 60 nominal cadences for WASP-18. Refit period and epoch while holding shape fixed. Keep the observation times and gaps unchanged. Report central 68% and 95% percentile intervals only for sufficiently resolved and stable fits. The reported interval is local to the favored peak and does not measure competing alias probabilities.
6. Query the NASA Exoplanet Archive composite period after the entire blind calculation. Record the query URL, retrieval date, source reference and absolute and relative differences. [NASA Exoplanet Archive TAP documentation](https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html)

## Actual benchmark result

The run used 18,299 TESS sector 2 cadences and 9,299 trial periods. The selected period was **0.9414585238 days**, with a 95% bootstrap interval of **0.9414493717–0.9414687092 days**. The box duration was **2.00 hours** and depth was **9,770.0 ± 14.2 ppm** using the formal box uncertainty. The refit sampled **28 of 29** predicted events. The archive response returned **0.9414522300 days** on **2026-12-05**, an absolute difference of **0.544 seconds**. [NASA catalog query](https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_orbper%2Cpl_orbper_reflink+from+pscomppars+where+pl_name%3D%27WASP-18+b%27&format=json)

The run writes `reports/detection/wasp18_detection.json` and `reports/detection/wasp18_detection_report.md`. The periodogram, candidate ranking, phase fold, binned box model, observed events, residuals and period uncertainty plots are generated under `reports/figures/detection/`.

## Limitations

BLS likelihood power is neither a false-alarm probability nor evidence that a signal is planetary by itself. The radius approximation sqrt(depth) assumes a small opaque companion, a uniform undiluted stellar disk and a non-grazing transit. The formal depth error excludes correlated noise, systematics and uncertainty in the fit geometry. The bootstrap interval is conditional on the detrending, local timing model and block length. The benchmark recovers the known WASP-18 b signal from one sector. Astrophysical vetting and autonomous orchestration are separate phases.

