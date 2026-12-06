# EXOGEN Phase 6 photometric V2 pilot

## Results on 6 December 2026

The run attempted all **20** planned TIC targets and downloaded and processed **17** real TESS light curves. MAST returned no supported product for three targets. All outcomes are checkpointed, including the candidate comparisons for screened signals.

| Outcome | FP planned | CP/KP planned | Total |
| --- | ---: | ---: | ---: |
| Unique match to planned TOI | 4 | 4 | 8 |
| Screened signal with no catalog match | 1 | 4 | 5 |
| No screened signal | 1 | 2 | 3 |
| Ambiguous match | 1 | 0 | 1 |
| Acquisition failure | 3 | 0 | 3 |
| Different candidate identified | 0 | 0 | 0 |
| Processing error | 0 | 0 | 0 |
| Total | 10 | 10 | 20 |

The eight matched hosts fell below the training and uncertainty gates. V2 remains experimental and the evaluator produced no model, performance scores, calibrated probabilities, abstention statistics or SHAP values. V1's archived catalog evaluation yielded 66.67% accuracy, 76.84% ROC-AUC, 73.56% PR-AUC, 87.38% accepted accuracy and 62.27% abstention with isotonic calibration. These are historical catalog-domain results. A paired classifier comparison requires a fitted V2 and a shared held-out cohort. The agent remains on the existing compatible-catalog V1 path and its BLS abstention safeguard.

All four matched positives were KP. Across the eight matched TOIs, the largest absolute BLS-to-catalog period difference was 0.017%. Median BLS depth and duration were 84.2% and 80.0% of their catalog values, respectively. The period agreement reflects the matching gate. The depth and duration differences are descriptive for this selected sample and do not establish a population correction. Secondary-eclipse SNR was unavailable for seven matches, odd/even depth difference for two, and relative depth MAD for one. The other ten feature columns were complete across the eight matches. No model features were selected.

The run stopped at the 20-target checkpoint. The complete automated suite passed with **82 passed and 2 skipped**, and `pip check` found no broken requirements. Regenerating the pilot report from disk recovered all 20 completed outcomes without repeating extraction.

[Pilot records](../reports/ml_v2/pilot.json) · [Evaluation gate and paired measurement audit](../reports/ml_v2/evaluation.json)

## WASP-18 agent investigation

The live Gemini session `4d17e08aa2df` used 18,299 retained observations from TESS sector 2. Its fresh blind search recovered a period of **0.94145852 days**, a **9,770 ppm** depth, a **2-hour** duration and **28 observed events**. Scientific verification returned `planet_like_candidate`. The ML tool returned `insufficient_ml_evidence` and abstained because the BLS measurements fell outside V1's validated measurement provenance. The published period of 0.94145223 days was retrieved after the blind assessment froze and differed by 0.544 seconds. The session completed 13 tool calls and 8 Gemini calls, including a retry after a transient 503 response.

[Research report](../reports/ml_v2/agent/4d17e08aa2df/research_report.md) · [Evidence ledger](../reports/ml_v2/agent/4d17e08aa2df/evidence_ledger.json)

## Scope and data contract

The pilot measures the strongest screened signal in one real TESS light curve per TIC host. It uses the existing MAST SPOC/TESS-SPOC acquisition, EXOGEN quality masking and one-day detrending, weighted BLS, and Phase 4 diagnostics. The existing product ranking prefers SPOC and 120-second cadence. The BLS configuration uses the standard period grid, duration bank and screen, with bootstrap disabled for extraction throughput. WASP-18 (TIC 100100827), TIC 9727392, and TIC 17361 are reserved before sampling. V1 artifacts and catalog inference retain their original paths and feature contract.

The seeded plan interleaves FP and CP/KP hosts, takes one planned TOI per TIC, excludes conflicting duplicate TOIs and mixed-label hosts, and samples catalog periods from 0.4 to 10 days with a usable epoch. The plan uses these catalog fields for cohort selection. Acquisition, preprocessing, detection and diagnostics receive the TIC and observation data alone. They save the blind result before matching.

### Identity rule

1. Compare the strongest screened BLS period with every catalog candidate on its TIC. Require an absolute difference at most the smaller of 0.5% of the catalog period and the period error that would produce drift of half a fitted transit duration across the observed span.
2. Propagate each period-compatible catalog epoch to its nearest cycle to the observed midpoint. Compare with the nearest BLS event in full BJD. The TESS FITS time scale is TDB. The TOI table labels its epoch BJD, and the pilot treats it as compatible with TESS BJD TDB at this matching precision.
3. Propagate the larger absolute upper/lower error in each catalog quantity in quadrature, with period error scaled by the cycle count. Require the resulting three-sigma timing error to be at most half the fitted duration, and the epoch residual to be at most half the duration plus that error. This approximation assumes independent catalog errors and a linear ephemeris.
4. Attach a label only if the unique compatible identity is the planned TOI. Multiple compatible rows or competing untestable ephemerides are ambiguous. An alternate TOI on the same star is recorded separately. Harmonic aliases can contribute to unmatched outcomes because the label rule requires a direct period match.

[NASA Exoplanet Archive TOI column definitions](https://exoplanetarchive.ipac.caltech.edu/docs/API_TOI_columns.html)

### Measurements

| Feature | Measurement |
| --- | --- |
| Period, depth, duration | Weighted BLS period in days, depth in ppm, duration in hours |
| Duty cycle | Duration divided by orbital period in the same units |
| SNR, observed event count | BLS formal depth SNR and covered event count |
| Odd/even depth difference | Absolute difference of the two parity-group depths in ppm |
| Secondary eclipse | Formal SNR of the strongest tested secondary dip |
| Depth consistency | MAD of fitted event depths divided by the median depth |
| Correlated noise | Transit-duration time-binning beta |
| Stellar variability | Dominant off-eclipse sinusoidal semiamplitude in normalized flux |
| Harmonic ambiguity | Highest flagged harmonic BLS power divided by primary power, with zero indicating no flagged harmonic among the available alternatives |
| Robustness | Fraction of tested perturbations preserving rank, period and depth |

Unavailable diagnostics are JSON null. The model matrix contains only measured photometric features. TIC, TOI, dispositions and scientific conclusions serve provenance, label construction or partitioning.

### Experimental evaluation

The evaluator requires independent hosts in both classes across training, calibration fit, calibration selection, conformal calibration and final test. The prespecified minima per class are 30, 10, 10, 10 and 10 respectively. A fixed grouped split must satisfy all five minima. Each grouped CV fit selects optional features with at least 80% availability in both classes on its fitting hosts and learns its own median imputer. Bounded Logistic Regression, Random Forest and XGBoost grids use mean CV average precision for selection. Train-versus-validation average precision is reported to expose overfitting.

Offline evaluation scores Brier loss, log loss, ECE, reliability bins, host conformal coverage, accuracy at accepted coverage, abstention, and held-out classification metrics with grouped bootstrap intervals. Missing core inputs, more than two missing features, and observations outside the per-feature central training ranges trigger OOD abstention. A non-singleton conformal set also triggers abstention. SHAP uses a training-only background and explains calibrated probabilities on the imputed representation. The comparison with V1 requires matching identities and labels on the intersection of the two test sets, with each model receiving measurements in its own native domain. The paired measurement audit can run on the pilot without scoring classifiers.

## Reproduction

Run from the workspace root in PowerShell with the existing environment and the project ML extras. Network access to NASA TAP and MAST is required for uncached data.

```powershell
.venv/Scripts/python -m exogen.ml.photometric_v2 --limit 20 --max-attempts 20
.venv/Scripts/python -m exogen.ml.train_photometric_v2
.venv/Scripts/python -m pytest -q --tb=short --basetemp .pytest_cache/phase6-v2
.venv/Scripts/python -m pip check
.venv/Scripts/python -m exogen.agents.runner --target "WASP-18" --objective "Investigate the candidate with blind photometry, scientific verification and complementary ML candidate assessment" --input data/processed/tic100100827_sector02.csv --quality-report reports/tic100100827_sector02_quality.json --provider gemini --deterministic-fallback --output-dir reports/ml_v2/agent --max-runtime 180 --max-tool-calls 15 --max-iterations 18
```

Keep the cached TOI CSV to reproduce the exact seeded target plan. The SHA-256, query, seed and extraction configuration are recorded in the contract. A rerun skips completed outcomes and reuses staged FITS, processed photometry and blind results. Use `--retry-errors` to retry acquisition or processing errors and `--max-attempts 0` to regenerate the summary from checkpoints. Increasing `--limit` retains the existing prefix for the same catalog, seed and exclusions. FITS and intermediate products are under `data/cache/ml_v2`, evaluation and agent reports under `reports/ml_v2`, and any fitted offline artifact under `models/photometric_v2`.

### Scientific limits

This is a disposition-stratified sample of cataloged TOIs with measurable ephemerides. The short-period cut, product availability, cadence, single-sector baseline, strongest-peak rule, event screen, and match requirements all affect inclusion. Class proportions and pilot match rates do not estimate survey prevalence. Harmonics, timing variations, long ephemeris extrapolations, contamination, dilution, varying noise and cadence can affect recovery and measurement transfer. The catalog-to-BLS measurement ratios are descriptive and depend on the matched subset. Scientific verification and publication-reference comparison retain their separate roles in the agent.
