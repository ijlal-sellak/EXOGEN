# Phase 6 machine learning architecture

EXOGEN trains a supervised model on finalized TESS TOI dispositions. Its output is complementary to the scientific verification. The present model can score TOI-origin measurements and abstains on EXOGEN BLS measurements until transfer has been validated on paired independent observations.

## Run

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,ml,notebook]"
.\.venv\Scripts\python.exe -m exogen.ml.dataset
.\.venv\Scripts\python.exe -m exogen.ml.training
.\.venv\Scripts\python.exe -m exogen.ml.benchmark
.\.venv\Scripts\python.exe -m exogen.ml.inference --detection reports/detection/wasp18_detection.json
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe -m pip check
```

Dataset acquisition caches raw bytes and a NASA TAP query manifest under `data/cache/ml`. Use `--refresh` to create a newer snapshot from the mutable catalog. Preserve the original CSV and manifest to reproduce the reported split. A change in snapshot SHA-256 changes the model version. Training writes the seed, feature contract, estimator configuration, library versions, calibration, support box, conformal threshold and training-only SHAP background to `models/trained/manifest.json`. Data transforms have no fitted parameters for the selected forest. Its estimator uses skops with a fixed tree type allowlist. XGBoost uses its native data-oriented UBJ format if selected. Local artifact hashes are checked for consistency, and loading accepts artifacts only from the workspace.

The [TOI data dictionary](https://exoplanetarchive.ipac.caltech.edu/docs/API_TOI_columns.html) gives the official dispositions and physical units. Kepler's [cumulative KOI table](https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html) has a broader false-positive taxonomy, including non-transit-like events. TOI offers TESS measurements without mixing that label taxonomy or transferring a Kepler-trained model.

### Feature contract

| Input | Unit | Predictive representation |
| --- | --- | --- |
| `pl_orbper` | days | log10 period in days |
| `pl_trandep` | ppm | log10 fractional depth after dividing by a million |
| `pl_trandurh` | hours | log10 duration in hours divided by period in hours |

Period, depth, and duty cycle describe eclipse recurrence, amplitude, and geometry. Catalog duration is first-to-last contact and EXOGEN uses a fitted box. Differences in detrending, data baseline and fit shape can change all three measurements. SNR, observed transit count, odd/even, secondary eclipse, and event consistency lack matched training definitions. Stellar temperature, gravity, and radius are not guaranteed at inference. Candidate IDs and dispositions are excluded from predictors. Missing, nonfinite or physically invalid required measurements cause abstention. The cohort uses complete cases and reports what is removed.

### Validation and explanation

Ten stratified grouped host folds are assigned to training (six), calibrator fit, calibrator selection, host-block conformal calibration, and outer test (one each). Benchmark TICs are excluded before splitting. Within the training partition, four grouped folds compare bounded configurations of dummy, logistic, random forest, and XGBoost by average precision. Logistic scaling is fit inside each fold. Tree and logistic loss balance classes, and XGBoost sample weights are computed from each fitting fold. Fold means, standard deviations and training gaps are reported for each family's selected variant. The final outer test is evaluated for the selected calibrated model and its uncalibrated probabilities. Confidence intervals resample whole TIC groups.

Choose uncalibrated, sigmoid, or isotonic by log loss on the independent calibration-selection fold. Isotonic is only considered with at least 40 calibration-fit rows in each class and 20 distinct scores. Use 10 equal-width probability bins for ECE. The host-block conformal threshold is the finite-sample 90% order statistic of the worst nonconformity score per calibration host. An empty or two-class set causes abstention. The support box rejects features outside their training 0.5th–99.5th percentile marginal ranges. Report observed coverage and error among accepted test cases. Coverage can change under TOI population and measurement shift.

SHAP explains calibrated probability using an exact explainer over three features, with 24 training-only background rows. Global results summarize 80 held-out rows, and waterfall plots show examples from both catalog classes. SHAP values are model associations and exclude causal astrophysical interpretation.

### Agent

Request complementary evidence explicitly:

```powershell
.\.venv\Scripts\python.exe -m exogen.agents.runner --provider deterministic --target "WASP-18" --objective "Investigate transit signals with complementary machine learning evidence" --input data/processed/tic100100827_sector02.csv --detection reports/detection/wasp18_detection.json --max-runtime 240
```

The typed tool `ml_candidate_assessment` uses a fixed workspace model directory and the blind candidate's numeric fit. It can also be considered when classical checks leave the investigation inconclusive and a model manifest exists. Its output goes into the evidence ledger with feature completeness, domain checks, uncertainty, and the scientific comparison. It contributes no vote to Phase 4 rules. The tool never reads benchmark labels or permits model paths from provider arguments. A missing optional dependency or artifact returns insufficient ML evidence.

See the [model card](ml_model_card.md) for the measured evaluation and limitations.

