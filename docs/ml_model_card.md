# EXOGEN TESS transit classifier model card

**Version** `toi-5741b352d3b3-42`. Random forest with 120 trees, maximum depth 5, minimum leaf size 4, balanced class weights, and isotonic calibration. Seed 42.

## Intended use

Complementary ranking of TESS TOI catalog measurements under a two-class disposition model. Training positives are confirmed or known planets (CP/KP), and negatives are catalog false positives (FP). False alarms (FA), unresolved candidates (PC/APC), and missing dispositions are excluded. FP is a catalog disposition and the TOI table does not provide an astrophysical subtype for every negative. The externally verified false-positive example is an eclipsing binary. The model cannot confirm planets or override scientific verification. [NASA TOI schema](https://exoplanetarchive.ipac.caltech.edu/docs/API_TOI_columns.html)

## Data and evaluation

NASA TAP snapshot acquired on 2026-12-05, with latest catalog row update 2026-11-23. It contained 8,175 rows with no duplicate TOI IDs. Raw missing counts were 109 periods, zero depths, and four durations. The final cohort had 2,723 rows from 2,578 TIC hosts, including 1,413 positives and 1,310 negatives. Twenty-eight eligible labeled rows had missing or physically invalid measurements. TICs 100100827, 9727392, and 17361 were reserved before any split. [NASA snapshot query](https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+tid%2Ctoi%2Ctfopwg_disp%2Cpl_orbper%2Cpl_trandep%2Cpl_trandurh%2Crowupdate+from+toi+order+by+tid%2Ctoi%2Crowupdate&format=csv)

| Partition | Rows | TIC hosts | Purpose |
| --- | ---: | ---: | --- |
| Training | 1,634 | 1,548 | Inner grouped CV and final base model |
| Calibrator fit | 272 | 258 | Fit sigmoid and isotonic alternatives |
| Calibrator selection | 272 | 257 | Choose calibration by log loss |
| Conformal | 272 | 258 | Set host-block prediction-set threshold |
| Final test | 273 | 257 | Held-out evaluation |

| Model family | Inner CV AP, mean ± SD | Inner CV ROC-AUC | Training AP |
| --- | ---: | ---: | ---: |
| Dummy prior | 0.519 ± 0.001 | 0.500 | 0.519 |
| Logistic regression | 0.648 ± 0.009 | 0.686 | 0.645 |
| Random forest | 0.759 ± 0.033 | 0.766 | 0.852 |
| XGBoost | 0.743 ± 0.024 | 0.752 | 0.910 |

The forest led grouped validation average precision. Its training-to-validation AP gap was 0.093. The best XGBoost variant had a gap of 0.168. On the final test set, the calibrated forest achieved accuracy 0.667, balanced accuracy 0.672, precision 0.752, recall 0.535, F1 0.626, ROC-AUC 0.768, AP 0.736, and MCC 0.356. Host-bootstrap 95% intervals were 0.681–0.802 for AP, 0.718–0.822 for ROC-AUC, and 0.614–0.727 for balanced accuracy. Confusion matrix in FP, CP/KP order was [[106, 25], [66, 76]]. FP precision/recall were 0.616/0.809 and CP/KP precision/recall were 0.752/0.535.

## Calibration and abstention

Calibration-selection log loss was 0.564 uncalibrated, 0.558 sigmoid, and 0.549 isotonic. On test hosts, isotonic improved log loss from 0.5625 to 0.5557 and ten-bin ECE from 0.0632 to 0.0599. Brier score rose from 0.1914 to 0.1915. The fitted conformal nonconformity threshold was 0.7333 at nominal 90% host coverage. Test host-simultaneous coverage was 94.9%. The combined support and prediction-set rules accepted 103 of 273 test examples, with 12.6% error among accepted cases. Eleven rows were outside the support box and 170 rows were abstentions overall. Entropy describes the calibrated class distribution and is unrelated to orbital-period measurement uncertainty.

## Explainability and external benchmarks

Mean absolute SHAP on the calibrated probability scale was 0.086 for log depth, 0.085 for log duty cycle, and 0.081 for log period over 80 test rows. Contributions can change sign across signals. The example waterfalls include disagreements with the catalog, which is expected for a three-feature proxy.

| Reserved example | Independent check | TOI-origin result |
| --- | --- | --- |
| WASP-18 b / TOI-185.01 | NASA Planetary Systems lists WASP-18 b and its published period | 0.344 CP/KP probability; two-class set, abstain |
| TOI-236.01 / TIC 9727392 | MAST TESS-EBs lists a matched eclipse ephemeris at 4.534568 days | 0.500 CP/KP probability; two-class set, abstain |
| TOI-3127.01 / TIC 17361 | APC disposition and no matched default NASA Planetary Systems row | 0.800 conditional CP/KP prediction; no verified label or benchmark correctness claim |

The real EXOGEN WASP-18 detection had complete feature inputs and returned `insufficient_ml_evidence` because its BLS measurement origin is outside the validated model domain. Agent session `c8c5d912b390` recorded that abstention and retained `planet_like_candidate` from the scientific checks. [NASA WASP-18 record](https://exoplanetarchive.ipac.caltech.edu/overview/WASP-18) · [MAST TESS-EBs](https://stdatu.stsci.edu/hlsp/tess-ebs)

## Limitations

The training cohort reflects follow-up selection, label quality, and the complete-case filter. TOI measurement procedures can differ between catalog rows and from BLS summaries. TIC grouping prevents exact TIC overlap; it does not prove independence across nearby blends or cross-identifications. Coverage relies on similar host populations and does not transfer to unvetted candidates or other measurement pipelines. Marginal support checks are not a full multivariate shift detector. Three features cannot characterize eclipse shape, contamination, or astrophysical cause. See [architecture and commands](machine_learning_architecture.md).

