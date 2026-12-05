# Scientific verification

## Run

From the repository root in PowerShell, generate the Phase 2 and Phase 3 inputs if needed, then run the local verification. It needs no network access.

```powershell
.\.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider
.\.venv\Scripts\python.exe -m exogen.verification.pipeline --target "WASP-18" --input data/processed/tic100100827_sector02.csv --detection reports/detection/wasp18_detection.json
```

Use `--quality-report` for a custom Phase 2 report, and `--output-dir` or `--figures-dir` for separate runs. The CLI help lists threshold, detrending, leave-one-out, and seed options. The code validates the Phase 2 CSV and quality-report SHA-256 hashes against the detection report and checks target, row count, sector, and time metadata. Reports are written under `reports/verification/` and plots under `reports/figures/verification/` by default.

## Interfaces and methods

`exogen.verification.registry.TOOLS` provides seven individually callable functions and descriptors of their required inputs, preconditions, cost, failure conditions, and JSON output schema. Tools accept the Phase 3 `DetectionSeries` and `Candidate` plus a `VerificationConfig`. Robustness additionally accepts `TrialData` with the paired normalized and detrended series. `verify` orchestrates the functions and never takes a catalog period as input. The report attaches the previously retrieved benchmark separately.

- **Odd/even** groups events by the integer nearest (time − epoch) / period, so missing events do not flip parity. For each event, depth is the weighted outside mean minus the weighted inside mean. Variances from the disjoint means are added, then event depths are pooled by parity. Default alternation requires 5 formal sigma and a difference of at least 15% of the deeper group. Both groups must have resolved dips to support alternating eclipses at the primary period.
- **Secondary search** masks primary transits, fits boxes against two-sided local phase baselines over three widths, and reports phase 0.5 separately from the exploratory scan. The one-sided Gaussian tail is Bonferroni-adjusted for valid box trials and two search families. This is a formal white-noise screen. Red noise and phase structure can cause formally significant results. An occultation can be planetary. [NASA Kepler vetting methodology](https://doi.org/10.1088/2041-8205/713/2/L103)
- **Event consistency** checks coverage using cadence counts and occupied phase bins. The local grid varies center and duration. Timing is withheld for boundary fits. Shoulder-to-core depth ratios and fitted duration distributions give coarse shape diagnostics. Scatter in fitted times is descriptive.
- **Variability** uses weighted floating-mean Lomb–Scargle after masking primary and detected secondary windows. The Baluev estimate is conditional on an independent Gaussian null. The sinusoidal amplitude and proximity to orbital harmonics help interpret the peak. They do not determine stellar rotation. [Astropy Lomb–Scargle documentation](https://docs.astropy.org/en/stable/timeseries/lombscargle.html)
- **Harmonics** compare BLS likelihood, parity, fraction of covered events with dips and residual depth after removing the primary box. Rank by nonduplicate status, parity, dip fraction, and BLS likelihood. A duplicate represents an explanation of the same data. Residual peaks can still reflect box-model mismatch.
- **Noise** measures off-eclipse RMS, scaled MAD and nearest-cadence lag correlation. The measured sample standard deviation of time-bin means divided by white-noise scaling from each bin's actual sample count gives beta. The noise-adjusted SNR proxy scales the formal SNR by the median formal error relative to measured RMS, capped at unity, and divides by at least unity beta. It does not estimate a transit false-alarm probability.
- **Robustness** switches from detrended to normalized photometry, applies Phase 2 gap-aware baseline estimation with alternate windows, changes the duration grid, splits the observations by time, and leaves selected transit windows out using the configured seed. Local BLS refits compare the primary with the same alternate period neighborhoods. Reported changes in period, depth, strength, and rank quantify sensitivity around the Phase 3 hypotheses.

## Assessment and limitations

Each result gives a hypothesis, method, parameters, measurements, uncertainty statement, status, limitations and run time. The planet-like category requires repeatable local dips, perturbation stability, clean primary parity, no comparable secondary in the completed search, and evidence against competing harmonics. Suspected false positive requires corroborated alternating eclipses. Mixed or missing evidence leads to an inconclusive or insufficient-evidence result. The rules do not turn statuses into probabilities.

## WASP-18 sector 2 results

The blind disposition was **planet-like candidate**. Of 29 predicted events, 27 met the stricter local fit criteria, one was missing, and one was partial. Event depth MAD was 144.4 ppm. The primary even and odd depths were 9,776.1 and 9,723.6 ppm, a 1.69 formal sigma difference. The half-period had a 424.6 formal sigma alternation with this event-local measurement, and all seven related alternatives were ranked as duplicate explanations.

The targeted and exploratory secondary searches both selected phase 0.5, with a 2.5-hour box depth of 372.9 ± 14.8 ppm (formal). This shallow dip is compatible with an occultation or residual phase structure. The dominant off-eclipse period was 0.471162 days, near half the transit period, with 202.9 ppm semiamplitude. Off-eclipse RMS was 568.3 ppm and the two-hour beta was 2.38. The noise-adjusted SNR proxy was about 275, compared with a formal Phase 3 depth SNR of 686. All 17 perturbations kept the primary ranked first within the configured period and depth tolerances.

One TESS sector cannot establish the astrophysical source of the dips. Correlated noise, blending, pixel offsets, eccentric occultations, and detrending effects remain possible. Additional sectors, TESS pixel difference imaging, neighbor photometry, and spectroscopy are useful follow-up investigations. Catalog agreement is shown separately from the blind conclusion.

