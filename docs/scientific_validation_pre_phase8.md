# EXOGEN scientific robustness validation before Phase 8

## TIC 9727392 development diagnostic

In archived session `da8fc42da68f`, weighted BLS recovered a 4.53447896-day periodic signal with six covered events, a 21,623 ppm box depth, a 4-hour box duration and formal SNR 255.6. Those measurements support a periodic signal. The old rule promoted that signal to `planet_like_candidate` after the required tools completed.

| Diagnostic | Archived finding | What the measurement constrains |
| --- | --- | --- |
| Odd/even | At the selected period, 3 even and 3 odd events were consistent at 0.63 formal sigma. At the 2.267115-day half period, the two measured groups were about 21,900 and 1,189 ppm. | Agreement at the full period tests consecutive primary events. The half-period groups show the unequal primary and secondary dips. |
| Secondary eclipses | Both the phase-0.5 trial and the free-phase scan peaked at phase 0.5, with a 1,145 ppm depth, six contributing orbits and formal SNR 11.0. | The old 30%-of-primary depth threshold left this roughly 5.3%-of-primary dip inconclusive. The scan already searched non-circular phases. |
| Shape and duration | All six local boxes selected the same 4-hour grid width. Median shoulder/core depth ratio was about 0.881. | The archived ratio overlaps the comparison transits. The box fits do not independently measure ingress or egress or establish source geometry. |
| Harmonics | The primary ranked first and six alternatives were marked duplicate explanations. | The nearby half-period trial did not supply a sufficiently large independent box-subtraction residual. That result concerns the period choice. |
| Stellar variability | No comparably strong non-orbital peak supported the variability hypothesis. | This reduces support for variability as the dominant signal source. |
| Correlated noise and robustness | Transit-scale beta was 1.96. All 13 perturbations retained the rank, period and depth within tolerance. | Stability establishes repeatability under the tested perturbations. Correlated noise remains relevant to the significance of shallow structure. |

The key aggregation error was accepting any `inconclusive` secondary result as a positive planet-like gate. The archived H2 summary also called the binary hypothesis contradicted based on E005, the agreement between consecutive primary events. The revised summary keeps that finding as a constraint on alternation and leaves unequal primary and secondary eclipses possible. The decision and evidence records show that the deterministic fallback executed the tools and the final scientific rules produced the verdict. [Original report](../reports/dashboard/live/da8fc42da68f/research_report.md) · [Evidence ledger](../reports/dashboard/live/da8fc42da68f/evidence_ledger.json) · [Decision trace](../reports/dashboard/live/da8fc42da68f/decision_trace.json)

## Rule changes

- Keep the separate phase-0.5 and free-phase families. Compare secondary dips using local, two-sided baselines in each sufficiently covered orbit. Estimate uncertainty from the larger of propagated errors and event-to-event scatter. Apply a one-sided Student-t test and a two-family Bonferroni correction over each family's trials. Require the dip to be positive in more than three quarters of the measured events.
- Separate a repeatable shallow secondary, a substantial repeatable secondary, and an adequately covered search without either a repeatable or a substantial unresolved dip. A shallow repeatable secondary leaves planetary occultation, blended eclipses and a stellar companion photometrically plausible.
- Measure odd/even means from independent event windows and include between-event scatter in the uncertainty. Keep harmonic and stability measurements as supporting diagnostics. Parity on a derived half-period tests the same signal as the phase-0.5 secondary and does not by itself establish an independent discovery.
- Compare cadence-integrated symmetric trapezoids over a width grid independent of the best event box. Resolve a flat-bottom or pointed profile only with sufficient cadence and consistent preference in at least three events and at least two thirds of the measured events. Per-event symmetric ingress/egress values are grid estimates. They are neither separate ingress and egress measurements nor physical transit fits.
- Gate `planet_like_candidate` on resolved flat-bottom morphology, repeatable and stable primary events, usable parity and secondary screens, and completed variability and harmonic checks. Unresolved secondary or shape evidence permits an inconclusive assessment. Substantial secondary evidence requires corroboration before a suspected false positive assessment.
- Preserve the blind freeze before any external period comparison. Target names, known dispositions and published ephemerides do not enter these scientific rules.

Event-level scatter captures some within-orbit cadence correlation. Coherent systematics across orbits can still invalidate the t approximation. The shape contrast uses formal cadence uncertainties and repeated events to mitigate, with no exact false-alarm interpretation. Flat-bottom morphology is compatible with some binaries. Single-sector aperture photometry alone cannot identify the dimming source. The conditional period intervals describe the selected BLS peak and do not span alternative harmonics.

## Gemini fallback

Across the five benchmark targets' archived Gemini sessions listed below there were seven 429 `RESOURCE_EXHAUSTED`, two 503 `UNAVAILABLE`, and two 504 `DEADLINE_EXCEEDED` rejections. WASP-18 also recorded two successful Gemini responses with the same configured model. These traces show quota or rate pressure, service unavailability and deadline failures. They do not identify which quota triggered a 429. There were no structured-response or model-not-found rejections in those five traces. [WASP-18](../reports/dashboard/live/3da213bcf31b/decision_trace.json) · [WASP-19](../reports/dashboard/live/80163a51f863/decision_trace.json) · [WASP-12](../reports/dashboard/live/b64645c0a5cc/decision_trace.json) · [HD 189733](../reports/dashboard/live/a26365ea223b/decision_trace.json) · [TIC 9727392](../reports/dashboard/live/da8fc42da68f/decision_trace.json)

The graph keeps its bounded application-level retry count. It backs off for transient failures, respects numeric `Retry-After` values within its eight-second wait bound, and skips retries that would exceed that bound or the remaining runtime. The provider traces and JSON report expose the reason, HTTP status and retry decision. Deterministic fallback remains available. [Gemini troubleshooting](https://ai.google.dev/gemini-api/docs/troubleshooting)

A live Gemini probe returned two 429s with a recorded two-second wait between attempts. It switched to deterministic policy and acquired the supplied WASP-18 photometry before reaching the deliberately capped one-tool budget. [Live probe trace](../reports/scientific_validation/gemini_probe/4a481bbb81a3/decision_trace.json)

## Blind validation design

TIC 9727392 and the four previously inspected planets form the development recurrences. The external holdouts were prespecified as the first three distinct TIC identifiers in increasing order from the local TESS-EBs v1.0 snapshot with sector 2 coverage and a catalog period of 0.6 to 5 days, excluding development targets. This defers catalog period and epoch comparisons until all blind runs have finished. The TESS-EBs catalog uses BJD minus 2457000 for the primary epoch. This small catalog-selected sample is a stress test on independently labeled binaries. Its reference catalog also includes TESS photometry, so it is not an independent instrument test. [MAST TESS-EBs](https://stdatu.stsci.edu/hlsp/tess-ebs) · [Catalog paper and time definition](https://doi.org/10.3847/1538-4365/ac324a)

The development recurrences use the actual archived sector photometry and recompute the BLS search and verification. Holdouts acquire MAST sector-2 light curves through the standard loader. Science runs use the same deterministic agent with published-reference comparison disabled until after the blind outputs are recorded. The external audit records period ratios and primary-phase offsets, which should be considered together when deciding whether the same signal was recovered. The benchmark does not change ML V1 inference or the experimental status of Photometric V2. Archived V2 features predate the updated verification diagnostics.

## Results

| Target | Cohort | Sector | Blind period (days) | Conditional 95% period interval (days) | Assessment | Stop |
| --- | --- | ---: | ---: | --- | --- | --- |
| WASP-18 | Development | 2 | 0.94145852 | [0.94144937, 0.94146871] | `inconclusive` | `insufficient_evidence` |
| WASP-19 | Development | 9 | 0.78884526 | [0.78882421, 0.78886545] | `planet_like_candidate` | `sufficient_evidence` |
| WASP-12 | Development | 20 | 1.09141999 | [1.09139182, 1.09144740] | `inconclusive` | `insufficient_evidence` |
| HD 189733 | Development | 41 | 2.21857150 | [2.21854587, 2.21859263] | `planet_like_candidate` | `sufficient_evidence` |
| TIC 9727392 | Development binary | 2 | 4.53447896 | [4.53420880, 4.53477773] | `inconclusive` | `insufficient_evidence` |
| TIC 8989778 | Held-out binary | 2 | 0.61280010 | [0.61251994, 0.61313158] | `inconclusive` | `insufficient_evidence` |
| TIC 9054370 | Held-out binary | 2 | 1.59499823 | [1.59494582, 1.59505880] | `inconclusive` | `insufficient_evidence` |
| TIC 9209932 | Held-out binary | 2 | 3.52223198 | [3.52046588, 3.52397358] | `inconclusive` | `insufficient_evidence` |

TIC 9727392 had six events and the coarse shape test found a flat bottom in all six. Each local box selected 4 hours. The symmetric trapezoid estimated 0.625 hours per slope in five events and 1.25 hours in one. The phase-0.5 dip repeated at 1,139 ppm with an event-level, trial-adjusted p-value of 0.000334. That secondary prevented a planet-like verdict. WASP-18 and WASP-12 show the sensitivity cost of the same rule. Their repeatable phase-0.5 dips were 370 and 443 ppm, respectively, and their single-sector photometry received inconclusive assessments.

All three held-out binaries received inconclusive assessments. The ephemerides of TIC 8989778 and TIC 9209932 matched the catalog period and lay within 0.011 cycles of the catalog primary. TIC 9054370 returned half the catalog orbital period of 3.18995946 days and folded near the catalog secondary phase. Its narrow conditional bootstrap interval around the detected peak does not account for that orbital alias. This sample shows that the new gate avoided planet-like verdicts in three additional binary cases. It does not establish binary-classification recall or a survey false-positive rate.

[Machine-readable results and per-session report links](../reports/scientific_validation/pre_phase8_final/summary.json) · [Frozen cohort and catalog hash](../reports/scientific_validation/pre_phase8_final/cohort.json) · [New TIC 9727392 report](../reports/scientific_validation/pre_phase8_final/9727392/581321475a56/research_report.md)

A follow-up audit encountered MAST acquisition failures on the three holdouts, and four planet jobs timed out during the parallel saved-photometry replay. A subsequent serial rerun completed all eight blind freezes and reproduced every period, conditional interval, assessment and stop reason in the table. The revised TIC 9727392 summary reports H2 as unresolved. [MAST audit](../reports/scientific_validation/pre_phase8_audit/summary.json) · [Complete serial replay](../reports/scientific_validation/pre_phase8_serial/summary.json) · [TIC 9727392 hypothesis summary](../reports/scientific_validation/pre_phase8_serial/9727392/398d5bcd7cdd/hypotheses.json)

## Automated validation

The complete Python suite passed with 96 tests passed and two skipped. The synthetic cases include a repeatable secondary away from phase 0.5, a single dip that passes the pooled formal screen without repeating, a repeatable shallow secondary, a pointed primary, and bounded provider retries. Both frontend unit tests and all seven Chrome tests passed, including the real engine investigation. Earlier browser attempts saw API and MAST availability failures. The complete passing rerun used the production preview and an API process with working MAST access. TypeScript, ESLint, the production bundle and `pip check` passed. The production build reported its large-chunk warning.

## Reproduction

From the repository root with the existing environment and archived inputs:

```powershell
.\.venv\Scripts\python.exe -m exogen.verification.regression --output reports/scientific_validation/pre_phase8_reproduction --workers 3
.\.venv\Scripts\python.exe -m pytest -q --tb=short --basetemp .pytest_cache/pre-phase8
.\.venv\Scripts\python.exe -m pip check
```

If MAST is unavailable, add `--replay-holdouts reports/scientific_validation/pre_phase8_final` to use saved sector photometry from the recorded holdout run. The replay recomputes blind detection and verification, then performs the catalog audit after freeze.

With the API and Vite servers running, use PowerShell from `app/observatory`:

```powershell
npm.cmd run typecheck
npm.cmd run lint
npm.cmd test
npm.cmd run build
$env:EXOGEN_CHROME = "C:\Program Files\Google\Chrome\Application\chrome.exe"
$env:EXOGEN_E2E_LIVE = "1"
npm.cmd run test:browser
```

## Modified files

- Verification and evaluation: `src/exogen/verification/{diagnostics,events,evidence,regression}.py`, `src/exogen/tools/science.py`.
- Agent policy, provider and reporting: `src/exogen/agents/{graph,policy,providers,report}.py`.
- Dashboard status: `app/observatory/src/Mission.tsx`.
- Automated regression: `tests/{test_agent,test_gemini_provider,test_verification}.py` and `app/observatory/e2e/observatory.spec.ts`.
- Scientific report: `docs/scientific_validation_pre_phase8.md`. Generated benchmark reports and traces are under `reports/scientific_validation/`.
