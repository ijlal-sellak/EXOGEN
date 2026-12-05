"""Harmonic comparison and bounded perturbation tests."""

from time import perf_counter

from astropy.timeseries import BoxLeastSquares
import numpy as np

from exogen.astronomy.detection_models import Candidate, DetectionSeries
from exogen.astronomy.preprocessing import _baseline
from exogen.astronomy.transit_detection import fold_transit, harmonic_label

from .events import odd_even
from .models import Investigation, TrialData, VerificationConfig, validate_candidate
from .photometry import event_windows, measure_depth, outcome, primary_mask


def harmonics(series: DetectionSeries, candidate: Candidate, alternatives: tuple[Candidate, ...],
              config: VerificationConfig, parity: Investigation | None = None) -> Investigation:
    """Compare fixed ephemerides and inspect remaining dips after subtracting the primary."""
    started = perf_counter()
    if parity is None:
        parity = odd_even(series, candidate, config, alternatives)
    if parity.identifier != "odd_even":
        raise ValueError("Expected odd-even evidence.")
    parity_rows = parity.measurements.get("trials", [])
    primary_fold = fold_transit(series, candidate)
    baseline = float(np.ptp(series.time))
    rows = []
    for index, trial in enumerate((candidate, *alternatives)):
        validate_candidate(trial)
        support, covered = 0, 0
        duration = trial.duration_hours / 24
        for _, center, region in event_windows(series, trial):
            delta = series.time[region] - center
            depth = measure_depth(series.flux[region], series.flux_error[region], abs(delta) < duration / 2,
                                  abs(delta) >= .75 * duration, config.minimum_points)
            if depth is not None:
                covered += 1
                support += depth.snr >= config.event_snr
        mask = primary_mask(series, trial)
        residual = measure_depth(primary_fold.residuals, series.flux_error, mask, ~mask, config.minimum_points)
        residual_snr = residual.snr if residual else None
        ratio = harmonic_label(trial.period_days, candidate.period_days, baseline) if index else None
        parity_row = next((r for r in parity_rows if r["period_days"] == trial.period_days), {})
        inconsistent = bool(parity_row.get("alternating"))
        fraction = support / covered if covered else 0.
        eclipses_at_alternative = bool(ratio and residual_snr is not None
                                       and residual_snr > max(8., .25 * trial.depth_snr) and fraction >= .7)
        duplicate = bool(index and ratio and not eclipses_at_alternative)
        rows.append({"source_index": index, "period_days": trial.period_days, "relationship": ratio,
                     "bls_power": trial.bls_power, "reported_events": trial.observed_events,
                     "covered_events": covered, "events_with_dips": int(support), "dip_fraction": fraction,
                     "odd_even_significance": parity_row.get("significance"),
                     "alternating": inconsistent, "residual_depth": residual.value if residual else None,
                     "residual_depth_error": residual.error if residual else None,
                     "residual_formal_snr": residual_snr, "duplicate_explanation": duplicate,
                     "independent_residual_in_harmonic": eclipses_at_alternative})
    rows.sort(key=lambda row: (row["duplicate_explanation"], row["alternating"],
                               -row["dip_fraction"], -row["bls_power"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    primary = next(row for row in rows if row["source_index"] == 0)
    viable = [r for r in rows if r["independent_residual_in_harmonic"]]
    duplicates = sum(r["duplicate_explanation"] for r in rows)
    if not alternatives:
        status = "insufficient_data"
    elif viable:
        status = "supports"
    elif duplicates and primary["rank"] == 1 and primary["dip_fraction"] >= .7:
        status = "contradicts"
    else:
        status = "inconclusive"
    return outcome("harmonics", "H5", started,
                   "Phase 3 power, locally covered dips, parity and fixed-box residual checks.",
                   {"relationship_tolerance_in_rayleigh_bins": .25,
                    "residual_relative_snr_threshold": .25, "minimum_dip_snr": config.event_snr},
                   {"ranking": rows, "duplicate_count": duplicates, "primary_rank": primary["rank"],
                    "viable_harmonics": len(viable)},
                   "A harmonic retains substantial residual dips." if viable else
                   "Harmonics mostly explain the same dips as the primary." if duplicates else
                   "No duplicate harmonic was resolved.",
                   status, ("Residuals retain unmodeled ingress, egress, occultations and variability.",
                            "A residual dip at a fixed period is not an independent planet search.",
                            "Ranking is lexicographic, not a probability."),
                   "Dip and residual errors include formal uncertainty only.")


def robustness(data: TrialData, candidate: Candidate, alternatives: tuple[Candidate, ...],
               config: VerificationConfig) -> Investigation:
    """Refit fixed candidate neighborhoods under controlled, reproducible perturbations."""
    started = perf_counter()
    series = data.detrended
    validate_candidate(candidate)
    trials = (candidate, *alternatives)
    time = series.time
    span = float(np.ptp(time))
    base_duration = candidate.duration_hours / 24
    all_rows = np.ones(time.size, dtype=bool)
    cases = [("baseline", series, all_rows, (0.8, 1., 1.2)),
             ("duration_grid", series, all_rows, (.7, .85, 1.15, 1.3))]
    unavailable = []
    if data.normalized is None:
        unavailable = ["normalized"] + [f"detrend_{w:g}d" for w in config.robustness_windows_days]
    else:
        normalized = data.normalized
        cases.append(("normalized", normalized, all_rows, (.8, 1., 1.2)))
        for window in config.robustness_windows_days:
            trend = _baseline(time, normalized.flux, data.gap_cadences * series.metadata.cadence_seconds / 86400,
                              window)
            if np.all(trend == 1):
                unavailable.append(f"detrend_{window:g}d")
                continue
            alternate = DetectionSeries(series.metadata, time, normalized.flux / trend,
                                        normalized.flux_error / trend)
            cases.append((f"detrend_{window:g}d", alternate, all_rows, (.8, 1., 1.2)))
    center = np.median(time)
    cases.extend((("first_half", series, time <= center, (.8, 1., 1.2)),
                  ("second_half", series, time > center, (.8, 1., 1.2))))
    events = [(index, center) for index, center, region in event_windows(series, candidate)
              if np.count_nonzero(abs(time[region] - center) < base_duration / 2) >= config.minimum_points]
    rng = np.random.default_rng(config.seed)
    count = min(config.robustness_max_event_trials, len(events))
    for position in np.sort(rng.choice(len(events), count, replace=False)):
        index, center = events[position]
        omit = min(1.5 * base_duration, .45 * candidate.period_days)
        cases.append((f"leave_event_{index}_out", series, abs(time - center) >= omit, (.8, 1., 1.2)))

    rows = []
    baseline_row = None
    for name, variant, keep, factors in cases:
        t = variant.time[keep]
        if t.size < 30 or np.ptp(t) < 2 * candidate.period_days:
            unavailable.append(name)
            continue
        bls = BoxLeastSquares(t - t[0], variant.flux[keep], dy=variant.flux_error[keep])
        peaks = []
        for trial in trials:
            width = (trial.duration_hours / 24) * trial.period_days / span * .6
            grid = np.linspace(trial.period_days - width, trial.period_days + width, 25)
            durations = trial.duration_hours / 24 * np.array(factors)
            durations = durations[durations < grid[0]]
            if not durations.size:
                peaks.append(None)
                continue
            power = bls.power(grid, durations)
            best = int(np.argmax(power.power))
            peaks.append({"period_days": float(power.period[best]), "depth": float(power.depth[best]),
                          "formal_snr": float(power.depth_snr[best]), "power": float(power.power[best])})
        main = peaks[0]
        if main is None:
            unavailable.append(name)
            continue
        order = sorted((i for i, item in enumerate(peaks) if item is not None),
                       key=lambda i: peaks[i]["power"], reverse=True)
        rank = order.index(0) + 1
        if baseline_row is None:
            baseline_row = main
        dp = (main["period_days"] - baseline_row["period_days"]) / candidate.period_days
        dd = ((main["depth"] - baseline_row["depth"]) / baseline_row["depth"]
              if baseline_row["depth"] > 0 else None)
        stable = bool(rank == 1 and abs(dp) <= config.robustness_period_tolerance
                      and dd is not None and abs(dd) <= config.robustness_depth_tolerance)
        rows.append({"case": name, "observations": t.size, **main, "rank": rank, "candidate_order": order,
                     "period_fraction_change": dp, "depth_fraction_change": dd, "stable": stable,
                     "power_change": main["power"] - baseline_row["power"],
                     "formal_snr_change": main["formal_snr"] - baseline_row["formal_snr"],
                     "candidate_peaks": peaks})
    variants = [row for row in rows if row["case"] != "baseline"]
    stable_count = sum(row["stable"] for row in variants)
    if len(variants) < 3:
        status = "insufficient_data"
    elif stable_count / len(variants) >= .8:
        status = "contradicts"
    else:
        status = "supports"
    return outcome("robustness", "H4", started,
                   "Local BLS refits of the primary and Phase 3 alternatives across deterministic perturbations.",
                   {"seed": config.seed, "event_trials": config.robustness_max_event_trials,
                    "windows_days": list(config.robustness_windows_days),
                    "period_fraction_tolerance": config.robustness_period_tolerance,
                    "depth_fraction_tolerance": config.robustness_depth_tolerance},
                   {"cases": rows, "stable_variants": stable_count, "tested_variants": len(variants),
                    "unavailable": unavailable},
                   f"{stable_count} of {len(variants)} variants preserved rank, period and depth within thresholds.",
                   status, ("Refits search bounded neighborhoods rather than a fresh blind global grid.",
                            "Alternative detrending retains the original Phase 2 row and quality selections.",
                            "Subset SNR decreases with retained observations and is not compared as a probability."),
                   "Spread is a sensitivity diagnostic, not a confidence interval.")

