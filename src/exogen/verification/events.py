"""Odd/even tests and individual transit consistency."""

from time import perf_counter

import numpy as np

from exogen.astronomy.detection_models import Candidate, DetectionSeries

from .models import Investigation, VerificationConfig, validate_candidate
from .photometry import Depth, event_windows, measure_depth, outcome


def odd_even(series: DetectionSeries, candidate: Candidate, config: VerificationConfig,
             alternatives: tuple[Candidate, ...] = ()) -> Investigation:
    """Compare event-level means of local depths at even and odd event indices."""
    started = perf_counter()

    def measure_trial(trial: Candidate) -> dict:
        validate_candidate(trial)
        groups = [[], []]
        duration = trial.duration_hours / 24
        for index, center, region in event_windows(series, trial):
            offsets = series.time[region] - center
            distance = abs(offsets)
            inside = distance < duration / 2
            outside = distance >= .75 * duration
            if not (np.any(outside & (offsets < 0)) and np.any(outside & (offsets > 0))):
                continue
            depth = measure_depth(series.flux[region], series.flux_error[region],
                                  inside, outside, config.minimum_points)
            if depth is not None:
                groups[index % 2].append(depth)
        row = {"period_days": trial.period_days, "even_events": len(groups[0]),
               "odd_events": len(groups[1]), "significance": None,
               "effect_fraction": None, "alternating": False, "both_groups_dip": False}
        if min(map(len, groups)) < config.minimum_group_events:
            return row
        def summary(group):
            values = np.array([d.value for d in group])
            return Depth(float(values.mean()), max(float(values.std(ddof=1) / np.sqrt(len(group))),
                                                   float(np.linalg.norm([d.error for d in group]) / len(group))))

        even, odd = map(summary, groups)
        sigma = float(abs(even.value - odd.value) / np.hypot(even.error, odd.error))
        fraction = abs(even.value - odd.value) / max(abs(even.value), abs(odd.value), 1e-12)
        row.update(even_depth=even.value, odd_depth=odd.value, even_error=even.error,
                   odd_error=odd.error, significance=sigma, effect_fraction=fraction,
                   alternating=sigma >= config.odd_even_sigma and fraction >= config.odd_even_min_fraction,
                   both_groups_dip=min(even.snr, odd.snr) >= config.event_snr)
        return row

    rows = [measure_trial(trial) for trial in (candidate, *alternatives)]
    primary = rows[0]
    if primary["significance"] is None:
        status, interpretation = "insufficient_data", "Too few locally measured events in both parity groups."
    elif primary["alternating"] and primary["both_groups_dip"]:
        status, interpretation = "supports", "Both parity groups dip, with a resolved alternating depth."
    elif primary["alternating"]:
        status, interpretation = "inconclusive", "The parity groups differ, but one lacks a resolved dip."
    elif primary["both_groups_dip"]:
        status, interpretation = "contradicts", "The measured parity groups lack a large alternating depth."
    else:
        status, interpretation = "inconclusive", "The parity groups lack independently resolved dips."
    return outcome("odd_even", "H2", started, "Disjoint event-local weighted in/out depth means.",
                   {"sigma_threshold": config.odd_even_sigma,
                    "effect_fraction_threshold": config.odd_even_min_fraction,
                    "minimum_events_per_group": config.minimum_group_events},
                   {"trials": rows}, interpretation, status,
                   ("Equal-depth binaries and blended systems can pass.",
                    "Alternation can also reflect an incorrect trial period."),
                   "Group errors use the larger of propagated measurement error and event-to-event scatter.")


def _shape(time, flux, error, duration: float, cadence: float) -> tuple[str, float, float]:
    """Compare symmetric trapezoids while fitting width independently of the event box."""
    exposure = time[:, None] + cadence * np.linspace(-.5, .5, 7)
    ingress = np.array([0., .125, .25, .375, .5])
    measured = flux / error
    fits = []
    for width in duration * np.array([.75, 1., 1.25, 1.5]):
        radius = np.abs(exposure / width)
        for fraction in ingress:
            profile = (radius < .5) if fraction == 0 else np.clip((.5 - radius) / fraction, 0, 1)
            design = np.column_stack((np.ones(time.size), -profile.mean(axis=1))) / error[:, None]
            coeffs = np.linalg.lstsq(design, measured, rcond=None)[0]
            fits.append((float(np.sum((measured - design @ coeffs) ** 2)), width, fraction))
    flat = min(fit for fit in fits if fit[2] <= .25)
    pointed = min(fit for fit in fits if fit[2] >= .375)
    delta = pointed[0] - flat[0]
    kind = "flat_bottom" if delta >= 9 else "pointed" if delta <= -9 else "unresolved"
    _, width, fraction = min(flat, pointed)
    return kind, float(width * fraction * 24), delta


def transit_consistency(series: DetectionSeries, candidate: Candidate,
                        config: VerificationConfig) -> Investigation:
    """Fit event-local boxes only when coverage resolves both baseline sides and transit."""
    started = perf_counter()
    validate_candidate(candidate)
    duration = candidate.duration_hours / 24
    cadence = series.metadata.cadence_seconds / 86400
    rows = []
    for index, center, region in event_windows(series, candidate):
        t = series.time[region] - center
        flux, error = series.flux[region], series.flux_error[region]
        nominal = abs(t) < duration / 2
        count = int(nominal.sum())
        positions = np.histogram(t[nominal], bins=8, range=(-duration/2, duration/2))[0]
        coverage = min(1., count * cadence / duration, np.count_nonzero(positions) / 8)
        row = {"index": index, "predicted_time": center, "observed_time": None,
               "timing_residual_minutes": None, "depth": None, "depth_error": None,
               "duration_hours": None, "shoulder_to_core_depth_ratio": None,
               "shape": "unresolved", "symmetric_ingress_egress_hours": None, "shape_delta_chi2": None,
               "coverage": coverage, "in_transit_points": count,
               "valid_points": t.size, "state": "missing" if count == 0 else "partial"}
        baseline = abs(t) >= 1.0 * duration
        if (coverage < config.event_min_coverage or
            min(np.count_nonzero(baseline & (t < 0)), np.count_nonzero(baseline & (t > 0)))
                < config.minimum_points):
            rows.append(row)
            continue
        best = None
        for shift in np.linspace(-duration / 4, duration / 4, 11):
            for width in duration * np.array([.75, 1, 1.25]):
                inside = abs(t - shift) < width / 2
                depth = measure_depth(flux, error, inside, baseline, config.minimum_points)
                if depth is not None and (best is None or depth.snr > best[0].snr):
                    best = (depth, float(shift), float(width))
        if best is not None:
            depth, shift, width = best
            row.update(depth=depth.value, depth_error=depth.error, state="weak")
            if depth.snr >= config.event_snr:
                boundary = abs(shift) >= duration / 4 * .999
                row.update(state="boundary" if boundary else "fit", duration_hours=width * 24)
                centered = abs(t - shift)
                core = measure_depth(flux, error, centered < width / 4, baseline,
                                     config.minimum_points)
                shoulder = measure_depth(flux, error, (centered >= width / 4) & (centered < width / 2),
                                         baseline, config.minimum_points)
                if core and shoulder and core.snr >= config.event_snr:
                    row["shoulder_to_core_depth_ratio"] = shoulder.value / core.value
                if not boundary:
                    row.update(observed_time=center + shift, timing_residual_minutes=shift * 1440)
                    if width / cadence >= 8 and min(np.count_nonzero((t - shift < 0) & nominal),
                                                    np.count_nonzero((t - shift > 0) & nominal)) >= 3:
                        kind, ingress, delta = _shape(t - shift, flux, error, duration, cadence)
                        row.update(shape=kind, symmetric_ingress_egress_hours=ingress, shape_delta_chi2=delta)
        rows.append(row)
    fit = [row for row in rows if row["state"] in ("fit", "boundary")]
    timing = np.array([row["timing_residual_minutes"] for row in fit if row["state"] == "fit"])
    depths = np.array([row["depth"] for row in fit])
    shapes = np.array([row["shoulder_to_core_depth_ratio"] for row in fit
                       if row["shoulder_to_core_depth_ratio"] is not None])
    shape_counts = {key: sum(row["shape"] == key for row in fit) for key in ("flat_bottom", "pointed", "unresolved")}
    shape_profile = next((key for key in ("flat_bottom", "pointed")
                          if shape_counts[key] >= 3 and shape_counts[key] >= 2 * len(fit) / 3), "unresolved")
    median = float(np.median(depths)) if depths.size else None
    mad = float(1.4826 * np.median(abs(depths - median))) if depths.size else None
    supported_fraction = len(fit) / max(1, sum(row["state"] not in ("missing", "partial") for row in rows))
    consistency = bool(len(fit) >= 3 and supported_fraction >= .7 and mad <= .35 * median)
    if len(fit) < 3:
        status = "insufficient_data"
    else:
        status = "supports" if consistency else "inconclusive"
    return outcome("transit_consistency", "H1", started,
                   "Event-local weighted box grid with nominal cadence and phase-bin coverage checks.",
                   {"coverage_threshold": config.event_min_coverage, "formal_snr_threshold": config.event_snr,
                    "timing_grid_step_minutes": duration * .05 * 1440},
                   {"events": rows, "predicted": len(rows), "measured_dips": len(fit),
                    "missing": sum(r["state"] == "missing" for r in rows),
                    "partial": sum(r["state"] == "partial" for r in rows),
                    "weak": sum(r["state"] == "weak" for r in rows),
                    "timing_boundary": sum(r["state"] == "boundary" for r in rows),
                    "median_depth": median, "depth_mad": mad, "measured_dip_fraction": supported_fraction,
                    "timing_rms_minutes": float(np.sqrt(np.mean(timing**2))) if timing.size else None,
                    "shape_events": shapes.size, "shape_profile": shape_profile, "shape_counts": shape_counts,
                    "shape_ratio_mad": float(1.4826 * np.median(abs(shapes - np.median(shapes))))
                    if shapes.size else None,
                    "duration_grid_counts": {str(factor): int(sum(
                        np.isclose(r["duration_hours"], duration * 24 * factor)
                        for r in fit)) for factor in (.75, 1., 1.25)}},
                   "Repeated local dips with comparable depths." if consistency else
                   "Event coverage or consistency does not establish repeated comparable dips.",
                   status, ("Boundary timing estimates are withheld.",
                            "Symmetric cadence-integrated ingress/egress templates probe coarse shape, not physical geometry.",
                            "Timing scatter is descriptive and cannot establish TTVs."),
                   "Depth errors are formal. Timing grid resolution is not a timing uncertainty.")

