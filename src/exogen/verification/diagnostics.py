"""Secondary dips, out-of-eclipse variability, and correlated-noise diagnostics."""

from time import perf_counter

from astropy.timeseries import LombScargle
import numpy as np
from scipy.special import ndtr

from exogen.astronomy.detection_models import Candidate, DetectionSeries
from exogen.astronomy.transit_detection import orbital_phase

from .models import Investigation, VerificationConfig, validate_candidate
from .photometry import measure_depth, outcome, primary_mask


def secondary_eclipse(series: DetectionSeries, candidate: Candidate,
                      config: VerificationConfig) -> Investigation:
    """Scan eclipse locations with a local phase baseline after masking the primary."""
    started = perf_counter()
    validate_candidate(candidate)
    phase = orbital_phase(series.time, candidate.period_days, candidate.epoch_offset_days) % 1
    primary_width = candidate.duration_hours / (24 * candidate.period_days)
    usable = ~primary_mask(series, candidate, 1.3)
    widths = primary_width * np.array([.75, 1., 1.25])

    def fit(center: float, width: float) -> dict | None:
        if min(center, 1 - center) < .65 * primary_width + width / 2:
            return None
        offset = ((phase - center + .5) % 1) - .5
        inside = usable & (abs(offset) < width / 2)
        outside = usable & (abs(offset) >= .75 * width) & (abs(offset) <= 1.75 * width)
        if min(np.count_nonzero(outside & (offset < 0)),
               np.count_nonzero(outside & (offset > 0))) < config.minimum_points:
            return None
        depth = measure_depth(series.flux, series.flux_error, inside, outside, config.minimum_points)
        if depth is None:
            return None
        return {"phase": float(center), "depth": depth.value, "error": depth.error,
                "formal_snr": depth.snr, "duration_hours": float(width * candidate.period_days * 24),
                "in_box_points": int(inside.sum()),
                "observed_events": int(np.unique(np.rint(
                    (series.time[inside] - candidate.epoch_offset_days) / candidate.period_days - center
                )).size)}

    targeted = [x for width in widths if (x := fit(.5, width)) is not None]
    scanned = [x for phase_center in np.arange(config.secondary_phase_steps) / config.secondary_phase_steps
               for width in widths if (x := fit(phase_center, width)) is not None]
    # Keep targeted and exploratory families separate, with a two-family Bonferroni factor.
    def summarize(trials: list[dict]) -> dict | None:
        if not trials:
            return None
        best = max(trials, key=lambda trial: trial["formal_snr"]).copy()
        best["trials"] = len(trials)
        best["adjusted_white_noise_p"] = min(1., float(2 * len(trials) * ndtr(-best["formal_snr"])))
        best["passes_formal_screen"] = bool(best["adjusted_white_noise_p"] < config.secondary_alpha
                                            and best["observed_events"] >= 3)
        return best

    fixed, best = summarize(targeted), summarize(scanned)
    significant = [x for x in (fixed, best) if x and x["passes_formal_screen"]]
    strongest = max(significant, key=lambda x: x["formal_snr"], default=None)
    comparable = bool(strongest and strongest["depth"] >= .3 * max(candidate.depth_fraction, 1e-12))
    status = "supports" if comparable else ("inconclusive" if scanned or targeted else "insufficient_data")
    interpretation = ("A formal secondary dip has a substantial depth relative to the primary."
                      if comparable else "A shallow formal dip is compatible with an occultation or residual structure."
                      if strongest else "No secondary passed the formal multi-trial screen.")
    return outcome("secondary_eclipse", "H2", started,
                   "Three box durations at phase 0.5 and across phase with two-sided local baselines.",
                   {"alpha": config.secondary_alpha, "phase_grid": config.secondary_phase_steps,
                    "comparable_depth_fraction": .3},
                   {"targeted": fixed, "exploratory": best, "strongest": strongest,
                    "comparable_to_primary": comparable, "phase_trials": scanned},
                   interpretation, status,
                   ("Phase 0.5 is the circular-orbit timing expectation; the scan permits other phases.",
                    "Planetary occultations, orbital modulation and correlated systematics can make dips."),
                   "Formal one-sided Gaussian tails with Bonferroni trial counts; red noise is unmodeled.")


def out_of_eclipse(series: DetectionSeries, candidate: Candidate,
                   secondary: Investigation | None = None) -> np.ndarray:
    keep = ~primary_mask(series, candidate, 1.25)
    if secondary is not None:
        phase = orbital_phase(series.time, candidate.period_days, candidate.epoch_offset_days)
        for family in ("targeted", "exploratory"):
            best = secondary.measurements.get(family)
            if isinstance(best, dict) and best.get("passes_formal_screen"):
                offset = (phase - best["phase"] + .5) % 1 - .5
                keep &= abs(offset) >= 1.25 * best["duration_hours"] / (48 * candidate.period_days)
    return keep


def stellar_variability(series: DetectionSeries, candidate: Candidate, config: VerificationConfig,
                        secondary: Investigation | None = None) -> Investigation:
    """Compute a weighted, floating-mean Lomb–Scargle periodogram off eclipse."""
    started = perf_counter()
    keep = out_of_eclipse(series, candidate, secondary)
    time = series.time[keep]
    values: dict = {"n_out_of_eclipse": time.size}
    interpretation = "Too few off-eclipse cadences or too short an observing span."
    status = "insufficient_data"
    if time.size >= 30 and np.ptp(time) > 2 * config.variability_period_min_days:
        t = time - time[0]
        lower = 2 / t[-1]
        upper = 1 / config.variability_period_min_days
        ls = LombScargle(t, series.flux[keep], series.flux_error[keep])
        frequency, power = ls.autopower(minimum_frequency=lower, maximum_frequency=upper,
                                       samples_per_peak=6, method="fast")
        valid = np.isfinite(power)
        if np.any(valid):
            frequency, power = frequency[valid], power[valid]
            index = int(np.argmax(power))
            f = frequency[index]
            period = 1 / f
            sine = ls.model_parameters(f)[1:]
            amplitude = float(np.linalg.norm(sine))
            orbital = 1 / candidate.period_days
            nearest = min((orbital * m for m in (0.5, 1, 2, 3, 4)), key=lambda x: abs(f - x))
            commensurate = bool(abs(f - nearest) * t[-1] < 1)
            orbital_amplitude = (float(np.linalg.norm(ls.model_parameters(orbital)[1:]))
                                 if lower <= orbital <= upper else None)
            peak_power = float(power[index])
            fap_estimate = float(ls.false_alarm_probability(
                np.clip(peak_power, 0, 1), method="baluev",
                minimum_frequency=lower, maximum_frequency=upper))
            fap = fap_estimate if np.isfinite(fap_estimate) else None
            status = ("supports" if not commensurate and fap is not None and fap < .01
                      and amplitude >= .5 * max(candidate.depth_fraction, 0) else "inconclusive")
            interpretation = ("Peak is near an orbital frequency or harmonic."
                              if commensurate else "Off-eclipse variability is resolved under a white-noise null."
                              if status == "supports" else "No comparably strong non-orbital peak supports variability.")
            values.update(frequency_per_day=frequency.tolist(), power=power.tolist(),
                          dominant_period_days=float(period), period_to_transit_ratio=float(period / candidate.period_days),
                          dominant_power=peak_power, sinusoidal_semiamplitude=amplitude,
                          orbital_frequency_semiamplitude=orbital_amplitude, orbit_related=commensurate,
                          white_noise_baluev_fap_estimate=fap)
    return outcome("stellar_variability", "H3", started, "Weighted Lomb–Scargle with eclipse masks.",
                   {"minimum_period_days": config.variability_period_min_days, "samples_per_peak": 6},
                   values, interpretation, status,
                   ("Orbital modulation, spots, pulsations, aliases and spacecraft trends can overlap.",
                    "A sinusoid is not a physical identification of rotation."),
                   "Baluev false-alarm estimate assumes an independent Gaussian null; not a transit FAP.")


def noise_analysis(series: DetectionSeries, candidate: Candidate, config: VerificationConfig,
                   secondary: Investigation | None = None) -> Investigation:
    """Measure off-eclipse RMS, time-averaging beta and gap-safe lag correlation."""
    started = perf_counter()
    keep = out_of_eclipse(series, candidate, secondary)
    time = series.time[keep]
    flux = series.flux[keep]
    cadence = series.metadata.cadence_seconds / 86400
    values: dict = {"off_eclipse_points": time.size}
    status, interpretation = "insufficient_data", "Too few off-eclipse cadences."
    if time.size >= 30:
        residual = flux - np.mean(flux)
        rms = float(np.sqrt(np.mean(residual**2)))
        mad = float(1.4826 * np.median(abs(flux - np.median(flux))))
        diffs = np.diff(time)
        adjacent = diffs < 1.5 * cadence
        left, right = residual[:-1][adjacent], residual[1:][adjacent]
        lag = float(np.corrcoef(left, right)[0, 1]) if min(left.size, right.size) >= 3 and min(
            np.std(left), np.std(right)) > 0 else None
        rows = []
        observing_segments = np.searchsorted(
            series.time[1:][np.diff(series.time) > 10 * cadence], time, side="right")
        for hours in sorted({.25, .5, 1., float(candidate.duration_hours), 3., 4.}):
            width = hours / 24
            means, counts = [], []
            for group in np.unique(observing_segments):
                segment = observing_segments == group
                ids = np.floor((time[segment] - time[segment][0]) / width).astype(int)
                n = np.bincount(ids)
                valid = n >= max(3, width / cadence * .5)
                means.extend(np.bincount(ids, weights=residual[segment])[valid] / n[valid])
                counts.extend(n[valid])
            if len(means) >= 5 and rms > 0:
                measured = float(np.std(means, ddof=1))
                white = float(rms * np.sqrt(np.mean(1 / np.asarray(counts))))
                rows.append({"hours": hours, "rms": measured, "white_rms": white, "beta": measured/white,
                             "bins": len(means)})
        duration_bin = next((r for r in rows if r["hours"] == candidate.duration_hours), None)
        beta = duration_bin["beta"] if duration_bin else None
        positions = series.time[1:][np.diff(series.time) > 10 * cadence]
        window = float(abs(np.mean(np.exp(2j * np.pi * (series.time - series.time[0])
                                          / candidate.period_days)))**2)
        values.update(rms=rms, mad=mad, lag_one_correlation=lag, time_binned=rows, duration_beta=beta,
                      gaps=positions.tolist(), transit_coverage=candidate.transit_coverage,
                      sampling_window_power=window, formal_depth_snr=candidate.depth_snr,
                      noise_adjusted_snr_proxy=(candidate.depth_snr * min(
                          1., float(np.median(series.flux_error[keep])) / rms) / max(1., beta)
                          if beta is not None and rms > 0 else None))
        status = "supports" if beta is not None and beta >= config.red_beta_threshold else "inconclusive"
        interpretation = ("Transit-timescale scatter exceeds white-noise scaling, supporting correlated noise as a contributor."
                          if status == "supports" else "No large transit-timescale noise excess was resolved.")
    return outcome("noise_analysis", "H4", started, "Off-eclipse scatter and unequal-count time-bin scaling.",
                   {"red_beta_threshold": config.red_beta_threshold, "gap_cadences": 10},
                   values, interpretation, status,
                   ("Intrinsic variability can inflate beta; this does not identify an instrumental cause.",
                    "The adjusted SNR is a diagnostic, not a calibrated detection significance."),
                   "Beta and lag correlation are descriptive point estimates.")

