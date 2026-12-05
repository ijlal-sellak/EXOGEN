"""Blind, weighted Box Least Squares search of a Phase 2 light curve."""

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
from time import perf_counter

from astropy.timeseries import BoxLeastSquares
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from exogen.config import Settings
from exogen.logging import configure_logging

from .detection_models import (
    Candidate, DetectionResult, DetectionSeries, FoldedTransit, PeriodUncertainty,
    SearchConfig, load_detection_series,
)
from .models import FloatArray

logger = logging.getLogger("exogen.astronomy.transit_detection")


def orbital_phase(time: FloatArray, period: float, epoch: float) -> FloatArray:
    """Return phase in cycles on [-0.5, 0.5), with transit centered at zero."""
    return ((time - epoch) / period + 0.5) % 1 - 0.5


def _event_coverage(
    time: FloatArray, period: float, epoch: float, duration: float,
) -> tuple[int, int, int]:
    inside = np.abs(orbital_phase(time, period, epoch)) < duration / (2 * period)
    event = np.rint((time[inside] - epoch) / period).astype(int)
    first = int(np.ceil((time[0] - epoch) / period))
    last = int(np.floor((time[-1] - epoch) / period))
    _, counts = np.unique(event[(event >= first) & (event <= last)], return_counts=True)
    return int(np.count_nonzero(counts >= 2)), max(0, last - first + 1), int(inside.sum())


def _candidate(series: DetectionSeries, config: SearchConfig, power, index: int) -> Candidate:
    period = float(power.period[index])
    duration = float(power.duration[index])
    epoch = float(power.transit_time[index])
    time = series.time - series.time[0]
    epoch %= period
    depth = float(power.depth[index])
    snr = float(power.depth_snr[index])
    events, predicted, n_in = _event_coverage(time, period, epoch, duration)
    reference = series.metadata.bjd_reference_integer + series.metadata.bjd_reference_fraction
    offset_epoch = float(series.time[0] + epoch)
    bls = BoxLeastSquares(time, series.flux, dy=series.flux_error)
    stats = bls.compute_stats(period, duration, epoch)
    odd, odd_error = stats["depth_odd"]
    even, even_error = stats["depth_even"]
    difference_error = np.hypot(odd_error, even_error)
    difference = abs(odd - even) / difference_error if 0 < difference_error < np.inf else None
    return Candidate(
        period_days=period, epoch_offset_days=offset_epoch,
        epoch_btjd=offset_epoch + (reference - 2457000), epoch_bjd_tdb=offset_epoch + reference,
        duration_hours=duration * 24, depth_fraction=depth, depth_percent=depth * 100,
        depth_ppm=depth * 1e6, depth_uncertainty_fraction=float(power.depth_err[index]),
        depth_snr=snr, bls_power=float(power.power[index]), observed_events=events,
        predicted_events=predicted, in_transit_observations=n_in,
        transit_coverage=events / predicted if predicted else 0,
        radius_ratio=float(np.sqrt(depth)) if 0 < depth < 1 else None,
        sampling_window_power=float(abs(np.mean(np.exp(2j * np.pi * time / period))) ** 2),
        odd_even_difference_sigma=float(difference) if difference is not None else None,
        passes_screen=depth > 0 and snr >= config.minimum_snr and events >= config.minimum_events,
    )


def harmonic_label(period: float, reference: float, baseline: float) -> str | None:
    """Flag peaks near integer or selected low-order rational period ratios."""
    for multiple in range(2, 9):
        for ratio, label in ((multiple, f"{multiple}x"), (1 / multiple, f"1/{multiple}x")):
            if abs(1 / period - 1 / (reference * ratio)) * baseline <= 0.25:
                return label
    for ratio, label in ((1.5, "3/2x"), (2 / 3, "2/3x")):
        if abs(1 / period - 1 / (reference * ratio)) * baseline <= 0.25:
            return label
    return None


@dataclass(frozen=True)
class _TimingFit:
    parameters: FloatArray
    lower: FloatArray
    upper: FloatArray


def _trapezoid(time: FloatArray, p: FloatArray) -> FloatArray:
    period, epoch, half_width, flat_fraction, depth, baseline = p
    distance = np.abs(orbital_phase(time, period, epoch)) * period
    return baseline - depth * np.clip(
        (half_width - distance) / (half_width * (1 - flat_fraction)), 0, 1,
    )


def _refine_timing(
    series: DetectionSeries, candidate: Candidate, bounds: tuple[float, float],
) -> _TimingFit | None:
    time = series.time - series.time[0]
    period = candidate.period_days
    epoch = candidate.epoch_offset_days - series.time[0]
    epoch += round((time[-1] / 2 - epoch) / period) * period
    duration = candidate.duration_hours / 24
    width = duration * period / time[-1]
    lower = np.array([max(bounds[0], period - width), epoch - duration / 2,
                      duration / 4, 0., 0., -np.inf])
    upper = np.array([min(bounds[1], period + width), epoch + duration / 2,
                      min(duration, period / 4), .95, np.inf, np.inf])
    guess = np.array([period, epoch, duration / 2, .6, candidate.depth_fraction,
                      np.median(series.flux)])
    result = least_squares(lambda p: (_trapezoid(time, p) - series.flux) / series.flux_error,
                           guess, bounds=(lower, upper), x_scale="jac",
                           max_nfev=100, tr_solver="lsmr")
    if not result.success or np.any(result.active_mask[:2]):
        return None
    return _TimingFit(result.x, lower, upper)


def _bootstrap(
    series: DetectionSeries, timing: _TimingFit | None, config: SearchConfig,
) -> PeriodUncertainty:
    n = config.bootstrap_iterations
    if n == 0:
        return PeriodUncertainty(status="disabled", requested=n)
    if timing is None:
        return PeriodUncertainty(status="unstable", requested=n,
                                 reason="Local trapezoid timing did not converge away from its bounds.")
    time = series.time - series.time[0]
    parameters = timing.parameters
    model = _trapezoid(time, parameters)
    residual = (series.flux - model) / series.flux_error
    residual -= np.median(residual)
    cadence = series.metadata.cadence_seconds / 86400
    block = max(2, round(config.block_hours / 24 / cadence))
    segments = np.split(np.arange(time.size), np.flatnonzero(np.diff(time) > 5 * cadence) + 1)
    starts = np.concatenate([part[: max(0, part.size - block + 1)] for part in segments])
    if n < 20 or starts.size < 2 * block:
        return PeriodUncertainty(status="unstable", requested=n, block_cadences=block,
                                 reason="Need at least 20 replicates and enough contiguous residual blocks.")
    offsets = np.arange(block)
    rng = np.random.default_rng(config.seed)
    samples = []
    edge_hits = 0
    for _ in range(n):
        drawn = np.empty_like(residual)
        for part in segments:
            chosen = rng.choice(starts, (part.size + block - 1) // block)
            drawn[part] = residual[(chosen[:, None] + offsets).ravel()[: part.size]]
        flux = model + drawn * series.flux_error

        def residual_for_timing(ephemeris: FloatArray) -> FloatArray:
            trial = np.concatenate((ephemeris, parameters[2:]))
            return (_trapezoid(time, trial) - flux) / series.flux_error

        trial = least_squares(residual_for_timing, parameters[:2],
                              bounds=(timing.lower[:2], timing.upper[:2]),
                              x_scale="jac", max_nfev=40)
        if trial.success and np.isfinite(trial.x).all():
            edge_hits += bool(np.any(trial.active_mask))
            samples.append(float(trial.x[0]))
    details = dict(requested=n, successful=len(samples), boundary_hits=edge_hits,
                   block_cadences=block, samples_days=tuple(samples))
    if len(samples) < 0.9 * n or edge_hits > 0.05 * n or len(set(samples)) < 3:
        return PeriodUncertainty(status="unstable", **details,
                                 reason="Too many failed or boundary fits, or period variation was unresolved.")
    intervals = np.quantile(samples, [0.025, 0.16, 0.84, 0.975])
    if intervals[1] == intervals[2]:
        return PeriodUncertainty(status="unstable", **details,
                                 reason="Central interval collapsed numerically.")
    return PeriodUncertainty(status="ok", **details,
                             interval_68_days=(float(intervals[1]), float(intervals[2])),
                             interval_95_days=(float(intervals[0]), float(intervals[3])))


def detect_transits(series: DetectionSeries, config: SearchConfig) -> DetectionResult:
    """Search for periodic dips with no access to a reference ephemeris."""
    started = perf_counter()
    time = series.time - series.time[0]
    span = float(time[-1])
    lower = config.min_period_days
    upper = config.max_period_days if config.max_period_days is not None else span / 2
    if upper <= lower or upper > span:
        raise ValueError("Period bounds must be ordered and within the observation span.")
    durations = np.unique(np.asarray(config.durations_hours) / 24)
    count = int(np.ceil(np.log(upper / lower) * span * config.grid_samples_per_drift / durations[0]))
    if count > 100_000:
        raise ValueError("Period grid exceeds 100,000 trials. Narrow the range or use longer durations.")
    periods = np.geomspace(lower, upper, max(3, count + 1))
    bls = BoxLeastSquares(time, series.flux, dy=series.flux_error)
    broad = bls.power(periods, durations, objective="likelihood", oversample=config.oversample)
    power = np.asarray(broad.power)
    peaks = np.unique(np.r_[find_peaks(power)[0], 0, power.size - 1])
    ranked = peaks[np.argsort(power[peaks])[::-1]]
    candidates: list[Candidate] = []
    for index in ranked:
        period = periods[index]
        if any(abs(1 / period - 1 / c.period_days) * span
               < min(0.2, 2 * c.duration_hours / (24 * c.period_days)) for c in candidates):
            continue
        left, right = periods[max(0, index - 2)], periods[min(power.size - 1, index + 2)]
        local = bls.power(np.linspace(left, right, 41), durations, oversample=2 * config.oversample)
        candidates.append(_candidate(series, config, local, int(np.argmax(local.power))))
        if len(candidates) >= config.candidate_count:
            break
    candidates.sort(key=lambda c: c.bls_power, reverse=True)
    best = next((c for c in candidates if c.passes_screen), None)
    if best is None:
        uncertainty = PeriodUncertainty(status="no_candidate", requested=config.bootstrap_iterations)
    else:
        timing = _refine_timing(series, best, (lower, upper))
        if timing is not None:
            at_period = bls.power(timing.parameters[:1], durations, oversample=2 * config.oversample)
            refined = _candidate(series, config, at_period, 0).model_copy(
                update={"period_method": "local trapezoid timing"})
            if refined.passes_screen:
                candidates[candidates.index(best)] = refined
                best = refined
            else:
                timing = None
        candidates = [
            c if c is best else c.model_copy(update={
                "harmonic_of_best": harmonic_label(c.period_days, best.period_days, span)
            }) for c in candidates
        ]
        uncertainty = _bootstrap(series, timing, config)
    return DetectionResult(config, periods, power, tuple(candidates), best, uncertainty,
                           perf_counter() - started)


def fold_transit(series: DetectionSeries, candidate: Candidate, bins: int = 160) -> FoldedTransit:
    """Build phase, a weighted box model, and inverse-variance phase bins."""
    if bins < 2:
        raise ValueError("At least two phase bins are required.")
    time = series.time - series.time[0]
    epoch = candidate.epoch_offset_days - series.time[0]
    phase = orbital_phase(time, candidate.period_days, epoch)
    duration = candidate.duration_hours / 24
    inside = np.abs(phase) < duration / (2 * candidate.period_days)
    model = BoxLeastSquares(time, series.flux, dy=series.flux_error).model(
        time, candidate.period_days, duration, epoch)
    index = np.minimum(((phase + 0.5) * bins).astype(int), bins - 1)
    weights = 1 / series.flux_error**2
    total = np.bincount(index, weights=weights, minlength=bins)
    weighted_flux = np.bincount(index, weights=series.flux * weights, minlength=bins)
    valid = total > 0
    return FoldedTransit(
        phase, series.flux, series.flux_error, model, series.flux - model, inside,
        (np.flatnonzero(valid) + .5) / bins - .5, weighted_flux[valid] / total[valid],
        1 / np.sqrt(total[valid]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--quality-report", type=Path)
    parser.add_argument("--output-dir", type=Path, help="Report directory")
    parser.add_argument("--figures-dir", type=Path)
    parser.add_argument("--min-period", type=float, default=0.4)
    parser.add_argument("--max-period", type=float)
    parser.add_argument("--durations-hours", type=float, nargs="+",
                        default=SearchConfig().durations_hours)
    parser.add_argument("--grid-samples-per-drift", type=int, default=4)
    parser.add_argument("--bootstrap-iterations", type=int, default=100)
    parser.add_argument("--block-hours", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference-planet", help="NASA archive planet name, usually TARGET b")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    try:
        settings = Settings()
        configure_logging(settings)
        report_path = args.quality_report or settings.reports_dir / f"{args.input.stem}_quality.json"
        output = (args.output_dir or settings.reports_dir / "detection").resolve()
        figures = (args.figures_dir or (output / "figures" if args.output_dir else
                                       settings.reports_dir / "figures" / "detection")).resolve()
        if not all(path.is_relative_to(Path.cwd().resolve()) for path in (output, figures)):
            raise ValueError("Outputs must be inside the workspace.")
        data = load_detection_series(args.input, report_path)
        names = (data.metadata.target.casefold(), str(data.metadata.tic_id),
                 f"tic {data.metadata.tic_id}")
        if args.target.strip().casefold() not in names:
            raise ValueError("Requested target disagrees with the quality report.")
        config = SearchConfig(min_period_days=args.min_period, max_period_days=args.max_period,
                              durations_hours=tuple(args.durations_hours),
                              grid_samples_per_drift=args.grid_samples_per_drift,
                              bootstrap_iterations=args.bootstrap_iterations, block_hours=args.block_hours,
                              seed=args.seed)
        result = detect_transits(data, config)
        from .detection_outputs import write_detection
        from .detection_validation import compare_reference

        if result.best is not None:
            logger.info("event=blind_fit period_days=%.10f duration_hours=%.4f snr=%.2f",
                        result.best.period_days, result.best.duration_hours, result.best.depth_snr)
        comparison = compare_reference(result.best, args.reference_planet or f"{data.metadata.target} b",
                                       skip=args.skip_validation)
        json_path, markdown_path = write_detection(data, result, comparison, args.input, report_path,
                                                   output, figures)
        print(f"Period: {result.best.period_days:.10f} d" if result.best else "No candidate passed screening")
        print(f"Bootstrap: {result.uncertainty.status} | Archive comparison: {comparison.status}")
        print(f"Reports: {json_path} and {markdown_path}")
        print(f"Figures: {figures}")
        print(f"Total: {perf_counter() - started:.2f} s | Blind search: {result.elapsed_seconds:.2f} s")
        return 0
    except (OSError, ValueError, KeyError) as exc:
        logger.error("event=detection_failed error=%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

