"""Deterministic preprocessing of a single TESS FITS light curve."""

import numpy as np

from .models import (
    DataQualityReport, FloatArray, FluxStatistics, PreprocessingConfig,
    ProcessedLightCurve, RawLightCurve,
)


def _statistics(flux: FloatArray) -> FluxStatistics:
    return FluxStatistics(median=float(np.median(flux)), mean=float(np.mean(flux)),
                          std=float(np.std(flux)), minimum=float(flux.min()),
                          maximum=float(flux.max()))


def _segments(time: FloatArray, gap_days: float) -> list[slice]:
    boundaries = [0, *(np.flatnonzero(np.diff(time) > gap_days) + 1), time.size]
    return [slice(start, end) for start, end in zip(boundaries, boundaries[1:])]


def _baseline(
    time: FloatArray, flux: FloatArray, gap_days: float, window_days: float | None,
) -> FloatArray:
    trend = np.ones_like(flux)
    if window_days is None:
        return trend
    for segment in _segments(time, gap_days):
        t, f = time[segment], flux[segment]
        if t[-1] - t[0] < window_days:
            continue
        bins = np.floor((t - t[0]) / window_days)
        boundaries = [0, *(np.flatnonzero(np.diff(bins)) + 1), t.size]
        samples = [slice(start, end) for start, end in zip(boundaries, boundaries[1:])
                   if end - start >= 5]
        centers = [np.median(t[part]) for part in samples]
        medians = [np.median(f[part]) for part in samples]
        if len(centers) >= 2 and min(medians) > 0:
            trend[segment] = np.interp(t, centers, medians)
    return trend


def preprocess(raw: RawLightCurve, config: PreprocessingConfig) -> ProcessedLightCurve:
    """Clean observations while preserving dips and native time sampling."""
    time_ok = np.isfinite(raw.time)
    flux_ok = np.isfinite(raw.flux)
    error_ok = np.isfinite(raw.flux_error)
    nonpositive = error_ok & (raw.flux_error <= 0)
    valid = time_ok & flux_ok & error_ok & ~nonpositive
    good_quality = (raw.quality & np.uint32(config.quality_bitmask)) == 0
    selected = np.flatnonzero(valid & good_quality)
    # Primary key is time, then uncertainty, then original FITS row.
    ordered = selected[np.lexsort((selected, raw.flux_error[selected], raw.time[selected]))]
    _, first = np.unique(raw.time[ordered], return_index=True)
    indices = ordered[first]
    if not indices.size:
        raise ValueError("No usable observations remain after invalid and quality filtering.")

    gap_days = config.gap_cadences * raw.metadata.cadence_seconds / 86400
    time, flux = raw.time[indices], raw.flux[indices]
    median = float(np.median(flux))
    if not np.isfinite(median) or median <= 0:
        raise ValueError("Median usable flux must be positive and finite.")

    clipped = 0
    if config.positive_outlier_sigma is not None:
        relative = flux / median
        residual = relative / _baseline(time, relative, gap_days, config.trend_window_days)
        center = np.median(residual)
        scale = 1.4826 * np.median(np.abs(residual - center))
        if time.size >= 3:
            # Demand an isolated spike above both neighbors within the same segment.
            # A noise floor prevents a nearly exact baseline from collapsing the threshold.
            threshold = config.positive_outlier_sigma * np.maximum(
                scale, raw.flux_error[indices][1:-1] / median
            )
            neighbors = np.maximum(residual[:-2], residual[2:])
            contiguous = np.diff(time) <= gap_days
            keep = np.ones(time.size, dtype=bool)
            keep[1:-1] = ~(
                contiguous[:-1] & contiguous[1:]
                & (residual[1:-1] > np.maximum(center, neighbors) + threshold)
            )
            clipped = int(np.count_nonzero(~keep))
            indices = indices[keep]
            time, flux = raw.time[indices], raw.flux[indices]
            median = float(np.median(flux))
            if not np.isfinite(median) or median <= 0:
                raise ValueError("Median flux after outlier filtering must be positive.")

    normalized = flux / median
    normalized_error = raw.flux_error[indices] / median
    trend = _baseline(time, normalized, gap_days, config.trend_window_days)
    detrended = normalized / trend
    gaps = np.diff(time)
    cadence_intervals = gaps[gaps <= gap_days]
    raw_count = raw.time.size
    report = DataQualityReport(
        raw_count=raw_count, valid_count=time.size, removed_count=raw_count - time.size,
        invalid_removed=int(np.count_nonzero(~valid)),
        quality_removed=int(np.count_nonzero(valid & ~good_quality)),
        duplicate_removed=ordered.size - first.size, positive_outlier_removed=clipped,
        quality_flagged_raw_count=int(np.count_nonzero(raw.quality)),
        quality_mask_matches_raw_count=int(np.count_nonzero(~good_quality)),
        missing_time=int(np.count_nonzero(~time_ok)), missing_flux=int(np.count_nonzero(~flux_ok)),
        missing_flux_error=int(np.count_nonzero(~error_ok)),
        nonpositive_flux_error=int(np.count_nonzero(nonpositive)),
        retention_percent=100 * time.size / raw_count, duration_days=float(time[-1] - time[0]),
        median_cadence_seconds=(float(np.median(cadence_intervals) * 86400)
                                if cadence_intervals.size else None),
        gap_count=int(np.count_nonzero(gaps > gap_days)), normalization_flux=median,
        raw_flux=_statistics(raw.flux[flux_ok]), normalized_flux=_statistics(normalized),
        detrended_flux=_statistics(detrended), config=config,
        operations=(
            "Remove nonfinite time, flux and error, and nonpositive error",
            "Reject selected quality bits",
            "Sort by time and keep the lowest-error exact duplicate",
            ("Optional isolated positive spikes rejected using MAD and uncertainty floor"
             if config.positive_outlier_sigma is not None
             else "Outlier clipping disabled"),
            "Divide flux and error by the retained median flux",
            ("Fit gap-separated binned-median baseline and divide flux and error"
             if config.trend_window_days is not None else "Detrending disabled"),
        ),
    )
    return ProcessedLightCurve(raw.metadata, time, normalized, normalized_error, detrended,
                               normalized_error / trend, trend, raw.quality[indices], report)

