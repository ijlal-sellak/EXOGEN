"""Weighted local photometry and absolute ephemeris indexing."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from pydantic import JsonValue

from exogen.astronomy.detection_models import Candidate, DetectionSeries
from exogen.astronomy.models import FloatArray
from exogen.astronomy.transit_detection import orbital_phase

from .models import Hypothesis, Investigation, Status, validate_candidate


@dataclass(frozen=True)
class Depth:
    value: float
    error: float

    @property
    def snr(self) -> float:
        return self.value / self.error


def event_indices(time: FloatArray, candidate: Candidate) -> NDArray[np.int64]:
    return np.floor((time - candidate.epoch_offset_days) / candidate.period_days + .5).astype(np.int64)


def primary_mask(series: DetectionSeries, candidate: Candidate, padding: float = 1) -> NDArray[np.bool_]:
    validate_candidate(candidate)
    phase = orbital_phase(series.time, candidate.period_days, candidate.epoch_offset_days)
    return abs(phase) < padding * candidate.duration_hours / (48 * candidate.period_days)


def weighted_mean(values: FloatArray, errors: FloatArray) -> Depth:
    weights = 1 / errors**2
    summed = float(weights.sum())
    return Depth(float(np.dot(weights, values) / summed), summed**-.5)


def measure_depth(flux: FloatArray, error: FloatArray, inside: NDArray[np.bool_],
                  outside: NDArray[np.bool_], minimum: int) -> Depth | None:
    if min(int(inside.sum()), int(outside.sum())) < minimum:
        return None
    inner = weighted_mean(flux[inside], error[inside])
    outer = weighted_mean(flux[outside], error[outside])
    return Depth(outer.value - inner.value, float(np.hypot(outer.error, inner.error)))


def event_windows(series: DetectionSeries, candidate: Candidate):
    """Yield each predicted center, including those in gaps, with a local slice."""
    duration = candidate.duration_hours / 24
    period = candidate.period_days
    epoch = candidate.epoch_offset_days
    first = int(np.ceil((series.time[0] - epoch) / period))
    last = int(np.floor((series.time[-1] - epoch) / period))
    radius = min(2.5 * duration, .49 * period)
    for index in range(first, last + 1):
        center = epoch + period * index
        start, end = series.time.searchsorted([center - radius, center + radius])
        yield index, center, slice(start, end)


def outcome(identifier: str, hypothesis: Hypothesis, started: float, methodology: str,
            parameters: dict[str, JsonValue], measurements: dict[str, JsonValue],
            interpretation: str, status: Status, limitations: tuple[str, ...],
            uncertainty: str | None = None) -> Investigation:
    return Investigation(identifier=identifier, hypothesis=hypothesis, methodology=methodology,
                         parameters=parameters, measurements=measurements, uncertainty=uncertainty,
                         interpretation=interpretation, status=status, limitations=limitations,
                         elapsed_seconds=perf_counter() - started)

