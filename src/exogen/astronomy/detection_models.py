"""Data and configuration contracts for the single-sector transit search."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, PositiveFloat, model_validator

from .models import FloatArray, ObservationMetadata, Record


class SearchConfig(Record):
    min_period_days: PositiveFloat = 0.4
    max_period_days: PositiveFloat | None = None
    durations_hours: tuple[PositiveFloat, ...] = (1, 1.5, 2, 2.5, 3, 3.5, 4, 5)
    grid_samples_per_drift: int = Field(default=4, ge=2, le=20)
    oversample: int = Field(default=10, ge=5, le=40)
    candidate_count: int = Field(default=8, ge=1, le=25)
    minimum_snr: PositiveFloat = 8
    minimum_events: int = Field(default=3, ge=2)
    bootstrap_iterations: int = Field(default=100, ge=0, le=2000)
    seed: int = Field(default=42, ge=0)
    block_hours: PositiveFloat = 2

    @model_validator(mode="after")
    def check_grid(self) -> Self:
        if not self.durations_hours or max(self.durations_hours) >= self.min_period_days * 24:
            raise ValueError("Supply transit durations shorter than the minimum period.")
        if self.max_period_days is not None and self.max_period_days <= self.min_period_days:
            raise ValueError("Maximum period must exceed minimum period.")
        return self


@dataclass(frozen=True)
class DetectionSeries:
    metadata: ObservationMetadata
    time: FloatArray
    flux: FloatArray
    flux_error: FloatArray

    def __post_init__(self) -> None:
        if self.time.ndim != 1 or self.time.size < 10:
            raise ValueError("At least ten time samples in a 1-D array are required.")
        for column in (self.time, self.flux, self.flux_error):
            if column.shape != self.time.shape or not np.isfinite(column).all():
                raise ValueError("Detection columns must be finite aligned 1-D arrays.")
        if (np.diff(self.time) <= 0).any() or (self.flux_error <= 0).any():
            raise ValueError("Times must increase strictly and detrended errors must be positive.")


def load_detection_series(csv_path: Path, quality_path: Path) -> DetectionSeries:
    """Load the Phase 2 export with its matching observation metadata."""
    with quality_path.open(encoding="utf-8") as stream:
        report = json.load(stream)
    metadata = ObservationMetadata.model_validate(report["metadata"])
    columns = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=np.float64, ndmin=1)
    required = {"time", "detrended_flux", "detrended_flux_error", "sector"}
    if not required.issubset(columns.dtype.names or ()):
        raise ValueError("CSV is missing Phase 2 time, detrended flux, error or sector columns.")
    if columns.size != report["quality"]["valid_count"] or not np.all(columns["sector"] == metadata.sector):
        raise ValueError("CSV row count or sector disagrees with the quality report.")
    return DetectionSeries(metadata, columns["time"], columns["detrended_flux"],
                           columns["detrended_flux_error"])


class Candidate(Record):
    period_days: PositiveFloat
    period_method: Literal["weighted BLS", "local trapezoid timing"] = "weighted BLS"
    epoch_offset_days: float
    epoch_btjd: float
    epoch_bjd_tdb: float
    duration_hours: PositiveFloat
    depth_fraction: float
    depth_percent: float
    depth_ppm: float
    depth_uncertainty_fraction: PositiveFloat
    depth_snr: float
    bls_power: float
    observed_events: int
    predicted_events: int
    in_transit_observations: int
    transit_coverage: float = Field(ge=0, le=1)
    radius_ratio: float | None
    sampling_window_power: float
    odd_even_difference_sigma: float | None = None
    passes_screen: bool
    harmonic_of_best: str | None = None


class PeriodUncertainty(Record):
    status: Literal["ok", "unstable", "disabled", "no_candidate"]
    reason: str | None = None
    requested: int
    successful: int = 0
    boundary_hits: int = 0
    block_cadences: int = 0
    interval_68_days: tuple[float, float] | None = None
    interval_95_days: tuple[float, float] | None = None
    samples_days: tuple[float, ...] = ()


@dataclass(frozen=True)
class DetectionResult:
    config: SearchConfig
    periods: FloatArray
    power: FloatArray
    candidates: tuple[Candidate, ...]
    best: Candidate | None
    uncertainty: PeriodUncertainty
    elapsed_seconds: float


@dataclass(frozen=True)
class FoldedTransit:
    phase: FloatArray
    flux: FloatArray
    errors: FloatArray
    model: FloatArray
    residuals: FloatArray
    in_transit: NDArray[np.bool_]
    bin_phase: FloatArray
    bin_flux: FloatArray
    bin_error: FloatArray

