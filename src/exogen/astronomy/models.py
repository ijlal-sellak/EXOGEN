"""Validated observation and preprocessing records."""

from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator

FloatArray = NDArray[np.float64]
QualityArray = NDArray[np.uint32]


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, allow_inf_nan=False, extra="forbid")


class ObservationMetadata(Record):
    target: str = Field(min_length=1)
    tic_id: PositiveInt
    mission: Literal["TESS"] = "TESS"
    sector: PositiveInt
    archive: Literal["MAST"] = "MAST"
    author: Literal["SPOC", "TESS-SPOC"]
    product_uri: str = Field(pattern=r"^mast:")
    filename: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    pipeline_version: str | None = None
    cadence_seconds: PositiveFloat
    flux_column: Literal["PDCSAP_FLUX", "SAP_FLUX"]
    flux_unit: str = Field(min_length=1)
    time_format: Literal["offset BJD"] = "offset BJD"
    time_unit: Literal["d"] = "d"
    time_scale: Literal["tdb"] = "tdb"
    bjd_reference_integer: PositiveInt
    bjd_reference_fraction: float = Field(ge=0, lt=1)


class PreprocessingConfig(Record):
    quality_bitmask: int = Field(ge=0, le=2**32 - 1)
    gap_cadences: PositiveFloat = 10.0
    trend_window_days: PositiveFloat | None = 1.0
    positive_outlier_sigma: PositiveFloat | None = None


class FluxStatistics(Record):
    median: float
    mean: float
    std: float = Field(ge=0)
    minimum: float
    maximum: float


class DataQualityReport(Record):
    raw_count: PositiveInt
    valid_count: PositiveInt
    removed_count: int = Field(ge=0)
    invalid_removed: int = Field(ge=0)
    quality_removed: int = Field(ge=0)
    duplicate_removed: int = Field(ge=0)
    positive_outlier_removed: int = Field(ge=0)
    quality_flagged_raw_count: int = Field(ge=0)
    quality_mask_matches_raw_count: int = Field(ge=0)
    missing_time: int = Field(ge=0)
    missing_flux: int = Field(ge=0)
    missing_flux_error: int = Field(ge=0)
    nonpositive_flux_error: int = Field(ge=0)
    retention_percent: float = Field(gt=0, le=100)
    duration_days: float = Field(ge=0)
    median_cadence_seconds: PositiveFloat | None
    gap_count: int = Field(ge=0)
    normalization_flux: PositiveFloat
    raw_flux: FluxStatistics
    normalized_flux: FluxStatistics
    detrended_flux: FluxStatistics
    operations: tuple[str, ...]
    config: PreprocessingConfig

    @model_validator(mode="after")
    def check_counts(self) -> Self:
        removed = (self.invalid_removed + self.quality_removed + self.duplicate_removed
                   + self.positive_outlier_removed)
        if removed != self.removed_count or self.valid_count + removed != self.raw_count:
            raise ValueError("Quality report row counts do not reconcile.")
        return self


def _validate_arrays(size: int, *columns: NDArray) -> None:
    if size == 0 or any(column.shape != (size,) for column in columns):
        raise ValueError("Light curve columns must be nonempty, aligned 1-D arrays.")


@dataclass(frozen=True)
class RawLightCurve:
    metadata: ObservationMetadata
    time: FloatArray
    flux: FloatArray
    flux_error: FloatArray
    quality: QualityArray

    def __post_init__(self) -> None:
        _validate_arrays(self.time.size, self.time, self.flux, self.flux_error, self.quality)
        if any(column.dtype.kind != "f" for column in (self.time, self.flux, self.flux_error)):
            raise ValueError("Time, flux and uncertainty must be floating-point arrays.")
        if self.quality.dtype != np.uint32:
            raise ValueError("Quality flags must be unsigned 32-bit integers.")


@dataclass(frozen=True)
class ProcessedLightCurve:
    metadata: ObservationMetadata
    time: FloatArray
    normalized_flux: FloatArray
    normalized_flux_error: FloatArray
    detrended_flux: FloatArray
    flux_error: FloatArray
    trend: FloatArray
    quality: QualityArray
    report: DataQualityReport

    def __post_init__(self) -> None:
        columns = (self.time, self.normalized_flux, self.normalized_flux_error,
                   self.detrended_flux, self.flux_error, self.trend, self.quality)
        _validate_arrays(self.time.size, *columns)
        if any(not np.isfinite(column).all() for column in columns):
            raise ValueError("Processed columns must be finite.")
        if (np.diff(self.time) <= 0).any():
            raise ValueError("Processed times must be strictly increasing.")
        if min(self.normalized_flux_error.min(), self.flux_error.min(), self.trend.min()) <= 0:
            raise ValueError("Processed uncertainties and baseline must be positive.")
        if self.quality.dtype != np.uint32 or self.report.valid_count != self.time.size:
            raise ValueError("Processed flags or report count are inconsistent.")

