"""Common TESS transit summaries with explicit units and measurement origins."""

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field

from exogen.astronomy.detection_models import Candidate
from exogen.astronomy.models import Record

ARCHIVE_FIELDS = ("pl_orbper", "pl_trandep", "pl_trandurh")
FEATURES = ("log10_period_days", "log10_depth_fraction", "log10_duty_cycle")
FEATURE_VERSION = "tess-transit-summary-v1"
CONTRACT = {"version": FEATURE_VERSION, "inputs": dict(zip(ARCHIVE_FIELDS, ("days", "ppm", "hours"))),
            "features": FEATURES,
            "transforms": ["log10(period in days)", "log10(depth in ppm / 1e6)",
                           "log10(duration in hours / (24 * period in days))"],
            "exclusions": ["identifiers and dispositions", "SNR and transit counts with differing definitions",
                           "stellar properties absent from EXOGEN", "verification metrics absent from TOI"]}


class TransitMeasurements(Record):
    mission: Literal["TESS", "Kepler", "K2", "unknown"]
    origin: Literal["nasa_toi", "exogen_bls", "other"]
    period_days: float | None = None
    depth_ppm: float | None = None
    duration_hours: float | None = None
    observed_events: int | None = Field(default=None, ge=0)


def measured_matrix(frame: pd.DataFrame) -> np.ndarray:
    period, depth, duration = frame[list(ARCHIVE_FIELDS)].to_numpy(dtype=float).T
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        duty = duration / (24 * period)
        raw = np.column_stack((period, depth / 1e6, duty))
        valid = np.isfinite(raw).all(axis=1) & (raw > 0).all(axis=1) & (depth < 1e6) & (duty < .5)
        transformed = np.full_like(raw, np.nan)
        transformed[valid] = np.log10(raw[valid])
    return transformed


def from_candidate(candidate: Candidate, mission: str = "TESS") -> TransitMeasurements:
    return TransitMeasurements(mission=mission, origin="exogen_bls", period_days=candidate.period_days,
                               depth_ppm=candidate.depth_fraction * 1e6,
                               duration_hours=candidate.duration_hours,
                               observed_events=candidate.observed_events)


def input_matrix(value: TransitMeasurements) -> np.ndarray:
    return measured_matrix(pd.DataFrame([(value.period_days, value.depth_ppm, value.duration_hours)],
                                        columns=ARCHIVE_FIELDS))

