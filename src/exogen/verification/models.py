"""Stable, JSON-serializable evidence contracts and shared typed inputs."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from pydantic import Field, JsonValue, PositiveFloat

from exogen.astronomy.detection_models import Candidate, DetectionSeries
from exogen.astronomy.models import Record

Hypothesis = Literal["H1", "H2", "H3", "H4", "H5"]
Status = Literal["supports", "contradicts", "inconclusive", "insufficient_data", "error"]
Assessment = Literal["planet_like_candidate", "suspected_false_positive", "inconclusive",
                     "insufficient_evidence"]


class VerificationConfig(Record):
    odd_even_sigma: PositiveFloat = 5
    odd_even_min_fraction: float = Field(default=.15, gt=0, lt=1)
    minimum_group_events: int = Field(default=2, ge=2)
    minimum_points: int = Field(default=5, ge=3)
    event_min_coverage: float = Field(default=.6, gt=0, le=1)
    event_snr: PositiveFloat = 5
    secondary_alpha: float = Field(default=.001, gt=0, lt=1)
    secondary_phase_steps: int = Field(default=120, ge=24, le=600)
    variability_period_min_days: PositiveFloat = .2
    red_beta_threshold: PositiveFloat = 1.5
    robustness_windows_days: tuple[PositiveFloat, ...] = (0.75, 1.5, 2.0)
    robustness_max_event_trials: int = Field(default=10, ge=0, le=100)
    robustness_period_tolerance: float = Field(default=.003, gt=0, lt=.1)
    robustness_depth_tolerance: float = Field(default=.25, gt=0, lt=1)
    seed: int = Field(default=42, ge=0)


class Investigation(Record):
    identifier: str
    hypothesis: Hypothesis
    methodology: str
    parameters: dict[str, JsonValue]
    measurements: dict[str, JsonValue]
    uncertainty: str | None
    interpretation: str
    status: Status
    limitations: tuple[str, ...]
    elapsed_seconds: float = Field(ge=0)


class HypothesisEvaluation(Record):
    hypothesis: Hypothesis
    title: str
    supporting_evidence: tuple[str, ...]
    contradictory_evidence: tuple[str, ...]
    missing_evidence: tuple[str, ...]
    limitations: tuple[str, ...]
    follow_up: tuple[str, ...]


@dataclass(frozen=True)
class TrialData:
    """The same retained cadences before and after Phase 2 detrending."""

    detrended: DetectionSeries
    normalized: DetectionSeries | None = None
    gap_cadences: float = 10

    def __post_init__(self) -> None:
        if not np.isfinite(self.gap_cadences) or self.gap_cadences <= 0:
            raise ValueError("The gap threshold must be finite and positive.")
        if self.normalized is not None and (
            self.normalized.metadata != self.detrended.metadata
            or not np.array_equal(self.normalized.time, self.detrended.time)
        ):
            raise ValueError("Normalized and detrended observations must share provenance and cadences.")


def validate_candidate(candidate: Candidate) -> None:
    if not 0 < candidate.duration_hours / 24 < candidate.period_days / 2:
        raise ValueError("Verification requires a duration shorter than half an orbit.")

