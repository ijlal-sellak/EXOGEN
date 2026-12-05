"""Callable tools and scientific interface metadata for future orchestration."""

from collections.abc import Callable
from dataclasses import dataclass

from .alternatives import harmonics, robustness
from .diagnostics import noise_analysis, secondary_eclipse, stellar_variability
from .events import odd_even, transit_consistency
from .models import Investigation


@dataclass(frozen=True)
class ScientificTool:
    name: str
    scientific_purpose: str
    function: Callable[..., Investigation]
    required_inputs: tuple[str, ...]
    preconditions: str
    computational_cost: str
    failure_conditions: str

    def describe(self) -> dict:
        return {"name": self.name, "scientific_purpose": self.scientific_purpose,
                "required_inputs": self.required_inputs, "preconditions": self.preconditions,
                "computational_cost": self.computational_cost, "failure_conditions": self.failure_conditions,
                "output_schema": Investigation.model_json_schema()}


TOOLS: dict[str, ScientificTool] = {
    tool.name: tool for tool in (
        ScientificTool("odd_even", "Test alternating event depths", odd_even,
                       ("series", "candidate", "config"), "Both parity groups must be covered.",
                       "Linear in samples per trial ephemeris.",
                       "Sparse groups, malformed ephemeris or errors."),
        ScientificTool("secondary_eclipse", "Compare targeted and exploratory eclipse dips", secondary_eclipse,
                       ("series", "candidate", "config"), "Out-of-primary phase coverage.",
                       "Cadences times number of phase-duration trials.", "Sparse phase windows or invalid ephemeris."),
        ScientificTool("transit_consistency", "Measure and compare individual events", transit_consistency,
                       ("series", "candidate", "config"), "Time-ordered observations and fitted ephemeris.",
                       "Local grid per observed event.", "Missing baselines, phase coverage or significant dips."),
        ScientificTool("stellar_variability", "Search off-eclipse periodic variability", stellar_variability,
                       ("series", "candidate", "config"), "At least 30 off-eclipse samples and usable span.",
                       "Fast Lomb–Scargle on a regular frequency grid.", "Poor sampling or nonfinite periodogram."),
        ScientificTool("harmonics", "Rank primary and competing period explanations", harmonics,
                       ("series", "candidate", "alternatives", "config"), "At least one alternative for comparisons.",
                       "Local depths and one folded residual comparison per period.", "Unsupported coverage or invalid periods."),
        ScientificTool("noise_analysis", "Measure transit-scale correlated noise", noise_analysis,
                       ("series", "candidate", "config"), "At least 30 off-eclipse cadences.",
                       "Linear in samples per time-bin scale.", "Too few populated time bins or constant residuals."),
        ScientificTool("robustness", "Perturb detrending, duration and observed subsets", robustness,
                       ("data", "candidate", "alternatives", "config"), "Phase 2 paired products enable detrending tests.",
                       "Local BLS grid per variant and period.", "Sparse subsets or unavailable normalized flux."),
    )
}

