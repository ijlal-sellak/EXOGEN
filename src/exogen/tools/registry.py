"""Allowlisted scientific capabilities with independent prerequisites."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from exogen.agents.schemas import Contract, ResearchState, ToolResult
from exogen.verification.registry import TOOLS as VERIFICATION_TOOLS


class NoArguments(Contract):
    """Tool inputs are bound to trusted session artifacts and settings."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    purpose: str
    preconditions: tuple[str, ...]
    computational_cost: str
    failure_conditions: str
    execute: Callable[[ResearchState, Path, str], ToolResult]

    def describe(self) -> dict:
        return {"name": self.name, "description": self.description, "scientific_purpose": self.purpose,
                "input_schema": NoArguments.model_json_schema(), "output_schema": ToolResult.model_json_schema(),
                "preconditions": self.preconditions, "computational_cost": self.computational_cost,
                "failure_conditions": self.failure_conditions}


def _dispatch(state: ResearchState, directory: Path, tool: str) -> ToolResult:
    from .science import run_science

    return run_science(state, directory, tool)


def _spec(name: str, purpose: str, needs: tuple[str, ...], cost: str, failures: str) -> ToolSpec:
    return ToolSpec(name, purpose, purpose, needs, cost, failures, _dispatch)


TOOLS = {
    spec.name: spec for spec in (
        _spec("acquire_observations", "Load a supplied sector or fetch a public TESS archive product.",
              (), "I/O, network for fresh targets", "Archive or supplied data unavailable."),
        _spec("preprocess_observations", "Validate or preprocess real TESS photometry.",
              ("acquire_observations",), "Moderate", "Invalid or mismatched cadences."),
        _spec("detect_transits", "Load verified blind detection or run the weighted Phase 3 search.",
              ("preprocess_observations",), "Moderate", "Invalid metadata or search failure."),
        *(_spec(name, spec.scientific_purpose, ("detect_transits",), spec.computational_cost,
                spec.failure_conditions) for name, spec in VERIFICATION_TOOLS.items()),
        _spec("aggregate_evidence", "Apply Phase 4 rules to completed numerical investigations.",
              ("detect_transits",), "Low", "Unavailable or unverified evidence."),
        _spec("ml_candidate_assessment", "Check model-domain compatibility and compare optional ML evidence with photometry.",
              ("detect_transits",), "Low", "Missing trusted model or unsupported measurement domain."),
        _spec("compare_published_reference", "Compare against the catalog only after blind freeze.",
              ("detect_transits",), "I/O, network if uncached", "Archive or benchmark unavailable."),
        _spec("acquire_additional_sector", "Test a separate TESS sector without joining photometry.",
              ("detect_transits",), "Archive I/O and separate BLS search", "No new sector or usable detection."),
    )
}


def check_action(state: ResearchState, name: str, arguments: dict) -> ToolSpec:
    NoArguments.model_validate(arguments)
    if name not in TOOLS:
        raise ValueError("Unknown scientific tool.")
    spec = TOOLS[name]
    if any(required not in state.completed_experiments for required in spec.preconditions):
        raise ValueError("Scientific tool prerequisites are incomplete.")
    if state.blind_frozen != (name == "compare_published_reference"):
        raise ValueError("The benchmark requires a frozen blind assessment.")
    if name not in ("acquire_observations", "preprocess_observations", "detect_transits"):
        if state.detection_results is None:
            raise ValueError("A screened transit candidate is required.")
    if name == "aggregate_evidence" and not state.verification_results:
        raise ValueError("At least one numerical verification is required.")
    if name == "acquire_additional_sector" and state.resource_budget.max_additional_sectors == 0:
        raise ValueError("Additional observations require user permission.")
    return spec

