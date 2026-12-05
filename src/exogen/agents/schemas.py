"""Serializable state and provider contracts for one research session."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from exogen.astronomy.detection_models import Candidate
from exogen.verification.models import Assessment, HypothesisEvaluation

Mode = Literal["deterministic", "gemini", "ollama", "mock"]
Stop = Literal["sufficient_evidence", "insufficient_evidence", "resource_budget_exhausted",
               "repeated_action_detected", "tool_failure", "provider_failure", "user_requested_stop"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Budget(Contract):
    max_iterations: int = Field(default=20, ge=1, le=100)
    max_tool_calls: int = Field(default=20, ge=1, le=100)
    max_llm_calls: int = Field(default=16, ge=0, le=100)
    max_runtime_seconds: float = Field(default=180, gt=0)
    max_additional_sectors: int = Field(default=0, ge=0, le=1)
    max_retries: int = Field(default=1, ge=0, le=3)
    tool_timeout: float = Field(default=45, gt=0)
    provider_timeout: float = Field(default=90, gt=0)


class Plan(Contract):
    focus: str = Field(max_length=200)
    hypotheses: list[Literal["H1", "H2", "H3", "H4", "H5"]] = Field(max_length=5)
    experiments: list[str] = Field(max_length=14)
    missing: list[str] = Field(max_length=10)
    expected_cost: Literal["low", "moderate", "high"]


class Decision(Contract):
    tool: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict, max_length=4)
    rationale: str = Field(min_length=1, max_length=260)
    question: str = Field(min_length=1, max_length=220)
    information_gain: str = Field(min_length=1, max_length=200)
    evidence_ids: list[str] = Field(default_factory=list, max_length=16)


class Evidence(Contract):
    evidence_id: str
    experiment_id: str
    tool: str
    target: str
    sector: int | None
    status: str
    measurements: dict[str, JsonValue]
    units: dict[str, str] = Field(default_factory=dict)
    uncertainty: str | None = None
    interpretation: str
    limitations: list[str] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    hypothesis: str | None = None


class HypothesisState(HypothesisEvaluation):
    qualitative_assessment: Literal["supported", "contradicted", "mixed", "unresolved"]
    next_investigation: str | None = None
    unresolved_contradictions: list[str] = Field(default_factory=list)


class ResearchState(Contract):
    research_id: str
    user_objective: str = Field(min_length=1, max_length=1200)
    target: str = Field(min_length=1, max_length=100)
    target_identifier: int | None = None
    sector: int | None = Field(default=None, gt=0)
    observation_sectors: list[int] = Field(default_factory=list)
    research_plan: Plan | None = None
    plan_revisions: list[Plan] = Field(default_factory=list)
    current_action: Decision | None = None
    available_tools: list[str] = Field(default_factory=list)
    executed_tools: list[str] = Field(default_factory=list)
    completed_experiments: dict[str, Evidence] = Field(default_factory=dict)
    failed_experiments: list[Evidence] = Field(default_factory=list)
    astronomical_data_references: dict[str, str] = Field(default_factory=dict)
    artifacts_sha256: dict[str, str] = Field(default_factory=dict)
    detection_results: Candidate | None = None
    alternatives: list[Candidate] = Field(default_factory=list)
    verification_results: dict[str, str] = Field(default_factory=dict)
    evidence_records: list[Evidence] = Field(default_factory=list)
    hypothesis_states: list[HypothesisState] = Field(default_factory=list)
    hypothesis_revisions: list[list[HypothesisState]] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    decision_history: list[dict[str, JsonValue]] = Field(default_factory=list)
    resource_budget: Budget = Field(default_factory=Budget)
    iteration_count: int = 0
    tool_calls: int = 0
    llm_calls: int = 0
    elapsed_seconds: float = 0
    stopping_reason: Stop | None = None
    final_assessment: Assessment | None = None
    provisional_assessment: Assessment = "insufficient_evidence"
    blind_frozen: bool = False
    benchmark: dict[str, JsonValue] = Field(default_factory=dict)
    report_paths: dict[str, str] = Field(default_factory=dict)
    initial_files: dict[str, str] = Field(default_factory=dict)
    provider: Mode = "deterministic"
    model: str | None = None
    fallback_enabled: bool = False
    fallback_used: bool = False
    skip_reference: bool = False
    next_node: str = "initialize_research"


class ToolResult(Contract):
    measurements: dict[str, JsonValue] = Field(default_factory=dict)
    units: dict[str, str] = Field(default_factory=dict)
    uncertainty: str | None = None
    interpretation: str
    limitations: list[str] = Field(default_factory=list)
    status: str = "ok"
    artifacts: dict[str, str] = Field(default_factory=dict)
    candidate: Candidate | None = None
    alternatives: list[Candidate] = Field(default_factory=list)
    target_identifier: int | None = None
    sector: int | None = None
    sectors: list[int] = Field(default_factory=list)
    hypothesis: str | None = None

