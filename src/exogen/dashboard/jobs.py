"""Bounded job execution around existing EXOGEN research sessions."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Lock
from typing import Literal
from uuid import uuid4
import re

from pydantic import Field, field_validator

from exogen.agents.memory import ResearchMemory
from exogen.agents.runner import research_run
from exogen.agents.schemas import Budget, Contract, ResearchState
from exogen.config import Settings
from exogen.tools.science import digest

from .observations import observations, require_compatible
from .targets import is_demo, validate_target

JobStatus = Literal["queued", "running", "cancelling", "cancelled", "completed", "failed"]


class InvestigationRequest(Contract):
    target: str
    objective: str = Field(min_length=1, max_length=1200)
    sector: int | None = Field(default=None, ge=1, le=999)
    provider: Literal["deterministic", "gemini"] = "deterministic"
    max_runtime: int = Field(default=180, ge=15, le=600)
    max_tool_calls: int = Field(default=15, ge=1, le=30)
    max_iterations: int = Field(default=18, ge=1, le=40)
    reference: bool = False
    reuse_demo_photometry: bool = False

    @field_validator("target")
    @classmethod
    def safe_target(cls, value: str) -> str:
        return validate_target(value)

    @field_validator("objective")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Research objective cannot be blank.")
        return value.strip()


class JobSnapshot(Contract):
    id: str
    status: JobStatus
    error: str | None = None
    can_resume: bool = False
    stopping_reason: str | None = None
    assessment: str | None = None


@dataclass
class Job:
    id: str
    status: JobStatus = "queued"
    error: str | None = None
    cancel: Event = field(default_factory=Event)


class Jobs:
    def __init__(self, root: Path, settings: Settings):
        self.root, self.settings = root, settings
        self.live = root / "reports/dashboard/live"
        self.memory = ResearchMemory(self.live / "research.sqlite3")
        self.lock = Lock()
        self.jobs: dict[str, Job] = {}
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="exogen-job")

    def _submit(self, state: ResearchState) -> JobSnapshot:
        job = Job(state.research_id)
        self.jobs[job.id] = job
        self.pool.submit(self._run, job, state)
        return JobSnapshot(id=job.id, status=job.status)

    def _capacity(self):
        if sum(j.status in {"queued", "running", "cancelling"} for j in self.jobs.values()) >= 2:
            raise OverflowError("Two investigations are already active.")

    def create(self, request: InvestigationRequest) -> JobSnapshot:
        cache = (self.root / self.settings.data_dir / "cache").resolve()
        if not cache.is_relative_to(self.root):
            raise ValueError("Observation cache is outside the workspace.")
        availability = observations(request.target, cache)
        require_compatible(availability, request.sector)
        with self.lock:
            self._capacity()
            if request.provider == "gemini" and not gemini_configured(self.settings):
                raise ValueError("Gemini is not configured on the server.")
            files = {}
            target = request.target
            if request.reuse_demo_photometry:
                selected = request.sector if request.sector is not None else availability.automatic_sector
                if not is_demo(target) or selected != 2:
                    raise ValueError("Cached demonstration photometry is restricted to WASP-18 sector 2.")
                target = "WASP-18"
                files = {"csv": str(self.root / "data/processed/tic100100827_sector02.csv"),
                         "quality": str(self.root / "reports/tic100100827_sector02_quality.json")}
            state = ResearchState(
                research_id=uuid4().hex[:12], target=target, user_objective=request.objective,
                target_identifier=availability.target.tic, sector=request.sector, provider=request.provider,
                model=self.settings.llm_model if request.provider == "gemini" else None, fallback_enabled=True,
                skip_reference=not request.reference, initial_files=files,
                artifacts_sha256={path: digest(Path(path)) for path in files.values()},
                resource_budget=Budget(max_runtime_seconds=request.max_runtime,
                                       max_tool_calls=request.max_tool_calls, max_iterations=request.max_iterations,
                                       max_llm_calls=8, tool_timeout=45, provider_timeout=30),
            )
            self.memory.create(state)
            return self._submit(state)

    def _run(self, job: Job, state: ResearchState) -> None:
        with self.lock:
            if not job.cancel.is_set():
                job.status = "running"
        try:
            result = research_run(state, self.live, self.memory, self.settings,
                                  cancelled=job.cancel.is_set, emit=lambda _: None)
            with self.lock:
                if result.stopping_reason == "user_requested_stop":
                    job.status = "cancelled"
                elif result.stopping_reason in {"tool_failure", "provider_failure"}:
                    job.status = "failed"
                    job.error = next((row.interpretation for row in reversed(result.evidence_records)
                                      if row.status == "error"), "The investigation stopped after a tool or provider failure.")
                else:
                    job.status = "completed"
        except Exception:
            import logging

            logging.getLogger(__name__).exception("Investigation failed (%s)", job.id)
            with self.lock:
                job.status, job.error = "failed", "Investigation failed. Review the server log and checkpoint."

    def get_state(self, identifier: str) -> ResearchState:
        if not re.fullmatch(r"[a-f0-9]{12}", identifier):
            raise LookupError("Unknown investigation.")
        try:
            return self.memory.load(identifier)
        except ValueError as exc:
            raise LookupError("Unknown investigation.") from exc

    def snapshot(self, identifier: str) -> JobSnapshot:
        with self.lock:
            job = self.jobs.get(identifier)
            state = self.get_state(identifier)
            can_resume = state.next_node != "__end__" and not state.blind_frozen
            status = job.status if job else (
                "cancelled" if can_resume else "completed" if state.next_node == "__end__"
                and state.stopping_reason not in {"tool_failure", "provider_failure"} else "failed")
            return JobSnapshot(id=identifier, status=status, error=job.error if job else None,
                               can_resume=can_resume and status in {"cancelled", "failed"},
                               stopping_reason=state.stopping_reason, assessment=state.final_assessment)

    def cancel(self, identifier: str) -> JobSnapshot:
        with self.lock:
            job = self.jobs.get(identifier)
            state = self.get_state(identifier)
            if not job or job.status not in {"queued", "running", "cancelling"} or state.blind_frozen:
                raise ValueError("This investigation is no longer cancellable.")
            job.status = "cancelling"
            job.cancel.set()
            return JobSnapshot(id=identifier, status=job.status)

    def resume(self, identifier: str) -> JobSnapshot:
        with self.lock:
            state = self.get_state(identifier)
            active = self.jobs.get(identifier)
            if (state.next_node == "__end__" or state.blind_frozen
                    or (active and active.status not in {"cancelled", "failed"})):
                raise ValueError("This investigation cannot be resumed.")
            self._capacity()
            return self._submit(state)

    def close(self) -> None:
        with self.lock:
            for job in self.jobs.values():
                job.cancel.set()
        self.pool.shutdown(wait=True)


def gemini_configured(settings: Settings) -> bool:
    return bool(settings.llm_provider == "gemini" and settings.llm_model
                and settings.google_api_key and settings.google_api_key.get_secret_value())
