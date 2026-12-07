"""LangGraph coordinator, with a persisted continuation after each node."""

import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from exogen.tools.registry import TOOLS, check_action
from exogen.verification.evidence import evaluate
from exogen.verification.models import Investigation

from . import policy
from .memory import ResearchMemory
from .providers import Provider, ProviderError, validation_issues
from .schemas import Decision, Evidence, HypothesisState, Plan, ResearchState, ToolResult


class GraphState(TypedDict):
    research: dict


class ResearchGraph:
    def __init__(self, directory: Path, memory: ResearchMemory, provider: Provider | None = None,
                 executor: Callable | None = None, emit: Callable[[str], None] | None = None,
                 cancelled: Callable[[], bool] | None = None):
        self.workspace = Path.cwd().resolve()
        self.directory = directory.resolve()
        if not self.directory.is_relative_to(self.workspace):
            raise ValueError("Research session directory is outside the workspace.")
        self.memory, self.provider = memory, provider
        self.executor = executor or self._worker
        self.emit = emit or (lambda message: print(message, flush=True))
        self.cancelled = cancelled or (lambda: False)
        self.started = perf_counter()
        self.previously_elapsed = 0.

    def elapsed(self) -> float:
        return self.previously_elapsed + perf_counter() - self.started

    def remaining(self, state: ResearchState) -> float:
        return state.resource_budget.max_runtime_seconds - self.elapsed()

    def trace(self, state: ResearchState, kind: str, **details) -> None:
        state.decision_history.append({"event": kind, "elapsed_seconds": self.elapsed(), **details})
        labels = {"initialized": "EXOGEN", "plan": "PLANNER", "decision": "AGENT",
                  "tool_started": "TOOL", "evidence": "EVIDENCE", "hypotheses": "HYPOTHESIS",
                  "revised": "AGENT", "stopped": "AGENT", "report": "REPORT", "provider": "PLANNER"}
        self.emit(f"[{labels[kind]}] {kind} " + json.dumps(details, ensure_ascii=True, default=str))

    def _worker(self, state: ResearchState, action: Decision, timeout: float) -> ToolResult:
        directory = self.directory / "artifacts"
        packet = {"state": state.model_dump(mode="json"), "action": action.model_dump(mode="json"),
                  "directory": str(directory)}
        worker_cache = directory / "runtime"
        worker_cache.mkdir(parents=True, exist_ok=True)
        environment = {key: value for key, value in os.environ.items()
                       if key.upper() not in {"GOOGLE_API_KEY", "GEMINI_API_KEY"}}
        environment.update({name: str(worker_cache) for name in
                            ("MPLCONFIGDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "TEMP", "TMP", "TMPDIR")})
        try:
            proc = subprocess.run([sys.executable, "-X", "utf8", "-m", "exogen.tools.worker"], input=json.dumps(packet),
                                  capture_output=True, encoding="utf-8", timeout=timeout, check=False,
                                  env=environment, cwd=self.workspace)
        except subprocess.TimeoutExpired:
            raise ValueError("Scientific tool exceeded its time limit.") from None
        if proc.returncode != 0:
            raise ValueError("Scientific worker failed.")
        response = json.loads(proc.stdout)
        if "error" in response:
            raise ValueError(response["error"])
        return ToolResult.model_validate(response)

    def _ask(self, state: ResearchState, schema: type[BaseModel], options: list[str],
             validate: Callable) -> BaseModel | None:
        if state.provider == "deterministic" or state.fallback_used:
            return None
        reason = "Provider unavailable."
        for attempt in range(1, 2 + state.resource_budget.max_retries):
            if self.remaining(state) <= 0 or state.llm_calls >= state.resource_budget.max_llm_calls:
                reason = "Model call or runtime budget reached."
                break
            if self.provider is None:
                break
            state.llm_calls += 1
            self.memory.save(state)
            timeout = min(self.remaining(state), state.resource_budget.provider_timeout)
            started = perf_counter()
            failure: dict = {}
            retryable = True
            retry_after = None
            try:
                result = self.provider.complete(schema, policy.INSTRUCTIONS, policy.model_context(state, options),
                                                timeout)
                validate(result)
                self.trace(state, "provider", mode=state.provider, schema=schema.__name__,
                           outcome="accepted", attempt=attempt, call=state.llm_calls,
                           timeout_seconds=round(timeout, 2), duration_seconds=round(perf_counter() - started, 2))
                return result
            except ProviderError as exc:
                reason = exc.category
                retryable = exc.retryable
                retry_after = exc.retry_after_seconds
                failure = {"http_status": exc.http_status, "api_status": exc.api_status,
                           "issues": list(exc.issues)}
            except ValidationError as exc:
                reason = "response_validation"
                failure = {"issues": list(validation_issues(exc))}
            except ValueError as exc:
                reason = ("Unavailable or repeated action." if str(exc) == "Tool is unavailable for this decision."
                          else "scientific_policy_validation")
            self.trace(state, "provider", mode=state.provider, schema=schema.__name__, outcome="rejected",
                       attempt=attempt, call=state.llm_calls, reason=reason,
                       timeout_seconds=round(timeout, 2), duration_seconds=round(perf_counter() - started, 2),
                       retryable=retryable, **failure)
            if not retryable:
                break
            if (attempt <= state.resource_budget.max_retries and state.llm_calls < state.resource_budget.max_llm_calls
                    and reason in {"rate_limited", "service_unavailable", "deadline_exceeded", "connection_error"}):
                delay = max(2 ** attempt, retry_after or 0)
                if delay > 8 or self.remaining(state) <= delay + min(5, state.resource_budget.provider_timeout):
                    self.trace(state, "provider", mode=state.provider, outcome="retry_skipped", reason=reason,
                               retry_after_seconds=retry_after)
                    break
                self.trace(state, "provider", mode=state.provider, outcome="retry_wait", reason=reason,
                           retry_delay_seconds=delay)
                sleep(delay)
                if self.cancelled():
                    raise KeyboardInterrupt
        fallback = state.fallback_enabled and self.remaining(state) > 0
        self.trace(state, "provider", mode=state.provider, reason=reason, fallback=fallback,
                   outcome="fallback" if fallback else "unavailable")
        if fallback:
            state.fallback_used = True
        elif state.llm_calls >= state.resource_budget.max_llm_calls or self.remaining(state) <= 0:
            state.stopping_reason = "resource_budget_exhausted"
        elif reason == "Unavailable or repeated action.":
            state.stopping_reason = "repeated_action_detected"
        else:
            state.stopping_reason = "provider_failure"
        return None

    def initialize_research(self, state: ResearchState) -> str:
        state.available_tools = list(TOOLS)
        self.trace(state, "initialized", research_id=state.research_id, target=state.target, provider=state.provider)
        return "plan_research"

    def plan_research(self, state: ResearchState) -> str:
        options = policy.fallback_plan(state).experiments
        planned = self._ask(state, Plan, options, lambda plan: policy.validate_plan(plan, options, state.target))
        if state.stopping_reason:
            return "finalize_research"
        state.research_plan = planned or policy.fallback_plan(state)
        state.plan_revisions.append(state.research_plan)
        self.trace(state, "plan", mode="deterministic" if state.provider == "deterministic" or state.fallback_used
                   else state.provider, experiments=state.research_plan.experiments,
                   expected_cost=state.research_plan.expected_cost)
        return "select_next_action"

    def select_next_action(self, state: ResearchState) -> str:
        budget = state.resource_budget
        if policy.sufficient(state) and "aggregate_evidence" in state.completed_experiments:
            state.stopping_reason = "sufficient_evidence"
            return "finalize_research"
        if (self.remaining(state) <= 0 or state.iteration_count >= budget.max_iterations
                or state.tool_calls >= budget.max_tool_calls):
            state.stopping_reason = "resource_budget_exhausted"
            return "finalize_research"
        options = policy.eligible(state)
        if not options:
            state.stopping_reason = ("tool_failure" if any(row.tool in policy.PREREQUISITES
                                                          for row in state.failed_experiments)
                                     else "sufficient_evidence" if policy.sufficient(state)
                                     else "insufficient_evidence")
            return "finalize_research"
        if len(options) == 1:
            decision, mode = policy.fallback_decision(state, options[0]), "scientific_policy"
        else:
            def validate(proposal: Decision) -> None:
                policy.validate_decision(proposal, state, options)
                check_action(state, proposal.tool, proposal.arguments)

            proposed = self._ask(state, Decision, options, validate)
            if state.stopping_reason:
                return "finalize_research"
            decision = proposed or policy.fallback_decision(state, options[0])
            mode = state.provider if proposed else "deterministic"
        if decision.tool in state.executed_tools:
            state.stopping_reason = "repeated_action_detected"
            return "finalize_research"
        state.current_action = decision
        self.trace(state, "decision", mode=mode, **decision.model_dump(mode="json"))
        return "execute_scientific_tool"

    def _run(self, state: ResearchState, decision: Decision, *, benchmark: bool = False) -> Evidence:
        name = decision.tool
        state.tool_calls += 1
        if not benchmark:
            state.iteration_count += 1
        self.trace(state, "tool_started", tool=name, call=state.tool_calls)
        # Persist counters before dispatch so interrupted attempts are accounted for.
        self.memory.save(state)
        from exogen.tools.science import digest

        try:
            check_action(state, name, decision.arguments)
            timeout = min(self.remaining(state), state.resource_budget.tool_timeout)
            if timeout <= 0:
                raise ValueError("No time remains for tool execution.")
            result = self.executor(state, decision, timeout)
            if name in ("detect_transits", "acquire_additional_sector") and result.candidate:
                expected = {"period_days": result.candidate.period_days,
                            "depth_ppm": result.candidate.depth_ppm,
                            "duration_hours": result.candidate.duration_hours}
                if any(result.measurements.get(key) != value for key, value in expected.items()):
                    raise ValueError("Detection evidence disagrees with the fitted candidate.")
            elif name == "compare_published_reference" and result.status == "compared":
                if result.measurements.get("detected_period_days") != state.detection_results.period_days:
                    raise ValueError("Benchmark does not match the frozen candidate.")
            # Normalize path spelling without moving a registered grant to a new symlink target.
            inputs = {Path(os.path.abspath(self.workspace / value)) for value in state.initial_files.values()}
            artifacts = {}
            for key, value in result.artifacts.items():
                path = (self.workspace / value).resolve()
                if not path.is_relative_to(self.workspace) or (
                    not path.is_relative_to(self.directory) and path not in inputs
                ):
                    raise ValueError("Scientific artifact is outside its authorized directory.")
                artifacts[key] = str(path)
            hashes = {path: digest(Path(path)) for path in artifacts.values()}
            result = result.model_copy(update={"artifacts": artifacts})
            if name in ("acquire_observations", "preprocess_observations"):
                state.astronomical_data_references.update(result.artifacts)
            if name == "acquire_observations":
                state.target_identifier, state.sector = result.target_identifier, result.sector
                state.observation_sectors = result.sectors
            elif name == "detect_transits":
                state.detection_results, state.alternatives = result.candidate, result.alternatives
                state.astronomical_data_references.update(result.artifacts)
            if "investigation" in result.artifacts:
                investigation = Investigation.model_validate_json(
                    Path(result.artifacts["investigation"]).read_text(encoding="utf-8"))
                if (investigation.identifier, investigation.status, investigation.hypothesis) != (
                    name, result.status, result.hypothesis
                ):
                    raise ValueError("Investigation provenance disagrees with its registration.")
                state.verification_results[name] = result.artifacts["investigation"]
            elif result.hypothesis:
                raise ValueError("Missing underlying investigation artifact.")
            state.artifacts_sha256.update(hashes)
        except (ValueError, OSError, ProviderError) as exc:
            result = ToolResult(status="error", interpretation=str(exc)[:300])
        row = Evidence(evidence_id=f"E{state.tool_calls:03d}", experiment_id=f"X{state.tool_calls:03d}",
                       tool=name, sector=result.sector or state.sector, target=state.target,
                       status=result.status, measurements=result.measurements, units=result.units,
                       uncertainty=result.uncertainty, interpretation=result.interpretation,
                       limitations=result.limitations, artifacts=result.artifacts, hypothesis=result.hypothesis)
        return row

    def execute_scientific_tool(self, state: ResearchState) -> str:
        action = state.current_action
        if action is None:
            raise ValueError("Missing current action.")
        if (self.remaining(state) <= 0 or state.tool_calls >= state.resource_budget.max_tool_calls
                or state.iteration_count >= state.resource_budget.max_iterations):
            state.stopping_reason = "resource_budget_exhausted"
            return "finalize_research"
        row = self._run(state, action)
        state.executed_tools.append(action.tool)
        state.evidence_records.append(row)
        if row.status == "error":
            state.failed_experiments.append(row)
        else:
            state.completed_experiments[action.tool] = row
        return "evaluate_evidence"

    def evaluate_evidence(self, state: ResearchState) -> str:
        row = state.evidence_records[-1]
        self.trace(state, "evidence", evidence_id=row.evidence_id, tool=row.tool, status=row.status,
                   measurements=row.measurements, interpretation=row.interpretation)
        return "update_hypotheses"

    def update_hypotheses(self, state: ResearchState) -> str:
        records = tuple(Investigation(identifier=row.tool, hypothesis=row.hypothesis,
                                      methodology="Phase 4 numerical investigation",
                                      parameters={}, measurements=row.measurements, uncertainty=row.uncertainty,
                                      interpretation=row.interpretation, status=row.status,
                                      limitations=tuple(row.limitations), elapsed_seconds=0)
                        for row in state.evidence_records if row.hypothesis)
        verdict, hypotheses, _ = evaluate(records)
        ids = {row.tool: row.evidence_id for row in state.evidence_records}
        state.provisional_assessment = verdict
        hypothesis_tools = {"H1": ("transit_consistency",), "H2": ("odd_even", "secondary_eclipse"),
                            "H3": ("stellar_variability",), "H4": ("noise_analysis", "robustness"),
                            "H5": ("harmonics",)}
        state.hypothesis_states = []
        for h in hypotheses:
            supports = tuple(ids[name] for name in h.supporting_evidence)
            contradicts = tuple(ids[name] for name in h.contradictory_evidence)
            assessment = ("mixed" if supports and contradicts else "supported" if supports else
                          "contradicted" if contradicts else "unresolved")
            next_tool = next((tool for tool in hypothesis_tools[h.hypothesis]
                              if tool not in state.executed_tools), None)
            state.hypothesis_states.append(HypothesisState.model_validate({
                **h.model_dump(mode="json"), "supporting_evidence": supports,
                "contradictory_evidence": contradicts, "qualitative_assessment": assessment,
                "next_investigation": next_tool,
                "unresolved_contradictions": [*supports, *contradicts] if assessment == "mixed" else [],
            }))
        if not state.hypothesis_revisions or state.hypothesis_states != state.hypothesis_revisions[-1]:
            state.hypothesis_revisions.append(state.hypothesis_states)
        state.unresolved_questions = [f"{h.hypothesis}: {q}" for h in hypotheses for q in h.missing_evidence]
        self.trace(state, "hypotheses", provisional=verdict, open_questions=len(state.unresolved_questions))
        return "revise_plan"

    def revise_plan(self, state: ResearchState) -> str:
        # Reorder on observed evidence. The model can choose among eligible experiments at the next node.
        plan = policy.fallback_plan(state)
        if state.research_plan is not None:
            plan = plan.model_copy(update={"focus": state.research_plan.focus,
                                           "hypotheses": state.research_plan.hypotheses,
                                           "expected_cost": state.research_plan.expected_cost})
        if not state.plan_revisions or plan != state.plan_revisions[-1]:
            state.research_plan = plan
            state.plan_revisions.append(plan)
            self.trace(state, "revised", experiments=plan.experiments, triggered_by=state.evidence_records[-1].evidence_id)
        return "select_next_action"

    def finalize_research(self, state: ResearchState) -> str:
        from .report import write_report

        if not state.blind_frozen:
            state.final_assessment = (state.provisional_assessment if state.stopping_reason == "sufficient_evidence"
                                      or state.provisional_assessment in ("inconclusive", "insufficient_evidence")
                                      else "inconclusive")
            state.blind_frozen = True
            state.current_action = None
            self.trace(state, "stopped", reason=state.stopping_reason, assessment=state.final_assessment)
            self.memory.save(state)
        if not state.benchmark:
            if (not state.skip_reference and state.detection_results is not None
                    and state.tool_calls < state.resource_budget.max_tool_calls and self.remaining(state) > 0):
                action = policy.fallback_decision(state, "compare_published_reference")
                self.trace(state, "decision", mode="post_freeze", **action.model_dump(mode="json"))
                row = self._run(state, action, benchmark=True)
                state.executed_tools.append(row.tool)
                state.evidence_records.append(row)
                state.benchmark = row.measurements or {"status": "pending", "reason": row.interpretation}
                self.trace(state, "evidence", evidence_id=row.evidence_id, tool=row.tool, status=row.status)
            else:
                state.benchmark = {"status": "skipped", "reason": "Disabled, no candidate, or remaining budget too small."}
        state.elapsed_seconds = self.elapsed()
        self.trace(state, "report", directory=str(self.directory))
        state.report_paths = write_report(state, self.directory)
        return END

    def run(self, state: ResearchState) -> ResearchState:
        self.previously_elapsed, self.started = state.elapsed_seconds, perf_counter()
        if state.next_node == END:
            return state
        graph = StateGraph(GraphState)
        nodes = ("initialize_research", "plan_research", "select_next_action", "execute_scientific_tool",
                 "evaluate_evidence", "update_hypotheses", "revise_plan", "finalize_research")

        def wrapper(method):
            def run_node(data: GraphState) -> GraphState:
                current = ResearchState.model_validate(data["research"])
                if not current.blind_frozen and self.cancelled():
                    raise KeyboardInterrupt
                current.next_node = method(current)
                current.elapsed_seconds = self.elapsed()
                self.memory.save(current)
                return {"research": current.model_dump(mode="json")}
            return run_node

        for node in nodes:
            graph.add_node(node, wrapper(getattr(self, node)))
        routes = {name: name for name in (*nodes, END)}
        route = lambda value: value["research"]["next_node"]
        graph.add_conditional_edges(START, route, routes)
        for node in nodes:
            graph.add_conditional_edges(node, route, routes)
        response = graph.compile().invoke({"research": state.model_dump(mode="json")},
                                         config={"recursion_limit": 10 + 6 * state.resource_budget.max_iterations})
        return ResearchState.model_validate(response["research"])

