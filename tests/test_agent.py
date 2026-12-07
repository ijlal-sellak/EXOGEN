"""Offline agent tests with explicitly synthetic observations and scripted providers."""

from pathlib import Path
import json

from pydantic import ValidationError
import pytest

from exogen.agents.graph import ResearchGraph
from exogen.agents.memory import ResearchMemory
from exogen.agents.policy import model_context, validate_decision
from exogen.agents.providers import MockProvider, ProviderError
from exogen.agents.schemas import Budget, Decision, ResearchState, ToolResult
from exogen.tools.registry import TOOLS, check_action
from exogen.tools.science import _compact, save
from exogen.verification.models import TrialData, VerificationConfig
from exogen.verification.registry import TOOLS as VERIFICATION_TOOLS
from test_verification import candidate, synthetic


@pytest.fixture(autouse=True)
def temporary_workspace(tmp_path, monkeypatch):
    """Give the graph's workspace guard the same root as the synthetic session."""
    monkeypatch.chdir(tmp_path)


def _plan():
    return {"focus": "Distinguish competing astrophysical explanations.", "hypotheses": ["H1", "H2"],
            "experiments": ["transit_consistency", "odd_even"], "missing": ["Independent depth measurements"],
            "expected_cost": "low"}


def _proposal(tool, **changes):
    return {"tool": tool, "arguments": {}, "rationale": "Test the current photometric evidence.",
            "question": "Which explanation fits the observed dips?", "information_gain": "Distinguish hypotheses.",
            "evidence_ids": ["E003"], **changes}


def _session(tmp_path, **kwargs):
    memory = ResearchMemory(tmp_path / "memory.sqlite3")
    state = ResearchState(research_id="synthetic-session", target="Synthetic only",
                          user_objective="Investigate these synthetic transit signals", **kwargs)
    memory.create(state)
    return state, memory


@pytest.mark.parametrize("retry_after, delays, fallback", [(3, [3], False), (90, [], True)])
def test_rate_limit_respects_retry_after_or_falls_back(tmp_path, monkeypatch, retry_after, delays, fallback):
    from exogen.agents.schemas import Plan

    slept = []
    monkeypatch.setattr("exogen.agents.graph.sleep", slept.append)
    state, memory = _session(tmp_path, provider="mock", fallback_enabled=True)
    provider = MockProvider([ProviderError("Rate limited.", category="rate_limited", http_status=429,
                                          retry_after_seconds=retry_after), _plan()])
    research = ResearchGraph(tmp_path, memory, provider)
    result = research._ask(state, Plan, ["odd_even", "transit_consistency"], lambda _: None)
    assert slept == delays
    assert state.fallback_used is fallback
    assert (result is None) is fallback
    assert state.llm_calls == (1 if fallback else 2)


def _executor(directory, scenario="planet", *, fail=None, extra=None):
    series = synthetic(scenario, secondary=.006 if scenario == "binary" else 0.)
    best, alternate = candidate(), candidate(1.3 / 2, .006, 480)
    config = VerificationConfig(secondary_phase_steps=48, robustness_max_event_trials=2)

    def call(state, decision, timeout):
        name = decision.tool
        assert timeout > 0
        if fail == name:
            raise ValueError("Synthetic tool failure.")
        if extra:
            extra(state, decision)
        if name == "acquire_observations":
            return ToolResult(target_identifier=1, sector=1, sectors=[1],
                              interpretation="Synthetic data loaded for test.")
        if name == "preprocess_observations":
            return ToolResult(interpretation="Synthetic preprocessing fixture.")
        if name == "detect_transits":
            return ToolResult(candidate=best, alternatives=[alternate],
                              measurements={"period_days": best.period_days, "depth_ppm": best.depth_ppm,
                                            "duration_hours": best.duration_hours},
                              interpretation="Synthetic candidate fixture.")
        if name == "aggregate_evidence":
            return ToolResult(measurements={"assessment": state.provisional_assessment},
                              interpretation="Synthetic aggregation fixture.")
        if name == "compare_published_reference":
            assert state.blind_frozen
            return ToolResult(status="pending", interpretation="Synthetic offline benchmark fixture.",
                              measurements={"status": "pending", "reason": "Synthetic archive response."})
        function = VERIFICATION_TOOLS[name].function
        if name == "odd_even":
            result = function(series, best, config, (alternate,))
        elif name == "harmonics":
            result = function(series, best, (alternate,), config)
        elif name == "robustness":
            result = function(TrialData(series, series), best, (alternate,), config)
        else:
            result = function(series, best, config)
        measurements, units = _compact(result)
        artifacts = directory / "artifacts"
        artifacts.mkdir(exist_ok=True)
        return ToolResult(measurements=measurements, units=units, status=result.status,
                          interpretation=result.interpretation, hypothesis=result.hypothesis,
                          artifacts={"investigation": save(artifacts / f"{name}.json",
                                                           result.model_dump(mode="json"))})
    return call


@pytest.mark.parametrize("scenario,verdict", [
    ("planet", "planet_like_candidate"),
    ("binary", "suspected_false_positive"),
    ("noise", "insufficient_evidence"),
])
def test_graph_adapts_to_synthetic_evidence(tmp_path, scenario, verdict):
    state, memory = _session(tmp_path)
    result = ResearchGraph(tmp_path, memory, executor=_executor(tmp_path, scenario)).run(state)
    assert result.final_assessment == verdict
    assert result.observation_sectors == [1]
    assert result.executed_tools[:3] == ["acquire_observations", "preprocess_observations", "detect_transits"]
    assert len(result.executed_tools) == len(set(result.executed_tools))
    if scenario == "planet":
        assert result.executed_tools[5] == "secondary_eclipse"
    if scenario == "binary":
        assert result.executed_tools.index("harmonics") < result.executed_tools.index("secondary_eclipse")
    assert result.plan_revisions and result.hypothesis_revisions
    ids = {row.evidence_id for row in result.evidence_records}
    assert len(ids) == len(result.evidence_records)
    assert all(ref in ids for h in result.hypothesis_states
               for ref in (*h.supporting_evidence, *h.contradictory_evidence))
    assert memory.load(state.research_id) == result
    report = json.loads(Path(result.report_paths["json"]).read_text(encoding="utf-8"))
    assert report["blind_assessment"] == verdict
    assert report["detection"]["period_days"] == candidate().period_days
    assert all(row["tool"] != "compare_published_reference" for row in report["blind_evidence"])


def test_model_selects_an_allowed_different_first_investigation(tmp_path):
    state, memory = _session(tmp_path, provider="mock", fallback_enabled=True)
    provider = MockProvider([_plan(), _proposal("noise_analysis")])
    result = ResearchGraph(tmp_path, memory, provider, _executor(tmp_path)).run(state)
    assert result.executed_tools[3] == "noise_analysis"
    assert result.executed_tools[4] == "robustness" or "robustness" in result.executed_tools
    assert result.llm_calls == 4  # one plan, one valid decision, two failed attempts
    assert result.fallback_used
    context = provider.contexts[1]
    assert "E003" in {row["id"] for row in context["completed"]}
    assert context["plan"] is not None


def test_validation_rejects_paths_unknown_evidence_and_claims(tmp_path):
    state, _ = _session(tmp_path)
    with pytest.raises(ValidationError):
        check_action(state, "acquire_observations", {"path": "forbidden"})
    with pytest.raises(ValueError, match="prerequisite"):
        check_action(state, "odd_even", {})
    with pytest.raises(ValueError, match="unknown evidence"):
        validate_decision(Decision.model_validate(_proposal("odd_even")), state, ["odd_even"])
    bad = Decision.model_validate(_proposal("odd_even", evidence_ids=[], rationale="Confirmed planet"))
    with pytest.raises(ValueError, match="prohibited"):
        validate_decision(bad, state, ["odd_even"])


@pytest.mark.parametrize("responses,reason", [
    ([{"invalid": True}, {"invalid": True}], "provider_failure"),
    ([ProviderError("mock unavailable"), ProviderError("mock unavailable")], "provider_failure"),
    ([_plan(), _proposal("detect_transits"), _proposal("detect_transits")], "repeated_action_detected"),
])
def test_invalid_provider_or_repeated_action_stops(tmp_path, responses, reason):
    state, memory = _session(tmp_path, provider="mock")
    result = ResearchGraph(tmp_path, memory, MockProvider(responses), _executor(tmp_path)).run(state)
    assert result.stopping_reason == reason
    assert result.final_assessment != "planet_like_candidate"
    assert result.executed_tools.count("detect_transits") <= 1


def test_tool_failure_and_budget_keep_partial_evidence(tmp_path):
    state, memory = _session(tmp_path, resource_budget=Budget(max_tool_calls=2))
    result = ResearchGraph(tmp_path, memory, executor=_executor(tmp_path)).run(state)
    assert result.stopping_reason == "resource_budget_exhausted"
    assert result.tool_calls == 2
    assert result.final_assessment == "insufficient_evidence"
    state, memory = _session(tmp_path / "other")
    directory = tmp_path / "other"
    result = ResearchGraph(directory, memory, executor=_executor(directory, fail="acquire_observations")).run(state)
    assert result.stopping_reason == "tool_failure"
    assert result.failed_experiments[0].tool == "acquire_observations"


def test_checkpoint_resume_does_not_repeat_successful_tool(tmp_path):
    state, memory = _session(tmp_path)

    def interrupt(state, action):
        if action.tool == "odd_even":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ResearchGraph(tmp_path, memory, executor=_executor(tmp_path, extra=interrupt)).run(state)
    saved = memory.load(state.research_id)
    assert saved.next_node == "execute_scientific_tool"
    assert "acquire_observations" in saved.completed_experiments
    artifact = str((tmp_path / "artifacts" / "transit_consistency.json").resolve())
    assert saved.verification_results["transit_consistency"] == artifact
    assert artifact in saved.artifacts_sha256
    result = ResearchGraph(Path("."), memory, executor=_executor(tmp_path)).run(saved)
    assert result.executed_tools.count("acquire_observations") == 1
    assert result.executed_tools.count("transit_consistency") == 1
    assert result.verification_results["transit_consistency"] == artifact
    assert result.final_assessment == "planet_like_candidate"


@pytest.mark.parametrize("kind,allowed", [
    ("absolute", True), ("relative", True), ("normalized", True), ("registered_input", True),
    ("external", False), ("traversal", False), ("other_session", False),
])
def test_artifact_authorization_in_temporary_workspace(tmp_path, monkeypatch, kind, allowed):
    workspace = tmp_path / "workspace"
    session = workspace / "session"
    artifact = session / "artifacts" / "observation.json"
    registered = workspace / "input.json"
    external = tmp_path / "outside.json"
    sibling = workspace / "session-other" / "observation.json"
    for path in (artifact, registered, external, sibling):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    monkeypatch.chdir(workspace)
    paths = {
        "absolute": str(artifact),
        "relative": "session/artifacts/observation.json",
        "normalized": "session/artifacts/../artifacts/observation.json",
        "registered_input": str(registered),
        "external": str(external),
        "traversal": "session/artifacts/../../input.json",
        "other_session": str(sibling),
    }
    state, memory = _session(
        session, resource_budget=Budget(max_tool_calls=1),
        initial_files={"csv": "input.json"} if kind == "registered_input" else
        {"csv": str(external)} if kind == "external" else {},
    )

    def executor(state, decision, timeout):
        return ToolResult(interpretation="Synthetic acquisition artifact.",
                          artifacts={"csv": paths[kind]})

    result = ResearchGraph(Path("session"), memory, executor=executor).run(state)
    evidence = result.evidence_records[0]
    if allowed:
        expected = str((registered if kind == "registered_input" else artifact).resolve())
        assert evidence.status == "ok"
        assert evidence.artifacts == {"csv": expected}
        assert result.astronomical_data_references == {"csv": expected}
        assert expected in result.artifacts_sha256
    else:
        assert evidence.status == "error"
        assert evidence.interpretation == "Scientific artifact is outside its authorized directory."
        assert not result.astronomical_data_references
        assert not result.artifacts_sha256


def test_session_lease_blocks_overlapping_writers(tmp_path):
    state, memory = _session(tmp_path)
    with memory.lease(state.research_id):
        with pytest.raises(ValueError, match="already running"):
            with memory.lease(state.research_id):
                pytest.fail("Concurrent lease was granted.")
    with memory.lease(state.research_id):
        assert memory.load(state.research_id) == state


def test_benchmark_is_never_in_model_context(tmp_path):
    state, _ = _session(tmp_path)
    state.benchmark = {"published_period_days": 9999.123456}
    state.initial_files["source_detection"] = "confidential/path"
    context = json.dumps(model_context(state, ["odd_even"]))
    assert "9999" not in context and "benchmark" not in context and "confidential" not in context
    with pytest.raises(ValueError):
        check_action(state, "compare_published_reference", {})


def test_registry_has_execution_inputs_and_output_contracts():
    assert len(TOOLS) == 14
    assert all(tool.describe()["input_schema"]["additionalProperties"] is False and callable(tool.execute)
               for tool in TOOLS.values())

