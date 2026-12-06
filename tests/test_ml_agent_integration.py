"""Offline checks with synthetic science evidence and an optional ML result."""

import json

import pytest

from exogen.agents.graph import ResearchGraph
from exogen.agents.schemas import ToolResult
from exogen.tools.registry import check_action
from exogen.tools.science import run_science
from test_agent import _executor, _session
from test_verification import candidate


def test_agent_can_request_ml_without_overriding_science(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state, memory = _session(tmp_path)
    state.user_objective = "Investigate using machine learning as complementary evidence"
    base = _executor(tmp_path)

    def executor(state, action, timeout):
        if action.tool == "ml_candidate_assessment":
            assert state.provisional_assessment == "planet_like_candidate"
            return ToolResult(measurements={"predicted_class": "false_positive",
                                           "scientific_comparison": "conflict"},
                              interpretation="Synthetic conflicting ML evidence.")
        return base(state, action, timeout)

    result = ResearchGraph(tmp_path, memory, executor=executor).run(state)
    assert result.final_assessment == "planet_like_candidate"
    assert "ml_candidate_assessment" not in result.verification_results
    row = result.completed_experiments["ml_candidate_assessment"]
    assert row.hypothesis is None and row.measurements["scientific_comparison"] == "conflict"
    assert result.executed_tools.index(row.tool) < result.executed_tools.index("compare_published_reference")


def test_ml_tool_keeps_prerequisite_and_artifact_security(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state, _ = _session(tmp_path)
    with pytest.raises(ValueError, match="prerequisite"):
        check_action(state, "ml_candidate_assessment", {})
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        check_action(state, "ml_candidate_assessment", {"model_path": "../forbidden.skops"})
    quality = tmp_path / "quality.json"
    quality.write_text(json.dumps({"metadata": {"mission": "TESS"}}), encoding="utf-8")
    state.astronomical_data_references = {"quality": str(quality)}
    state.detection_results = candidate()
    result = run_science(state, tmp_path, "ml_candidate_assessment")
    assert result.status == "insufficient_data"
    assert result.measurements["status"] == "insufficient_ml_evidence"
    assert not result.artifacts

