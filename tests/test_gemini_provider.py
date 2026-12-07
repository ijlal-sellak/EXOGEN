"""Gemini SDK boundary tests. No network or live credentials are used."""

import json
from types import SimpleNamespace

from pydantic import SecretStr
import pytest

from exogen.agents import policy
from exogen.agents.providers import GeminiProvider, ProviderError, _gemini_schema
from exogen.agents.schemas import Decision, Plan


def test_wire_schema_constrains_tool_arguments_and_evidence():
    ctx = {"eligible_tools": [{"name": "noise_analysis"}], "completed": [{"id": "E003"}]}
    decision = _gemini_schema(Decision, ctx)
    assert "$defs" not in decision
    assert decision["properties"]["arguments"]["additionalProperties"] is False
    assert decision["properties"]["tool"]["enum"] == ["noise_analysis"]
    evidence = decision["properties"]["evidence_ids"]
    assert evidence["items"]["enum"] == ["E003"]
    assert evidence["minItems"] == 1
    assert "evidence_ids" in decision["required"]
    assert _gemini_schema(Plan, ctx)["properties"]["experiments"]["items"]["enum"] == ["noise_analysis"]


def _mock_sdk(monkeypatch, response=None, error=None):
    genai = pytest.importorskip("google.genai")
    calls = {}

    class Client:
        def __init__(self, *, api_key, http_options):
            calls["options"] = http_options
            self.models = self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def generate_content(self, **kwargs):
            calls.update(kwargs)
            if error:
                raise error
            return SimpleNamespace(text=response, candidates=[])

    monkeypatch.setattr(genai, "Client", Client)
    return calls


def test_sdk_config_and_structured_response(monkeypatch):
    payload = {"tool": "noise_analysis", "arguments": {}, "evidence_ids": ["E003"],
               "rationale": "Assess measured scatter.", "question": "Is noise correlated?",
               "information_gain": "Distinguish an instrumental contribution."}
    calls = _mock_sdk(monkeypatch, json.dumps(payload))
    context = {"eligible_tools": [{"name": "noise_analysis"}], "completed": [{"id": "E003"}]}
    request = GeminiProvider("gemini-4-hydrogen", SecretStr("synthetic-key"))
    assert request.complete(Decision, "Return one action.", context, 60) == Decision.model_validate(payload)
    assert calls["options"].timeout == 60000 and calls["options"].retry_options.attempts == 1
    assert calls["config"].response_mime_type == "application/json"
    assert calls["config"].thinking_config.thinking_level == "LOW"


def test_api_deadline_details_are_safe(monkeypatch):
    genai = pytest.importorskip("google.genai")
    error = genai.errors.ServerError(504, {"error": {"status": "DEADLINE_EXCEEDED",
                                                     "message": "synthetic-key from external error"}}, None)
    _mock_sdk(monkeypatch, error=error)
    with pytest.raises(ProviderError) as caught:
        GeminiProvider("gemini-4-hydrogen", SecretStr("synthetic-key")).complete(Plan, "Plan.", {}, 60)
    assert caught.value.category == "deadline_exceeded"
    assert caught.value.http_status == 504 and caught.value.api_status == "DEADLINE_EXCEEDED"
    assert caught.value.retryable
    assert "synthetic-key" not in str(caught.value)


@pytest.mark.parametrize("code,status,category,retryable", [
    (429, "RESOURCE_EXHAUSTED", "rate_limited", True),
    (503, "UNAVAILABLE", "service_unavailable", True),
    (404, "NOT_FOUND", "model_or_endpoint_not_found", False),
])
def test_provider_distinguishes_service_errors_and_retry_after(monkeypatch, code, status, category, retryable):
    genai = pytest.importorskip("google.genai")
    response = SimpleNamespace(headers={"Retry-After": "4", "Authorization": "hidden"})
    _mock_sdk(monkeypatch, error=genai.errors.APIError(code, {"error": {"status": status}}, response))
    with pytest.raises(ProviderError) as caught:
        GeminiProvider("gemini-4-hydrogen", SecretStr("synthetic-key")).complete(Plan, "Plan.", {}, 30)
    assert caught.value.category == category
    assert caught.value.retryable is retryable
    assert caught.value.retry_after_seconds == 4
    assert "hidden" not in str(caught.value)


@pytest.mark.parametrize("response,category", [(None, "empty_response"), ("{}", "response_validation")])
def test_empty_and_invalid_output_have_distinct_diagnostics(monkeypatch, response, category):
    _mock_sdk(monkeypatch, response)
    with pytest.raises(ProviderError) as caught:
        GeminiProvider("gemini-4-hydrogen", SecretStr("synthetic-key")).complete(Plan, "Plan.", {}, 60)
    assert caught.value.category == category


def test_target_name_is_allowed_but_unverified_measurements_are_rejected():
    plan = Plan(focus="Analyze WASP-18 for evidence.", hypotheses=["H1"],
                experiments=["odd_even"], missing=[], expected_cost="low")
    policy.validate_plan(plan, ["odd_even"], "WASP-18")
    with pytest.raises(ValueError, match="numerical claim"):
        policy.validate_plan(plan.model_copy(update={"focus": "WASP-18 has a period of 3 days."}),
                             ["odd_even"], "WASP-18")

