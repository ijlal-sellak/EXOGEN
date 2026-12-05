"""Opt-in provider handshake using a synthetic planning prompt."""

import os

import pytest

from exogen.agents.providers import create_provider
from exogen.agents.schemas import Plan
from exogen.config import Settings


@pytest.mark.skipif(os.getenv("EXOGEN_RUN_LIVE_LLM_TEST") != "1", reason="requires a configured live model")
def test_live_provider_structured_plan() -> None:
    config = Settings()
    assert config.llm_provider in ("gemini", "ollama"), "Set EXOGEN_LLM_PROVIDER to a live provider."
    provider = create_provider(config.llm_provider, config.llm_model, config.google_api_key, config.ollama_base_url)
    assert provider is not None
    plan = provider.complete(
        Plan, "Return a synthetic research plan with exactly the listed tool as its sole experiment.",
        {"objective": "Test alternating dips", "eligible_tools": [{"name": "odd_even"}]},
        config.provider_timeout_seconds,
    )
    assert plan.experiments == ["odd_even"]

