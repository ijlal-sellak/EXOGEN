"""Smoke tests for Phase 1 package boundaries and runtime setup."""

import importlib
import logging
from pathlib import Path

import pytest

from exogen.config import Settings
from exogen.logging import configure_logging


@pytest.mark.parametrize(
    "package", ["astronomy", "agents", "ml", "tools", "verification", "reporting"]
)
def test_package_imports(package: str) -> None:
    importlib.import_module(f"exogen.{package}")


def test_settings_prioritize_environment_over_dotenv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("EXOGEN_DATA_DIR", raising=False)
    monkeypatch.delenv("EXOGEN_REPORTS_DIR", raising=False)
    monkeypatch.setenv("EXOGEN_LOG_LEVEL", "DEBUG")
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "EXOGEN_LOG_LEVEL=WARNING\nEXOGEN_DATA_DIR=observations\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=dotenv)

    assert settings.log_level == "DEBUG"
    assert settings.data_dir == Path("observations")
    assert settings.reports_dir == Path("reports")


def test_logging_setup_is_repeatable(capsys: pytest.CaptureFixture[str]) -> None:
    logger = logging.getLogger("exogen")
    original_handlers = logger.handlers.copy()
    original_level = logger.level
    original_propagation = logger.propagate
    try:
        for handler in original_handlers:
            logger.removeHandler(handler)
        settings = Settings(_env_file=None, log_level="DEBUG")
        configure_logging(settings)
        configure_logging(settings)
        logging.getLogger("exogen.astronomy").debug("Smoke test")
        assert len(logger.handlers) == 1
        output = capsys.readouterr().err
        assert "Z DEBUG exogen.astronomy Smoke test" in output
        assert output.count("Smoke test") == 1
    finally:
        for handler in logger.handlers.copy():
            logger.removeHandler(handler)
            handler.close()
        for handler in original_handlers:
            logger.addHandler(handler)
        logger.setLevel(original_level)
        logger.propagate = original_propagation
