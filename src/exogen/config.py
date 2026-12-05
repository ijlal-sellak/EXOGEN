"""Centralized runtime configuration."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """Load EXOGEN settings from the environment and the local dotenv file."""

    model_config = SettingsConfigDict(
        env_prefix="EXOGEN_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: LogLevel = "INFO"
    data_dir: Path = Path("data")
    reports_dir: Path = Path("reports")
    llm_provider: Literal["deterministic", "gemini", "ollama"] = "deterministic"
    llm_model: str | None = None
    google_api_key: SecretStr | None = Field(default=None, validation_alias="GOOGLE_API_KEY")
    ollama_base_url: str = Field(default="http://localhost:11434", validation_alias="OLLAMA_BASE_URL")
    max_iterations: int = 20
    max_tool_calls: int = 20
    max_llm_calls: int = 16
    max_runtime_seconds: float = 180
    max_retries: int = 1
    provider_timeout_seconds: float = 90
    tool_timeout_seconds: float = 45
