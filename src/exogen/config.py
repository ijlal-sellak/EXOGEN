"""Centralized runtime configuration."""

from pathlib import Path
from typing import Literal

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
