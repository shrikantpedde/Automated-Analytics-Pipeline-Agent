from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM Configuration
    llm_provider: Literal[
        "disabled",
        "openai",
        "openai-compatible",
        "ollama",
        "lmstudio",
        "anthropic",
        "gemini",
    ] = "disabled"

    llm_model: str = ""
    llm_timeout_seconds: int = Field(default=30, ge=1)
    llm_max_retries: int = Field(default=2, ge=0)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "local"

    # Provider-specific API keys (optional, can also be set via standard env vars)
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""

    # File Processing
    large_file_threshold_mb: int = Field(default=64, ge=1)

    # DuckDB Configuration
    duckdb_memory_limit: str = "2GB"
    duckdb_temp_directory: str = "work/duckdb_tmp"

    # Email Configuration
    smtp_host: str = "smtp.gmail.com"
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_user: str = ""
    smtp_pass: str = ""
    email_from: str = ""

    # Google Drive
    google_drive_client_secrets: str = "credentials.json"
    google_drive_token: str = "token.json"

    @field_validator("llm_provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        supported = {
            "disabled",
            "openai",
            "openai-compatible",
            "ollama",
            "lmstudio",
            "anthropic",
            "gemini",
        }
        if v not in supported:
            raise ValueError(
                f"Unsupported LLM_PROVIDER {v!r}. Choose one of: {', '.join(sorted(supported))}."
            )
        return v

    @field_validator("duckdb_memory_limit")
    @classmethod
    def validate_memory_limit(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("DUCKDB_MEMORY_LIMIT cannot be empty")
        return v.strip()

    @field_validator("duckdb_temp_directory")
    @classmethod
    def validate_temp_dir(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("DUCKDB_TEMP_DIRECTORY cannot be empty")
        Path(v).mkdir(parents=True, exist_ok=True)
        return v.strip()

    @property
    def effective_openai_key(self) -> str:
        return self.openai_api_key or ""

    @property
    def effective_anthropic_key(self) -> str:
        return self.anthropic_api_key or ""

    @property
    def effective_gemini_key(self) -> str:
        return self.gemini_api_key or ""


def load_settings(env_file: str | Path | None = None) -> Settings:
    """Load settings from environment and optional .env file."""
    if env_file:
        return Settings(_env_file=env_file, _env_file_encoding="utf-8")
    return Settings()