from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationInfo, field_validator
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
        "groq",
        "ollama",
        "lmstudio",
        "anthropic",
        "gemini",
        "openrouter",
        "nvidia",
        "cloudflare",
    ] = "disabled"

    llm_model: str = Field(default="", validate_default=True)
    llm_timeout_seconds: int = Field(default=30, ge=1)
    llm_max_retries: int = Field(default=2, ge=0)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "local"

    # Provider-specific API keys (optional, can also be set via standard env vars)
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    openai_api_keys: str = ""
    gemini_api_keys: str = ""
    openrouter_api_key: str = ""
    openrouter_api_keys: str = ""
    nvidia_api_key: str = ""
    nvidia_api_keys: str = ""
    cloudflare_account_id: str = ""
    cloudflare_api_key: str = ""
    cloudflare_api_keys: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    cloudflare_base_url: str = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"

    # Fast conversational routing credentials and local Ollama fallback.
    groq_api_key: str = ""
    groq_api_keys: str = ""
    groq_model: str = Field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), validate_default=True)
    groq_base_url: str = "https://api.groq.com/openai/v1"
    ollama_chat_base_url: str = "http://127.0.0.1:11434"
    ollama_chat_model: str = "qwen2.5-coder"

    # File Processing
    large_file_threshold_mb: int = Field(default=64, ge=1)

    # DuckDB Configuration
    duckdb_memory_limit: str = "4GB"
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

    @field_validator("llm_model", mode="before")
    @classmethod
    def normalize_gemini_model(cls, value: str | None, info: ValidationInfo) -> str:
        model = str(value or "").strip()
        if info.data.get("llm_provider") == "gemini" and model in {
            "", "gemini-2.0-flash", "gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.0-flash",
        }:
            return "gemini-3.8-flash"
        return model

    @field_validator("groq_model", mode="before")
    @classmethod
    def normalize_groq_model(cls, value: str | None) -> str:
        model = str(value or "").strip()
        if model in {"", "llama-3.3-70b-versatile"}:
            return "openai/gpt-oss-20b"
        return model

    @field_validator("llm_provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        supported = {
            "disabled",
            "openai",
            "openai-compatible",
            "groq",
            "ollama",
            "lmstudio",
            "anthropic",
            "gemini",
            "openrouter",
            "nvidia",
            "cloudflare",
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
