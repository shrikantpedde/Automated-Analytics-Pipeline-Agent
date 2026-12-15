from __future__ import annotations

import os
import re
import logging
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


logger = logging.getLogger(__name__)

CONSTRAINED_MEMORY_LIMIT_BYTES = 600 * 1024 * 1024
CONSTRAINED_DUCKDB_MEMORY_LIMIT = "256MB"


def available_memory_bytes() -> int | None:
    """Return the effective container memory limit, falling back to system RAM."""
    for limit_path in (
        Path("/sys/fs/cgroup/memory.max"),
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    ):
        try:
            raw = limit_path.read_text(encoding="ascii").strip()
            if raw.casefold() == "max":
                continue
            value = int(raw)
            # cgroup v1 reports a very large sentinel for an unlimited limit.
            if 0 < value < (1 << 60):
                return value
        except (OSError, ValueError):
            continue
    try:
        import psutil

        value = int(psutil.virtual_memory().total)
        if value > 0:
            return value
    except (ImportError, OSError, AttributeError):
        pass
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def default_duckdb_memory_limit() -> str:
    """Reserve most container RAM for Python, reports, and the web server."""
    total = available_memory_bytes()
    if total is None:
        return "512MB"
    if total <= CONSTRAINED_MEMORY_LIMIT_BYTES:
        return CONSTRAINED_DUCKDB_MEMORY_LIMIT
    mebibytes = max(1, int(total * 0.35 / (1024**2)))
    return f"{mebibytes}MB"


def duckdb_memory_limit_is_explicit(value: str | None) -> bool:
    """Validate a DuckDB memory quantity before passing it to SQL."""
    return bool(value and re.fullmatch(r"\s*\d+(?:\.\d+)?\s*(?:B|KB|MB|GB|TB)\s*", value, re.I))


def is_constrained_container(total_memory_bytes: int | None = None) -> bool:
    """Whether the process runs under a memory cap that needs stricter upload limits."""
    total = available_memory_bytes() if total_memory_bytes is None else total_memory_bytes
    return total is not None and total <= CONSTRAINED_MEMORY_LIMIT_BYTES


def effective_duckdb_memory_limit(
    requested: str | None = None,
    *,
    total_memory_bytes: int | None = None,
) -> str:
    """Validate and clamp DuckDB memory to the safe cap for the current container."""
    value = (requested or os.getenv("DUCKDB_MEMORY_LIMIT") or default_duckdb_memory_limit()).strip()
    if not duckdb_memory_limit_is_explicit(value):
        raise ValueError("DuckDB memory limit must be a size such as 512MB or 4GB")
    if not is_constrained_container(total_memory_bytes):
        return value

    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(B|KB|MB|GB|TB)\s*", value, re.I)
    assert match is not None  # validated above
    factor = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}[match.group(2).upper()]
    requested_bytes = int(float(match.group(1)) * factor)
    maximum_bytes = 256 * 1024 * 1024
    return value if requested_bytes <= maximum_bytes else CONSTRAINED_DUCKDB_MEMORY_LIMIT


def duckdb_connection_config(
    requested_memory: str | None = None,
    *,
    temp_directory: str | Path | None = None,
) -> dict[str, str]:
    """Return bounded DuckDB settings with a writable disk-spill directory."""
    memory_limit = effective_duckdb_memory_limit(requested_memory)
    spill_directory = Path(
        temp_directory or os.getenv("DUCKDB_TEMP_DIRECTORY") or "work/duckdb_tmp"
    ).expanduser()
    spill_directory.mkdir(parents=True, exist_ok=True)
    return {
        "memory_limit": memory_limit,
        "temp_directory": str(spill_directory.resolve()),
        "TimeZone": "UTC",
    }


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
        "freellmapi",
    ] = "disabled"

    llm_model: str = Field(default="", validate_default=True)
    llm_timeout_seconds: int = Field(default=12, ge=1)
    ask_ai_total_budget_seconds: float = Field(
        default=60.0,
        ge=1.0,
        validation_alias=AliasChoices("ASK_AI_TOTAL_BUDGET_SECONDS", "ask_ai_total_budget_seconds"),
    )
    llm_max_retries: int = Field(default=1, ge=0)
    llm_cooldown_rate_limit_seconds: int = Field(default=60, ge=0, le=3600)
    llm_rate_limit_cooldown_seconds: int | None = Field(default=None, ge=0, le=3600)
    llm_cooldown_quota_seconds: int = Field(default=900, ge=0, le=86400)
    llm_cooldown_auth_seconds: int = Field(default=900, ge=0, le=3600)
    llm_cooldown_missing_model_seconds: int = Field(default=900, ge=0, le=3600)
    llm_cooldown_local_connect_seconds: int = Field(default=300, ge=0, le=3600)
    llm_cooldown_transient_seconds: int = Field(default=30, ge=0, le=1800)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "local"
    llm_provider_order: str = ""
    ask_ai_provider_order: str = ""

    # Provider-specific API keys (optional, can also be set via standard env vars)
    openai_api_key: str = ""
    openai_api_key_1: str = ""
    openai_api_key_2: str = ""
    openai_api_key_3: str = ""
    anthropic_api_key: str = ""
    gemini_api_key: str = ""
    gemini_api_key_1: str = ""
    gemini_api_key_2: str = ""
    gemini_api_key_3: str = ""
    openai_api_keys: str = ""
    gemini_api_keys: str = ""
    openai_models: str = ""
    openai_model: str = ""
    gemini_models: str = ""
    gemini_model: str = ""
    openrouter_api_key: str = ""
    openrouter_api_key_1: str = ""
    openrouter_api_key_2: str = ""
    openrouter_api_key_3: str = ""
    openrouter_api_keys: str = ""
    openrouter_models: str = ""
    openrouter_model: str = Field(
        default_factory=lambda: os.getenv(
            "OPENROUTER_MODEL",
            "meta-llama/llama-3.3-70b-instruct:free",
        )
    )
    nvidia_api_key: str = ""
    nvidia_api_key_1: str = ""
    nvidia_api_key_2: str = ""
    nvidia_api_key_3: str = ""
    nvidia_api_keys: str = ""
    nvidia_models: str = ""
    nvidia_model: str = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
    cloudflare_account_id: str = ""
    cloudflare_api_key: str = ""
    cloudflare_api_key_1: str = ""
    cloudflare_api_key_2: str = ""
    cloudflare_api_key_3: str = ""
    cloudflare_api_keys: str = ""
    cloudflare_model: str = ""
    freellmapi_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("FREELLMAPI_ENABLED", "freellmapi_enabled"),
    )
    freellmapi_api_key: str = ""
    freellmapi_api_keys: str = ""
    freellmapi_models: str = ""
    freellmapi_model: str = "auto:fastest"
    freellmapi_base_url: str = "https://api.freellmapi.com/v1"
    openai_base_url: str = "https://api.openai.com/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    cloudflare_base_url: str = "https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1"

    # Fast conversational routing credentials and local Ollama fallback.
    groq_api_key: str = ""
    groq_api_key_1: str = ""
    groq_api_key_2: str = ""
    groq_api_key_3: str = ""
    groq_api_keys: str = ""
    groq_models: str = ""
    groq_model: str = Field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), validate_default=True)
    groq_base_url: str = "https://api.groq.com/openai/v1"
    ollama_chat_base_url: str = Field(
        default="http://localhost:11434",
        validation_alias=AliasChoices("OLLAMA_BASE_URL", "OLLAMA_CHAT_BASE_URL"),
    )
    ollama_chat_model: str = Field(
        default="qwen2.5:3b",
        validation_alias=AliasChoices("OLLAMA_MODEL", "OLLAMA_CHAT_MODEL"),
    )

    # File Processing
    large_file_threshold_mb: int = Field(default=64, ge=1)

    # DuckDB Configuration
    duckdb_memory_limit: str = Field(default_factory=default_duckdb_memory_limit)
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
            "", "gemini-2.0-flash", "gemini-3.0-flash",
        }:
            normalized = "gemini-3.8-flash"
            logger.info("Normalized Gemini model ID %r to %r", model or "(default)", normalized)
            return normalized
        return model

    @field_validator("groq_model", mode="before")
    @classmethod
    def normalize_groq_model(cls, value: str | None) -> str:
        model = str(value or "").strip()
        if not model:
            normalized = "openai/gpt-oss-20b"
            logger.info("Normalized Groq model ID %r to %r", model or "(default)", normalized)
            return normalized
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
            "freellmapi",
        }
        if v not in supported:
            raise ValueError(
                f"Unsupported LLM_PROVIDER {v!r}. Choose one of: {', '.join(sorted(supported))}."
            )
        return v

    @field_validator("duckdb_memory_limit")
    @classmethod
    def validate_memory_limit(cls, v: str) -> str:
        value = v.strip()
        if not duckdb_memory_limit_is_explicit(value):
            raise ValueError("DUCKDB_MEMORY_LIMIT must be a size such as 512MB or 4GB")
        return effective_duckdb_memory_limit(value)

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


def dotenv_disabled() -> bool:
    """Return True when environment flags disable automatic repository .env loading."""
    return (
        os.environ.get("PYTHON_DOTENV_DISABLED") == "1"
        or os.environ.get("DATAPILOT_DISABLE_DOTENV") == "1"
    )


def load_settings(env_file: str | Path | None = None) -> Settings:
    """Load settings from environment and optional .env file."""
    if dotenv_disabled():
        repository_env = Path(__file__).resolve().parent.parent / ".env"
        requested_env = Path(env_file).expanduser().resolve() if env_file else None
        if requested_env is None or requested_env == repository_env.resolve():
            return Settings(_env_file=None)
    if env_file:
        return Settings(_env_file=env_file, _env_file_encoding="utf-8")
    return Settings()
