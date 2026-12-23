from __future__ import annotations

from contextlib import contextmanager
import os
import re
import logging
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator, Literal

from pydantic import AliasChoices, Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


logger = logging.getLogger(__name__)

CONSTRAINED_MEMORY_LIMIT_BYTES = 600 * 1024 * 1024
CONSTRAINED_DUCKDB_MEMORY_LIMIT = "256MB"
DEFAULT_LAPTOP_DUCKDB_CAP_MB = 1024
# Local Ollama models (e.g. qwen2.5:3b) occupy ~1.93 GB weights (~2.2-2.3 GB incl. KV/runtime).
OLLAMA_RESIDENT_RESERVE_MB = 2250.0
MIN_HEADROOM_AFTER_OLLAMA_MB = 1024.0
# Empirically verified multi-table input ceiling on a 15.27 GB Windows laptop:
# ~500 MB (524.81 MB synthetic run peaked at 2,835.57 MB RSS / 422.41 MB DuckDB spill
# across prepare_master_analytics_for_eda + PyArrow/Parquet export handoff), NOT 2 GB.
PROVEN_SAFE_LAPTOP_DATASET_CEILING_MB = 500
PROVEN_500MB_TRANSIENT_EXPORT_PEAK_MB = 2835.57
_OLLAMA_PS_CACHE_LOCK = threading.Lock()
_OLLAMA_PS_CACHE: dict[str, tuple[float, list[dict[str, Any]]]] = {}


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


def live_available_memory_bytes() -> int | None:
    """Return live free/available RAM in bytes, respecting cgroup headroom when present."""
    sys_avail: int | None = None
    try:
        import psutil

        avail = int(psutil.virtual_memory().available)
        if avail > 0:
            sys_avail = avail
    except (ImportError, OSError, AttributeError):
        sys_avail = None

    cgroup_avail: int | None = None
    for limit_path, current_path in (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    ):
        try:
            raw_limit = limit_path.read_text(encoding="ascii").strip()
            if raw_limit.casefold() == "max":
                continue
            limit_val = int(raw_limit)
            if 0 < limit_val < (1 << 60):
                used_val = int(current_path.read_text(encoding="ascii").strip())
                cgroup_avail = max(0, limit_val - used_val)
                break
        except (OSError, ValueError):
            continue

    if cgroup_avail is not None and sys_avail is not None:
        return min(cgroup_avail, sys_avail)
    return cgroup_avail if cgroup_avail is not None else sys_avail


def ollama_resident_models(base_url: str | None = None, *, timeout_seconds: float = 0.15) -> list[dict[str, Any]]:
    """Return currently resident Ollama models from `/api/ps` without blocking."""
    raw = str(base_url or os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_CHAT_BASE_URL") or "http://127.0.0.1:11434").strip().rstrip("/")
    if not raw:
        return []
    resolved = re.sub(r"^(https?://)localhost(?=[:/]|$)", r"\g<1>127.0.0.1", raw, flags=re.IGNORECASE)
    now = time.monotonic()
    with _OLLAMA_PS_CACHE_LOCK:
        cached = _OLLAMA_PS_CACHE.get(resolved)
        if cached is not None and (now - cached[0]) < 5.0:
            return list(cached[1])
    models: list[dict[str, Any]] = []
    try:
        import httpx

        resp = httpx.get(
            f"{resolved}/api/ps",
            timeout=httpx.Timeout(connect=timeout_seconds, read=timeout_seconds, write=timeout_seconds, pool=timeout_seconds),
        )
        if resp.is_success:
            body = resp.json()
            if isinstance(body, dict) and isinstance(body.get("models"), list):
                models = [item for item in body["models"] if isinstance(item, dict)]
    except Exception:
        models = []
    with _OLLAMA_PS_CACHE_LOCK:
        _OLLAMA_PS_CACHE[resolved] = (time.monotonic(), list(models))
    return models


def _parse_memory_limit_bytes(value: str) -> int:
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(B|KB|MB|GB|TB)\s*", value, re.I)
    if match is None:
        raise ValueError("DuckDB memory limit must be a size such as 512MB or 4GB")
    factor = {"B": 1, "KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}[match.group(2).upper()]
    return int(float(match.group(1)) * factor)


def default_duckdb_memory_limit() -> str:
    """Bound DuckDB using both total and live available RAM so the laptop stays responsive."""
    total = available_memory_bytes()
    if total is None:
        return "512MB"
    if total <= CONSTRAINED_MEMORY_LIMIT_BYTES:
        return CONSTRAINED_DUCKDB_MEMORY_LIMIT
    total_mb = max(256, int(total * 0.35 / (1024**2)))
    live_avail = live_available_memory_bytes()
    if live_avail is not None and live_avail > 0:
        avail_mb = max(256, int(live_avail * 0.45 / (1024**2)))
        mebibytes = min(total_mb, avail_mb, DEFAULT_LAPTOP_DUCKDB_CAP_MB)
    else:
        mebibytes = min(total_mb, DEFAULT_LAPTOP_DUCKDB_CAP_MB)
    return f"{max(256, mebibytes)}MB"


def assess_duckdb_ollama_headroom(
    requested: str | None = None,
    *,
    total_memory_bytes: int | None = None,
    ollama_base_url: str | None = None,
) -> dict[str, Any]:
    """Evaluate live free RAM and realistic ~2.2 GB Ollama reserve before opening heavy DuckDB."""
    base_limit = effective_duckdb_memory_limit(requested, total_memory_bytes=total_memory_bytes)
    requested_mb = max(1, int(_parse_memory_limit_bytes(base_limit) / (1024**2)))
    if is_constrained_container(total_memory_bytes):
        return {
            "duckdb_limit": base_limit,
            "available_mb": None,
            "reserve_mb": 0.0,
            "headroom_after_reserve_mb": None,
            "ollama_resident": False,
            "co_residency_safe": False,
            "warning": "Constrained container detected; DuckDB capped at container limit.",
            "proven_safe_dataset_ceiling_mb": PROVEN_SAFE_LAPTOP_DATASET_CEILING_MB,
        }
    live_avail = live_available_memory_bytes()
    if live_avail is None or live_avail <= 0:
        return {
            "duckdb_limit": base_limit,
            "available_mb": None,
            "reserve_mb": 0.0,
            "headroom_after_reserve_mb": None,
            "ollama_resident": False,
            "co_residency_safe": True,
            "warning": None,
            "proven_safe_dataset_ceiling_mb": PROVEN_SAFE_LAPTOP_DATASET_CEILING_MB,
        }
    avail_mb = live_avail / (1024**2)
    ollama_disabled = str(os.getenv("LLM_PROVIDER", "") or "").strip().casefold() in {"disabled", "rules", "off", "none"}
    base_url_env = ollama_base_url if ollama_base_url is not None else (os.getenv("OLLAMA_BASE_URL") or os.getenv("OLLAMA_CHAT_BASE_URL") or "")
    ollama_possible = (not ollama_disabled) and (bool(base_url_env.strip()) or not os.getenv("GROQ_API_KEY"))
    reserve_mb = 0.0
    resident: list[dict[str, Any]] = []
    warning: str | None = None
    co_residency_safe = True
    if ollama_possible:
        resident = ollama_resident_models(base_url_env or "http://127.0.0.1:11434")
        if not resident and avail_mb < 7168.0:
            # Keep realistic 2.2 GB headroom if an on-demand local model could still be loaded.
            reserve_mb = OLLAMA_RESIDENT_RESERVE_MB
            headroom_after_reserve = avail_mb - reserve_mb
            if headroom_after_reserve < MIN_HEADROOM_AFTER_OLLAMA_MB:
                co_residency_safe = False
                warning = (
                    f"Low live free RAM ({avail_mb:.0f} MB available) cannot safely co-host heavy DuckDB "
                    f"and on-demand Ollama (~{OLLAMA_RESIDENT_RESERVE_MB:.0f} MB incl. KV); "
                    f"lowering DuckDB cap and keeping Ollama warmup lazy."
                )
    headroom_mb = max(0.0, avail_mb - reserve_mb)
    safe_cap_mb = max(256, min(DEFAULT_LAPTOP_DUCKDB_CAP_MB, int(headroom_mb * 0.30)))
    resolved_limit = f"{min(requested_mb, safe_cap_mb)}MB"
    return {
        "duckdb_limit": resolved_limit,
        "available_mb": round(avail_mb, 2),
        "reserve_mb": reserve_mb,
        "headroom_after_reserve_mb": round(headroom_mb, 2),
        "ollama_resident": bool(resident),
        "co_residency_safe": co_residency_safe,
        "warning": warning,
        "proven_safe_dataset_ceiling_mb": PROVEN_SAFE_LAPTOP_DATASET_CEILING_MB,
    }


def heavy_duckdb_memory_limit(
    requested: str | None = None,
    *,
    total_memory_bytes: int | None = None,
    ollama_base_url: str | None = None,
) -> str:
    """Re-check live free RAM and realistic Ollama residency before opening a heavy DuckDB connection."""
    info = assess_duckdb_ollama_headroom(
        requested,
        total_memory_bytes=total_memory_bytes,
        ollama_base_url=ollama_base_url,
    )
    if info.get("warning") and not is_constrained_container(total_memory_bytes):
        logger.warning("%s (duckdb_limit=%s)", info["warning"], info["duckdb_limit"])
    return str(info["duckdb_limit"])


def duckdb_threads(requested: int | None = None) -> int:
    """Return configured DuckDB worker thread count (defaults to 2)."""
    if requested is not None:
        return max(1, min(8, int(requested)))
    raw = str(os.getenv("DATAPILOT_DUCKDB_THREADS", "2") or "2").strip()
    try:
        return max(1, min(8, int(raw)))
    except ValueError:
        return 2


def create_per_connection_spill_dir(base_dir: str | Path | None = None) -> Path:
    """Create an isolated per-connection UUID spill directory to prevent worker races."""
    root = Path(base_dir or os.getenv("DUCKDB_TEMP_DIRECTORY") or "work/duckdb_tmp").expanduser()
    spill_dir = root / uuid.uuid4().hex
    spill_dir.mkdir(parents=True, exist_ok=True)
    return spill_dir.resolve()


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


@contextmanager
def open_duckdb_connection(
    database: str | Path = ":memory:",
    *,
    requested_memory: str | None = None,
    temp_directory: str | Path | None = None,
    preserve_insertion_order: bool = False,
    threads: int | None = None,
    heavy: bool = False,
) -> Iterator[Any]:
    """Open a bounded DuckDB connection with an isolated per-connection UUID spill dir."""
    import duckdb

    mem_limit = (
        heavy_duckdb_memory_limit(requested_memory)
        if heavy
        else effective_duckdb_memory_limit(requested_memory)
    )
    spill_dir = create_per_connection_spill_dir(temp_directory)
    cfg = {
        "memory_limit": mem_limit,
        "temp_directory": str(spill_dir),
        "TimeZone": "UTC",
    }
    con = duckdb.connect(database=str(database), config=cfg)
    try:
        con.execute(f"SET threads={duckdb_threads(threads)}")
        con.execute(f"SET preserve_insertion_order={'true' if preserve_insertion_order else 'false'}")
        yield con
    finally:
        try:
            con.close()
        except Exception:
            pass
        shutil.rmtree(spill_dir, ignore_errors=True)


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
    llm_base_url: str = "http://127.0.0.1:11434/v1"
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
        default="http://127.0.0.1:11434",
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
