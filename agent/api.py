from __future__ import annotations

import csv

import asyncio

import copy

import gc

import hashlib

import inspect

import ipaddress

import json

import logging
import math

import os

from collections import deque
from contextlib import asynccontextmanager
from contextvars import ContextVar

import re

import shutil

import stat

import sys

import subprocess

import tempfile

import threading

import time

import uuid

import zipfile

from datetime import datetime, timezone
from decimal import Decimal

from functools import lru_cache, wraps

from pathlib import Path, PurePosixPath

from typing import Any

from dotenv import load_dotenv

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile

from fastapi.middleware.cors import CORSMiddleware

from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse as StarletteJSONResponse, Response, StreamingResponse

from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel, ConfigDict, Field


from agent.config import Settings, dotenv_disabled, duckdb_connection_config, effective_duckdb_memory_limit, is_constrained_container, load_settings

from agent.emailer import parse_recipients, submit_email
from agent.excel_warnings import suppress_openpyxl_extension_warnings

from agent.llm import (
    LLMConfigurationError,
    LLMUpstreamError,
    NumericClaimVerificationError,
    _harvest_all_context_numbers,
    answer_dataset_question,
    llm_configuration_error,
    unverified_numeric_claims,
)
_ORIGINAL_ANSWER_DATASET_QUESTION = answer_dataset_question
from agent.chat_context import (
    MAX_CONTEXT_CHARS,
    build_variation_summary_sql,
    build_compact_dataset_context,
    build_pipeline_audit_evidence,
    close_run_duckdb_connections,
    context_with_question_evidence,
    execute_read_only_analytical_query,
    filter_internal_agent_columns,
    has_unmapped_requested_concepts,
    missing_schema_capability,
    validate_read_only_analytical_sql,
)
_DEFAULT_BUILD_PIPELINE_AUDIT_EVIDENCE = build_pipeline_audit_evidence
from agent.llm_router import (
    CHAT_RESPONSE_CACHE,
    ChatProviderError,
    active_ask_ai_provider_info,
    generate_readonly_sql,
    route_dataset_chat,
    unwrap_answer_text,
)

from agent.multi_pipeline import run_pipeline

from agent.relational_analytics import build_question_evidence

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _configured_root(env_name: str, default: Path) -> Path:
    raw = os.getenv(env_name, "").strip()
    return Path(raw) if raw else default


_DEFAULT_OUTPUT_ROOT = _configured_root("DATAPILOT_OUTPUT_ROOT", PROJECT_ROOT / "outputs")
OUTPUT_ROOT = _DEFAULT_OUTPUT_ROOT
_RUN_ID_RE = re.compile(r"run_\d{8}_\d{6}(?:_[a-f0-9]{12})?")

_DEFAULT_JOB_STATE_ROOT = _configured_root("DATAPILOT_JOB_STATE_ROOT", PROJECT_ROOT / "work" / "jobs")
JOB_STATE_ROOT = _DEFAULT_JOB_STATE_ROOT

_DEFAULT_UPLOAD_ROOT = _configured_root("DATAPILOT_UPLOAD_ROOT", PROJECT_ROOT / "work" / "web_uploads")
UPLOAD_ROOT = _DEFAULT_UPLOAD_ROOT

_DEFAULT_STAGED_UPLOAD_ROOT = _configured_root("DATAPILOT_STAGED_UPLOAD_ROOT", UPLOAD_ROOT / "staged")
STAGED_UPLOAD_ROOT = _DEFAULT_STAGED_UPLOAD_ROOT


def _output_root() -> Path:
    if OUTPUT_ROOT != _DEFAULT_OUTPUT_ROOT:
        return OUTPUT_ROOT
    return _configured_root("DATAPILOT_OUTPUT_ROOT", OUTPUT_ROOT)


def _job_state_root() -> Path:
    if JOB_STATE_ROOT != _DEFAULT_JOB_STATE_ROOT:
        return JOB_STATE_ROOT
    return _configured_root("DATAPILOT_JOB_STATE_ROOT", JOB_STATE_ROOT)


def _upload_root() -> Path:
    if UPLOAD_ROOT != _DEFAULT_UPLOAD_ROOT:
        return UPLOAD_ROOT
    return _configured_root("DATAPILOT_UPLOAD_ROOT", UPLOAD_ROOT)


def _staged_upload_root() -> Path:
    if STAGED_UPLOAD_ROOT != _DEFAULT_STAGED_UPLOAD_ROOT:
        return STAGED_UPLOAD_ROOT
    raw = os.getenv("DATAPILOT_STAGED_UPLOAD_ROOT", "").strip()
    if raw:
        return Path(raw)
    if _upload_root() != _DEFAULT_UPLOAD_ROOT:
        return _upload_root() / "staged"
    return STAGED_UPLOAD_ROOT

STAGED_UPLOAD_TTL_SECONDS = 6 * 60 * 60

ORPHANED_WORK_TTL_SECONDS = 24 * 60 * 60

DEFAULT_MAX_STORED_RUNS = 20

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

MAX_FILE_BYTES = 200 * 1024 * 1024

MAX_TOTAL_UPLOAD_BYTES = 1024 * 1024 * 1024

MAX_UPLOAD_COUNT = 100

CONSTRAINED_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
CONSTRAINED_MAX_DATASET_ROWS = 100_000

ALLOWED_EXTENSIONS = {

    ".csv", ".xlsx", ".xls", ".xlsm", ".tsv", ".json", ".jsonl",

    ".parquet", ".sqlite", ".db", ".sql", ".feather", ".orc",

    ".sav", ".sas7bdat", ".dta", ".pkl", ".pickle",

    ".txt", ".xml",

}

if not dotenv_disabled():
    load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger("datapilot.api")


def _run_coro_sync(coro: Any) -> Any:
    """Execute a coroutine on the shared router background loop without per-call Proactor teardown."""
    from agent.llm_router import _get_sync_event_loop

    loop = _get_sync_event_loop()
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    return future.result()

def _strict_json_value(value: Any) -> Any:
    """Recursively convert non-finite numeric values to JSON null."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if type(value).__name__ in {"NAType", "NaTType"}:
        return None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, dict):
        return {str(key): _strict_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return _strict_json_value(value.tolist())
    if hasattr(value, "item"):
        return _strict_json_value(value.item())
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


class JSONResponse(StarletteJSONResponse):
    """API JSON response that never emits JavaScript-only NaN/Infinity tokens."""

    def render(self, content: Any) -> bytes:
        return json.dumps(
            jsonable_encoder(_strict_json_value(content)),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")


@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    """Complete server startup immediately, then schedule a delayed non-blocking Ollama probe."""
    async def _delayed_ollama_probe() -> None:
        try:
            await asyncio.sleep(2.0)
            from agent.llm_router import probe_ollama_health, warmup_ollama_model

            settings = load_settings(PROJECT_ROOT / ".env")
            await probe_ollama_health(settings, force=True)
            await warmup_ollama_model(settings, ask_ai_active=False)
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.debug("Delayed startup Ollama health probe skipped.")

    probe_task = asyncio.create_task(_delayed_ollama_probe())
    try:
        yield
    finally:
        if not probe_task.done():
            probe_task.cancel()
            try:
                await probe_task
            except asyncio.CancelledError:
                pass


app = FastAPI(
    title="DataPilot AI local API",
    version="1.0.0",
    default_response_class=JSONResponse,
    lifespan=_app_lifespan,
)


class ChartConfig(BaseModel):
    """Validated chart payload with forward-compatible chart-library options."""

    model_config = ConfigDict(extra="allow")
    id: str | None = None
    title: str | None = None
    type: str | None = None
    data: list[dict[str, Any]] = Field(default_factory=list)


class ChatResponse(BaseModel):
    """Stable JSON contract for Ask AI, including empty collection defaults."""

    model_config = ConfigDict(extra="allow")
    answer: str = ""
    provider: str = ""
    model: str | None = None
    active_provider_model: str | None = None
    intent: str | None = None
    suggested_questions: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    run_id: str | None = None
    session_id: str | None = None
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    charts: list[ChartConfig] = Field(default_factory=list)
    insights: list[str] = Field(default_factory=list)
    error: dict[str, Any] | str | None = None
    detail: str | None = None


class AnalysisResponse(BaseModel):
    """Common analytics envelope; absent optional collections are always arrays."""

    model_config = ConfigDict(extra="allow")
    available: bool = False
    run_id: str | None = None
    summary: dict[str, Any] | None = None
    charts: list[ChartConfig] = Field(default_factory=list)
    insights: list[str] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=lambda: {"columns": [], "rows": [], "total_rows": 0, "truncated": False})


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=64)
    run_id: str | None = Field(default=None, max_length=32)
    dataset_context: str = Field(default="", max_length=4000)
    stream: bool = False

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "DATAPILOT_CORS_ORIGINS",
        "http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:4173,http://localhost:4173",
    ).split(",")
    if origin.strip()
]

app.add_middleware(

    CORSMiddleware,

    allow_origins=cors_origins or ["http://127.0.0.1:5173"],

    allow_credentials=False,

    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],

    allow_headers=["Content-Type", "Authorization", "X-Workspace-Id", "X-Workspace-Token", "X-Session-Token"],

)

_REQUEST_WORKSPACE_CTX: ContextVar[str | None] = ContextVar("datapilot_request_workspace", default=None)
_REQUEST_TOKEN_CTX: ContextVar[str | None] = ContextVar("datapilot_request_workspace_token", default=None)


_RATE_LIMIT_LOCK = threading.Lock()
_RATE_LIMIT_BUCKETS: dict[str, deque[float]] = {}


def _client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return str(request.client.host)
    return "127.0.0.1"


def _rate_limit_check(request: Request, bucket: str, default_limit: int, env_var: str) -> JSONResponse | None:
    raw = os.getenv(env_var, "").strip()
    try:
        limit = int(raw) if raw else default_limit
    except ValueError:
        limit = default_limit
    if limit <= 0:
        return None
    now = time.monotonic()
    key = f"{bucket}:{_client_ip(request)}"
    with _RATE_LIMIT_LOCK:
        dq = _RATE_LIMIT_BUCKETS.setdefault(key, deque())
        cutoff = now - 60.0
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= limit:
            retry_after = max(1, int(60.0 - (now - dq[0])))
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                content={
                    "error": "rate_limit_exceeded",
                    "detail": f"Rate limit exceeded for {bucket}. Retry in {retry_after}s.",
                },
            )
        dq.append(now)
    return None


@app.exception_handler(Exception)
async def json_unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
    """Keep unexpected API failures machine-readable instead of returning HTML."""
    logger.exception("Unhandled request error for %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"error": "internal_server_error", "detail": "An unexpected server error occurred."},
    )


def _is_loopback_bind(request: Request) -> bool:
    server = request.scope.get("server")
    host = str(server[0]).strip("[]").casefold() if server else ""
    if host in {"localhost", "testserver"}:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _apply_security_headers(response: Response) -> Response:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data: blob:; font-src 'self' data:; frame-src 'self' blob:; connect-src 'self'; object-src 'none'; base-uri 'self'",
    )
    return response


@app.middleware("http")
async def require_api_token_and_security_headers(request: Request, call_next):
    """Enforce per-IP rate limits, disconnect handling, and security headers."""
    path = request.url.path
    if request.method != "OPTIONS" and path.startswith("/api/") and path != "/api/health":
        if request.method == "POST":
            if path in {"/api/chat", "/api/ask"}:
                limited = _rate_limit_check(request, "chat", 60, "DATAPILOT_RATE_LIMIT_CHAT")
                if limited is not None:
                    return _apply_security_headers(limited)
            elif path in {"/api/runs", "/api/uploads"}:
                limited = _rate_limit_check(request, "runs", 20, "DATAPILOT_RATE_LIMIT_RUNS")
                if limited is not None:
                    return _apply_security_headers(limited)

    ws_header = (
        request.headers.get("X-Workspace-Id")
        or request.headers.get("X-Datapilot-Workspace")
        or request.query_params.get("workspace_id")
        or ""
    ).strip() or None
    tok_header = (
        request.headers.get("X-Workspace-Token")
        or request.headers.get("X-Session-Token")
        or ""
    ).strip() or None
    ws_tok = _REQUEST_WORKSPACE_CTX.set(ws_header)
    sec_tok = _REQUEST_TOKEN_CTX.set(tok_header)
    try:
        response = await call_next(request)
    except Exception as exc:
        name = type(exc).__name__
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)) or name in {
            "ClientDisconnect",
            "EndOfStream",
        }:
            logger.debug("Client disconnected cleanly on %s %s", request.method, path)
            return Response(status_code=499)
        raise
    finally:
        _REQUEST_WORKSPACE_CTX.reset(ws_tok)
        _REQUEST_TOKEN_CTX.reset(sec_tok)
    return _apply_security_headers(response)

_jobs: dict[str, dict[str, Any]] = {}

_jobs_lock = threading.RLock()

_archive_lock = threading.RLock()

_run_retention_lock = threading.RLock()

_active_job_id: str | None = None
_active_job_ids: set[str] = set()


def _max_concurrent_jobs() -> int:
    from .config import CONSTRAINED_MEMORY_LIMIT_BYTES, available_memory_bytes
    mem = available_memory_bytes()
    if mem is not None and mem <= CONSTRAINED_MEMORY_LIMIT_BYTES:
        return 1
    try:
        return max(1, int(os.environ.get("DATAPILOT_MAX_CONCURRENT_JOBS", "2") or 2))
    except ValueError:
        return 2


def _clear_active_job_locked(job_id: str) -> None:
    global _active_job_id
    _active_job_ids.discard(job_id)
    if _active_job_id == job_id:
        _active_job_id = next(iter(_active_job_ids), None)


def _job_blocks_new_run(job: dict[str, Any]) -> bool:
    """Keep admission closed through the asynchronous export phase."""
    return (
        job.get("status") in {"queued", "running"}
        or job.get("phase") == "core_ready"
        or job.get("exports_status") in {"pending", "running", "building"}
    )

_email_jobs: dict[str, dict[str, Any]] = {}

_email_jobs_lock = threading.RLock()

_CHAT_FOLLOWUP_CONTEXT: dict[str, tuple[float, str, str]] = {}
_CHAT_FOLLOWUP_CONTEXT_LOCK = threading.RLock()
_CHAT_FOLLOWUP_CONTEXT_TTL_SECONDS = 30 * 60
_CHAT_FOLLOWUP_CONTEXT_MAX_ENTRIES = 512


def _resolve_chat_follow_up(question: str, run_id: str, session_id: str | None) -> str:
    """Expand the supported bottom-N refinement using only this session's last question."""
    match = re.fullmatch(
        r"\s*(?:now\s+)?(?:show|list|display|give\s+me)\s+only\s+(?:the\s+)?bottom\s+(\d+)\s*[?.!]*\s*",
        question,
        re.IGNORECASE,
    )
    if not match or not session_id:
        return question
    now = time.monotonic()
    with _CHAT_FOLLOWUP_CONTEXT_LOCK:
        previous = _CHAT_FOLLOWUP_CONTEXT.get(session_id)
        if previous is None:
            return question
        expires_at, previous_run_id, previous_question = previous
        if expires_at <= now or previous_run_id != run_id:
            _CHAT_FOLLOWUP_CONTEXT.pop(session_id, None)
            return question
    count = max(1, min(25, int(match.group(1))))
    refined, replacements = re.subn(
        r"\b(?:top|bottom)\s+\d+\b",
        f"bottom {count}",
        previous_question,
        count=1,
        flags=re.IGNORECASE,
    )
    if replacements:
        return refined
    return f"{previous_question.rstrip(' ?.!')}, bottom {count}"


def _remember_chat_follow_up(session_id: str | None, run_id: str, question: str) -> None:
    if not session_id:
        return
    now = time.monotonic()
    with _CHAT_FOLLOWUP_CONTEXT_LOCK:
        expired = [key for key, value in _CHAT_FOLLOWUP_CONTEXT.items() if value[0] <= now]
        for key in expired:
            _CHAT_FOLLOWUP_CONTEXT.pop(key, None)
        _CHAT_FOLLOWUP_CONTEXT[session_id] = (
            now + _CHAT_FOLLOWUP_CONTEXT_TTL_SECONDS,
            run_id,
            question,
        )
        while len(_CHAT_FOLLOWUP_CONTEXT) > _CHAT_FOLLOWUP_CONTEXT_MAX_ENTRIES:
            _CHAT_FOLLOWUP_CONTEXT.pop(next(iter(_CHAT_FOLLOWUP_CONTEXT)))


def _job_state_path(job_id: str) -> Path | None:
    if not re.fullmatch(r"[0-9a-f]{32}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", job_id, re.IGNORECASE):
        return None
    return _job_state_root() / f"{job_id}.json"


def _persist_job_locked(job_id: str) -> None:
    job = _jobs.get(job_id)
    path = _job_state_path(job_id)
    if job is None or path is None:
        return
    _job_state_root().mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(_strict_json_value(job), ensure_ascii=False, default=str, allow_nan=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _recover_persisted_jobs() -> None:
    """Load job records and mark jobs interrupted by a server restart as failed."""
    job_root = _job_state_root()
    if not job_root.is_dir():
        return
    restart_message = (
        "The server restarted while this job was queued or running. The analysis may have been "
        "interrupted by an out-of-memory kill; start a new run."
    )
    for path in job_root.glob("*.json"):
        if path.is_symlink() or not re.fullmatch(r"(?:[0-9a-f]{32}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\.json", path.name, re.IGNORECASE):
            continue
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("Ignoring unreadable job state file %s", path.name)
            continue
        if not isinstance(job, dict) or job.get("job_id") != path.stem:
            logger.warning("Ignoring invalid job state file %s", path.name)
            continue
        if job.get("status") in {"queued", "running"}:
            job.update(
                status="failed",
                phase="failed",
                message=restart_message,
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            with _jobs_lock:
                _jobs[path.stem] = job
                _persist_job_locked(path.stem)
        else:
            with _jobs_lock:
                _jobs.setdefault(path.stem, job)


@app.on_event("startup")
def recover_jobs_after_restart() -> None:
    _recover_persisted_jobs()
    _cleanup_generated_storage()
    # Verify sensitive secret files are never tracked by git (without reading them)
    try:
        tracked = []
        for candidate in (".env", "credentials.json", "token.json"):
            res = subprocess.run(
                ["git", "ls-files", "--error-unmatch", candidate],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                timeout=3,
            )
            if res.returncode == 0:
                tracked.append(candidate)
        if tracked:
            logger.critical(
                "SECURITY WARNING: Sensitive secret file(s) are tracked in git: %s. Remove them from git tracking immediately!",
                ", ".join(tracked),
            )
    except Exception:
        pass


@app.on_event("startup")
async def register_windows_connection_reset_handler() -> None:
    """Ignore only the benign Windows Proactor pipe-reset emitted on client disconnect."""
    if os.name != "nt":
        return
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()

    def handle_loop_exception(active_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        exception = context.get("exception")
        handle = context.get("handle")
        callback = getattr(handle, "_callback", None)
        callback_owner = getattr(callback, "__self__", None)
        is_pipe_disconnect = (
            isinstance(exception, ConnectionResetError)
            and getattr(exception, "winerror", None) == 10054
            and type(callback_owner).__name__ == "_ProactorBasePipeTransport"
            and getattr(callback, "__name__", "") == "_call_connection_lost"
        )
        if is_pipe_disconnect:
            return
        if previous_handler is not None:
            previous_handler(active_loop, context)
        else:
            active_loop.default_exception_handler(context)

    loop.set_exception_handler(handle_loop_exception)

class EmailRequest(BaseModel):

    recipients: str = Field(min_length=3, max_length=2000)

class AskRequest(BaseModel):

    question: str = Field(max_length=2000)

    run_id: str | None = Field(default=None, max_length=32)

    dataset_context: str = Field(default="", max_length=4000)

def _read_json(path: Path, default: Any = None) -> Any:

    try:

        return json.loads(path.read_text(encoding="utf-8"))

    except (OSError, json.JSONDecodeError):

        return default


def _metadata_fingerprint(run_dir: Path) -> str:
    names = (
        "analysis_summary.json", "relational_analysis.json", "model_schema.json", "profile.json",
        "metric_verification.json", "metrics_registry.json", "cohort_rfm.json", "quality_report.json",
        "data_quality_scorecard.csv", "olist_analysis.json", "delivery_driver_analysis.json", "insights.csv",
    )
    identity = []
    for name in names:
        path = run_dir / name
        try:
            stat_result = path.stat()
            identity.append((name, stat_result.st_size, stat_result.st_mtime_ns))
        except OSError:
            identity.append((name, None, None))
    return hashlib.sha256(repr(identity).encode("utf-8")).hexdigest()


def _parquet_fingerprint(path: Path) -> str:
    parquet_files = sorted(path.rglob("*.parquet")) if path.is_dir() else ([path] if path.is_file() else [])
    identity = []
    for file_path in parquet_files:
        try:
            stat_result = file_path.stat()
            identity.append((file_path.relative_to(path).as_posix() if path.is_dir() else file_path.name,
                             stat_result.st_size, stat_result.st_mtime_ns))
        except OSError:
            continue
    return hashlib.sha256(repr(identity).encode("utf-8")).hexdigest()


@lru_cache(maxsize=32)
def _cached_ask_run_context(
    workspace: str,
    run_id: str,
    run_dir_name: str,
    fingerprint: str,
) -> dict[str, Any]:
    """Keep parsed run metadata/schema hot while its files remain unchanged."""
    del workspace, run_id, fingerprint
    run_dir = Path(run_dir_name)
    return {
        "analysis_summary": _read_json(run_dir / "analysis_summary.json", {}) or {},
        "relational_analysis": _read_json(run_dir / "relational_analysis.json", {}) or {},
        "model_schema": _read_json(run_dir / "model_schema.json", {}) or {},
        "profile": _read_json(run_dir / "profile.json", {}) or {},
        "metric_verification": _read_json(run_dir / "metric_verification.json", {}) or {},
        "metrics_registry": _read_json(run_dir / "metrics_registry.json", {}) or {},
        "cohort_rfm": _read_json(run_dir / "cohort_rfm.json", {}) or {},
        "quality_report": _read_json(run_dir / "quality_report.json", {}) or {},
    }


@lru_cache(maxsize=32)
def _cached_ask_pipeline_audit_evidence(
    workspace: str,
    run_id: str,
    run_dir_name: str,
    fingerprint: str,
) -> list[dict[str, Any]]:
    run_context = _cached_ask_run_context(workspace, run_id, run_dir_name, fingerprint)
    from agent.chat_context import build_pipeline_audit_evidence as _build_audit

    return _build_audit(
        Path(run_dir_name),
        summary=run_context.get("analysis_summary"),
        quality=run_context.get("quality_report"),
        model_schema=run_context.get("model_schema"),
    )


@lru_cache(maxsize=256)
def _cached_question_evidence(
    run_id: str,
    parquet_path: str,
    fingerprint: str,
    normalized_question: str,
) -> dict[str, Any]:
    """Cache aggregate-only evidence by run, Parquet identity, and normalized question."""
    del run_id, fingerprint
    return build_question_evidence(Path(parquet_path), normalized_question)


@lru_cache(maxsize=32)
def _cached_ask_dataset_context(
    workspace: str,
    run_id: str,
    run_dir_name: str,
    parquet_path: str,
    parquet_fingerprint: str,
    metadata_fingerprint: str,
    include_internal_columns: bool = False,
    additional_sources: tuple[tuple[str, str, str], ...] = (),
) -> dict[str, Any]:
    """Cache a compact schema/statistics/sample context while a run is unchanged."""
    del parquet_fingerprint
    metadata = _cached_ask_run_context(workspace, run_id, run_dir_name, metadata_fingerprint)
    catalog: str | dict[str, str] = parquet_path
    if additional_sources:
        catalog = {"active_dataset": parquet_path, **{name: path for name, path, _fingerprint in additional_sources}}
    return build_compact_dataset_context(
        catalog,
        profile=metadata["profile"],
        summary=metadata["analysis_summary"],
        model_schema=metadata["model_schema"],
        include_internal_columns=include_internal_columns,
    )


def _summary_kpi_facts(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Select numeric, named KPI values from the stored analysis summary."""
    raw_kpis = summary.get("kpis") or []
    values: list[dict[str, Any]] = []
    if isinstance(raw_kpis, dict):
        for name, raw in list(raw_kpis.items())[:12]:
            if isinstance(raw, dict):
                value = raw.get("value")
                unit = raw.get("unit")
            else:
                value, unit = raw, None
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.append({"name": str(name), "value": value, "unit": unit})
    elif isinstance(raw_kpis, list):
        for raw in raw_kpis[:12]:
            if not isinstance(raw, dict):
                continue
            name = raw.get("name") or raw.get("label") or raw.get("metric")
            value = raw.get("value")
            if name and isinstance(value, (int, float)) and not isinstance(value, bool):
                values.append({"name": str(name), "value": value, "unit": raw.get("unit")})
    return values


def _verified_active_run_context_facts(context: Any) -> dict[str, Any]:
    """Map the bounded active-run context into named facts for numeric verification.

    Ask AI sends this context to the provider, so its aggregate values are valid
    evidence too. Keep the verifier registry private to the server response path;
    the public evidence list and API contract remain unchanged.
    """
    if not isinstance(context, dict):
        return {}

    # The complete object is already bounded by build_compact_dataset_context;
    # copying it avoids silently dropping new numeric fields added to the model
    # context in future versions.
    facts: dict[str, Any] = copy.deepcopy(context)
    # The named views below improve semantic matching, but keep the original
    # numeric arrays too so no values are lost if a future context shape adds
    # extra statistics or category columns.
    facts["_original_active_run_context_fields"] = {
        key: copy.deepcopy(context[key])
        for key in ("schema", "numeric_statistics", "categorical_top_values")
        if key in context
    }
    schema = context.get("schema")
    if isinstance(schema, list):
        facts["schema"] = {
            str(column[0]): {"null_count": column[2]}
            for column in schema
            if isinstance(column, (list, tuple)) and len(column) >= 3 and column[0]
        }

    numeric_statistics = context.get("numeric_statistics")
    if isinstance(numeric_statistics, list):
        named_statistics: dict[str, dict[str, Any]] = {}
        statistic_names = ("minimum", "maximum", "mean", "median")
        for item in numeric_statistics:
            if not isinstance(item, (list, tuple)) or not item or not item[0]:
                continue
            named_statistics[str(item[0])] = {
                statistic_names[index]: item[index + 1]
                for index in range(min(len(item) - 1, len(statistic_names)))
            }
        facts["numeric_statistics"] = named_statistics

    categorical_top_values = context.get("categorical_top_values")
    if isinstance(categorical_top_values, list):
        named_categories: dict[str, Any] = {}
        for item in categorical_top_values:
            if not isinstance(item, (list, tuple)) or len(item) < 2 or not item[0]:
                continue
            named_categories[str(item[0])] = {
                "top_values": [
                    {"value": row[0], "count": row[1], "percent_of_rows": row[2]}
                    for row in item[1]
                    if isinstance(row, (list, tuple)) and len(row) >= 3
                ] if isinstance(item[1], list) else [],
            }
        facts["categorical_top_values"] = named_categories

    return facts


_ASK_MONETARY_TERMS = re.compile(
    r"\b(?:revenue|sales|amount|price|cost|profit|gmv|mrr|arr|fee|charge|balance|income|expense|"
    r"salary|wage|payment|spend|budget|tax|refund|credit|debit|currency)\b",
    re.IGNORECASE,
)


def _ask_context_uses_currency(question: str, live_query: Any) -> bool:
    """Apply configured currency only when the Ask AI result is monetary."""
    parts = [question]
    if isinstance(live_query, dict):
        columns = live_query.get("columns")
        if isinstance(columns, list):
            parts.extend(str(column) for column in columns)
        plan = live_query.get("plan")
        if isinstance(plan, dict):
            parts.extend(str(plan.get(key) or "") for key in ("metric", "title"))
    return bool(_ASK_MONETARY_TERMS.search(" ".join(parts)))


_ASK_UNITLESS_TERMS = re.compile(
    r"\b(?:count|counts|row|rows|record|records|entity|entities|customer|customers|"
    r"rate|ratio|percent|percentage|pct|share|flag|binary|probability|score|age|days|"
    r"quantity|quantities|units|rank|index|year|month)\b",
    re.IGNORECASE,
)


def _ask_result_currency_is_safe(query_result: Any) -> bool:
    """Use a currency display only when every numeric output column is unit-safe."""
    if not isinstance(query_result, dict):
        return False
    columns = query_result.get("columns")
    rows = query_result.get("rows")
    if not isinstance(columns, list) or not isinstance(rows, list):
        return False
    has_monetary_column = False
    for index, raw_column in enumerate(columns):
        column = str(raw_column)
        values = [
            row.get(raw_column) if isinstance(row, dict)
            else row[index] if isinstance(row, (list, tuple)) and index < len(row)
            else None
            for row in rows
        ]
        if not any(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
            continue
        if _ASK_MONETARY_TERMS.search(column):
            has_monetary_column = True
            continue
        if _ASK_UNITLESS_TERMS.search(column):
            continue
        # Unknown numeric columns stay unitless rather than inheriting a
        # dataset-wide DATAPILOT_CURRENCY setting.
        return False
    return has_monetary_column


_ASK_EXECUTIVE_DETAIL_RE = _ASK_SQL_SIGNAL = re.compile(
    r"\b(?:how\s+many|number\s+of|where|with|whose|that|from|in|for|among|above|below|over|under|"
    r"greater\s+than|less\s+than|at\s+least|at\s+most|between|equal(?:s)?|"
    r"by|per|across|within|group(?:ed)?|breakdown|distribution|"
    r"rate|rates|percent|percentage|share|conditional|percentile|quantile|quartile|"
    r"count|sum|totals?|average|avg|mean|median|min(?:imum)?|max(?:imum)?|"
    r"customer(?:s)?|cohort(?:s)?|categor(?:y|ies)|correlation|correlate|compare|compared|comparison|difference|versus|"
    r"segment|segments|filter|filtered|condition|conditions|top|bottom|highest|lowest|"
    r"anomal(?:y|ies)|outlier(?:s)?|trend(?:s)?|month|monthly|weekly|quarterly|yearly|"
    r"risk|risks|return(?:s)?|cancel(?:led|ed|lation)?|refund(?:s)?|churn|missing|null(?:s)?|quality|kpi(?:s)?|rfm)\b",
    re.IGNORECASE,
)

_ASK_EXECUTIVE_INTENT = re.compile(
    r"\b(?:executive\s+summary|summar(?:y|ies|ize|ise|izing|ising|ization|isation)|overview|insights?|"
    r"recommend(?:ation|ations|ed|ing)?|strateg(?:y|ies)|general\s+takeaways?)\b",
    re.IGNORECASE,
)
_ASK_EXECUTIVE_QUERY_DETAIL = re.compile(
    r"\b(?:how\s+many|number\s+of|where|whose|above|below|over|under|greater\s+than|less\s+than|"
    r"at\s+least|at\s+most|between|equal(?:s)?|by|per|across|within|group(?:ed)?|breakdown|"
    r"distribution|rate|rates|percent|percentage|share|conditional|percentile|quantile|quartile|"
    r"count|sum|total|average|avg|mean|median|min(?:imum)?|max(?:imum)?|correlation|correlate|"
    r"compare|compared|comparison|difference|versus|segment(?:s)?|filter(?:ed)?|condition(?:s)?|"
    r"cohort(?:s)?|categor(?:y|ies)|customer(?:s)?|region|state|country|product|channel|"
    r"top|bottom|highest|lowest|risk|risks|anomal(?:y|ies)|outlier(?:s)?|trend(?:s)?|month|monthly|"
    r"weekly|quarterly|yearly|return(?:s)?|cancel(?:led|ed|lation)?|refund(?:s)?|churn|missing|null(?:s)?|quality|kpi(?:s)?|rfm)\b",
    re.IGNORECASE,
)


def _ask_requires_dynamic_sql(
    question: str,
    columns: list[dict[str, str]] | None = None,
    categorical_samples: dict[str, list[Any]] | None = None,
    evidence: dict[str, Any] | None = None,
) -> bool:
    """Use live SQL for explicit data fields, filters, aggregations, and comparisons."""
    if "_agent_" in question.casefold():
        return True
    if _ASK_COMPLEX_QUERY_INTENT.search(question):
        return True
    normalized_question = " ".join(re.findall(r"[a-z0-9]+", question.casefold()))
    mentioned_values = [str(column.get("name", "")) for column in columns or []]
    category_values = [
        str(value)
        for values in (categorical_samples or {}).values()
        for value in values
    ]
    if _ASK_EXECUTIVE_INTENT.search(question):
        has_cached_evidence = any(
            isinstance(item, dict)
            and re.fullmatch(r"E(?:[1-9]|10)", str(item.get("id", "")))
            for item in (evidence or {}).get("evidence", [])
        )
        mentions_sampled_value = False
        for value in category_values:
            normalized_value = " ".join(re.findall(r"[a-z0-9]+", value.casefold()))
            if normalized_value and re.search(rf"\b{re.escape(normalized_value)}\b", normalized_question):
                mentions_sampled_value = True
                break
        if (
            has_cached_evidence
            and not _ASK_EXECUTIVE_QUERY_DETAIL.search(question)
            and not mentions_sampled_value
        ):
            return False
    if _ASK_SQL_SIGNAL.search(question):
        return True
    mentioned_values.extend(category_values)
    for value in mentioned_values:
        normalized_name = " ".join(re.findall(r"[a-z0-9]+", value.casefold()))
        if normalized_name and re.search(rf"\b{re.escape(normalized_name)}\b", normalized_question):
            return True
    return False


def _ask_dataset_path(run_dir: Path) -> Path | None:
    """Find a cleaned analytics source in this run, without crossing its directory."""
    root = run_dir.resolve()
    candidates = [
        run_dir / "master_analytics.parquet",
        run_dir / "cleaned.parquet",
        *sorted(run_dir.rglob("fact_*.parquet"), key=lambda path: path.as_posix().casefold()),
    ]
    csv_candidates = [
        run_dir / "eligible_analytics_dataset.csv",
        run_dir / "final_analytics_dataset.csv",
        run_dir / "master_analytics.csv",
        *sorted(run_dir.rglob("*cleaned*.csv"), key=lambda path: path.as_posix().casefold()),
    ]
    for candidate in (*candidates, *csv_candidates):
        if candidate.is_symlink() or not candidate.is_file():
            continue
        resolved = candidate.resolve()
        if root in resolved.parents and resolved.suffix.casefold() in {".parquet", ".csv"}:
            return resolved
    return None


def _ask_dataset_sources(run_dir: Path) -> dict[str, Path]:
    """Catalog the primary analytics table and all cleaned/staged run-local tables."""
    primary = _ask_dataset_path(run_dir)
    if primary is None:
        return {}
    root = run_dir.resolve()
    sources: dict[str, Path] = {"active_dataset": primary, "master_analytics": primary}
    used = {str(primary).casefold()}
    candidates = sorted(
        (
            path for path in run_dir.rglob("*")
            if path.is_file() and not path.is_symlink()
            and path.suffix.casefold() in {".csv", ".parquet"}
            and not any(part.casefold() in {"raw", "work", "archive"} for part in path.relative_to(run_dir).parts[:-1])
            and (
                path.name.casefold().startswith(("cleaned_", "staged_", "fact_", "dim_"))
                or path.stem.casefold().endswith("_dataset")
                or path.stem.casefold() in {
                    "eligible_analytics_dataset", "final_analytics_dataset",
                    "payment_method_breakdown", "delivery_sla_analysis",
                    "category_revenue", "product_revenue", "cohort_retention",
                    "freight_economics_by_state",
                }
                or any(part.casefold() in {"cleaned", "staged", "tables"} for part in path.relative_to(run_dir).parts[:-1])
            )
        ),
        key=lambda path: (
            0 if path.name.casefold().startswith(("cleaned_", "staged_", "fact_", "dim_")) else 1,
            path.as_posix().casefold(),
        ),
    )
    aliases: set[str] = {"active_dataset", "master_analytics"}
    for path in candidates:
        resolved = path.resolve()
        if root not in resolved.parents or str(resolved).casefold() in used:
            continue
        original_stem = path.stem
        stem = original_stem.casefold()
        for prefix in ("cleaned_", "staged_", "fact_", "dim_"):
            if stem.startswith(prefix):
                stem = stem[len(prefix):]
                break
        exact_alias = re.sub(r"[^A-Za-z0-9_]+", "_", original_stem).strip("_") or "table"
        normalized_alias = re.sub(r"[^A-Za-z0-9_]+", "_", stem).strip("_") or "table"
        for alias in dict.fromkeys((exact_alias, normalized_alias)):
            if not alias[0].isalpha() and alias[0] != "_":
                alias = "table_" + alias
            base, suffix = alias, 2
            while alias.casefold() in aliases:
                alias = f"{base}_{suffix}"
                suffix += 1
            aliases.add(alias.casefold())
            sources[alias] = resolved
        used.add(str(resolved).casefold())
    return sources


def _overview_source_table_count(run_context: dict[str, Any], dataset_sources: dict[str, Path]) -> int:
    """Count distinct raw source tables, excluding internal aliases, cleaned views, and derived marts."""
    for meta_key in ("quality_report", "profile", "model_schema"):
        meta = run_context.get(meta_key)
        if isinstance(meta, dict):
            tables = meta.get("tables")
            if isinstance(tables, (dict, list)) and len(tables) > 0:
                return len(tables)
    summary = run_context.get("analysis_summary")
    if isinstance(summary, dict):
        try:
            tc = int(summary.get("table_count") or 0)
            if tc > 0:
                return tc
        except (TypeError, ValueError):
            pass
    # Fallback when metadata lacks table registry: deduplicate cleaned_/staged_ physical files.
    source_paths: set[str] = set()
    for alias, path in (dataset_sources or {}).items():
        if alias in {"active_dataset", "master_analytics"}:
            continue
        low_name = Path(path).name.casefold()
        if low_name.startswith(("cleaned_", "staged_")):
            source_paths.add(str(Path(path)).casefold())
    return len(source_paths) if source_paths else 1


def _ask_result_fallback(query_result: dict[str, Any], evidence_id: str) -> str:
    """Give a direct, evidence-cited answer if synthesis defers despite a live result."""
    rows = query_result.get("rows", [])
    if not rows:
        return f"The live DuckDB query found no matching rows [{evidence_id}]."
    row = rows[0]
    if not isinstance(row, dict) or not row:
        return f"The live DuckDB query returned a result for this question [{evidence_id}]."

    plan = query_result.get("plan") if isinstance(query_result.get("plan"), dict) else {}
    if plan.get("intent") in {"top_n", "bottom_n", "payment_method_breakdown", "category_breakdown"} and len(rows) > 1:
        lines = []
        for index, item in enumerate(rows, start=1):
            if not isinstance(item, dict) or not item:
                continue
            parts = []
            for name, value in item.items():
                if value is None:
                    continue
                label = re.sub(r"[_\s]+", " ", str(name)).strip()
                if isinstance(value, bool):
                    display = "yes" if value else "no"
                elif isinstance(value, (int, float)):
                    display = f"{float(value):,.2f}%" if re.search(r"(?:rate|pct|percent|share)", label, re.I) else (
                        f"{value:,.2f}" if isinstance(value, float) and not value.is_integer() else f"{value:,.0f}"
                    )
                else:
                    display = str(value)
                parts.append(f"{label}: {display}")
            lines.append(f"{index}. " + "; ".join(parts))
        summary = query_result.get("top_n_summary") or {}
        extra = ""
        if summary.get("combined_share_pct") is not None:
            extra = f" The returned entities represent {float(summary['combined_share_pct']):.2f}% combined share."
        title = plan.get("title") or "Ranked results"
        return f"{title}: " + "; ".join(lines) + f" [{evidence_id}]." + extra

    values = []
    for name, value in row.items():
        label = re.sub(r"[_\s]+", " ", str(name)).strip()
        if isinstance(value, bool):
            display = "yes" if value else "no"
        elif isinstance(value, (int, float)):
            if re.search(r"(?:rate|pct|percent)", label, re.IGNORECASE):
                display = f"{float(value):,.2f}%"
            else:
                display = f"{value:,.2f}" if isinstance(value, float) and not value.is_integer() else f"{value:,.0f}"
        else:
            display = str(value)
        values.append(f"{label}: {display}")
    return f"The live DuckDB query returned {', '.join(values)} [{evidence_id}]."


def _prepare_top_n_query_result(question: str, query_result: dict[str, Any] | None) -> dict[str, Any] | None:
    """Remove unnamed ranking buckets and register a derived top-N share as evidence."""
    if not isinstance(query_result, dict) or query_result.get("status") != "ok":
        return query_result
    plan = query_result.get("plan") if isinstance(query_result.get("plan"), dict) else {}
    if plan.get("intent") not in {"top_n", "bottom_n"}:
        return query_result
    rows = query_result.get("rows")
    if not isinstance(rows, list):
        return query_result
    requested = re.search(r"\btop\s+(\d{1,2})\b", question, re.I)
    top_n = max(1, min(25, int(requested.group(1)))) if requested else max(1, min(25, int(plan.get("top_n") or 10)))
    dimension = re.sub(r"[^a-z0-9]", "", str(plan.get("dimension") or "").casefold())
    rows_clean: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        dimension_key = next((key for key in row if re.sub(r"[^a-z0-9]", "", str(key).casefold()) == dimension), None)
        value = row.get(dimension_key) if dimension_key is not None else next(iter(row.values()), None)
        normalized = str(value or "").strip().casefold()
        if value is None or normalized in {"", "null", "null (unnamed)", "(null)", "(unnamed)", "none", "nan", "<na>"}:
            continue
        rows_clean.append(row)
    rows_clean = rows_clean[:top_n]
    query_result["rows"] = rows_clean
    plan["top_n"] = top_n
    query_result["plan"] = plan
    share_values = [
        float(value)
        for row in rows_clean
        for name, value in row.items()
        if re.search(r"(?:^|[^a-z])share(?:[^a-z]|$)|share\s*\(%\)", str(name), re.I)
        and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    ]
    query_result["top_n_summary"] = {
        "requested_count": top_n,
        "returned_count": len(rows_clean),
        "combined_share_pct": round(sum(share_values), 2) if len(share_values) == len(rows_clean) and rows_clean else None,
    }
    return query_result


def _enrich_entity_labels(run_dir: Path, result: dict[str, Any] | None) -> dict[str, Any] | None:
    """Add canonical descriptive labels next to identifier values in query results."""
    if not isinstance(result, dict) or not isinstance(result.get("rows"), list):
        return result
    lookup_path = run_dir / "entity_label_lookups.json"
    try:
        lookups = json.loads(lookup_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return result
    if not isinstance(lookups, dict):
        return result
    enriched_rows = []
    for raw_row in result["rows"]:
        if not isinstance(raw_row, dict):
            enriched_rows.append(raw_row)
            continue
        row = dict(raw_row)
        key_lookup = {str(key).casefold(): key for key in row}
        for identifier_column, labels in lookups.items():
            if not isinstance(labels, dict):
                continue
            actual_key = key_lookup.get(str(identifier_column).casefold())
            if actual_key is None:
                continue
            label_key = f"{actual_key}_label"
            if label_key in row or row[actual_key] is None:
                continue
            descriptive = labels.get(str(row[actual_key]).strip())
            if descriptive:
                row[label_key] = str(descriptive)
        enriched_rows.append(row)
    return {**result, "rows": enriched_rows}


_ASK_QUERY_DEFERRAL = re.compile(
    r"\b(?:if you (?:run|were to run)|you (?:can|could|should) run (?:a )?query|"
    r"does not include a pre[- ]computed|pre[- ]computed .{0,80}(?:not available|not included|missing)|"
    r"to calculate .{0,80}(?:run|query|filter))\b",
    re.IGNORECASE,
)
_ASK_COMPLEX_QUERY_INTENT = re.compile(
    r"\b(?:cohort|repeat|reorder|reconciliation|reconcile|late|on[- ]?time|delivery\s+(?:delay|days|time)|"
    r"compare|comparison|versus|\bvs\b|year[- ]over[- ]year|month[- ]over[- ]month|period[- ]over[- ]period)\b|"
    r"customer[_ ]unique[_ ]id",
    re.IGNORECASE,
)
_TRANSIENT_PROVIDER_STATUSES = frozenset({408, 500, 502, 503, 504})


def _ask_schema_columns(compact_context: dict[str, Any]) -> list[dict[str, str]]:
    query_schema = compact_context.get("query_schema")
    if isinstance(query_schema, dict):
        catalog_columns = [
            {
                **column,
                **({"table": str(column.get("table") or table.get("name"))} if column.get("table") or table.get("name") else {}),
            }
            for table in (query_schema.get("tables") or [])
            if isinstance(table, dict)
            for column in (table.get("columns") or [])
            if isinstance(column, dict) and column.get("name")
        ]
        raw_columns = query_schema.get("columns")
        schema_columns = catalog_columns or (raw_columns if isinstance(raw_columns, list) else [])
        if schema_columns:
            return [
                {
                    "name": str(column["name"]),
                    "type": str(column.get("type") or "UNKNOWN"),
                    **({"table": str(column["table"])} if column.get("table") else {}),
                }
                for column in schema_columns
                if isinstance(column, dict) and column.get("name")
            ]
    context = compact_context.get("context", {})
    return [
        {"name": str(column[0]), "type": str(column[1]) if len(column) > 1 else "UNKNOWN"}
        for column in (context.get("schema", []) if isinstance(context, dict) else [])
        if isinstance(column, (list, tuple)) and column
    ]


def _ask_known_categorical_values(
    run_dir: Path | None,
    categorical_samples: dict[str, Any] | None = None,
) -> set[str]:
    """Collect known categorical values from sampled columns and canonical breakdown artifacts."""
    known: set[str] = set()
    if isinstance(categorical_samples, dict):
        for values in categorical_samples.values():
            if isinstance(values, (list, tuple, set)):
                for value in values:
                    text = str(value or "").strip()
                    if text:
                        known.add(text)
    if run_dir is None or not run_dir.is_dir():
        return known
    pay_csv = run_dir / "payment_method_breakdown.csv"
    if pay_csv.is_file():
        try:
            with pay_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    ptype = str(row.get("payment_type") or "").strip()
                    if ptype:
                        known.add(ptype)
        except OSError:
            pass
    for cat_name in ("category_breakdown.csv", "category_revenue.csv", "category_performance.csv"):
        cat_csv = run_dir / cat_name
        if not cat_csv.is_file():
            continue
        try:
            with cat_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    cat = str(
                        row.get("category")
                        or row.get("product_category")
                        or row.get("product_category_name_english")
                        or row.get("product_category_name")
                        or ""
                    ).strip()
                    if cat:
                        known.add(cat)
                        known.add(re.sub(r"[^a-z0-9]+", "_", cat.casefold()).strip("_"))
        except OSError:
            pass
        break
    for trans_name in ("cleaned_product_category_name_translation.csv", "product_category_name_translation.csv"):
        trans_csv = run_dir / trans_name
        if not trans_csv.is_file():
            continue
        try:
            with trans_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    for key in ("product_category_name", "product_category_name_english"):
                        val = str(row.get(key) or "").strip()
                        if val:
                            known.add(val)
        except OSError:
            pass
        break
    return known


def _ask_missing_metric(
    question: str,
    columns: list[dict[str, str]],
    *,
    table_schemas: list[dict[str, Any]] | None = None,
    has_forecast: bool = False,
    categorical_samples: dict[str, Any] | None = None,
    known_values: set[str] | list[str] | tuple[str, ...] | None = None,
) -> str | None:
    """Refuse the common derived business metrics when their source fields are absent."""
    missing = missing_schema_capability(
        question,
        columns,
        table_schemas=table_schemas,
        has_forecast=has_forecast,
        categorical_samples=categorical_samples,
        known_values=known_values,
    )
    if missing:
        return missing
    folded = question.casefold()
    names = [re.sub(r"[^a-z0-9]+", " ", column["name"].casefold()).strip() for column in columns]
    if re.search(r"\bprofit\s+margin\b", folded):
        direct = any("profit margin" in name or "profit_margin" in name for name in names)
        components = any(re.search(r"\bprofit\b", name) for name in names) and any(
            re.search(r"\b(?:revenue|sales|gmv)\b", name) for name in names
        )
        if not direct and not components:
            return "profit margin"
    if re.search(r"\bmarketing\s+(?:spend|cost|expense|budget)\b", folded):
        supported = any(
            re.search(r"\b(?:marketing|advertising|ads?)\b", name)
            and re.search(r"\b(?:spend|cost|expense|budget|investment)\b", name)
            for name in names
        )
        if not supported:
            return "marketing spend"
    return None


def _ask_out_of_schema_answer(metric: str, columns: list[dict[str, str]]) -> str:
    available = ", ".join(f"`{column['name']}`" for column in columns[:20])
    if len(columns) > 20:
        available += f", and {len(columns) - 20} more"
    if not available:
        available = "no user-visible columns"
    if re.search(r"marketing|acquisition|\bcac\b|\broas\b|impressions?", metric, re.I):
        return (
            "This dataset does not contain marketing or customer-acquisition spend data, so CAC, marketing ROI, and ROAS "
            "cannot be calculated from it. Payment method fields describe tender type, not marketing channel or spend. "
            f"Available columns include {available}."
        )
    return (
        f"The active dataset is missing {metric}, so I cannot calculate this request. "
        f"Available columns include {available}."
    )


def _ask_query_context(
    run_id: str,
    question: str,
    compact_context: dict[str, Any],
    evidence: dict[str, Any],
    canonical_metrics: dict[str, Any] | None = None,
    metrics_registry: dict[str, Any] | None = None,
) -> str:
    context_data = compact_context.get("context", {})
    query_schema = compact_context.get("query_schema")
    if not isinstance(query_schema, dict):
        query_schema = {
            "table_name": "active_dataset",
            "columns": _ask_schema_columns(compact_context),
            "categorical_samples": context_data.get("categorical_top_values", []),
        }
    columns = query_schema.get("columns", [])
    from agent.chat_context import _column_unit_class

    tables = []
    for table in query_schema.get("tables", []):
        if not isinstance(table, dict):
            continue
        table_columns = []
        for column in table.get("columns", []):
            if isinstance(column, dict) and column.get("name"):
                table_columns.append({
                    "name": str(column["name"]),
                    "type": str(column.get("type") or "UNKNOWN"),
                    "unit": _column_unit_class(str(column["name"]), str(column.get("type") or "")),
                })
        tables.append({
            "name": str(table.get("name") or ""),
            "role": str(table.get("role") or ""),
            "grain": table.get("grain"),
            "row_count": table.get("row_count"),
            "join_keys": table.get("join_keys", []),
            "columns": table_columns,
        })
    model_schema = context_data.get("model_schema", {}) if isinstance(context_data, dict) else {}
    relationships = model_schema.get("relationships", []) if isinstance(model_schema, dict) else []
    if isinstance(query_schema.get("relationships"), list):
        relationships = query_schema["relationships"]
    verified_joins = [
        relationship for relationship in relationships
        if isinstance(relationship, dict)
        and (
            relationship.get("join_allowed") is True
            or relationship.get("usedInMasterTable") is True
            or (
                str(relationship.get("cardinality") or "").casefold() in {"many-to-one", "one-to-one"}
                and str(relationship.get("preaggregationMode") or "").casefold() in {"", "deduplicate"}
            )
        )
    ][:24]
    full_population_metrics = copy.deepcopy(canonical_metrics) if isinstance(canonical_metrics, dict) else {}
    canonical_orders = full_population_metrics.get("canonical_orders")
    distinct_orders = full_population_metrics.get("distinct_orders")
    if isinstance(canonical_orders, dict) and canonical_orders.get("value") is not None:
        distinct_orders = canonical_orders["value"]
    full_population_metrics["distinct_orders"] = distinct_orders
    reg_dict = metrics_registry or compact_context.get("metrics_registry") or {}
    canonical_reg = reg_dict.get("canonical_revenue") or {}
    is_mixed_unconverted = bool(isinstance(reg_dict, dict) and reg_dict.get("mixed_currency") and not reg_dict.get("fx_converted"))
    mixed_curr_codes = [str(c).upper() for c in (reg_dict.get("currencies") or []) if c] if is_mixed_unconverted else []
    context_currency = context_data.get("currency") if isinstance(context_data, dict) else None
    currency_code = "" if is_mixed_unconverted else str(
        canonical_reg.get("currency_code")
        or (context_currency.get("code") if isinstance(context_currency, dict) else "")
        or ""
    ).strip().upper()
    currency_symbol = "" if is_mixed_unconverted else str(
        canonical_reg.get("currency_symbol")
        or (context_currency.get("symbol") if isinstance(context_currency, dict) else "")
        or ""
    ).strip()
    currency_instruction = (
        f"CRITICAL: Dataset contains MIXED UNCONVERTED CURRENCIES ({', '.join(mixed_curr_codes) or 'multiple'}). "
        "NEVER sum amounts across currencies into a single scalar total; always report amounts strictly partitioned per currency using verified currency_partitions or SQL GROUP BY currency."
        if is_mixed_unconverted
        else (
            f"CRITICAL: Dataset currency is {currency_code}"
            + (f" ({currency_symbol})" if currency_symbol else "")
            + (". NEVER output $ or USD." if currency_code != "USD" else ". Use $ for USD amounts.")
            if currency_code
            else "Dataset unit/currency is numeric/neutral unless otherwise stated in schema."
        )
    )
    raw_samples = query_schema.get("categorical_samples", {})
    compact_samples = {
        str(col): list(vals)[:6]
        for col, vals in list(raw_samples.items())[:24]
        if isinstance(vals, list) and vals
    } if isinstance(raw_samples, dict) else {}
    compact_registry = {
        key: (metrics_registry or compact_context.get("metrics_registry", {})).get(key)
        for key in (
            "canonical_revenue", "canonical_orders", "canonical_customers",
            "custom_kpis", "geo_shares", "country_shares",
            "mixed_currency", "fx_converted", "currencies", "currency_partitions", "mixed_currency_warnings",
        )
        if isinstance(metrics_registry or compact_context.get("metrics_registry"), dict)
        and (metrics_registry or compact_context.get("metrics_registry")).get(key) is not None
    }
    primary_cols = [
        {
            "name": str(column.get("name") or ""),
            "type": str(column.get("type") or "UNKNOWN"),
            "unit": _column_unit_class(str(column.get("name") or ""), str(column.get("type") or "")),
        }
        for column in columns
        if isinstance(column, dict) and column.get("name")
        and (not column.get("table") or column.get("table") == "active_dataset")
    ] or [
        {**column, "unit": _column_unit_class(str(column.get("name") or ""), str(column.get("type") or ""))}
        for column in columns[:40] if isinstance(column, dict)
    ]
    payload = {
        "run_id": run_id,
        "table_name": query_schema.get("table_name", "active_dataset"),
        "currency": {"code": currency_code or None, "symbol": currency_symbol or None},
        "currency_instruction": currency_instruction,
        "columns": primary_cols,
        "tables": tables,
        "registered_duckdb_view_names": [table["name"] for table in tables if table.get("name")],
        "registered_columns_by_view": {table["name"]: [column["name"] for column in table["columns"]] for table in tables if table.get("name")},
        "verified_join_keys": verified_joins,
        "categorical_samples": compact_samples,
        "verified_run_summary": context_data.get("summary", {}),
        "canonical_full_population_metrics": full_population_metrics,
        "metrics_registry": compact_registry,
        "question": question,
    }
    payload = filter_internal_agent_columns(payload, include_internal="_agent_" in question.casefold())
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    sql_context_limit = 12_000
    if len(encoded) > sql_context_limit:
        payload["verified_run_summary"] = {}
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded) > sql_context_limit:
        payload["categorical_samples"] = {
            k: list(v)[:3] for k, v in list((payload.get("categorical_samples") or {}).items())[:8]
        }
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded) > sql_context_limit:
        payload["canonical_full_population_metrics"] = {}
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded) > sql_context_limit:
        # registered_columns_by_view already carries per-table columns; strip redundant table column copies
        payload["tables"] = [
            {k: v for k, v in tbl.items() if k != "columns"}
            for tbl in (payload.get("tables") or [])
            if isinstance(tbl, dict)
        ]
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return encoded


_ASK_POPULATION_METRICS_LOCK = threading.RLock()
_ASK_POPULATION_METRICS_CACHE: dict[tuple[str, str], tuple[str, str, dict[str, Any]]] = {}


def _ask_full_population_metrics(
    dataset_path: Path | dict[str, Path],
    query_schema: dict[str, Any],
    metrics_registry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Recompute canonical totals against the full active relation, never sampled KPI summaries."""
    from agent.chat_context import NUMERIC_TYPES, _column_unit_class

    active_path = dataset_path.get("active_dataset") if isinstance(dataset_path, dict) else dataset_path
    if not isinstance(active_path, Path):
        active_path = Path(active_path) if active_path else None
    if active_path is None:
        return {}
    run_dir = active_path.resolve().parent
    run_id = run_dir.name
    metadata_fingerprint = _metadata_fingerprint(run_dir)
    data_fingerprint = _parquet_fingerprint(active_path.resolve())
    cache_key = (str(run_dir), run_id)
    with _ASK_POPULATION_METRICS_LOCK:
        cached = _ASK_POPULATION_METRICS_CACHE.get(cache_key)
        if cached and cached[0] == metadata_fingerprint and cached[1] == data_fingerprint:
            return copy.deepcopy(cached[2])

    persisted_registry = _read_json(run_dir / "metrics_registry.json", {})
    if not isinstance(persisted_registry, dict):
        persisted_registry = {}
    verification_doc = _read_json(run_dir / "metric_verification.json", {})
    if not isinstance(verification_doc, dict):
        verification_doc = {}
    verification_record = verification_doc.get("master_metric") or verification_doc.get("verification") or {}
    if not isinstance(verification_record, dict):
        verification_record = {}
    if not verification_record and len(verification_doc) == 1:
        only_record = next(iter(verification_doc.values()))
        verification_record = only_record if isinstance(only_record, dict) else {}
    verification_summary = {
        key: value for key, value in verification_record.items()
        if key in {"metric_name", "source_column", "aggregation", "status", "verified", "reportable", "definition"}
        and isinstance(value, (str, int, float, bool))
    }
    persisted_revenue = persisted_registry.get("canonical_revenue")
    persisted_orders = persisted_registry.get("canonical_orders")
    persisted_customers = persisted_registry.get("canonical_customers")
    persisted_values: dict[str, Any] = {}
    if isinstance(persisted_revenue, dict) and persisted_revenue.get("value") is not None:
        persisted_values["canonical_revenue"] = copy.deepcopy(persisted_revenue)
        persisted_values["monetary_totals"] = [{
            "source_column": persisted_revenue.get("source_column"),
            "aggregation": persisted_revenue.get("aggregation") or "sum",
            "value": persisted_revenue.get("value"),
            "unit": "currency",
        }]
    if isinstance(persisted_orders, dict) and persisted_orders.get("value") is not None:
        persisted_values["canonical_orders"] = copy.deepcopy(persisted_orders)
        persisted_values["distinct_orders"] = persisted_orders["value"]
        persisted_values["distinct_orders_source_column"] = persisted_orders.get("source_column")
    if isinstance(persisted_customers, dict) and persisted_customers.get("value") is not None:
        persisted_values["canonical_customers"] = copy.deepcopy(persisted_customers)

    persisted_verified = bool(
        verification_summary.get("verified") is True
        or str(verification_summary.get("status") or "").casefold() == "verified"
    )
    tables = query_schema.get("tables", []) if isinstance(query_schema, dict) else []
    active_table = next(
        (table for table in tables if isinstance(table, dict) and table.get("name") == "active_dataset"),
        None,
    )
    if (persisted_values and persisted_verified) or not isinstance(active_table, dict):
        if persisted_values:
            if verification_summary:
                persisted_values["metric_verification"] = verification_summary
            persisted_values["population_scope"] = "Full population metrics loaded from verified run artifacts."
            with _ASK_POPULATION_METRICS_LOCK:
                _ASK_POPULATION_METRICS_CACHE[cache_key] = (
                    metadata_fingerprint,
                    data_fingerprint,
                    copy.deepcopy(persisted_values),
                )
                if len(_ASK_POPULATION_METRICS_CACHE) > 64:
                    _ASK_POPULATION_METRICS_CACHE.pop(next(iter(_ASK_POPULATION_METRICS_CACHE)))
            return persisted_values
        return {}
    columns = [column for column in active_table.get("columns", []) if isinstance(column, dict) and column.get("name")]
    numeric = [
        column for column in columns
        if str(column.get("type") or "").upper().split("(", 1)[0] in NUMERIC_TYPES
    ]
    registry_revenue = (metrics_registry or {}).get("canonical_revenue", {})
    is_mixed_unconverted = bool(isinstance(metrics_registry, dict) and metrics_registry.get("mixed_currency") and not metrics_registry.get("fx_converted"))
    registered_source = str(registry_revenue.get("source_column") or "") if isinstance(registry_revenue, dict) else ""
    sums: list[dict[str, str]] = []
    if not is_mixed_unconverted:
        for column in numeric:
            name = str(column["name"])
            unit = _column_unit_class(name, str(column.get("type") or ""))
            if unit in {"currency", "monetary_unspecified"} or str(unit).startswith("currency:") or name.casefold() == registered_source.casefold():
                sums.append({"name": name, "alias": f"sum_metric_{len(sums)}"})
    order_columns = [
        str(column["name"]) for column in columns
        if re.search(r"(?:^|[^a-z0-9])order(?:s)?(?:[^a-z0-9]|$)", str(column["name"]), re.I)
        and re.search(r"(?:^|[^a-z0-9])(?:id|key|number)(?:$|[^a-z0-9])", str(column["name"]), re.I)
    ]
    order_column = next((name for name in order_columns if name.casefold() == "order_id"), None)
    order_column = order_column or (order_columns[0] if order_columns else None)
    registered_orders = (metrics_registry or {}).get("canonical_orders", {})
    if not isinstance(registered_orders, dict):
        registered_orders = {}
    registered_order_column = str(registered_orders.get("source_column") or "")
    if registered_order_column and any(name.casefold() == registered_order_column.casefold() for name in order_columns):
        order_column = registered_order_column

    expressions = ["COUNT(*)::BIGINT AS full_population_rows"]
    if order_column:
        expressions.append(f"COUNT(DISTINCT {_sql_ident(order_column)})::BIGINT AS distinct_orders")
    for metric in sums:
        expressions.append(
            f"SUM(TRY_CAST({_sql_ident(metric['name'])} AS DOUBLE)) AS {_sql_ident(metric['alias'])}"
        )
    sql = "SELECT " + ", ".join(expressions) + " FROM active_dataset"
    allowed_tables = [str(table["name"]) for table in tables if isinstance(table, dict) and table.get("name")]
    validated_sql = validate_read_only_analytical_sql(sql, allowed_tables=allowed_tables or {"active_dataset"})
    primary_columns = [column for column in columns if isinstance(column, dict)]
    result = execute_read_only_analytical_query(
        dataset_path,
        validated_sql,
        columns=primary_columns,
        table_schemas=tables,
    )
    row = (result.get("rows") or [{}])[0]
    values: dict[str, Any] = {
        "full_population_rows": row.get("full_population_rows"),
        "distinct_orders": row.get("distinct_orders"),
        "distinct_orders_source_column": order_column,
        "canonical_orders": {
            "label": registered_orders.get("label") or "Distinct Orders",
            "source_column": order_column,
            "aggregation": registered_orders.get("aggregation") or "count_distinct",
            "value": row.get("distinct_orders"),
        } if order_column else None,
    }
    totals = []
    for metric in sums:
        item = {"source_column": metric["name"], "aggregation": "sum", "value": row.get(metric["alias"]), "unit": "currency"}
        totals.append(item)
        if metric["name"].casefold() == registered_source.casefold():
            values["canonical_revenue"] = {
                "label": registry_revenue.get("label") or metric["name"],
                "source_column": metric["name"],
                "aggregation": registry_revenue.get("aggregation") or "sum",
                "value": row.get(metric["alias"]),
                "currency_code": registry_revenue.get("currency_code"),
                "currency_symbol": registry_revenue.get("currency_symbol"),
            }
    values["monetary_totals"] = totals
    if is_mixed_unconverted and isinstance(metrics_registry, dict):
        values["mixed_currency"] = True
        values["currency_partitions"] = list(metrics_registry.get("currency_partitions") or [])
        values["mixed_currency_warnings"] = list(metrics_registry.get("mixed_currency_warnings") or [])
        values["canonical_revenue"] = {
            "label": registry_revenue.get("label") if isinstance(registry_revenue, dict) else "Primary Metric",
            "source_column": registered_source or None,
            "aggregation": (registry_revenue.get("aggregation") if isinstance(registry_revenue, dict) else None) or "sum",
            "value": None,
            "mixed_currency_partitioned": True,
        }
    values["population_scope"] = "Full active_dataset relation; recomputed at query time. Stored sampled summaries are not canonical."
    if verification_summary:
        values["metric_verification"] = verification_summary
    with _ASK_POPULATION_METRICS_LOCK:
        _ASK_POPULATION_METRICS_CACHE[cache_key] = (
            metadata_fingerprint,
            data_fingerprint,
            copy.deepcopy(values),
        )
        if len(_ASK_POPULATION_METRICS_CACHE) > 64:
            _ASK_POPULATION_METRICS_CACHE.pop(next(iter(_ASK_POPULATION_METRICS_CACHE)))
    return values


def _sql_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _log_rejected_numeric_tokens(source: str, run_id: str, tokens: list[str]) -> None:
    if tokens:
        safe_tokens = ", ".join(repr(token[:40]) for token in tokens[:8])
        logger.warning(
            "%s rejected unverified numeric token(s) for run %s: %s",
            source,
            run_id,
            safe_tokens,
        )


def _row_count_result_for_display(question: str, facts: dict[str, Any]) -> dict[str, Any]:
    """Use the user's row-count wording when formatting a verified count result."""
    asks_for_row_count = re.search(
        r"\b(?:how many|number of|count of)\s+(?:the\s+)?(?:rows?|records?|entries|observations)\b|"
        r"\b(?:row|record)\s+count\b",
        question,
        re.IGNORECASE,
    )
    if not asks_for_row_count:
        return facts

    def label(name: Any) -> str:
        text = str(name)
        normalized = re.sub(r"[_\-]+", " ", text).casefold().strip()
        return "Row Count" if normalized in {"total rows", "row count"} else text

    display_facts = dict(facts)
    row_count = facts.get("row_count")
    if isinstance(row_count, int) and not isinstance(row_count, bool):
        display_facts["columns"] = ["Row Count"]
        display_facts["rows"] = [{"Row Count": row_count}]
        return display_facts

    columns = facts.get("columns")
    if isinstance(columns, list):
        display_facts["columns"] = [label(column) for column in columns]

    rows = facts.get("rows")
    if isinstance(rows, list):
        display_facts["rows"] = [
            {label(column): value for column, value in row.items()}
            if isinstance(row, dict)
            else row
            for row in rows
        ]
    return display_facts


def _ensure_mom_drivers_answer(
    answer: str,
    question: str,
    live_query: dict[str, Any] | None,
    evidence: dict[str, Any],
) -> str:
    """Never allow an LLM answer to claim 'no state drivers' when MoM segment deltas exist."""
    if not isinstance(live_query, dict) or live_query.get("status") != "ok":
        return answer
    plan_meta = live_query.get("plan") if isinstance(live_query.get("plan"), dict) else {}
    if plan_meta.get("intent") != "recent_complete_period_comparison":
        return answer
    rows = live_query.get("rows") or []
    if len(rows) <= 1 or not plan_meta.get("dimension"):
        return answer
    if not re.search(
        r"\b(?:no\s+(?:state|segment|geographic|category)\s+drivers?|drivers?\s+(?:are|were)\s+(?:not\s+available|unavailable|missing))\b",
        answer,
        re.I,
    ):
        return answer
    from agent.chat_context import format_deterministic_analyst_response

    live_item = next(
        (item for item in evidence.get("evidence", []) if isinstance(item, dict) and item.get("label") == "Live DuckDB analytical query result"),
        None,
    )
    ev_id = str((live_item or {}).get("id") or "E1")
    formatted = format_deterministic_analyst_response(
        question,
        query_result=live_query,
        query_plan=plan_meta,
        evidence_id=ev_id,
        context_data={"currency": evidence.get("currency")} if evidence.get("currency") else None,
    )
    return formatted or answer


def _format_deterministic_evidence_bullets(facts: dict[str, Any], *, limit: int = 6) -> list[str]:
    """Turn verified evidence into short readable bullets without exposing JSON."""
    bullets: list[str] = []
    hidden_keys = {"definition", "currency_code", "currency_symbol", "additional_facts_omitted"}

    def label_for(path: tuple[str, ...]) -> str:
        containers = {"monthly_summary", "summary", "facts", "evidence"}
        words = re.sub(
            r"[_\-]+",
            " ",
            " ".join(part for part in path if part.casefold() not in containers),
        ).split()
        return " ".join(
            "YoY" if word.casefold() == "yoy" else "%" if word.casefold() == "pct" else word.capitalize()
            for word in words
        )

    def add(path: tuple[str, ...], value: Any) -> None:
        if len(bullets) >= limit or not path or value is None:
            return
        if isinstance(value, bool):
            shown = "Yes" if value else "No"
        elif isinstance(value, float):
            shown = f"{value:,.2f}" if value % 1 else f"{value:,.0f}"
        elif isinstance(value, (int, str)):
            shown = str(value).replace("\r", " ").replace("\n", " ").strip()[:140]
        else:
            return
        if shown:
            bullets.append(f"- **{label_for(path)}:** {shown}")

    def visit(value: Any, path: tuple[str, ...] = (), depth: int = 0) -> None:
        if len(bullets) >= limit or depth > 5:
            return
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith(("{", "[")):
                try:
                    parsed = json.loads(stripped)
                except (TypeError, ValueError):
                    return
                if isinstance(parsed, (dict, list)):
                    visit(parsed, path, depth + 1)
                    return
            add(path, stripped)
            return
        if isinstance(value, dict):
            if path and path[-1].casefold() == "complete_month_peak":
                period = value.get("period")
                amount = value.get("value")
                symbol = str(value.get("currency_symbol") or "")
                if period is not None:
                    add(("Peak complete month",), period)
                if amount is not None:
                    rendered_amount = f"{symbol}{amount:,.2f}" if isinstance(amount, (int, float)) else f"{symbol}{amount}"
                    add(("Peak month value",), rendered_amount)
                return
            for key, child in value.items():
                key_text = str(key)
                if key_text.casefold() in hidden_keys:
                    continue
                visit(child, (*path, key_text), depth + 1)
                if len(bullets) >= limit:
                    break
            return
        if isinstance(value, list):
            if not value:
                return
            key = path[-1].casefold() if path else ""
            if key == "cutoff_periods":
                add(("Boundary periods flagged",), f"{len(value)} incomplete or partial periods")
                return
            if key == "rows" and isinstance(value[0], dict):
                visit(value[0], (*path[:-1], "Result"), depth + 1)
                if len(value) > 1:
                    add(("Additional returned rows",), len(value) - 1)
                return
            if all(isinstance(item, dict) for item in value):
                add(path, f"{len(value)} records available")
                return
            add(path, ", ".join(str(item) for item in value[:4])[:140])
            return
        add(path, value)

    visit(facts)
    return bullets


def _deterministic_chat_fallback(
    run_id: str,
    evidence: dict[str, Any] | None,
    *,
    reason: str = "The language model is unavailable.",
    question: str = "",
) -> dict[str, Any]:
    """Return a concise answer grounded only in stored or computed run evidence."""
    items = [
        item for item in (evidence or {}).get("evidence", [])
        if isinstance(item, dict) and isinstance(item.get("facts"), dict)
    ]
    live = next((item for item in items if item.get("label") == "Live DuckDB analytical query result"), None)
    candidates = [
        item for item in items
        if item.get("facts") and item.get("label") not in {"Pipeline cleaning, deduplication, and row retention audit"}
    ]
    stopwords = {
        "what", "how", "is", "are", "the", "total", "show", "which", "for", "in", "of", "a", "an",
        "and", "much", "many", "does", "with", "by", "to", "from", "was", "were", "give", "me",
    }

    def tokens(value: str) -> set[str]:
        words = re.findall(r"[a-z]+", value.casefold())
        return {
            word[:-3] + "y" if len(word) > 4 and word.endswith("ies")
            else word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is"))
            else word
            for word in words
        }

    question_tokens = tokens(question) - stopwords

    def evidence_terms(value: Any) -> set[str]:
        terms: set[str] = set()
        if isinstance(value, dict):
            for child_key, child in value.items():
                terms.update(tokens(str(child_key)))
                if str(child_key).casefold() in {"field", "metric", "measure", "name", "label", "dimension"} and isinstance(child, str):
                    terms.update(tokens(child))
                elif isinstance(child, (dict, list, tuple)):
                    terms.update(evidence_terms(child))
        elif isinstance(value, (list, tuple)):
            for child in value:
                terms.update(evidence_terms(child))
        return terms

    selected = live or max(
        candidates,
        key=lambda item: len(question_tokens & (tokens(str(item.get("label") or "")) | evidence_terms(item.get("facts", {})))),
        default=None,
    )
    citations: list[str] = []
    if selected:
        evidence_id = str(selected.get("id") or "")
        if re.fullmatch(r"E\d+", evidence_id):
            citations.append(evidence_id)
        facts = selected.get("facts", {})
        display_facts = _row_count_result_for_display(question, facts) if isinstance(facts, dict) else facts
        if (live is not None or display_facts is not facts) and isinstance(display_facts, dict):
            try:
                from agent.chat_context import format_deterministic_analyst_response
                plan_meta = display_facts.get("plan") if isinstance(display_facts.get("plan"), dict) else {
                    "intent": display_facts.get("intent"),
                    "title": display_facts.get("title"),
                    "dimension": display_facts.get("dimension"),
                    "unit_hint": display_facts.get("unit_hint"),
                    "unit_hints": display_facts.get("unit_hints"),
                    "source_columns": display_facts.get("source_columns"),
                    "primary_metric_column": display_facts.get("primary_metric_column"),
                    "period_completeness": display_facts.get("period_completeness"),
                    "prev_period": display_facts.get("prev_period"),
                    "curr_period": display_facts.get("curr_period"),
                    "cutoff_periods": display_facts.get("cutoff_periods"),
                    "total_eligible_value": display_facts.get("total_eligible_value"),
                    "denominator_label": display_facts.get("denominator_label"),
                    "denominator_note": display_facts.get("denominator_note"),
                }
                result_uses_currency = (
                    _ask_context_uses_currency(question, display_facts)
                    and _ask_result_currency_is_safe(display_facts)
                )
                if not result_uses_currency:
                    # Dataset-level DATAPILOT_CURRENCY must not decorate ratios,
                    # flags, or other non-monetary SQL columns.
                    plan_meta = {**plan_meta, "unit_hint": ""}
                formatted = format_deterministic_analyst_response(
                    question or str(display_facts.get("title") or ""),
                    query_result=display_facts,
                    query_plan=plan_meta,
                    evidence_id=evidence_id or "E1",
                    context_data=(
                        {"currency": (evidence or {}).get("currency")}
                        if result_uses_currency else None
                    ),
                )
                if formatted:
                    return {
                        "answer": formatted[:4000],
                        "provider": "deterministic DuckDB fallback",
                        "model": "duckdb-semantic-planner",
                        "citations": citations,
                        "run_id": run_id,
                        "session_id": run_id,
                        "evidence": items,
                        "charts": [],
                        "insights": [],
                        "error": None,
                    }
            except Exception:
                logger.exception("Senior analyst table formatter failed in fallback")
        if live is None and display_facts is facts and question.strip():
            try:
                from agent.llm_router import deterministic_local_answer

                local_ans = deterministic_local_answer(
                    question,
                    json.dumps({"question_evidence": items}, ensure_ascii=False, default=str),
                )
            except Exception:
                local_ans = None
            if local_ans:
                local_cites = list(dict.fromkeys(re.findall(r"\[(E\d+)\]", local_ans)))
                return {
                    "answer": local_ans[:4000],
                    "provider": "deterministic DuckDB fallback",
                    "model": "local-deterministic",
                    "citations": local_cites,
                    "run_id": run_id,
                    "session_id": run_id,
                    "evidence": items,
                    "charts": [],
                    "insights": [],
                    "error": None,
                }
        if isinstance(facts, dict):
            bullets = _format_deterministic_evidence_bullets(facts)
            detail = (
                f"Verified run evidence ({str(selected.get('label') or 'dataset aggregate')[:100]}):\n"
                + "\n".join(bullets)
                if bullets else "Verified run evidence is available, but it contains no displayable summary."
            )
        else:
            detail = "No matching aggregate is available in the verified run evidence."
        answer = f"{reason} {detail}"
        if citations:
            answer += f" [{citations[0]}]"
    else:
        answer = f"{reason} No matching pre-computed aggregate was available, so I cannot state a numeric result."
    return {
        "answer": answer[:4000],
        "provider": "deterministic DuckDB fallback",
        "model": None,
        "citations": citations,
        "run_id": run_id,
        "session_id": run_id,
        "evidence": items,
        "charts": [],
        "insights": [],
        "error": None,
    }


def _ask_repairable_duckdb_error(exc: Exception) -> bool:
    name = type(exc).__name__.casefold()
    message = str(exc).casefold()
    return (
        any(token in name for token in ("parser", "binder", "conversion", "catalog", "syntax"))
        or any(token in message for token in (
            "parser error", "binder error", "conversion error", "catalog error", "syntax error", "type mismatch",
            "cannot cast", "does not exist", "no function matches", "not found in from clause",
            "ambiguous reference", "does not have a column named", "referenced column",
        ))
    )


def _ask_llm_sql_configured(settings: Settings) -> bool:
    """Require an enabled provider or configured API credential before Text-to-SQL calls."""
    provider = str(getattr(settings, "llm_provider", "disabled") or "disabled").strip().casefold()
    if provider in {"ollama", "lmstudio"}:
        return True
    if provider == "openai-compatible":
        return bool(str(getattr(settings, "llm_api_key", "") or "").strip())
    from agent.llm_router import configured_provider_credentials

    return bool(configured_provider_credentials(settings))


def _finite_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _persisted_artifact_query_result(
    question: str,
    run_dir: Path | None,
    columns: list[dict[str, Any]] | None = None,
    table_schemas: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Resolve supported analytical questions directly from persisted run artifacts when SQL is unavailable."""
    if run_dir is None or not run_dir.exists():
        return None
    q_words = set(re.findall(r"[a-z]+", str(question or "").casefold()))
    if not q_words:
        return None
    if columns and has_unmapped_requested_concepts(question, columns, table_schemas=table_schemas):
        return None
    if not columns and (q_words & {
        "cac", "roi", "roas", "ltv", "cltv", "clv", "arpu", "arpa", "mrr", "arr",
        "ctr", "cpc", "cpm", "cpa", "cpl", "cvr", "cogs", "ebitda", "ebit", "nps", "csat",
        "channel", "channels", "campaign", "campaigns", "utm", "referrer", "referrers",
        "device", "devices", "browser", "browsers", "platform", "platforms",
        "warehouse", "warehouses", "impressions", "clicks", "pageviews", "bounce",
        "profit", "margin", "discount", "churn", "attrition", "salary", "salaries", "wages",
    }):
        return None
    q_lower = str(question or "").casefold()
    olist_analysis = _read_json(run_dir / "olist_analysis.json", {})
    registry = _read_json(run_dir / "metrics_registry.json", {})
    delivery_analysis = _read_json(run_dir / "delivery_driver_analysis.json", {})

    # 1. Delivery SLA breach rate and on-time vs late delivery review scores
    olist_kpis = olist_analysis.get("kpis", {}) if isinstance(olist_analysis, dict) else {}
    sla_reg = registry.get("delivery_sla") if isinstance(registry.get("delivery_sla"), dict) else {}
    canonical_sla_rate = _finite_number(
        olist_kpis.get("delivery_sla_breach_rate", olist_kpis.get("olist_delivery_sla_breach_rate"))
    )
    if canonical_sla_rate is None and sla_reg.get("late_delivery_rate_pct") is not None:
        canonical_sla_rate = _finite_number(sla_reg.get("late_delivery_rate_pct"))
        if canonical_sla_rate is not None:
            canonical_sla_rate = canonical_sla_rate / 100.0
    if (
        (q_words & {"late", "delayed", "sla", "breach"})
        and (q_words & {"deliver", "delivered", "delivery", "deliveries", "rate", "percent", "percentage", "share"})
        and not (q_words & {"review", "reviews", "rating", "score", "scores"})
        and not re.search(r"\b(?:by|per)\s+(?:month|week|day|year|quarter|state|category)\b", q_lower)
        and canonical_sla_rate is not None
    ):
        sla_row: dict[str, Any] = {
            "scope": "All delivered eligible orders with valid delivery and estimated calendar dates",
            "delivery_sla_breach_rate_pct": round(canonical_sla_rate * 100.0, 2),
        }
        eligible_delivered = _finite_number(
            olist_kpis.get("sla_eligible_delivered_orders", olist_kpis.get("olist_sla_eligible_delivered_orders", sla_reg.get("delivered_orders")))
        )
        late_count = _finite_number(
            olist_kpis.get("late_delivery_count", olist_kpis.get("olist_late_delivery_count", sla_reg.get("late_delivery_count")))
        )
        if eligible_delivered is not None:
            sla_row["delivered_eligible_orders"] = int(eligible_delivered)
        if late_count is not None:
            sla_row["late_orders"] = int(late_count)
        return {
            "status": "ok",
            "columns": list(sla_row.keys()),
            "rows": [sla_row],
            "truncated": False,
            "plan": {
                "intent": "delivery_sla_summary",
                "title": "Canonical Delivery SLA Breach Rate",
                "unit_hint": "percent",
                "primary_metric_column": "delivery_sla_breach_rate_pct",
            },
        }

    is_review_driver_question = bool(
        (q_words & {"review", "reviews", "rating", "ratings", "score", "scores"})
        and (
            q_words
            & {
                "deliver", "delivered", "delivery", "deliveries", "late", "delayed", "time",
                "why", "low", "lower", "bad", "poor", "drop", "driver", "drivers",
                "cause", "causes", "reason", "reasons", "explain", "compare", "difference",
            }
        )
        and not re.search(r"\b(?:by|per)\s+(?:month|week|day|year|quarter|state|category)\b", q_lower)
    )
    if is_review_driver_question:
        rows: list[dict[str, Any]] = []
        late_csv = run_dir / "late_delivery_vs_review.csv"
        if late_csv.exists():
            try:
                with late_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                    for raw_row in csv.DictReader(handle):
                        status = str(raw_row.get("delivery_status") or "").strip()
                        if not status:
                            continue
                        avg_val = _finite_number(raw_row.get("average_review_score"))
                        cnt_val = _finite_number(raw_row.get("orders"))
                        if avg_val is not None:
                            row_entry: dict[str, Any] = {
                                "delivery_status": status,
                                "orders": int(cnt_val) if cnt_val is not None else 0,
                                "average_review_score": round(avg_val, 4),
                            }
                            if canonical_sla_rate is not None:
                                row_entry["canonical_sla_breach_rate_pct"] = round(canonical_sla_rate * 100.0, 2)
                            rows.append(row_entry)
            except Exception:
                rows = []
        if not rows and isinstance(delivery_analysis, dict):
            timing = delivery_analysis.get("delivery_timing_impact")
            if isinstance(timing, dict):
                on_time = _finite_number(timing.get("on_time_avg_review"))
                late = _finite_number(timing.get("late_avg_review"))
                if on_time is not None:
                    rows.append({"delivery_status": "on_time", "average_review_score": round(on_time, 4)})
                if late is not None:
                    rows.append({"delivery_status": "late", "average_review_score": round(late, 4)})
        if rows:
            driver_summary = (
                delivery_analysis.get("delivery_timing_impact")
                if isinstance(delivery_analysis, dict) and isinstance(delivery_analysis.get("delivery_timing_impact"), dict)
                else {}
            )
            return {
                "status": "ok",
                "columns": list(rows[0].keys()),
                "rows": rows,
                "truncated": False,
                "plan": {
                    "intent": "delivery_review_comparison",
                    "title": "On-Time vs Late Delivery Review Scores & Drivers",
                    "unit_hint": "score",
                    "primary_metric_column": "average_review_score",
                    **({"driver_metrics": driver_summary} if driver_summary else {}),
                },
            }

    # 2. Payment method comparison
    is_raw_payment_count = bool(
        re.search(r"\bhow\s+many\s+payments?\b|\bpayment\s+(?:rows|records|count)\b", q_lower)
        and not re.search(r"\b(?:method|methods|type|types|credit|boleto|voucher|debit|share|breakdown|compare)\b", q_lower)
    )
    wants_unfiltered_scope = bool(re.search(
        r"\b(?:raw|unfiltered|including\s+cancel(?:ed|led)|all\s+(?:order\s+)?statuses|before\s+exclusions)\b",
        q_lower,
    ))
    has_payment_breakdown_ask = bool(
        (
            re.search(r"\bpayment(?:s)?\s*(?:_|\s)?(?:method|methods|type|types)\b", q_lower)
            or (q_words & {"credit", "boleto", "voucher", "debit"})
            or (
                (q_words & {"payment", "payments", "pay"})
                and (q_words & {"share", "breakdown", "compare", "comparison", "distribution", "mix", "top", "most", "value"})
            )
        )
        and not (q_words & {"missing", "null"})
        and not is_raw_payment_count
        and not wants_unfiltered_scope
        and not re.search(r"\b(?:by|per)\s+(?:month|week|day|year|quarter|state)\b", q_lower)
    )
    if has_payment_breakdown_ask:
        pay_rows: list[dict[str, Any]] = []
        total_val = 0.0
        pay_csv = run_dir / "payment_method_breakdown.csv"
        if pay_csv.exists():
            try:
                with pay_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                    raw_rows = list(csv.DictReader(handle))
                valid_raw = [
                    r for r in raw_rows
                    if str(r.get("payment_type") or "").strip() not in {"", "not_defined"}
                ]
                total_val = sum(_finite_number(r.get("payment_value")) or 0.0 for r in valid_raw)
                for raw_row in valid_raw:
                    ptype = str(raw_row.get("payment_type") or "").strip()
                    orders_cnt = _finite_number(raw_row.get("orders"))
                    tx_cnt = _finite_number(raw_row.get("payment_transactions"))
                    pay_val = _finite_number(raw_row.get("payment_value"))
                    if orders_cnt is None or pay_val is None:
                        continue
                    share_pct = round(pay_val * 100.0 / total_val, 2) if total_val > 0 else 0.0
                    entry: dict[str, Any] = {
                        "payment_type": ptype,
                        "orders": int(orders_cnt),
                        "payment_value": round(pay_val, 2),
                        "share_pct": share_pct,
                    }
                    if tx_cnt is not None:
                        entry["payment_transactions"] = int(tx_cnt)
                    pay_rows.append(entry)
            except Exception:
                pay_rows = []
        if not pay_rows and isinstance(olist_analysis, dict) and isinstance(olist_analysis.get("payment_methods"), list):
            raw_list = [r for r in olist_analysis["payment_methods"] if isinstance(r, dict) and r.get("payment_type") != "not_defined"]
            total_val = sum(_finite_number(r.get("payment_value")) or 0.0 for r in raw_list)
            for r in raw_list:
                ptype = str(r.get("payment_type") or "").strip()
                orders_cnt = _finite_number(r.get("orders"))
                pay_val = _finite_number(r.get("payment_value"))
                if ptype and orders_cnt is not None and pay_val is not None:
                    pay_rows.append({
                        "payment_type": ptype,
                        "orders": int(orders_cnt),
                        "payment_value": round(pay_val, 2),
                        "share_pct": round(pay_val * 100.0 / total_val, 2) if total_val > 0 else 0.0,
                    })
        if pay_rows:
            return {
                "status": "ok",
                "columns": list(pay_rows[0].keys()),
                "rows": pay_rows,
                "truncated": False,
                "canonical_metrics": {"total_eligible_payment_value": round(total_val, 2)},
                "plan": {
                    "intent": "payment_method_breakdown",
                    "title": "Payment Method Comparison (Eligible Orders)",
                    "dimension": "payment_type",
                    "unit_hint": "",
                    "unit_hints": {
                        "payment_value": "currency",
                        "share_pct": "percent",
                        "orders": "count",
                        "payment_transactions": "count",
                    },
                    "primary_metric_column": "payment_value",
                    "total_eligible_value": round(total_val, 2),
                    "denominator_label": "Total eligible payment value across all payment methods",
                    "denominator_note": f"Total eligible payment value across all payment methods: {total_val:,.2f}",
                },
            }

    # 3. Top product categories (canonical category_breakdown.csv -> category_revenue.csv -> category_performance.csv -> olist_analysis)
    has_category_ask = bool(
        (
            (q_words & {"category", "categories"})
            or re.search(r"\bproduct_categor(?:y|ies)(?:_name(?:_english)?)?\b", q_lower)
        )
        and not (q_words & {"bottom", "worst", "lowest", "least", "profit", "margin", "discount", "missing", "null"})
        and not wants_unfiltered_scope
        and not re.search(r"\bhow\s+many\s+products?\b|\btop\s+(?:three|3)\s+categories\s+combined\b|\bjoined\b|\bunit_cost\b", q_lower)
        and not re.search(r"\b(?:by|per)\s+(?:month|week|day|year|quarter|state)\b", q_lower)
    )
    if has_category_ask:
        cat_rows: list[dict[str, Any]] = []
        total_cat_gmv = 0.0
        slug_by_humanized: dict[str, str] = {}
        for trans_name in ("cleaned_product_category_name_translation.csv", "product_category_name_translation.csv"):
            trans_csv = run_dir / trans_name
            if trans_csv.is_file():
                try:
                    with trans_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                        for row in csv.DictReader(handle):
                            eng = str(row.get("product_category_name_english") or "").strip()
                            if eng and "_" in eng:
                                hum = " ".join(p[:1].upper() + p[1:].lower() for p in eng.replace("_", " ").split())
                                slug_by_humanized[hum.casefold()] = eng
                except Exception:
                    pass
                break

        cat_csv_used: Path | None = None
        for cat_filename in ("category_breakdown.csv", "category_revenue.csv", "category_performance.csv"):
            candidate_csv = run_dir / cat_filename
            if candidate_csv.is_file():
                cat_csv_used = candidate_csv
                break
        if cat_csv_used is not None:
            try:
                with cat_csv_used.open("r", encoding="utf-8-sig", newline="") as handle:
                    raw_cat_rows = list(csv.DictReader(handle))
                parsed_cat_rows: list[dict[str, Any]] = []
                for raw_row in raw_cat_rows:
                    cname_raw = str(
                        raw_row.get("product_category")
                        or raw_row.get("category")
                        or raw_row.get("product_category_name_english")
                        or raw_row.get("product_category_name")
                        or ""
                    ).strip()
                    gmv = _finite_number(
                        raw_row.get("gmv")
                        or raw_row.get("total_item_revenue")
                        or raw_row.get("revenue")
                        or raw_row.get("total_revenue")
                    )
                    if not cname_raw or gmv is None:
                        continue
                    cname = (
                        cname_raw
                        if cat_csv_used.name == "category_breakdown.csv"
                        else slug_by_humanized.get(
                            cname_raw.casefold(),
                            re.sub(r"\s+", "_", cname_raw.casefold())
                            if (isinstance(olist_analysis, dict) and olist_analysis and "_" not in cname_raw and " " in cname_raw and cname_raw.casefold() != "uncategorized")
                            else cname_raw,
                        )
                    )
                    units = _finite_number(raw_row.get("units_sold") or raw_row.get("order_items"))
                    orders_cnt = _finite_number(raw_row.get("orders") or raw_row.get("order_volume"))
                    provided_share = _finite_number(raw_row.get("share_pct") or raw_row.get("revenue_share_pct"))
                    entry = {
                        "product_category": cname,
                        "gmv": round(gmv, 2),
                        "share_pct": round(provided_share, 2) if provided_share is not None else None,
                        "units_sold": int(units) if units is not None else 0,
                    }
                    if orders_cnt is not None:
                        entry["orders"] = int(orders_cnt)
                    parsed_cat_rows.append(entry)
                if parsed_cat_rows:
                    parsed_cat_rows.sort(key=lambda r: float(r["gmv"]), reverse=True)
                    total_cat_gmv = sum(float(r["gmv"]) for r in parsed_cat_rows)
                    for row in parsed_cat_rows:
                        if row["share_pct"] is None:
                            row["share_pct"] = round(float(row["gmv"]) * 100.0 / total_cat_gmv, 2) if total_cat_gmv > 0 else 0.0
                    cat_rows = parsed_cat_rows[:10]
            except Exception:
                cat_rows = []

        if not cat_rows and isinstance(olist_analysis, dict) and isinstance(olist_analysis.get("top_categories"), list):
            for entry in olist_analysis["top_categories"][:10]:
                if not isinstance(entry, dict):
                    continue
                cname = str(entry.get("category_english") or entry.get("category") or "").strip()
                gmv = _finite_number(entry.get("total_item_revenue", entry.get("gmv")))
                units = _finite_number(entry.get("units_sold", entry.get("order_items")))
                if cname and gmv is not None:
                    cat_rows.append({
                        "product_category": cname,
                        "gmv": round(gmv, 2),
                        "units_sold": int(units) if units is not None else 0,
                    })
            if cat_rows:
                total_cat_gmv = _finite_number((registry.get("canonical_revenue") or {}).get("value") if isinstance(registry, dict) else None) or 0.0
        if cat_rows:
            return {
                "status": "ok",
                "columns": list(cat_rows[0].keys()),
                "rows": cat_rows,
                "truncated": False,
                "canonical_metrics": (
                    {"total_eligible_category_gmv": round(total_cat_gmv, 2)} if total_cat_gmv > 0 else {}
                ),
                "plan": {
                    "intent": "category_breakdown",
                    "dimension": "product_category",
                    "title": "Top Product Categories by GMV and Share",
                    "unit_hint": "",
                    "unit_hints": {
                        "gmv": "currency",
                        "share_pct": "percent",
                        "units_sold": "count",
                        "orders": "count",
                    },
                    "primary_metric_column": "gmv",
                    **({"total_eligible_value": round(total_cat_gmv, 2), "denominator_label": "Total eligible category GMV", "denominator_note": f"Total eligible category GMV: {total_cat_gmv:,.2f}"} if total_cat_gmv > 0 else {}),
                },
            }

    # 4. Top customer states
    if (q_words & {"state", "states"}) and not (q_words & {"bottom", "worst", "lowest", "least"}):
        state_rows: list[dict[str, Any]] = []
        if isinstance(olist_analysis, dict) and isinstance(olist_analysis.get("top_states"), list):
            for entry in olist_analysis["top_states"][:10]:
                if not isinstance(entry, dict):
                    continue
                st = str(entry.get("customer_state") or entry.get("state") or "").strip()
                gmv = _finite_number(entry.get("gmv", entry.get("product_revenue")))
                share = _finite_number(entry.get("share_pct"))
                if st and gmv is not None:
                    state_rows.append({
                        "customer_state": st,
                        "gmv": round(gmv, 2),
                        "share_pct": round(share, 2) if share is not None else None,
                    })
        if state_rows:
            return {
                "status": "ok",
                "columns": ["customer_state", "gmv", "share_pct"],
                "rows": state_rows,
                "truncated": False,
                "plan": {
                    "intent": "top_n",
                    "dimension": "customer_state",
                    "title": "Top Customer States by GMV",
                    "unit_hint": "currency",
                    "primary_metric_column": "gmv",
                },
            }

    # 5. Total GMV and order counts
    has_gmv_ask = bool(q_words & {"gmv", "revenue", "sales"})
    has_orders_ask = bool(q_words & {"order", "orders"})
    has_breakdown_ask = bool(q_words & {"category", "categories", "state", "states", "payment", "month", "monthly", "delivery", "late", "review"})
    if (has_gmv_ask and has_orders_ask) and not has_breakdown_ask and not re.search(r"\b(?:by|per)\b", q_lower):
        row_data: dict[str, Any] = {}
        if isinstance(olist_analysis, dict):
            gmv_val = _finite_number(olist_analysis.get("gross_merchandise_value", olist_analysis.get("delivered_gmv", olist_analysis.get("total_gmv"))))
            elig_val = _finite_number(olist_analysis.get("eligible_orders"))
            tot_val = _finite_number(olist_analysis.get("total_orders"))
            if gmv_val is not None:
                row_data["total_gmv"] = round(gmv_val, 2)
            if elig_val is not None:
                row_data["eligible_orders"] = int(elig_val)
            if tot_val is not None:
                row_data["full_population_orders"] = int(tot_val)
        if not row_data and isinstance(registry, dict):
            rev = _finite_number((registry.get("canonical_revenue") or {}).get("value") if isinstance(registry.get("canonical_revenue"), dict) else None)
            ords = _finite_number((registry.get("canonical_orders") or {}).get("value") if isinstance(registry.get("canonical_orders"), dict) else None)
            if rev is not None:
                row_data["total_gmv"] = round(rev, 2)
            if ords is not None:
                row_data["eligible_orders"] = int(ords)
        if row_data:
            return {
                "status": "ok",
                "columns": list(row_data.keys()),
                "rows": [row_data],
                "truncated": False,
                "plan": {
                    "intent": "kpi_summary",
                    "title": "Total GMV and Orders",
                    "unit_hint": "currency",
                    "primary_metric_column": "total_gmv" if "total_gmv" in row_data else list(row_data.keys())[0],
                },
            }

    # 6. Precomputed short-horizon forecast, ML driver importance, and hypothesis tests
    summary_doc = _read_json(run_dir / "analysis_summary.json", {})
    if isinstance(summary_doc, dict):
        if (q_words & {"forecast", "forecasting", "predict", "prediction", "projection", "projections"}) and not re.search(
            r"\b(beyond\s+the\s+observed|next\s+year|long[-\s]*term|20\d{2})\b", q_lower
        ):
            fc = summary_doc.get("forecast")
            if isinstance(fc, dict) and fc.get("available") and isinstance(fc.get("forecast"), list) and fc["forecast"]:
                fc_rows = [
                    {
                        "period": str(pt.get("period") or ""),
                        "forecast": round(float(pt.get("value") or 0), 2),
                        "ci_lower_95": round(float(pt.get("ci_lower") or 0), 2),
                        "ci_upper_95": round(float(pt.get("ci_upper") or 0), 2),
                        "method": str(pt.get("method") or fc.get("method") or "Time-series"),
                    }
                    for pt in fc["forecast"]
                    if isinstance(pt, dict)
                ]
                if fc_rows:
                    return {
                        "status": "ok",
                        "columns": ["period", "forecast", "ci_lower_95", "ci_upper_95", "method"],
                        "rows": fc_rows,
                        "truncated": False,
                        "plan": {
                            "intent": "forecast_summary",
                            "title": "Short-Horizon Time-Series Forecast",
                            "primary_metric_column": "forecast",
                        },
                    }
        # Quarantined exclusions vs retained IQR outlier flag events reconciliation
        if (q_words & {"quarantine", "quarantined", "excluded", "exclude", "dropped", "removed", "retained"}) and (
            q_words & {"outlier", "outliers", "iqr", "quarantine", "quarantined", "flag", "flagged", "row", "rows", "impact"}
        ):
            out_flags = 0
            out_csv = run_dir / "outlier_flags.csv"
            if out_csv.is_file():
                try:
                    with out_csv.open("rb") as fh:
                        out_flags = max(0, sum(1 for _ in fh) - 1)
                except OSError:
                    out_flags = 0
            quar_rows = 0
            quar_csv = run_dir / "quarantined_rows.csv"
            if quar_csv.is_file():
                try:
                    with quar_csv.open("rb") as fh:
                        quar_rows = max(0, sum(1 for _ in fh) - 1)
                except OSError:
                    quar_rows = 0
            recon = _read_json(run_dir / "dataset_reconciliation.json", {})
            mtotals = recon.get("metric_totals") if isinstance(recon, dict) and isinstance(recon.get("metric_totals"), dict) else {}
            quar_impact = _finite_number(mtotals.get("quarantined_metric_value"))
            if out_flags > 0 or quar_rows > 0:
                rec_row: dict[str, Any] = {
                    "quarantined_excluded_rows": int(quar_rows),
                    "retained_iqr_outlier_flag_events": int(out_flags),
                    "outlier_rows_excluded": 0,
                }
                if quar_impact is not None:
                    rec_row["quarantined_metric_impact"] = round(quar_impact, 2)
                return {
                    "status": "ok",
                    "columns": list(rec_row.keys()),
                    "rows": [rec_row],
                    "truncated": False,
                    "plan": {
                        "intent": "outlier_quarantine_reconciliation",
                        "title": "Quarantined Exclusions vs Retained Statistical Outlier Flags",
                        "unit_hint": "currency" if quar_impact is not None else "",
                        "primary_metric_column": "quarantined_excluded_rows",
                    },
                }

        wants_hypothesis = bool(
            (q_words & {"hypothesis", "anova", "kruskal", "chi", "ttest", "significant", "significance"})
            or (
                (q_words & {"categorical", "segment", "segments", "dimension", "dimensions"})
                and (q_words & {"impact", "effect", "driver", "drivers", "feature", "features", "predictor", "predictors"})
            )
        )
        if wants_hypothesis:
            ht_rows: list[dict[str, Any]] = []
            ht = summary_doc.get("hypothesis_tests")
            ht_items = ht.get("tests") if isinstance(ht, dict) else (ht if isinstance(ht, list) else [])
            if not ht_items and (run_dir / "hypothesis_tests.csv").is_file():
                try:
                    with (run_dir / "hypothesis_tests.csv").open("r", encoding="utf-8-sig", newline="") as hf:
                        ht_items = list(csv.DictReader(hf))
                except Exception:
                    ht_items = []
            for item in (ht_items or []):
                if not isinstance(item, dict):
                    continue
                dim_val = str(item.get("dimension") or item.get("driver") or "").strip()
                if not dim_val:
                    continue
                p_adj = _finite_number(item.get("p_value_adjusted", item.get("p_value")))
                eff_val = _finite_number(item.get("effect_size"))
                sig_raw = item.get("significant")
                sig_bool = sig_raw if isinstance(sig_raw, bool) else str(sig_raw or "").strip().casefold() in {"true", "1", "yes"}
                ht_rows.append({
                    "dimension": dim_val,
                    "test": str(item.get("test") or ""),
                    "p_value_adjusted": round(p_adj if p_adj is not None else 1.0, 6),
                    "effect_size": round(eff_val, 4) if eff_val is not None else None,
                    "significant": sig_bool,
                })
            ht_rows.sort(key=lambda r: (0 if r["significant"] else 1, -(r["effect_size"] or 0.0), r["p_value_adjusted"]))
            if ht_rows:
                return {
                    "status": "ok",
                    "columns": ["dimension", "test", "p_value_adjusted", "effect_size", "significant"],
                    "rows": ht_rows[:10],
                    "truncated": False,
                    "plan": {
                        "intent": "hypothesis_summary",
                        "title": "Categorical Statistical Hypothesis Tests (FDR-Adjusted)",
                        "primary_metric_column": "effect_size",
                    },
                }

        if q_words & {"driver", "drivers", "importance", "predictor", "predictors", "feature", "features"}:
            drv = summary_doc.get("target_drivers") if isinstance(summary_doc.get("target_drivers"), dict) and (summary_doc.get("target_drivers") or {}).get("available") else summary_doc.get("feature_importance")
            val_m = (drv.get("validation") or {}) if isinstance(drv, dict) else {}
            low_sig = (
                not isinstance(drv, dict)
                or bool(drv.get("suppressed"))
                or str(drv.get("model_quality_tag") or "").lower() == "low_explanatory_power"
                or (val_m.get("r2") is not None and float(val_m["r2"]) < 0.15)
                or (val_m.get("roc_auc") is not None and float(val_m["roc_auc"]) < 0.60)
            )
            if not low_sig and drv.get("available") and isinstance(drv.get("features"), list) and drv["features"]:
                drv_rows = [
                    {
                        "feature": str(ft.get("feature") or ""),
                        "importance": round(float(ft.get("importance") or 0), 4),
                        "method": str(ft.get("method") or ""),
                    }
                    for ft in drv["features"][:10]
                    if isinstance(ft, dict)
                ]
                if drv_rows:
                    return {
                        "status": "ok",
                        "columns": ["feature", "importance", "method"],
                        "rows": drv_rows,
                        "truncated": False,
                        "plan": {
                            "intent": "feature_importance_summary",
                            "title": f"Predictive Drivers ({drv.get('metric', 'Target')})",
                            "primary_metric_column": "importance",
                        },
                    }
        if q_words & {"hypothesis", "anova", "kruskal", "chi", "ttest", "significant", "significance"}:
            # Already attempted above with CSV fallback; retain block only if missed
            pass
        if q_words & {"correlation", "correlations", "correlate", "correlated", "pearson", "spearman"}:
            eda_doc = _read_json(run_dir / "eda.json", {})
            corr_doc = summary_doc.get("correlations")
            if not (isinstance(corr_doc, dict) and corr_doc.get("pairs")):
                corr_doc = eda_doc.get("correlations") if isinstance(eda_doc, dict) else {}
            pairs = corr_doc.get("pairs") if isinstance(corr_doc, dict) else []
            if isinstance(pairs, list) and pairs:
                non_derived = [p for p in pairs if isinstance(p, dict) and not p.get("possibly_derived")]
                selected_pairs = non_derived or [p for p in pairs if isinstance(p, dict)]
                corr_rows = []
                for p in selected_pairs[:10]:
                    pear = _finite_number(p.get("pearson", p.get("pearson_r")))
                    if pear is None:
                        continue
                    corr_rows.append({
                        "column_x": str(p.get("x") or ""),
                        "column_y": str(p.get("y") or ""),
                        "pearson_r": round(pear, 4),
                        "spearman_r": round(float(p["spearman"]), 4) if _finite_number(p.get("spearman")) is not None else None,
                        "p_value": round(float(p["p_value"]), 6) if _finite_number(p.get("p_value")) is not None else None,
                        "strength": str(p.get("strength") or ""),
                    })
                if corr_rows:
                    return {
                        "status": "ok",
                        "columns": list(corr_rows[0].keys()),
                        "rows": corr_rows,
                        "truncated": False,
                        "plan": {
                            "intent": "correlation_summary",
                            "title": "Precomputed Numeric Correlations",
                            "primary_metric_column": "pearson_r",
                        },
                    }
    return None


def _ask_live_query(
    question: str,
    run_id: str,
    dataset_path: Path | dict[str, Path],
    compact_context: dict[str, Any],
    evidence: dict[str, Any],
    settings: Settings,
    metrics_registry: dict[str, Any] | None = None,
    *,
    allow_row_count_query: bool = False,
    routing_deadline: float | None = None,
) -> dict[str, Any] | None:
    """Generate, validate, and run an active-run SQL query, falling back deterministically on 429/error."""
    from agent.chat_context import (
        ASK_AI_DETERMINISTIC_QUERY_TIMEOUT_SECONDS,
        build_pipeline_audit_evidence,
        plan_deterministic_analytical_sql,
    )

    active_path = dataset_path.get("active_dataset") if isinstance(dataset_path, dict) else dataset_path
    run_dir: Path | None = None
    if active_path is not None:
        run_dir = Path(active_path).resolve().parent
        persisted_registry = _read_json(run_dir / "metrics_registry.json", {})
        if isinstance(persisted_registry, dict):
            metrics_registry = {**persisted_registry, **(metrics_registry or {})}
        existing_labels = {
            str(item.get("label") or "")
            for item in evidence.get("evidence", [])
            if isinstance(item, dict)
        }
        for item in build_pipeline_audit_evidence(run_dir):
            label = str(item.get("label") or "")
            if not label or label in existing_labels:
                continue
            evidence.setdefault("evidence", []).append({
                "id": f"E{len(evidence.get('evidence', [])) + 1}",
                "label": label,
                "facts": item.get("facts", {}),
            })
            existing_labels.add(label)

    visible_columns = _ask_schema_columns(compact_context)
    query_schema = compact_context.get("query_schema", {})
    categorical_samples = query_schema.get("categorical_samples", {}) if isinstance(query_schema, dict) else {}
    known_values = _ask_known_categorical_values(run_dir, categorical_samples)
    compact_context = {
        **compact_context,
        "metrics_registry": metrics_registry or {},
        "known_values": sorted(known_values),
    }
    requires_sql = _ask_requires_dynamic_sql(question, visible_columns, categorical_samples, evidence)
    llm_sql_configured = _ask_llm_sql_configured(settings)
    planned = plan_deterministic_analytical_sql(
        question,
        visible_columns,
        compact_context=compact_context,
        categorical_samples=categorical_samples,
        evidence=evidence,
    )
    if not requires_sql and llm_sql_configured and planned:
        requires_sql = True
    if planned and planned.get("intent") == "row_count" and not allow_row_count_query:
        planned = None
    if planned and planned.get("intent") == "schema_refusal":
        return {"status": "schema_refusal", "message": planned.get("refusal", "The active dataset does not support this request.")}
    if re.match(r"^\s*(?:DROP|DELETE|TRUNCATE|ALTER|INSERT|UPDATE|CREATE|ATTACH|COPY)\b", str(question or ""), re.I):
        return {
            "status": "failed",
            "error": "read_only_sql_blocked",
            "refusal": "Read-only guard: data-modification and DDL statements (DROP, DELETE, ALTER, INSERT, UPDATE, ATTACH, COPY) are blocked.",
        }
    if planned and planned.get("intent") == "forecast_summary":
        fc = planned.get("forecast") if isinstance(planned.get("forecast"), dict) else {}
        pts = [pt for pt in (fc.get("forecast") or []) if isinstance(pt, dict)]
        if pts:
            fc_rows = [
                {
                    "period": str(pt.get("period") or ""),
                    "forecast": round(float(pt.get("value") or 0), 2),
                    "ci_lower_95": round(float(pt.get("ci_lower") or 0), 2),
                    "ci_upper_95": round(float(pt.get("ci_upper") or 0), 2),
                    "method": str(pt.get("method") or fc.get("method") or "Time-series"),
                }
                for pt in pts
            ]
            return {
                "status": "ok",
                "sql": "-- Deterministic forecast computed from complete historical periods",
                "plan": planned,
                "columns": ["period", "forecast", "ci_lower_95", "ci_upper_95", "method"],
                "rows": fc_rows,
                "truncated": False,
                "canonical_metrics": {},
                "rate_limited": False,
            }
    if planned and planned.get("intent") in {
        "hypothesis_summary",
        "feature_importance_summary",
        "correlation_summary",
        "outlier_quarantine_reconciliation",
    }:
        if isinstance(planned.get("rows"), list) and planned["rows"]:
            return {
                "status": "ok",
                "sql": "-- Precomputed statistical artifact",
                "plan": planned,
                "columns": list(planned.get("columns") or planned["rows"][0].keys()),
                "rows": planned["rows"],
                "truncated": False,
                "canonical_metrics": {},
                "rate_limited": False,
            }
        table_schemas = query_schema.get("tables", []) if isinstance(query_schema, dict) else []
        artifact_res = _persisted_artifact_query_result(
            question, run_dir, columns=visible_columns, table_schemas=table_schemas,
        )
        if artifact_res is not None:
            artifact_res.setdefault("canonical_metrics", {})
            artifact_res["rate_limited"] = False
            return artifact_res
    is_statistical_query = bool(re.search(
        r"\b(?:statistically\s+significant|significance|hypothesis|anova|kruskal|chi[-\s]?square|"
        r"t[-\s]?test|p[-\s]?value|feature\s+importance|predictors?|drivers?|correlat(?:e|ed|es|ion|ions)|pearson|spearman)\b",
        question,
        re.I,
    ))
    canonical_planned_intents = {
        "recent_complete_period_comparison",
        "complete_period_ranking",
        "payment_method_breakdown",
        "category_breakdown",
        "delivery_review_comparison",
        "delivery_sla_summary",
    }
    if is_statistical_query and not (planned and planned.get("intent") in canonical_planned_intents):
        table_schemas = query_schema.get("tables", []) if isinstance(query_schema, dict) else []
        artifact_res = _persisted_artifact_query_result(
            question, run_dir, columns=visible_columns, table_schemas=table_schemas,
        )
        if artifact_res is not None:
            artifact_res.setdefault("canonical_metrics", {})
            artifact_res["rate_limited"] = False
            return artifact_res
    if planned and planned.get("intent") == "statistical_unavailable":
        return {
            "status": "unavailable",
            "intent": "statistical_unavailable",
            "message": str(
                planned.get("message")
                or "No precomputed statistical significance, driver, or correlation artifact was found, and a safe DuckDB query could not be generated for this question."
            ),
        }
    table_schemas_for_artifacts = query_schema.get("tables", []) if isinstance(query_schema, dict) else []
    has_canonical_payment_artifact = bool(run_dir and (run_dir / "payment_method_breakdown.csv").is_file())
    has_canonical_category_artifact = bool(
        run_dir
        and (
            (run_dir / "category_breakdown.csv").is_file()
            or (
                (run_dir / "olist_analysis.json").is_file()
                and any((run_dir / name).is_file() for name in ("category_revenue.csv", "category_performance.csv"))
            )
        )
    )
    if (
        run_dir is not None
        and (not llm_sql_configured or has_canonical_payment_artifact or has_canonical_category_artifact)
    ):
        artifact_override = _persisted_artifact_query_result(
            question, run_dir, columns=visible_columns, table_schemas=table_schemas_for_artifacts,
        )
        if artifact_override is not None and artifact_override.get("plan", {}).get("intent") in {
            "payment_method_breakdown",
            "category_breakdown",
        }:
            intent_name = artifact_override["plan"]["intent"]
            if (
                not llm_sql_configured
                or (intent_name == "payment_method_breakdown" and has_canonical_payment_artifact)
                or (intent_name == "category_breakdown" and has_canonical_category_artifact)
            ):
                artifact_override.setdefault("canonical_metrics", {})
                artifact_override["rate_limited"] = False
                return artifact_override
    is_complex_query = bool(_ASK_COMPLEX_QUERY_INTENT.search(question))
    if is_complex_query and not llm_sql_configured and not (planned and planned.get("sql")):
        return {"status": "unavailable"}
    force_deterministic_plan = bool(
        planned
        and planned.get("sql")
        and (
            planned.get("intent") in {
                "row_lookup", "row_count", "payment_method_breakdown", "delivery_review_comparison",
                "delivery_sla_summary", "recent_complete_period_comparison",
            }
            or bool(planned.get("multitable_category"))
            or (
                planned.get("intent") == "kpi_summary"
                and not is_complex_query
                and (
                    bool(planned.get("multitable_kpi"))
                    or bool(re.search(r"\b(?:19|20)\d{2}\b", question))
                    or (
                        bool((metrics_registry or {}).get("canonical_revenue"))
                        and not re.search(
                            r"\b(?:by|per|group|top|bottom|compare|vs|split|filter|where|fee|discount|senior|month|week|day|year|quarter|state|category|segment|product|payment)\b",
                            question,
                            re.I,
                        )
                    )
                )
            )
            or (
                planned.get("intent") == "top_n"
                and not is_complex_query
                and str(planned.get("dimension") or "").casefold() == "customer_state"
            )
        )
    )
    if planned and planned.get("sql") and not requires_sql:
        requires_sql = True
    if not requires_sql and not (llm_sql_configured and planned):
        table_schemas = query_schema.get("tables", []) if isinstance(query_schema, dict) else []
        artifact_res = _persisted_artifact_query_result(
            question, run_dir, columns=visible_columns, table_schemas=table_schemas,
        )
        if artifact_res is not None:
            artifact_res.setdefault("canonical_metrics", {})
            artifact_res["rate_limited"] = False
            return artifact_res
        return None

    canonical_metrics: dict[str, Any] = {}
    query_context: dict[str, Any] | None = None
    rate_limited = False
    sql: str | None = None
    active_plan: dict[str, Any] | None = planned
    generated: dict[str, Any] | None = None
    variation_sql = build_variation_summary_sql(question, visible_columns)

    raw_requested = bool(re.search(
        r"\b(?:raw|unfiltered|all\s+rows|all\s+records|all\s+orders|canceled|cancelled|unavailable|excluded|quarantined|order_status|row_count)\b",
        question,
        re.I,
    ))
    active_dataset_where: str | None = None
    canonical_orders_reg = (metrics_registry or {}).get("canonical_orders")
    if not raw_requested and isinstance(canonical_orders_reg, dict):
        elig_col = str(canonical_orders_reg.get("eligibility_column") or "").strip()
        excl = [str(s).strip().lower() for s in (canonical_orders_reg.get("excluded_statuses") or []) if str(s).strip()]
        primary_col_map = {
            str(c.get("name") or "").casefold(): str(c.get("name") or "")
            for c in visible_columns
            if isinstance(c, dict) and c.get("name") and (not c.get("table") or c.get("table") == "active_dataset")
        }
        actual_elig_col = primary_col_map.get(elig_col.casefold()) if elig_col else None
        if actual_elig_col and excl:
            quoted_excl = ", ".join("'" + s.replace("'", "''") + "'" for s in excl)
            active_dataset_where = f"LOWER(COALESCE(CAST({_sql_ident(actual_elig_col)} AS VARCHAR), '')) NOT IN ({quoted_excl})"

    def _local_schema_summary_result(intercepted_stmt: str) -> dict[str, Any]:
        from agent.chat_context import _column_unit_class

        table_schemas = query_schema.get("tables", []) if isinstance(query_schema, dict) else []
        schema_rows: list[dict[str, Any]] = []
        for tbl in table_schemas:
            if not isinstance(tbl, dict):
                continue
            tname = str(tbl.get("name") or "active_dataset")
            for col in tbl.get("columns", []):
                if isinstance(col, dict) and col.get("name"):
                    schema_rows.append({
                        "table_name": tname,
                        "column_name": str(col["name"]),
                        "data_type": str(col.get("type") or "UNKNOWN"),
                        "unit_class": _column_unit_class(str(col["name"]), str(col.get("type") or "")),
                    })
        if not schema_rows:
            for col in visible_columns:
                if isinstance(col, dict) and col.get("name"):
                    schema_rows.append({
                        "table_name": str(col.get("table") or "active_dataset"),
                        "column_name": str(col["name"]),
                        "data_type": str(col.get("type") or "UNKNOWN"),
                        "unit_class": _column_unit_class(str(col["name"]), str(col.get("type") or "")),
                    })
        return {
            "status": "ok",
            "sql": f"-- Locally intercepted schema introspection ({intercepted_stmt[:120]})",
            "plan": {
                "intent": "schema_lookup",
                "title": "Registered DuckDB Table & Column Catalog",
                "unit_hints": {"table_name": "text", "column_name": "text", "data_type": "text", "unit_class": "text"},
            },
            "columns": ["table_name", "column_name", "data_type", "unit_class"],
            "rows": schema_rows[:80],
            "truncated": len(schema_rows) > 80,
            "canonical_metrics": canonical_metrics,
            "rate_limited": rate_limited,
        }

    def _run_validated(raw_sql: str, *, timeout_seconds: float = ASK_AI_DETERMINISTIC_QUERY_TIMEOUT_SECONDS) -> dict[str, Any]:
        from agent.llm_router import sanitize_sql_text

        cleaned_sql, is_introspect = sanitize_sql_text(str(raw_sql))
        if is_introspect and cleaned_sql:
            return _local_schema_summary_result(cleaned_sql)
        table_schemas = query_schema.get("tables", []) if isinstance(query_schema, dict) else []
        catalog_tables = set(dataset_path.keys()) if isinstance(dataset_path, dict) else {"active_dataset"}
        schema_tables = {str(item["name"]) for item in table_schemas if isinstance(item, dict) and item.get("name")}
        allowed_tables = sorted(catalog_tables | schema_tables) or ["active_dataset"]
        validated = validate_read_only_analytical_sql(
            cleaned_sql or str(raw_sql),
            allowed_tables=allowed_tables or {"active_dataset"},
        )
        primary_columns = [column for column in visible_columns if not column.get("table") or column.get("table") == "active_dataset"]
        return execute_read_only_analytical_query(
            dataset_path,
            validated,
            timeout_seconds=timeout_seconds,
            columns=primary_columns,
            table_schemas=table_schemas,
            active_dataset_where=active_dataset_where,
        )

    def _retain_result_primary(result: dict[str, Any], plan: dict[str, Any] | None) -> None:
        if not isinstance(plan, dict):
            return
        primary = plan.get("primary_metric_column")
        if primary and primary not in (result.get("columns") or []):
            plan.pop("primary_metric_column", None)

    deterministic_candidates: list[tuple[str, dict[str, Any] | None]] = []
    must_run_canonical_deterministic = bool(
        planned
        and planned.get("sql")
        and (
            planned.get("intent") == "recent_complete_period_comparison"
            or (
                planned.get("intent") == "kpi_summary"
                and not is_complex_query
                and bool((metrics_registry or {}).get("canonical_revenue"))
                and bool(re.search(r"\b(?:eligible\s+revenue|total\s+eligible|net\s+merchandise\s+revenue)\b", question, re.I))
                and not re.search(
                    r"\b(?:by|per|group|top|bottom|compare|vs|split|filter|where|fee|discount|senior|month|week|day|year|quarter|state|category|segment|product|payment)\b",
                    question,
                    re.I,
                )
            )
        )
    )
    if not llm_sql_configured or must_run_canonical_deterministic:
        if (force_deterministic_plan or must_run_canonical_deterministic) and planned:
            deterministic_candidates.append((str(planned["sql"]), planned))
        if variation_sql and not must_run_canonical_deterministic:
            deterministic_candidates.append((variation_sql, None))
        if planned and planned.get("sql"):
            deterministic_candidates.append((str(planned["sql"]), planned))
    deterministic_deadline = time.monotonic() + ASK_AI_DETERMINISTIC_QUERY_TIMEOUT_SECONDS
    attempted_sql: set[str] = set()
    for deterministic_sql, deterministic_plan in deterministic_candidates:
        if deterministic_sql in attempted_sql:
            continue
        attempted_sql.add(deterministic_sql)
        remaining_seconds = deterministic_deadline - time.monotonic()
        if remaining_seconds <= 0:
            break
        try:
            result = _run_validated(deterministic_sql, timeout_seconds=remaining_seconds)
            _retain_result_primary(result, deterministic_plan)
            return {
                "status": "ok",
                "plan": deterministic_plan,
                "canonical_metrics": canonical_metrics,
                "rate_limited": rate_limited,
                **result,
            }
        except TimeoutError:
            logger.info("Deterministic Ask AI SQL exceeded its local budget for run %s", run_id)
            break
        except Exception as deterministic_error:
            logger.debug(
                "Deterministic Ask AI SQL was not executable for run %s (%s): %s",
                run_id,
                type(deterministic_error).__name__,
                str(deterministic_error)[:300],
            )

    def _fallback_planned_or_artifact() -> dict[str, Any] | None:
        if planned and planned.get("sql") and str(planned["sql"]) not in attempted_sql:
            attempted_sql.add(str(planned["sql"]))
            try:
                res = _run_validated(str(planned["sql"]))
                _retain_result_primary(res, planned)
                return {
                    "status": "ok",
                    "plan": planned,
                    "canonical_metrics": canonical_metrics,
                    "rate_limited": rate_limited,
                    **res,
                }
            except Exception as planned_exc:
                logger.debug("Fallback planned SQL failed for run %s: %s", run_id, str(planned_exc)[:300])
        if not is_complex_query:
            table_schemas = query_schema.get("tables", []) if isinstance(query_schema, dict) else []
            artifact_res = _persisted_artifact_query_result(
                question, run_dir, columns=visible_columns, table_schemas=table_schemas,
            )
            if artifact_res is not None:
                artifact_res.setdefault("canonical_metrics", canonical_metrics)
                artifact_res["rate_limited"] = rate_limited
                return artifact_res
        return None

    def _call_generate_readonly_sql(**call_kwargs: Any) -> dict[str, Any]:
        sig_params = inspect.signature(generate_readonly_sql).parameters
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())
        filtered_kwargs = {
            k: v
            for k, v in call_kwargs.items()
            if accepts_kwargs or k in sig_params
        }
        try:
            return _run_coro_sync(generate_readonly_sql(question, query_context or {}, settings, **filtered_kwargs))
        except TypeError as exc:
            if "unexpected keyword argument" not in str(exc):
                raise
            stripped = {
                k: v for k, v in filtered_kwargs.items()
                if k not in {"ask_ai", "routing_deadline", "preferred_provider", "excluded_providers"}
            }
            return _run_coro_sync(generate_readonly_sql(question, query_context or {}, settings, **stripped))

    def _apply_generated_plan_metadata(payload: dict[str, Any], base_plan: dict[str, Any] | None) -> dict[str, Any]:
        merged = dict(base_plan or {})
        if payload.get("unit_hints"):
            merged["unit_hints"] = payload["unit_hints"]
        if payload.get("source_columns"):
            merged["source_columns"] = payload["source_columns"]
        if payload.get("summary"):
            merged["answer_summary"] = payload["summary"]
        if payload.get("primary_metric_column"):
            merged["primary_metric_column"] = payload["primary_metric_column"]
        return merged

    try:
        if not requires_sql:
            return None
        if not llm_sql_configured:
            fallback_res = _fallback_planned_or_artifact()
            if fallback_res is not None:
                return fallback_res
            return {"status": "unavailable"}
        needs_canonical_metrics = bool(re.search(
            r"\b(?:how\s+many|number\s+of|counts?|eligible|unique\s+customers?|repeat\s+customers?|raw\s+orders?|"
            r"full\s+population|all\s+orders?|total\s+(?:orders?|revenue|sales|gmv))\b",
            question,
            re.I,
        ))
        canonical_metrics = (
            _ask_full_population_metrics(dataset_path, query_schema, metrics_registry)
            if needs_canonical_metrics else {}
        )
        query_context = _ask_query_context(
            run_id, question, compact_context, evidence, canonical_metrics, metrics_registry,
        )
        from agent.llm_router import (
            MAX_ASK_AI_SQL_ROUTING_SECONDS,
            OLLAMA_LOCAL_SQL_TIMEOUT_SECONDS,
            _ask_ai_routing_budget_seconds,
            _ollama_explicitly_suppressed,
            configured_provider_credentials,
        )

        sql_default_budget = (
            OLLAMA_LOCAL_SQL_TIMEOUT_SECONDS
            if (not configured_provider_credentials(settings) and not _ollama_explicitly_suppressed(settings))
            else MAX_ASK_AI_SQL_ROUTING_SECONDS
        )
        routing_deadline = routing_deadline or (
            time.monotonic() + _ask_ai_routing_budget_seconds(settings, sql_default_budget)
        )
        sql_sig_params = inspect.signature(generate_readonly_sql).parameters
        supports_sql_escalation = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sql_sig_params.values()
        ) or "excluded_providers" in sql_sig_params
        exhausted_sql_providers: set[str] = set()

        while time.monotonic() < routing_deadline:
            try:
                generated = _call_generate_readonly_sql(
                    ask_ai=True,
                    routing_deadline=routing_deadline,
                    **(
                        {"excluded_providers": set(exhausted_sql_providers)}
                        if supports_sql_escalation and exhausted_sql_providers else {}
                    ),
                )
            except ChatProviderError as exc:
                rate_limited = rate_limited or ("429" in str(exc) or "rate" in str(exc).casefold())
                logger.warning("Configured LLM SQL generation was unavailable for run %s: %s", run_id, " ".join(str(exc).split())[:500])
                break
            if not isinstance(generated, dict):
                generated = {}
            sql = generated.get("sql")
            used_provider = str(generated.get("provider") or "").strip().casefold()
            diag = generated.get("routing_diagnostics") if isinstance(generated.get("routing_diagnostics"), dict) else {}
            for tried in diag.get("attempted_providers", []):
                if tried and str(tried).casefold() != used_provider:
                    exhausted_sql_providers.add(str(tried).casefold())
            active_plan = _apply_generated_plan_metadata(generated, planned)
            intercepted_stmt = generated.get("intercepted_schema_query")
            if intercepted_stmt and not sql:
                res_schema = _local_schema_summary_result(str(intercepted_stmt))
                res_schema["plan"] = _apply_generated_plan_metadata(generated, res_schema.get("plan"))
                return res_schema
            if not sql:
                if (
                    supports_sql_escalation
                    and used_provider
                    and used_provider not in {"unconfigured", "mocked"}
                    and used_provider not in exhausted_sql_providers
                    and time.monotonic() < routing_deadline
                ):
                    exhausted_sql_providers.add(used_provider)
                    continue
                break
            try:
                result = _run_validated(sql)
                _retain_result_primary(result, active_plan)
                return {
                    "status": "ok",
                    "plan": active_plan,
                    "canonical_metrics": canonical_metrics,
                    "rate_limited": rate_limited,
                    **result,
                }
            except Exception as first_error:
                if isinstance(first_error, TimeoutError):
                    return {"status": "resource_limited", "message": str(first_error), "rate_limited": rate_limited}
                last_sql = str(sql)
                last_error: Exception = first_error
                for repair_step in range(2):
                    repairable = _ask_repairable_duckdb_error(last_error) or isinstance(last_error, ValueError)
                    if not (repairable and time.monotonic() < routing_deadline):
                        break
                    try:
                        if query_context is None:
                            canonical_metrics = _ask_full_population_metrics(
                                dataset_path,
                                query_schema,
                                metrics_registry,
                            )
                            query_context = _ask_query_context(
                                run_id, question, compact_context, evidence, canonical_metrics, metrics_registry,
                            )
                        available_col_hint = ", ".join(
                            f"{c.get('table', 'active_dataset')}.{c.get('name')}"
                            for c in visible_columns[:80]
                            if isinstance(c, dict) and c.get("name")
                        )
                        detailed_repair_error = (
                            f"Repair step {repair_step + 1}/2 DuckDB {type(last_error).__name__}: {last_error} | "
                            "CRITICAL: Always alias every table in FROM/JOIN and qualify EVERY column with its explicit table alias "
                            "(e.g. o.order_id, i.price) to avoid Ambiguous reference errors. | "
                            f"Available registered columns: [{available_col_hint}]"
                        )
                        repaired = _call_generate_readonly_sql(
                            repair_error=detailed_repair_error,
                            previous_sql=last_sql,
                            ask_ai=True,
                            routing_deadline=routing_deadline,
                            **(
                                {"preferred_provider": used_provider}
                                if used_provider and used_provider not in {"unconfigured", "mocked"} else {}
                            ),
                        )
                        repaired_sql = repaired.get("sql") if isinstance(repaired, dict) else None
                        if not repaired_sql:
                            break
                        active_plan = _apply_generated_plan_metadata(repaired, active_plan)
                        last_sql = str(repaired_sql)
                        result = _run_validated(last_sql)
                        _retain_result_primary(result, active_plan)
                        return {
                            "status": "ok",
                            "plan": active_plan,
                            "canonical_metrics": canonical_metrics,
                            "rate_limited": rate_limited,
                            **result,
                        }
                    except ChatProviderError as exc:
                        rate_limited = rate_limited or ("429" in str(exc) or "rate" in str(exc).casefold())
                        break
                    except Exception as step_error:
                        if isinstance(step_error, TimeoutError):
                            return {"status": "resource_limited", "message": str(step_error), "rate_limited": rate_limited}
                        last_error = step_error
                        logger.warning(
                            "DuckDB SQL repair step %d failed for run %s (%s): %s",
                            repair_step + 1,
                            run_id,
                            used_provider or "provider",
                            " ".join(str(step_error).split())[:500],
                        )
                else:
                    logger.warning("DuckDB SQL query failed for run %s (%s): %s", run_id, used_provider or "provider", " ".join(str(last_error).split())[:500])

                if (
                    supports_sql_escalation
                    and used_provider
                    and used_provider not in {"unconfigured", "mocked"}
                    and used_provider not in exhausted_sql_providers
                    and time.monotonic() < routing_deadline
                ):
                    exhausted_sql_providers.add(used_provider)
                    logger.warning(
                        "SQL generation/validation failed on %s for run %s; escalating to next configured LLM provider.",
                        used_provider,
                        run_id,
                    )
                    continue
                break
    except ChatProviderError as exc:
        rate_limited = "429" in str(exc) or "rate" in str(exc).casefold()
        logger.warning("Configured LLM SQL generation was unavailable for run %s: %s", run_id, " ".join(str(exc).split())[:500])

    fallback_res = _fallback_planned_or_artifact()
    if fallback_res is not None:
        return fallback_res
    if is_statistical_query:
        return {
            "status": "unavailable",
            "intent": "statistical_unavailable",
            "rate_limited": rate_limited,
            "message": "No precomputed statistical significance, driver, or correlation artifact was found, and a safe DuckDB query could not be generated for this question.",
        }
    return {"status": "failed", "rate_limited": rate_limited}


def _safe_relative_path(raw_name: str) -> PurePosixPath:

    normalized = raw_name.replace("\\", "/")

    parts = normalized.split("/")

    if (

        not normalized

        or normalized.startswith("/")

        or any(part in {"", ".", ".."} for part in parts)

        or any(":" in part for part in parts)

    ):

        raise HTTPException(status_code=400, detail="An uploaded file has an unsafe path.")

    return PurePosixPath(*parts)


def _upload_limits() -> tuple[int, int]:
    """Return per-file and total byte caps for the active container size."""
    if is_constrained_container():
        return CONSTRAINED_MAX_UPLOAD_BYTES, CONSTRAINED_MAX_UPLOAD_BYTES
    return MAX_FILE_BYTES, MAX_TOTAL_UPLOAD_BYTES


def _constrained_upload_detail(reason: str) -> str:
    return (
        f"{reason} This container is limited to 25 MiB and 100,000 data rows because it has "
        "600 MiB RAM or less. Split the dataset or deploy on a larger-memory container."
    )


def _upload_size_detail(name: str, *, total: bool = False, uncompressed: bool = False) -> str:
    if is_constrained_container():
        label = "The total uncompressed dataset" if uncompressed else "The total selected upload" if total else name
        return _constrained_upload_detail(f"{label} exceeds the 25 MiB constrained-container limit.")
    if uncompressed:
        return "The total uncompressed dataset size exceeds the 1 GB per-run limit."
    if total:
        return "The total selected size exceeds the 1 GB per-run limit."
    return f"{name} exceeds the 200 MB per-file limit."


def _count_csv_rows(path: Path, row_limit: int) -> int:
    """Count logical records, including quoted multiline fields, without loading the file."""
    with path.open("rb") as handle:
        sample = handle.read(64 * 1024)
    delimiter = "\t" if path.suffix.casefold() == ".tsv" else ","
    try:
        dialect = csv.Sniffer().sniff(sample.decode("utf-8-sig", errors="replace"), delimiters=",\t;|")
        delimiter = dialect.delimiter
    except csv.Error:
        pass

    def count(encoding: str) -> int:
        total = 0
        with path.open("r", encoding=encoding, newline="") as handle:
            for row in csv.reader(handle, delimiter=delimiter):
                if not row or not any(str(cell).strip() for cell in row):
                    continue
                total += 1
                if total > row_limit + 1:
                    return row_limit + 1
        return max(0, total - 1)  # Uploaded tabular files use their first record as a header.

    try:
        return count("utf-8-sig")
    except UnicodeDecodeError:
        return count("latin1")


def _count_dataset_rows(path: Path, row_limit: int) -> int:
    """Count records in formats that can be checked within the constrained memory budget."""
    suffix = path.suffix.casefold()
    if suffix in {".csv", ".tsv", ".txt"}:
        return _count_csv_rows(path, row_limit)
    if suffix == ".jsonl":
        with path.open("rb") as handle:
            return sum(1 for line in handle if line.strip())
    if suffix in {".xlsx", ".xlsm"}:
        from openpyxl import load_workbook

        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            total = 0
            for sheet in workbook.worksheets:
                sheet_rows = 0
                for row in sheet.iter_rows(values_only=True):
                    if any(value is not None and str(value).strip() for value in row):
                        sheet_rows += 1
                        if total + sheet_rows > row_limit + len(workbook.worksheets):
                            return row_limit + 1
                total += max(0, sheet_rows - 1)  # Each worksheet has its own header row.
                if total > row_limit:
                    return total
            return total
        finally:
            workbook.close()
    if suffix in {".sqlite", ".db"}:
        import sqlite3
        from urllib.parse import quote

        uri_path = quote(path.resolve().as_posix(), safe="/:\\")
        connection = sqlite3.connect(f"file:{uri_path}?mode=ro", uri=True)
        try:
            tables = connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            total = 0
            for (table_name,) in tables:
                escaped_name = str(table_name).replace('"', '""')
                total += int(connection.execute(f'SELECT COUNT(*) FROM "{escaped_name}"').fetchone()[0])
                if total > row_limit:
                    return total
            return total
        finally:
            connection.close()

    readers = {".parquet": "read_parquet", ".json": "read_json_auto", ".orc": "read_orc"}
    reader = readers.get(suffix)
    if reader:
        import duckdb

        connection = duckdb.connect(database=":memory:", config=duckdb_connection_config())
        try:
            escaped_path = str(path.resolve()).replace("'", "''")
            return int(connection.execute(f"SELECT COUNT(*) FROM {reader}('{escaped_path}')").fetchone()[0])
        finally:
            connection.close()
    raise HTTPException(
        status_code=413,
        detail=_constrained_upload_detail(
            f"The row count for {path.name} cannot be safely verified in this container."
            " Convert it to CSV, Parquet, JSON, SQLite, or XLSX and retry."
        ),
    )


def _preflight_csv_uploads(input_dir: Path) -> None:
    """Reject malformed text tables before accepting an asynchronous run."""
    from agent.format_ingest import preflight_csv

    text_extensions = {".csv", ".tsv", ".txt"}
    with tempfile.TemporaryDirectory(prefix="datapilot-upload-preflight-") as staging:
        for path in sorted(input_dir.rglob("*"), key=lambda item: item.as_posix().casefold()):
            if path.is_symlink() or not path.is_file() or path.suffix.casefold() not in text_extensions:
                continue
            try:
                preflight_csv(path, Path(staging) / path.stem)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc


def _validate_constrained_dataset(input_dir: Path) -> None:
    """Fail before the worker starts if an upload exceeds the constrained row budget."""
    if not is_constrained_container():
        return
    remaining_rows = CONSTRAINED_MAX_DATASET_ROWS
    for path in sorted(input_dir.rglob("*"), key=lambda item: item.as_posix().casefold()):
        if path.is_symlink() or not path.is_file() or path.suffix.casefold() not in ALLOWED_EXTENSIONS:
            continue
        row_count = _count_dataset_rows(path, remaining_rows)
        remaining_rows -= row_count
        if remaining_rows < 0:
            raise HTTPException(
                status_code=413,
                detail=_constrained_upload_detail("The selected dataset exceeds 100,000 data rows."),
            )


def _extract_zip_tree(
    archive_path: Path,
    output_root: Path,
    archive_root: str | PurePosixPath,
    *,
    max_depth: int = 2,
    counters: dict[str, int] | None = None,
    saved_paths: set[str] | None = None,
) -> list[Path]:
    """Safely extract supported files from nested archives within bounded limits."""
    if output_root.is_symlink():
        raise HTTPException(status_code=400, detail="The ZIP extraction directory is unsafe.")
    root = output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    root_name = str(archive_root).replace("\\", "/")
    root_relative = PurePosixPath() if root_name in {"", "."} else _safe_relative_path(root_name)
    limits = counters if counters is not None else {"uncompressed_bytes": 0, "accepted_files": 0}
    limits.setdefault("uncompressed_bytes", 0)
    limits.setdefault("accepted_files", 0)
    seen = saved_paths if saved_paths is not None else set()
    extracted: list[Path] = []

    def is_junk(path: PurePosixPath) -> bool:
        return any(
            part == "__MACOSX" or part.startswith("._") or part in {".DS_Store", "Thumbs.db"}
            for part in path.parts
        )

    def copy_member(archive: zipfile.ZipFile, member: zipfile.ZipInfo, destination: Path, *, nested: bool) -> int:
        max_file_bytes, max_total_bytes = _upload_limits()
        if member.file_size > max_file_bytes:
            raise HTTPException(status_code=413, detail=_upload_size_detail(member.filename))
        destination.parent.mkdir(parents=True, exist_ok=True)
        resolved = destination.resolve()
        if root not in resolved.parents or destination.is_symlink():
            raise HTTPException(status_code=400, detail="A ZIP entry has an unsafe extraction path.")
        written = 0
        with archive.open(member, "r") as source, destination.open("wb") as target:
            while chunk := source.read(1024 * 1024):
                written += len(chunk)
                limits["uncompressed_bytes"] += len(chunk)
                if written > max_file_bytes:
                    raise HTTPException(status_code=413, detail=_upload_size_detail(member.filename))
                if limits["uncompressed_bytes"] > max_total_bytes:
                    raise HTTPException(status_code=413, detail=_upload_size_detail(member.filename, total=True, uncompressed=True))
                target.write(chunk)
        if written != member.file_size:
            raise HTTPException(status_code=400, detail=f"ZIP member {member.filename} has an invalid size record.")
        return written

    def walk(current_archive: Path, relative_root: PurePosixPath, depth: int) -> None:
        try:
            with zipfile.ZipFile(current_archive) as archive:
                for member in archive.infolist():
                    member_path = _safe_relative_path(member.filename)
                    if member.is_dir() or is_junk(member_path):
                        continue
                    if stat.S_ISLNK((member.external_attr >> 16) & 0xFFFF):
                        raise HTTPException(status_code=400, detail="ZIP archives containing symbolic links are not accepted.")
                    target_relative = _safe_relative_path((relative_root / member_path).as_posix())
                    suffix = Path(member_path.name).suffix.casefold()
                    if suffix == ".zip":
                        if depth >= max_depth:
                            raise HTTPException(status_code=413, detail=f"Nested ZIP depth exceeds the maximum of {max_depth}.")
                        with tempfile.NamedTemporaryFile(prefix=".nested-", suffix=".zip", dir=root, delete=False) as nested_file:
                            nested_path = Path(nested_file.name)
                        try:
                            copy_member(archive, member, nested_path, nested=True)
                            walk(nested_path, target_relative.with_suffix(""), depth + 1)
                        finally:
                            nested_path.unlink(missing_ok=True)
                        continue
                    if suffix not in ALLOWED_EXTENSIONS:
                        continue
                    if suffix in {".pkl", ".pickle"} and not _pickle_loading_enabled():
                        raise HTTPException(status_code=400, detail="The ZIP contains a pickle file. Set DATAPILOT_ALLOW_PICKLE=true on the server only for trusted inputs.")
                    key = target_relative.as_posix().casefold()
                    if key in seen:
                        raise HTTPException(status_code=400, detail=f"Duplicate uploaded path: {target_relative.name}")
                    if limits["accepted_files"] >= MAX_UPLOAD_COUNT:
                        raise HTTPException(status_code=413, detail=f"A run may contain at most {MAX_UPLOAD_COUNT} data files, including files inside ZIP archives.")
                    destination = root.joinpath(*target_relative.parts)
                    copy_member(archive, member, destination, nested=False)
                    seen.add(key)
                    limits["accepted_files"] += 1
                    extracted.append(destination)
        except zipfile.BadZipFile as exc:
            raise HTTPException(status_code=400, detail=f"{current_archive.name} is not a valid ZIP archive.") from exc

    walk(Path(archive_path), root_relative, 0)
    return extracted

def _cleanup_staged_uploads() -> None:

    """Remove upload selections abandoned for more than six hours."""

    staged_root = _staged_upload_root()
    if not staged_root.is_dir():

        return

    cutoff = datetime.now().timestamp() - STAGED_UPLOAD_TTL_SECONDS

    for path in staged_root.iterdir():

        try:

            if path.is_dir() and not path.is_symlink() and path.stat().st_mtime < cutoff:

                shutil.rmtree(path, ignore_errors=True)

        except OSError:

            logger.warning("Could not clean expired staged upload %s", path)


def _handle_remove_readonly(func: Any, path: str, _exc_info: Any) -> None:
    """Clear Windows read-only attributes and retry unlink/rmdir."""
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    except OSError:
        pass
    func(path)


def _rmtree_safe(target: Path) -> None:
    """Remove a directory tree safely on Windows even if files are read-only."""
    if sys.version_info >= (3, 12):
        shutil.rmtree(target, ignore_errors=False, onexc=_handle_remove_readonly)
    else:
        shutil.rmtree(target, ignore_errors=False, onerror=_handle_remove_readonly)


def _cleanup_stored_runs() -> int:

    """Keep the newest configured run directories and preserve active exports."""

    raw_limit = os.environ.get("DATAPILOT_MAX_STORED_RUNS", "").strip()

    try:

        maximum = int(raw_limit) if raw_limit else DEFAULT_MAX_STORED_RUNS

    except ValueError:

        logger.warning("Using the default stored-run limit after an invalid DATAPILOT_MAX_STORED_RUNS value.")

        maximum = DEFAULT_MAX_STORED_RUNS

    if maximum < 1:

        logger.warning("Using the default stored-run limit for DATAPILOT_MAX_STORED_RUNS values below 1.")

        maximum = DEFAULT_MAX_STORED_RUNS

    root = _output_root().resolve()

    if not root.is_dir():

        return 0

    with _run_retention_lock:

        candidates: list[tuple[str, int, Path]] = []

        for path in root.rglob("run_*"):

            try:

                if path.is_symlink() or not path.is_dir() or not _RUN_ID_RE.fullmatch(path.name):

                    continue

                resolved = path.resolve()

                if resolved != root and root not in resolved.parents:

                    continue

                candidates.append((resolved.name, resolved.stat().st_mtime_ns, resolved))

            except OSError:

                continue

        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)

        protected_ids: set[str] = set()

        with _jobs_lock:

            for job in _jobs.values():

                phase = str(job.get("phase") or "")

                if job.get("status") == "running" or phase == "core_ready" or job.get("exports_status") in {"pending", "running", "building"}:

                    result = job.get("result") if isinstance(job.get("result"), dict) else {}

                    run_id = result.get("run_id")

                    if isinstance(run_id, str):

                        protected_ids.add(run_id)

        keep_paths = {item[2] for item in candidates[:maximum]}

        keep_paths.update(path for _, _, path in candidates if path.name in protected_ids)

        deleted = 0

        for _, _, path in candidates:

            if path in keep_paths:

                continue

            try:

                _rmtree_safe(path)

                deleted += 1

            except OSError:

                logger.warning("Could not remove expired analysis run %s", path.name)

        return deleted


def _cleanup_orphaned_work_dirs() -> int:
    """Remove stale upload and DuckDB temp entries without touching job/cache state."""
    work_root = (PROJECT_ROOT / "work").resolve()
    upload_root = _upload_root()
    duckdb_temp_root = work_root / "duckdb_tmp"
    cutoff = datetime.now().timestamp() - ORPHANED_WORK_TTL_SECONDS

    with _jobs_lock:
        protected_ids = {
            job_id for job_id, job in _jobs.items()
            if job.get("status") == "running"
            or job.get("phase") == "core_ready"
            or job.get("exports_status") in {"pending", "running", "building"}
        }
    if _active_job_id:
        protected_ids.add(_active_job_id)
    protected_ids.update(_active_job_ids)
    active_job_present = bool(protected_ids)

    removed = 0
    for root in (upload_root, duckdb_temp_root):
        try:
            if root.is_symlink() or not root.is_dir():
                continue
            resolved_root = root.resolve()
            if resolved_root != work_root and work_root not in resolved_root.parents:
                continue
            if root == duckdb_temp_root and active_job_present:
                continue
            for path in root.iterdir():
                try:
                    if path.is_symlink() or path.name == "staged":
                        continue
                    if root == upload_root and path.name in protected_ids:
                        continue
                    if path.stat().st_mtime >= cutoff:
                        continue
                    resolved_path = path.resolve()
                    if resolved_path.parent != resolved_root:
                        continue
                    if path.is_dir():
                        shutil.rmtree(path)
                    elif root == duckdb_temp_root and path.is_file():
                        path.unlink()
                    else:
                        continue
                    removed += 1
                except OSError:
                    logger.warning("Could not remove orphaned work entry %s", path)
        except OSError:
            logger.warning("Could not inspect work directory %s", root)
    return removed


def _cleanup_generated_storage() -> None:
    """Apply bounded retention to generated artifacts and disposable working data."""
    cleanup_steps = (
        ("staged uploads", _cleanup_staged_uploads),
        ("stored runs", _cleanup_stored_runs),
        ("orphaned work directories", _cleanup_orphaned_work_dirs),
    )
    for label, cleanup in cleanup_steps:
        try:
            cleanup()
        except Exception:
            logger.exception("Cleanup of %s failed; retaining existing data.", label)
    try:
        from .excel_cache import prune_excel_cache

        prune_excel_cache()
    except Exception:
        logger.exception("Excel cache cleanup failed; retaining existing cache entries.")

_WORKSPACE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def _active_workspace_scope() -> tuple[str | None, str | None]:
    ws = (
        _REQUEST_WORKSPACE_CTX.get()
        or os.getenv("DATAPILOT_WORKSPACE", "").strip()
        or os.getenv("DATAPILOT_WORKSPACE_ID", "").strip()
        or None
    )
    tok = (
        _REQUEST_TOKEN_CTX.get()
        or os.getenv("DATAPILOT_WORKSPACE_TOKEN", "").strip()
        or os.getenv("DATAPILOT_SESSION_TOKEN", "").strip()
        or None
    )
    return ws, tok


def _verify_run_workspace_scope(
    run_path: Path,
    output_root: Path,
    active_ws: str | None,
    active_tok: str | None,
    *,
    subdir_workspace: str | None = None,
) -> None:
    if active_tok:
        scope_file = run_path / ".workspace_scope.json"
        if scope_file.is_file() and not scope_file.is_symlink():
            try:
                scope = json.loads(scope_file.read_text(encoding="utf-8"))
                expected_tok = str(scope.get("workspace_token") or "").strip()
                if expected_tok and not hashlib.sha256(active_tok.encode("utf-8")).hexdigest() == expected_tok and active_tok != expected_tok:
                    raise HTTPException(status_code=403, detail="Workspace session token mismatch.")
            except (OSError, json.JSONDecodeError):
                pass
    scope_file = run_path / ".workspace_scope.json"
    if scope_file.is_file() and not scope_file.is_symlink():
        try:
            scope = json.loads(scope_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            scope = {}
        if isinstance(scope, dict):
            recorded_root = str(scope.get("output_root") or "").strip()
            if recorded_root:
                try:
                    rec_norm = os.path.normcase(str(Path(recorded_root).resolve()))
                    act_norm = os.path.normcase(str(output_root))
                    expected_parent_norm = os.path.normcase(str(run_path.parent))
                    if rec_norm != act_norm and rec_norm != expected_parent_norm:
                        raise HTTPException(status_code=403, detail="Access to run from isolated output root is forbidden.")
                except OSError:
                    raise HTTPException(status_code=403, detail="Access to run from isolated output root is forbidden.")
            recorded_ws = str(scope.get("workspace_id") or "").strip() or None
            if recorded_ws:
                if active_ws and recorded_ws != active_ws:
                    raise HTTPException(status_code=403, detail="Access to run in another workspace is forbidden.")
                if not active_ws and subdir_workspace != recorded_ws:
                    raise HTTPException(status_code=403, detail="Workspace scope is required for this isolated run.")
            recorded_tok_hash = str(scope.get("workspace_token_sha256") or "").strip()
            if recorded_tok_hash:
                provided_hash = hashlib.sha256(active_tok.encode("utf-8")).hexdigest() if active_tok else ""
                if provided_hash != recorded_tok_hash:
                    raise HTTPException(status_code=403, detail="Access to scoped run requires matching workspace token.")


def _run_directory(run_id: str) -> Path:
    if not _RUN_ID_RE.fullmatch(run_id):
        raise HTTPException(status_code=404, detail="Analysis run was not found.")

    out_root = _output_root()
    if out_root.is_symlink():
        raise HTTPException(status_code=404, detail="Analysis run was not found.")
    output_root = out_root.resolve()
    active_ws, active_tok = _active_workspace_scope()

    if active_ws:
        if not _WORKSPACE_ID_RE.fullmatch(active_ws):
            raise HTTPException(status_code=403, detail="Invalid workspace identifier.")
        ws_dir = out_root / active_ws
        candidate = ws_dir / run_id
        if not ws_dir.is_symlink() and not candidate.is_symlink() and candidate.is_dir():
            path = candidate.resolve()
            if path.is_relative_to(output_root) and path.parent == ws_dir.resolve() and path.parent.parent == output_root:
                _verify_run_workspace_scope(path, output_root, active_ws, active_tok, subdir_workspace=active_ws)
                return path
        # Fail closed (403) if the requested run exists in another workspace rather than silently serving it.
        other_direct = out_root / run_id
        if not other_direct.is_symlink() and other_direct.is_dir():
            raise HTTPException(status_code=403, detail="Access to run outside the active workspace is forbidden.")
        if out_root.is_dir():
            for other in out_root.iterdir():
                if other.is_symlink() or not other.is_dir() or other.name == active_ws:
                    continue
                if (other / run_id).is_dir():
                    raise HTTPException(status_code=403, detail="Access to run in another workspace is forbidden.")
        raise HTTPException(status_code=404, detail="Analysis run was not found.")

    direct = out_root / run_id
    if not direct.is_symlink() and direct.is_dir():
        path = direct.resolve()
        if path.is_relative_to(output_root) and path.parent == output_root:
            _verify_run_workspace_scope(path, output_root, active_ws, active_tok, subdir_workspace=None)
            return path

    strict_isolation = os.getenv("DATAPILOT_STRICT_WORKSPACE_ISOLATION", "").strip().lower() in {"1", "true", "yes"}
    if not strict_isolation and out_root.is_dir():
        ws_dirs_with_runs: list[Path] = []
        matching: list[tuple[Path, Path]] = []
        for workspace in out_root.iterdir():
            if workspace.is_symlink() or not workspace.is_dir() or workspace.name.startswith((".", "_")):
                continue
            has_runs = any(
                child.is_dir() and not child.is_symlink() and _RUN_ID_RE.fullmatch(child.name)
                for child in workspace.iterdir()
            )
            if has_runs:
                ws_dirs_with_runs.append(workspace)
            candidate = workspace / run_id
            if not candidate.is_symlink() and candidate.is_dir():
                path = candidate.resolve()
                if path.is_relative_to(output_root) and path.parent == workspace.resolve() and path.parent.parent == output_root:
                    matching.append((workspace, path))
        if matching:
            if len(ws_dirs_with_runs) >= 2:
                raise HTTPException(
                    status_code=403,
                    detail="Workspace scope is required when multiple workspaces exist.",
                )
            ws_dir, path = matching[0]
            _verify_run_workspace_scope(path, output_root, active_ws, active_tok, subdir_workspace=ws_dir.name)
            return path

    raise HTTPException(status_code=404, detail="Analysis run was not found.")


def _ask_cache_scope(run_dir: Path) -> tuple[str, str]:
    """Return the workspace/run identity used to scope in-memory Ask caches."""
    resolved = run_dir.resolve()
    return str(resolved.parent), resolved.name

_PUBLIC_INTERNAL_RE = re.compile(r"(?:__agent_[a-zA-Z0-9_]*|_source_sheet)", re.IGNORECASE)
_INTERNAL_META_KEYS = {"source_row_column", "revenue_class_column"}


def _sanitize_public_payload(value: Any) -> Any:
    """Remove internal agent-generated metadata keys and column references from public API JSON."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            sk = str(k)
            if sk in _INTERNAL_META_KEYS or sk.startswith(("__agent_", "_source_")):
                continue
            cleaned[k] = _sanitize_public_payload(v)
        return cleaned
    if isinstance(value, list):
        out = []
        for item in value:
            if isinstance(item, str) and (item.startswith(("__agent_", "_source_")) or item.strip().casefold() == "internal metadata"):
                continue
            out.append(_sanitize_public_payload(item))
        return out
    if isinstance(value, str):
        if value.startswith(("__agent_", "_source_")):
            return None
        return _PUBLIC_INTERNAL_RE.sub("", value).strip() if _PUBLIC_INTERNAL_RE.search(value) else value
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _quality_badge(run_dir: Path, gate_status: Any, package_status: dict[str, Any]) -> dict[str, Any]:
    """One header badge from the three quality signals: pipeline gate, package QA audit, data-quality scorecard.

    FAIL  - an integrity check failed, QA audit overall failed, or delivery is blocked;  REVIEW - any other signal is not clean;  PASS - all clean.
    """
    from .analyst_package.qa_gate import blocking_failures

    qa = (package_status or {}).get("qa_audit") or (_read_json(run_dir / "qa_audit_report.json", {}) or {})
    reasons: list[str] = []
    status = "PASS"
    blocking = blocking_failures(qa) if qa else []
    qa_overall = str(qa.get("overall") or "").strip().upper()
    if (package_status or {}).get("delivery_blocked") or blocking:
        status = "FAIL"
        reasons.append("Integrity checks failed: " + (", ".join(blocking) or "delivery blocked"))
    gate = str(gate_status or "UNKNOWN").strip().upper()
    if gate in {"FAIL", "ERROR"} or qa_overall in {"FAIL", "ERROR"}:
        status = "FAIL"
        if gate in {"FAIL", "ERROR"}:
            reasons.append(f"Pipeline quality gate: {gate}")
        if qa_overall in {"FAIL", "ERROR"} and not blocking:
            reasons.append(f"Pre-delivery QA audit: {qa_overall}")
    elif gate not in {"PASS", "GREEN"}:
        status = "REVIEW" if status == "PASS" else status
        reasons.append(f"Pipeline quality gate: {gate}")
    failed_checks = [name for name, check in (qa.get("checks") or {}).items() if (check or {}).get("status") not in (None, "PASS") and name not in blocking]
    if failed_checks:
        status = "REVIEW" if status == "PASS" else status
        reasons.append("QA audit warnings: " + ", ".join(failed_checks))
    try:
        import pandas as _pd
        scorecard = _pd.read_csv(run_dir / "data_quality_scorecard.csv")
        rag = str(scorecard["rag_after"].iloc[0]).strip().upper() if "rag_after" in scorecard and len(scorecard) else ""
        if rag and rag not in {"GREEN", "PASS"}:
            status = "REVIEW" if status == "PASS" else status
            reasons.append(f"Data-quality scorecard: {rag}")
    except Exception:
        pass
    labels = {"PASS": "Quality gate passed", "REVIEW": "Quality: REVIEW", "FAIL": "Quality: FAIL"}
    return {"status": status, "label": labels[status], "reasons": reasons}


def _summary(run_dir: Path, quality: dict[str, Any] | None = None) -> dict[str, Any]:

    quality = quality if quality is not None else (_read_json(run_dir / "quality_report.json", {}) or {})

    eda = _read_json(run_dir / "eda.json", {}) or {}

    manifest = _read_json(run_dir / "manifest.json", {}) or {}

    package_status = _read_json(run_dir / "analyst_package_status.json", {}) or {}
    analysis_summary = _read_json(run_dir / "analysis_summary.json", {}) or {}
    model_schema = _read_json(run_dir / "model_schema.json", {}) or {}
    package_state = str(package_status.get("status") or "").casefold()
    if package_state == "failed":
        exports_status = "failed"
    elif package_state in {"completed", "partial", "ok"}:
        exports_status = "completed"
    elif all((run_dir / name).is_file() for name in ("interactive_dashboard.html", "dashboard_payload.json")):
        exports_status = "completed"
    else:
        exports_status = "pending"

    tables = quality.get("tables", {})

    rows_in = sum(int(item.get("raw_rows", 0) or 0) for item in tables.values())

    rows_kept = sum(int(item.get("cleaned_rows", 0) or 0) for item in tables.values())

    quarantined_rows = sum(int(item.get("business_rule_quarantined", 0) or 0) for item in tables.values())

    ingestion_retention = (rows_kept / rows_in) if rows_in else 0.0

    eligible_rows_kept = max(0, rows_kept - quarantined_rows)

    total_row_analytical_retention = (eligible_rows_kept / rows_in) if rows_in else 0.0

    dataset_reconciliation = quality.get("dataset_reconciliation") if isinstance(quality, dict) else None
    recon_counts = (dataset_reconciliation.get("row_counts") if isinstance(dataset_reconciliation, dict) else None) or {}
    olist_analysis = _read_json(run_dir / "olist_analysis.json", {}) or {}
    olist_kpis = (olist_analysis.get("kpis") if isinstance(olist_analysis, dict) else None) or {}
    olist_elig = (olist_analysis.get("eligibility") if isinstance(olist_analysis, dict) else None) or {}

    raw_orders_funnel = (
        olist_kpis.get("total_orders", olist_kpis.get("olist_total_orders"))
        or olist_elig.get("raw_orders")
        or recon_counts.get("raw_ingested_rows")
    )
    elig_orders_funnel = (
        olist_kpis.get("eligible_orders", olist_kpis.get("olist_eligible_orders"))
        or olist_elig.get("eligible_orders_analyzed")
        or recon_counts.get("eligible_rows")
    )
    pos_gmv_orders_funnel = olist_kpis.get("positive_revenue_orders", olist_kpis.get("olist_positive_gmv_orders")) or olist_elig.get("positive_metric_orders")
    deliv_ts_orders_funnel = (
        olist_kpis.get("sla_eligible_delivered_orders", olist_kpis.get("olist_sla_eligible_delivered_orders"))
        or olist_elig.get("delivered_timestamped_orders")
    )
    analytical_retention = total_row_analytical_retention
    if raw_orders_funnel and elig_orders_funnel and int(raw_orders_funnel) > 0 and int(elig_orders_funnel) <= int(raw_orders_funnel):
        if quarantined_rows > 0 and int(elig_orders_funnel) < int(raw_orders_funnel):
            analytical_retention = int(elig_orders_funnel) / int(raw_orders_funnel)

    population_funnel: dict[str, Any] = {
        "rows_in": rows_in,
        "rows_kept": rows_kept,
        "eligible_rows": eligible_rows_kept,
        "quarantined_rows": quarantined_rows,
        "ingestion_retention": round(ingestion_retention, 6),
        "total_row_analytical_retention": round(total_row_analytical_retention, 6),
        "analytical_retention": round(analytical_retention, 6),
    }
    if raw_orders_funnel is not None and elig_orders_funnel is not None:
        population_funnel["raw_orders"] = int(raw_orders_funnel)
        population_funnel["eligible_orders"] = int(elig_orders_funnel)
        if pos_gmv_orders_funnel is not None:
            population_funnel["positive_gmv_orders"] = int(pos_gmv_orders_funnel)
        if deliv_ts_orders_funnel is not None:
            population_funnel["delivered_timestamped_orders"] = int(deliv_ts_orders_funnel)

    fact_table = model_schema.get("factTable") if isinstance(model_schema, dict) else None
    fact_stats = tables.get(str(fact_table), {}) if fact_table else {}
    total_rows_value = analysis_summary.get("rows_analysed")
    if total_rows_value is None:
        total_rows_value = fact_stats.get("cleaned_rows", rows_kept)
    try:
        total_rows = max(0, int(total_rows_value or 0))
    except (TypeError, ValueError, OverflowError):
        total_rows = rows_kept

    business_columns_value = (
        model_schema.get("cleanedColumnCount")
        if isinstance(model_schema, dict) else None
    )
    if business_columns_value is None:
        business_columns_value = analysis_summary.get("cleaned_column_count")
    try:
        business_columns = max(0, int(business_columns_value or 0))
    except (TypeError, ValueError, OverflowError):
        business_columns = 0

    files = []

    for path in sorted(run_dir.iterdir(), key=lambda item: item.name.casefold()):

        if path.is_file() and not path.name.startswith("."):

            files.append({

                "name": path.name,

                "size": path.stat().st_size,

                "extension": path.suffix.lower(),

                "url": f"/api/runs/{run_dir.name}/files/{path.name}",

            })

    return {

        "run_id": run_dir.name,

        "created_at": datetime.fromtimestamp(run_dir.stat().st_mtime, timezone.utc).isoformat(),

        "gate_status": quality.get("gate_status", manifest.get("gate_status", "UNKNOWN")),

        "quality_badge": _quality_badge(run_dir, quality.get("gate_status", manifest.get("gate_status", "UNKNOWN")), package_status),

        "minimum_retention": quality.get("minimum_retention"),

        "table_count": len(tables),

        "tables": len(tables),

        "total_rows": total_rows,

        "business_columns": business_columns,

        "rows_in": rows_in,

        "rows_kept": rows_kept,

        "quarantined_rows": quarantined_rows,

        "ingestion_retention": ingestion_retention,

        "analytical_retention": analytical_retention,

        "population_funnel": population_funnel,

        "retention": analytical_retention if quarantined_rows > 0 else ingestion_retention,

        "kpis": _sanitize_public_payload(eda.get("kpis", {})),

        "currency": (eda.get("relational_analysis") or {}).get("currency"),

        "metric_availability": (eda.get("business_analysis") or {}).get("metric_availability", {}),

        "joined_dataset": _sanitize_public_payload(eda.get("joined_dataset")),

        "key_insights": _sanitize_public_payload(eda.get("key_insights", [])),

        "domain_analysis": _sanitize_public_payload(eda.get("domain_analysis")),

        "business_definitions": _sanitize_public_payload(quality.get("business_definitions")),

        "enterprise_traps": _sanitize_public_payload(quality.get("enterprise_traps")),

        "quality": _sanitize_public_payload(quality),

        "files": files,

        "llm_calls": manifest.get("llm_calls"),

        "exports_status": exports_status,

    }

def _job_result(run_dir: Path, result: dict[str, Any]) -> dict[str, Any]:

    item = _summary(run_dir, result.get("quality"))

    item["domain_analysis"] = result.get("domain_analysis", {})

    return item


def _pickle_loading_enabled() -> bool:
    return os.getenv("DATAPILOT_ALLOW_PICKLE", "").strip().casefold() in {"1", "true", "yes"}


async def _reject_client_pickle_override(request: Request) -> None:
    if "allow_pickle" in await request.form():
        raise HTTPException(
            status_code=422,
            detail="Pickle loading is controlled only by the server's DATAPILOT_ALLOW_PICKLE setting.",
        )

def _run_pipeline_job(job_id: str, input_dir: Path, min_retention: float, use_ai: bool,

                      memory_limit: str | None,

                      business_definitions: dict[str, Any] | str | None = None,

                      data_dictionary: Path | None = None) -> None:

    global _active_job_id

    with _jobs_lock:

        _jobs[job_id].update(

            status="running",

            exports_status="pending",

            phase="analysis",

            message="Analyzing tables, validating quality, and building reports.",

            started_at=datetime.now(timezone.utc).isoformat(),

        )

        _persist_job_locked(job_id)

    try:

        def publish_core_ready(core_result: dict[str, Any]) -> None:
            run_dir = Path(core_result["output_dir"]).resolve()
            payload = _job_result(run_dir, core_result)
            payload["exports_status"] = "running"
            with _jobs_lock:
                current = _jobs.get(job_id, {})
                if current.get("status") == "running":
                    current.update(
                        status="completed",
                        phase="core_ready",
                        message="Core analysis is ready. Reports and office deliverables are finishing in the background.",
                        core_ready_at=datetime.now(timezone.utc).isoformat(),
                        exports_status="running",
                        result=payload,
                    )

                    _persist_job_locked(job_id)

        result = run_pipeline(

            input_dir=input_dir,

            output_dir=_output_root(),

            min_retention=min_retention,

            use_ai=use_ai,

            allow_pickle=_pickle_loading_enabled(),

            memory_limit=memory_limit,

            on_core_ready=publish_core_ready,

            business_definitions=business_definitions,

            data_dictionary=data_dictionary,

        )

        run_dir = Path(result["output_dir"]).resolve()

        payload = _job_result(run_dir, result)

        with _jobs_lock:

            _jobs[job_id].update(

                status="completed",

                phase="complete",

                message="Analysis complete. Outputs are ready.",

                finished_at=datetime.now(timezone.utc).isoformat(),

                exports_status="completed",

                result=payload,

            )

            _persist_job_locked(job_id)

    except Exception as exc:

        logger.exception("Analytics job %s failed", job_id)

        with _jobs_lock:

            current = _jobs[job_id]

            if current.get("status") == "completed":

                current.update(

                    phase="exports_failed",

                    message="Core analysis is ready, but some reports or office deliverables could not be generated.",

                    exports_status="failed",

                    exports_error=f"{type(exc).__name__}: {exc}",

                    finished_at=datetime.now(timezone.utc).isoformat(),

                )

                _persist_job_locked(job_id)

            else:

                current.update(

                    status="failed",

                    phase="failed",

                    message=f"{type(exc).__name__}: {exc}",

                    finished_at=datetime.now(timezone.utc).isoformat(),

                )

                _persist_job_locked(job_id)

    finally:

        shutil.rmtree(input_dir, ignore_errors=True)

        with _jobs_lock:

            _clear_active_job_locked(job_id)

        _cleanup_generated_storage()

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    from fastapi.responses import Response
    return Response(status_code=204)

@app.get("/api/health")

def health() -> dict[str, Any]:

    settings = load_settings(PROJECT_ROOT / ".env")

    from agent.llm_router import get_ollama_warmup_status, get_provider_health_snapshot

    configuration_error = llm_configuration_error(settings)
    active_info = active_ask_ai_provider_info(settings)
    active_provider = str(active_info.get("provider") or settings.llm_provider)

    return {

        "status": "ok",

        "product": "DataPilot AI",

        "llm_provider": active_provider,

        "llm_model": active_info.get("model"),

        "ask_ai_provider": active_provider,

        "ask_ai_model": active_info.get("model"),

        "configured_llm_provider": settings.llm_provider,

        "llm_configured": configuration_error is None,

        "llm_configuration_message": configuration_error,

        "provider_health": get_provider_health_snapshot(),

        "ollama_warmup": get_ollama_warmup_status(),

    }

@app.post("/api/uploads", status_code=201)

async def stage_upload(

    request: Request,

    files: list[UploadFile] = File(...),

) -> dict[str, Any]:

    """Save selected files locally so users can upload first, then start analysis."""

    await _reject_client_pickle_override(request)

    if not files:

        raise HTTPException(status_code=400, detail="Choose at least one supported data file.")

    if len(files) > MAX_UPLOAD_COUNT:

        raise HTTPException(status_code=413, detail=f"Upload at most {MAX_UPLOAD_COUNT} files per selection.")

    _cleanup_staged_uploads()

    staged_root_dir = _staged_upload_root()
    staged_root_dir.mkdir(parents=True, exist_ok=True)

    upload_id = uuid.uuid4().hex

    stage_dir = staged_root_dir / upload_id

    stage_dir.mkdir(parents=True, exist_ok=False)

    total_bytes = 0

    accepted = 0

    max_file_bytes, max_total_bytes = _upload_limits()

    seen_paths: set[str] = set()

    try:

        for upload in files:

            relative = _safe_relative_path((upload.filename or "").replace("\\", "/"))

            suffix = Path(relative.name).suffix.lower()

            if suffix != ".zip" and suffix not in ALLOWED_EXTENSIONS:

                if len(files) == 1:

                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported file extension '{suffix or '(none)'}'. Upload CSV, Excel, Parquet, JSON, or ZIP datasets.",
                    )

                continue

            if suffix in {".pkl", ".pickle"} and not _pickle_loading_enabled():

                raise HTTPException(status_code=400, detail="Pickle files are disabled. Set DATAPILOT_ALLOW_PICKLE=true on the server only for trusted inputs.")

            key = relative.as_posix().casefold()

            if key in seen_paths:

                raise HTTPException(status_code=400, detail=f"Duplicate uploaded path: {relative.name}")

            seen_paths.add(key)

            destination = stage_dir.joinpath(*relative.parts)

            resolved = destination.resolve()

            if stage_dir.resolve() not in resolved.parents:

                raise HTTPException(status_code=400, detail="An uploaded file has an unsafe path.")

            destination.parent.mkdir(parents=True, exist_ok=True)

            file_bytes = 0

            with destination.open("wb") as target:

                while chunk := await upload.read(1024 * 1024):

                    file_bytes += len(chunk)

                    total_bytes += len(chunk)

                    if file_bytes > max_file_bytes:

                        raise HTTPException(status_code=413, detail=_upload_size_detail(relative.name))

                    if total_bytes > max_total_bytes:

                        raise HTTPException(status_code=413, detail=_upload_size_detail(relative.name, total=True))

                    target.write(chunk)

            accepted += 1

        if accepted == 0:

            raise HTTPException(status_code=400, detail="No supported data files were found. Choose a folder, supported data files, or a ZIP archive.")

        _preflight_csv_uploads(stage_dir)

        if is_constrained_container():
            remaining_rows = CONSTRAINED_MAX_DATASET_ROWS
            for path in sorted(stage_dir.rglob("*"), key=lambda item: item.as_posix().casefold()):
                if path.is_symlink() or not path.is_file() or path.suffix.casefold() not in ALLOWED_EXTENSIONS:
                    continue
                remaining_rows -= _count_dataset_rows(path, remaining_rows)
                if remaining_rows < 0:
                    raise HTTPException(
                        status_code=413,
                        detail=_constrained_upload_detail("The selected dataset exceeds 100,000 data rows."),
                    )

        return {"upload_id": upload_id, "file_count": accepted, "size_bytes": total_bytes}

    except Exception:

        shutil.rmtree(stage_dir, ignore_errors=True)

        raise

    finally:

        for upload in files:

            await upload.close()

@app.post("/api/runs", status_code=202)

async def start_run(

    request: Request,

    files: list[UploadFile] | None = File(default=None),

    upload_id: str = Form(""),

    min_retention: float = Form(0.80),

    use_ai: bool = Form(True),

    memory_limit: str | None = Form(None),

    business_definitions: str | None = Form(default=None),

    data_dictionary: UploadFile | None = File(default=None),

) -> dict[str, str]:

    global _active_job_id

    await _reject_client_pickle_override(request)

    if not 0.50 <= min_retention <= 1.0:

        raise HTTPException(status_code=422, detail="Minimum row retention must be between 0.50 and 1.00.")

    if memory_limit not in {None, "1GB", "2GB", "4GB", "8GB"}:

        raise HTTPException(status_code=422, detail="Choose a supported memory limit: 1GB, 2GB, 4GB, or 8GB.")

    parsed_business_definitions: dict[str, Any] | None = None

    if business_definitions and business_definitions.strip():

        try:

            raw_bd = json.loads(business_definitions)

            if not isinstance(raw_bd, dict):

                raise ValueError("business_definitions must be a JSON object.")

            parsed_business_definitions = raw_bd

        except (ValueError, TypeError) as exc:

            raise HTTPException(status_code=422, detail=f"Invalid business_definitions JSON: {exc}") from exc

    effective_memory_limit = effective_duckdb_memory_limit(memory_limit)

    uploads = files or []

    staged_dir: Path | None = None

    staged_paths: list[tuple[Path, PurePosixPath]] = []

    if upload_id:

        if uploads:

            raise HTTPException(status_code=400, detail="Send either a staged upload or files, not both.")

        if not re.fullmatch(r"[0-9a-fA-F]{32}", upload_id):

            raise HTTPException(status_code=400, detail="The staged upload has expired or is invalid. Upload the files again.")

        staged_root_dir = _staged_upload_root()
        staged_root_dir.mkdir(parents=True, exist_ok=True)

        staged_root = staged_root_dir.resolve()

        staged_dir = (staged_root_dir / upload_id).resolve()

        if staged_dir.parent != staged_root or not staged_dir.is_dir():

            raise HTTPException(status_code=404, detail="The staged upload has expired. Upload the files again.")

        for path in sorted(staged_dir.rglob("*")):

            if path.is_symlink():

                raise HTTPException(status_code=400, detail="Staged uploads containing symbolic links are not accepted.")

            if path.is_file():

                relative = _safe_relative_path(path.relative_to(staged_dir).as_posix())

                staged_paths.append((path, relative))

        if not staged_paths:

            raise HTTPException(status_code=400, detail="The staged upload is empty. Upload the files again.")

        if len(staged_paths) > MAX_UPLOAD_COUNT:

            raise HTTPException(status_code=413, detail=f"Upload at most {MAX_UPLOAD_COUNT} files per run.")

    if not uploads and not staged_paths:

        raise HTTPException(status_code=400, detail="Choose at least one supported data file.")

    if len(uploads) > MAX_UPLOAD_COUNT:

        raise HTTPException(status_code=413, detail=f"Upload at most {MAX_UPLOAD_COUNT} files per run.")

    job_id = str(uuid.uuid4())

    with _jobs_lock:

        stale_ids = [jid for jid in _active_job_ids if not _job_blocks_new_run(_jobs.get(jid, {}))]
        for jid in stale_ids:
            _active_job_ids.discard(jid)
        if _active_job_id is not None and not _job_blocks_new_run(_jobs.get(_active_job_id, {})):
            _active_job_id = next(iter(_active_job_ids), None)

        blocking_count = len(_active_job_ids)
        if _active_job_id and _active_job_id not in _active_job_ids and _job_blocks_new_run(_jobs.get(_active_job_id, {})):
            blocking_count += 1
        max_jobs = _max_concurrent_jobs()
        if blocking_count >= max_jobs:
            raise HTTPException(
                status_code=409,
                detail=f"Analysis concurrency limit reached ({max_jobs} active run(s)). Wait for an active run to finish before starting another.",
            )

        _active_job_ids.add(job_id)
        _active_job_id = job_id

    input_dir = _upload_root() / job_id

    input_dir.mkdir(parents=True, exist_ok=False)

    total_upload_bytes = 0

    total_dataset_bytes = 0

    saved_paths: set[str] = set()

    accepted = 0

    max_file_bytes, max_total_bytes = _upload_limits()

    def destination_for(relative: PurePosixPath) -> Path:

        destination = input_dir.joinpath(*relative.parts)

        resolved = destination.resolve()

        if input_dir.resolve() not in resolved.parents:

            raise HTTPException(status_code=400, detail="An uploaded file has an unsafe path.")

        key = relative.as_posix().casefold()

        if key in saved_paths:

            raise HTTPException(status_code=400, detail=f"Duplicate uploaded path: {relative.name}")

        saved_paths.add(key)

        destination.parent.mkdir(parents=True, exist_ok=True)

        return destination

    async def save_upload(upload: UploadFile, destination: Path, *, is_archive: bool) -> int:

        nonlocal total_upload_bytes, total_dataset_bytes

        file_bytes = 0

        with destination.open("wb") as target:

            while True:

                chunk = await upload.read(1024 * 1024)

                if not chunk:

                    break

                file_bytes += len(chunk)

                total_upload_bytes += len(chunk)

                if file_bytes > max_file_bytes:

                    raise HTTPException(status_code=413, detail=_upload_size_detail(upload.filename or destination.name))

                if total_upload_bytes > max_total_bytes:

                    raise HTTPException(status_code=413, detail=_upload_size_detail(upload.filename or destination.name, total=True))

                if not is_archive:

                    total_dataset_bytes += len(chunk)

                    if total_dataset_bytes > max_total_bytes:

                        raise HTTPException(status_code=413, detail=_upload_size_detail(upload.filename or destination.name, total=True, uncompressed=True))

                target.write(chunk)

        return file_bytes

    try:

        if staged_paths:

            for path, relative in staged_paths:

                uploads.append(UploadFile(file=path.open("rb"), filename=relative.as_posix()))

        for upload in uploads:

            raw_name = (upload.filename or "").replace("\\", "/")

            relative = _safe_relative_path(raw_name)

            suffix = Path(relative.name).suffix.lower()

            if suffix == ".zip":

                archive_parent = PurePosixPath(*relative.parts[:-1]) if len(relative.parts) > 1 else PurePosixPath()

                archive_root = archive_parent / Path(relative.name).stem

                temp_archive = input_dir / f".upload-{uuid.uuid4().hex}.zip"

                await save_upload(upload, temp_archive, is_archive=True)

                await upload.close()

                try:
                    archive_counters = {"uncompressed_bytes": total_dataset_bytes, "accepted_files": accepted}
                    _extract_zip_tree(
                        temp_archive,
                        input_dir,
                        archive_root,
                        max_depth=2,
                        counters=archive_counters,
                        saved_paths=saved_paths,
                    )
                    total_dataset_bytes = archive_counters["uncompressed_bytes"]
                    accepted = archive_counters["accepted_files"]

                except zipfile.BadZipFile as exc:

                    raise HTTPException(status_code=400, detail=f"{relative.name} is not a valid ZIP archive.") from exc

                except (OSError, RuntimeError, EOFError) as exc:

                    raise HTTPException(status_code=400, detail=f"Could not safely read {relative.name}: {exc}") from exc

                finally:

                    temp_archive.unlink(missing_ok=True)

                continue

            if suffix not in ALLOWED_EXTENSIONS:

                await upload.close()

                continue

            if suffix in {".pkl", ".pickle"} and not _pickle_loading_enabled():

                raise HTTPException(status_code=400, detail="Pickle files are disabled. Set DATAPILOT_ALLOW_PICKLE=true on the server only for trusted inputs.")

            destination = destination_for(relative)

            await save_upload(upload, destination, is_archive=False)

            await upload.close()

            accepted += 1

            if accepted > MAX_UPLOAD_COUNT:

                raise HTTPException(status_code=413, detail=f"Upload at most {MAX_UPLOAD_COUNT} supported data files per run.")

        if accepted == 0:

            raise HTTPException(status_code=400, detail="No supported table files were found. Choose a folder, supported CSV/Excel/JSON/database/statistical/text files, or a ZIP archive containing them.")

        _preflight_csv_uploads(input_dir)

        _validate_constrained_dataset(input_dir)

        saved_dict_path: Path | None = None

        if data_dictionary is not None and (data_dictionary.filename or "").strip():

            dict_suffix = Path(data_dictionary.filename).suffix.lower()

            if dict_suffix not in {".json", ".csv"}:

                raise HTTPException(status_code=422, detail="Data dictionary must be a .json or .csv file.")

            saved_dict_path = input_dir / f".datapilot_data_dictionary{dict_suffix}"

            with saved_dict_path.open("wb") as dict_out:

                dict_out.write(await data_dictionary.read(5 * 1024 * 1024))

            await data_dictionary.close()

        with _jobs_lock:

            _jobs[job_id] = {

                "job_id": job_id,

                "status": "queued",

                "phase": "queued",

                "message": "Files uploaded. Analysis is queued.",

                "created_at": datetime.now(timezone.utc).isoformat(),

                "uploaded_file_count": accepted,

                "exports_status": "pending",

            }

            _persist_job_locked(job_id)

        worker = threading.Thread(

            target=_run_pipeline_job,

            args=(job_id, input_dir, min_retention, use_ai, effective_memory_limit, parsed_business_definitions, saved_dict_path),

            name=f"datapilot-{job_id[:8]}",

            daemon=True,

        )

        worker.start()

        if staged_dir is not None:

            shutil.rmtree(staged_dir, ignore_errors=True)

        return {"job_id": job_id, "status": "queued"}

    except HTTPException:

        shutil.rmtree(input_dir, ignore_errors=True)

        with _jobs_lock:

            _clear_active_job_locked(job_id)

        raise

    except Exception:

        shutil.rmtree(input_dir, ignore_errors=True)

        with _jobs_lock:

            _clear_active_job_locked(job_id)

        raise

    finally:

        for upload in uploads:

            await upload.close()

@app.get("/api/jobs/{job_id}")

def get_job(job_id: str) -> dict[str, Any]:

    with _jobs_lock:

        job = _jobs.get(job_id)

        if job:

            return dict(job)

    state_path = _job_state_path(job_id)
    if state_path and state_path.is_file() and not state_path.is_symlink():
        try:
            persisted = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            persisted = None
        if isinstance(persisted, dict) and persisted.get("job_id") == job_id:
            with _jobs_lock:
                _jobs.setdefault(job_id, persisted)
                return dict(_jobs[job_id])

    raise HTTPException(status_code=404, detail="The analysis job was not found. Start a new analysis.")

@app.get("/api/runs")

def list_runs() -> dict[str, Any]:

    out_root = _output_root()
    active_ws, _active_tok = _active_workspace_scope()
    scan_root = (out_root / active_ws) if active_ws and _WORKSPACE_ID_RE.fullmatch(active_ws) else out_root
    if not active_ws:
        out_root.mkdir(parents=True, exist_ok=True)
    elif not scan_root.is_dir() or scan_root.is_symlink():
        return {"runs": []}

    runs = []

    for path in scan_root.glob("run_*"):

        if path.is_dir() and not path.is_symlink() and _RUN_ID_RE.fullmatch(path.name):

            summary = _summary(path)

            runs.append({

                key: summary[key]

                for key in ("run_id", "created_at", "gate_status", "table_count", "rows_in", "rows_kept", "retention", "files")

            })

    runs.sort(key=lambda item: item["created_at"], reverse=True)

    return {"runs": runs[:25]}

@app.get("/api/dashboard-data", response_model=AnalysisResponse)
def get_dashboard_data(run_id: str | None = None) -> dict[str, Any]:
    """Return the latest (or selected run's) machine-readable analytics for the UI."""
    if run_id:
        run_dir = _run_directory(run_id)
    else:
        active_ws, _active_tok = _active_workspace_scope()
        raw_out_root = _output_root()
        out_root = (raw_out_root / active_ws) if active_ws and _WORKSPACE_ID_RE.fullmatch(active_ws) else raw_out_root
        if not out_root.is_dir() or out_root.is_symlink():
            return {
                "available": False, "run_id": None, "summary": None,
                "missing_values_handled": 0,
                "relational_analysis": None,
                "metrics": {"columns": [], "rows": [], "total_rows": 0, "truncated": False},
            }
        candidates = [
            path for path in out_root.glob("run_*")
            if path.is_dir() and _RUN_ID_RE.fullmatch(path.name)
        ]
        if not candidates:
            return {
                "available": False, "run_id": None, "summary": None,
                "missing_values_handled": 0,
                "relational_analysis": None,
                "metrics": {"columns": [], "rows": [], "total_rows": 0, "truncated": False},
            }
        run_dir = max(candidates, key=lambda path: (path.name, path.stat().st_mtime_ns))

    summary = _read_json(run_dir / "analysis_summary.json")
    relational_analysis = _read_json(run_dir / "relational_analysis.json")
    from .currency import dashboard_currency
    currency = dashboard_currency((relational_analysis or {}).get("currency"))
    quality = _read_json(run_dir / "quality_report.json", {}) or {}
    missing_values_handled = sum(
        int(check.get("missing_filled", 0) or 0)
        for table in (quality.get("tables", {}) or {}).values()
        for check in (table.get("imputation_checks", []) or [])
    )

    metrics_path = run_dir / "advanced_metrics.csv"
    metric_columns: list[str] = []
    metric_rows: list[dict[str, Any]] = []
    total_metrics = 0
    truncated = False
    if metrics_path.is_file():
        numeric_fields = {"value", "n", "mean", "median", "q1", "q3", "iqr", "min", "max"}
        try:
            with metrics_path.open("r", encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                metric_columns = list(reader.fieldnames or [])
                for raw_row in reader:
                    total_metrics += 1
                    if len(metric_rows) >= 5000:
                        truncated = True
                        continue
                    row: dict[str, Any] = {}
                    for key, value in raw_row.items():
                        if value is None or value == "":
                            row[key] = None
                        elif key in numeric_fields:
                            try:
                                number = float(value)
                                row[key] = int(number) if number.is_integer() else number
                            except (TypeError, ValueError, OverflowError):
                                row[key] = value
                        else:
                            row[key] = value
                    metric_rows.append(row)
        except (OSError, UnicodeError, csv.Error) as exc:
            raise HTTPException(status_code=422, detail=f"Could not read advanced metrics for this run: {exc}") from exc

    return {
        "available": bool(summary is not None or metric_rows or (relational_analysis or {}).get("executed")),
        "run_id": run_dir.name,
        "summary": _sanitize_public_payload(summary),
        "relational_analysis": _sanitize_public_payload(relational_analysis),

        "currency": currency,
        "currency_code": currency["code"],
        "currency_symbol": currency["symbol"],

        "metric_availability": (quality.get("business_analysis") or {}).get("metric_availability", {}),
        "missing_values_handled": missing_values_handled,
        "metrics": {
            "columns": metric_columns,
            "rows": metric_rows,
            "total_rows": total_metrics,
            "truncated": truncated,
        },
    }

@app.get("/api/runs/{run_id}/dashboard-model")
def get_dashboard_model(run_id: str) -> JSONResponse:
    """Filter-ready model for the React executive dashboard (cube + governance + bounded drill-down records)."""
    run_dir = _run_directory(run_id)
    exports_status = str(_summary(run_dir).get("exports_status") or "pending")
    signature = _dashboard_model_signature(run_dir)
    cache_policy = (
        os.environ.get("DATAPILOT_DASHBOARD_API_MAX_RECORDS", ""),
        os.environ.get("DATAPILOT_DASHBOARD_MAX_PAYLOAD_MB", ""),
    )
    model = _cached_dashboard_model(str(run_dir), exports_status, signature, cache_policy)
    is_ready = bool(model.get("available")) and exports_status in {"completed", "ready", "partial", "ok"}
    headers = {"Cache-Control": "private, max-age=60, stale-while-revalidate=180" if is_ready else "no-store"}
    if is_ready:
        headers["ETag"] = '"' + hashlib.sha256(repr((exports_status, signature, cache_policy)).encode("utf-8")).hexdigest() + '"'
    return JSONResponse(_sanitize_public_payload(model), headers=headers)


def _json_drilldown_cell(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "item"):
        return _json_drilldown_cell(value.item())
    return str(value)


def _formula_safe_csv_cell(value: Any) -> str:
    from src.analytics_guardrails import sanitize_spreadsheet_cell

    text = "" if value is None else str(value)
    return str(sanitize_spreadsheet_cell(text))


@app.get("/api/runs/{run_id}/drilldown")
def get_dashboard_drilldown(
    run_id: str,
    date_from: str | None = None,
    date_to: str | None = None,
    filters: str | None = None,
    sort_col: str | None = None,
    sort_dir: str = "asc",
    page: int = 1,
    page_size: int = 25,
    format: str = "json",
) -> Any:
    """Query the full cleaned dataset via parameterized DuckDB SQL for exact dashboard drill-down."""
    import duckdb
    from agent.analyst_package.engine import is_sensitive
    from agent.sql_utils import qi, ql
    from src.analytics_guardrails import is_internal_column

    run_dir = _run_directory(run_id)
    exports_status = str(_summary(run_dir).get("exports_status") or "pending")
    signature = _dashboard_model_signature(run_dir)
    cache_policy = (
        os.environ.get("DATAPILOT_DASHBOARD_API_MAX_RECORDS", ""),
        os.environ.get("DATAPILOT_DASHBOARD_MAX_PAYLOAD_MB", ""),
    )
    model = _cached_dashboard_model(str(run_dir), exports_status, signature, cache_policy)
    if not model.get("available"):
        raise HTTPException(status_code=404, detail=str(model.get("reason") or "Dashboard model is unavailable."))

    root = run_dir.resolve()
    source_path: Path | None = None
    for candidate in (
        run_dir / "master_analytics.parquet",
        run_dir / "eligible_analytics_dataset.csv",
        run_dir / "final_analytics_dataset.csv",
        run_dir / "master_analytics.csv",
    ):
        if candidate.is_file() and not candidate.is_symlink():
            resolved = candidate.resolve()
            if root in resolved.parents:
                source_path = resolved
                break
    if source_path is None:
        source_path = _ask_dataset_path(run_dir)
    if source_path is None:
        raise HTTPException(status_code=404, detail="No cleaned dataset source found for drill-down.")

    source_sql = (
        f"read_parquet({ql(str(source_path))})"
        if source_path.suffix.casefold() == ".parquet"
        else f"read_csv_auto({ql(str(source_path))}, header=true, sample_size=-1)"
    )

    page_num = max(1, int(page or 1))
    size_num = max(1, min(200, int(page_size or 25)))
    is_csv = str(format or "json").strip().casefold() == "csv"

    con = duckdb.connect(database=":memory:", config=duckdb_connection_config())
    con.execute("SET TimeZone = 'UTC'")
    try:
        desc_rows = con.execute(f"DESCRIBE SELECT * FROM {source_sql}").fetchall()
        actual_cols = [str(row[0]) for row in desc_rows if row and row[0]]
        norm_to_actual: dict[str, str] = {}
        for col in actual_cols:
            norm_to_actual.setdefault(col, col)
            norm_to_actual.setdefault(col.casefold(), col)
            norm_key = re.sub(r"[^a-z0-9]+", "_", col.casefold()).strip("_")
            norm_to_actual.setdefault(norm_key, col)

        requested_cols = list((model.get("records") or {}).get("columns") or [])
        if not requested_cols:
            requested_cols = [
                col for col in actual_cols
                if not is_internal_column(col) and not is_sensitive(col)
            ]

        proj_exprs: list[str] = []
        valid_ui_cols: list[str] = []
        ui_to_actual: dict[str, str] = {}
        for ui_col in requested_cols:
            if is_internal_column(ui_col) or is_sensitive(ui_col):
                continue
            actual = norm_to_actual.get(ui_col) or norm_to_actual.get(ui_col.casefold())
            if actual and not is_internal_column(actual) and not is_sensitive(actual):
                valid_ui_cols.append(ui_col)
                ui_to_actual[ui_col] = actual
                proj_exprs.append(f"{qi(actual)} AS {qi(ui_col)}")

        if not proj_exprs:
            return {
                "total_rows": 0, "page": 1, "page_size": size_num,
                "page_count": 1, "columns": [], "rows": [],
            }

        where_clauses: list[str] = []
        params: list[Any] = []

        date_key = model.get("date_key")
        actual_date = (
            norm_to_actual.get(str(date_key)) or norm_to_actual.get(str(date_key or "").casefold())
            if date_key else None
        )
        if actual_date and (date_from or date_to):
            date_expr = (
                f"COALESCE(TRY_CAST({qi(actual_date)} AS DATE), "
                f"CAST(TRY_CAST({qi(actual_date)} AS TIMESTAMP) AS DATE))"
            )
            if date_from:
                where_clauses.append(f"{date_expr} >= TRY_CAST(? AS DATE)")
                params.append(str(date_from)[:10])
            if date_to:
                where_clauses.append(f"{date_expr} <= TRY_CAST(? AS DATE)")
                params.append(str(date_to)[:10])

        raw_filters: dict[str, Any] = {}
        if filters:
            try:
                parsed = json.loads(filters)
                if isinstance(parsed, dict):
                    raw_filters = parsed
            except (TypeError, ValueError):
                raw_filters = {}

        dims_by_key = {
            str(d.get("key")): d
            for d in ((model.get("cube") or {}).get("dims") or [])
            if isinstance(d, dict) and d.get("key")
        }
        dim_keys_map = model.get("dim_keys") if isinstance(model.get("dim_keys"), dict) else {}
        for dim_key, selected_raw in raw_filters.items():
            if not isinstance(selected_raw, list) or not selected_raw:
                continue
            selected_vals = [str(v) for v in selected_raw]
            mapped_key = dim_keys_map.get(dim_key) or dim_key
            actual_dim = norm_to_actual.get(str(mapped_key)) or norm_to_actual.get(str(dim_key).casefold())
            if not actual_dim:
                continue
            col_text = f"TRIM(CAST({qi(actual_dim)} AS VARCHAR))"
            dim_meta = dims_by_key.get(str(dim_key)) or {}
            known_non_other = [
                str(v) for v in (dim_meta.get("values") or [])
                if str(v) not in {"Other", "(missing)"}
            ]
            include_other = "Other" in selected_vals
            include_missing = "(missing)" in selected_vals
            explicit_vals = [v for v in selected_vals if v not in {"Other", "(missing)"}]

            or_parts: list[str] = []
            if explicit_vals:
                placeholders = ", ".join("?" for _ in explicit_vals)
                or_parts.append(f"{col_text} IN ({placeholders})")
                params.extend(explicit_vals)
            if include_missing:
                or_parts.append(f"({qi(actual_dim)} IS NULL OR {col_text} = '' OR {col_text} = '(missing)')")
            if include_other:
                if known_non_other:
                    placeholders = ", ".join("?" for _ in known_non_other)
                    or_parts.append(
                        f"({qi(actual_dim)} IS NULL OR {col_text} = '' OR {col_text} NOT IN ({placeholders}))"
                    )
                    params.extend(known_non_other)
                else:
                    or_parts.append("1=1")
            if or_parts:
                where_clauses.append("(" + " OR ".join(or_parts) + ")")

        where_sql = f" WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        total_row = con.execute(f"SELECT COUNT(*)::BIGINT FROM {source_sql}{where_sql}", params).fetchone()
        total_rows = int(total_row[0] or 0) if total_row else 0

        order_sql = ""
        if sort_col and sort_col in ui_to_actual:
            direction = "DESC" if str(sort_dir or "").strip().casefold() == "desc" else "ASC"
            order_sql = f" ORDER BY {qi(ui_to_actual[sort_col])} {direction} NULLS LAST"

        select_sql = f"SELECT {', '.join(proj_exprs)} FROM {source_sql}{where_sql}{order_sql}"
        if is_csv:
            export_limit = 50_000
            rows_raw = con.execute(f"{select_sql} LIMIT ?", [*params, export_limit]).fetchall()
            import io
            buf = io.StringIO()
            writer = csv.writer(buf, lineterminator="\r\n")
            writer.writerow(valid_ui_cols)
            for r in rows_raw:
                writer.writerow([_formula_safe_csv_cell(_json_drilldown_cell(cell)) for cell in r])
            csv_bytes = ("\ufeff" + buf.getvalue()).encode("utf-8")
            return Response(
                content=csv_bytes,
                media_type="text/csv; charset=utf-8",
                headers={
                    "Content-Disposition": f'attachment; filename="datapilot_{run_id}_filtered.csv"',
                    "Cache-Control": "no-store",
                },
            )

        page_count = max(1, (total_rows + size_num - 1) // size_num)
        safe_page = min(page_num, page_count)
        offset = (safe_page - 1) * size_num
        rows_raw = con.execute(f"{select_sql} LIMIT ? OFFSET ?", [*params, size_num, offset]).fetchall()
        rows = [[_json_drilldown_cell(cell) for cell in row] for row in rows_raw]
        return {
            "total_rows": total_rows,
            "page": safe_page,
            "page_size": size_num,
            "page_count": page_count,
            "columns": valid_ui_cols,
            "rows": rows,
        }
    finally:
        con.close()


def _dashboard_model_signature(run_dir: Path) -> tuple[tuple[str, int, int], ...]:
    """Version the bounded model cache from its inputs without reading large artifact bodies."""
    names = (
        "interactive_dashboard.html", "dashboard_payload.json", "relational_analysis.json",
        "analyst_package_status.json", "metric_reconciliation_signoff.csv",
    )
    signature = []
    for name in names:
        try:
            info = (run_dir / name).stat()
            signature.append((name, int(info.st_mtime_ns), int(info.st_size)))
        except OSError:
            signature.append((name, -1, -1))
    return tuple(signature)


@lru_cache(maxsize=24)
def _cached_dashboard_model(
    run_path: str,
    exports_status: str,
    signature: tuple[tuple[str, int, int], ...],
    cache_policy: tuple[str, str],
) -> dict[str, Any]:
    from .dashboard_model import load_dashboard_model

    # The policy tuple participates in the cache key; the loader reads the same
    # environment settings when it applies its record and byte limits.
    _ = signature, cache_policy
    return load_dashboard_model(Path(run_path), exports_status=exports_status)


def _unwrap_chat_answer(value: Any) -> str:
    """Extract readable answer text from JSON-wrapped provider responses."""
    answer = unwrap_answer_text(value)
    # Some compatible providers double-escape newlines inside an otherwise valid JSON string.
    return answer.replace("\\r\\n", "\r\n").replace("\\n", "\n").replace("\\r", "\r").strip()


def _format_ask_period_response(answer: str, question: str) -> str:
    """Render ISO timestamps as readable periods for period and comparison questions."""
    if not re.search(r"\b(month|monthly|period|trend|compare|comparison|year[- ]over[- ]year|yoy|MoM|month[- ]over[- ]month)\b", question, re.I):
        return answer
    answer = re.sub(r"\b(\d{4})-(\d{2})-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b", r"\1-\2", answer)
    answer = re.sub(r"\b(\d{4})-(\d{2})-\d{2}\b", r"\1-\2", answer)
    comparison = re.search(r"\b(?:compare|comparison|trend|month[- ]over[- ]month|year[- ]over[- ]year|yoy|mom|period[- ]over[- ]period)\b", question, re.I)
    if comparison:
        answer = re.sub(r"(?im)^\s*\*{0,2}Top\s+\d+\s+[^\n*]+?\s+by\s+[^\n*]+?\*{0,2}\s*$", "Period comparison", answer, count=1)
    return answer


def _partial_period_notes(run_dir: Path) -> list[str]:
    """Read only explicit partial-period coverage notes from the bounded dashboard metadata."""
    try:
        payload = json.loads((run_dir / "dashboard_payload.json").read_text(encoding="utf-8"))
        caveats = (payload.get("metadata") or {}).get("caveats") or []
    except (OSError, ValueError, TypeError):
        return []
    return [
        str(item) for item in caveats
        if isinstance(item, str) and re.search(r"partial.period|observations through|observed data ends", item, re.I)
    ][:4]


def _surface_partial_period_note(answer: str, question: str, notes: list[str], evidence: dict[str, Any]) -> str:
    """Attach a sourced coverage caveat when the user asks about a sharp time-period move."""
    if not notes or not re.search(r"\b(drop|dropped|declin\w*|fell|fall\w*|decreas\w*|spike|month[- ]end|partial period)\b", question, re.I):
        return answer
    requested_period = re.search(r"\b(?:19|20)\d{2}-\d{2}\b", question)
    note = next((item for item in notes if not requested_period or requested_period.group(0) in item), None)
    if note is None:
        return answer
    if note.casefold() in answer.casefold():
        return answer
    evidence_rows = evidence.get("evidence", []) if isinstance(evidence, dict) else []
    coverage = next((item for item in evidence_rows if item.get("label") == "Observed partial-period coverage"), None)
    citation = f" [{coverage['id']}]" if coverage and coverage.get("id") else ""
    return answer.rstrip() + f"\n\nCoverage caveat: {note}{citation}."


def _ask_chat_timeout_fallback(request: ChatRequest) -> dict[str, Any] | JSONResponse:
    """Build a verified local summary when request work reaches its outer deadline."""
    requested_run_id = request.session_id or request.run_id
    if request.run_id and request.session_id and request.session_id != request.run_id and _RUN_ID_RE.fullmatch(request.session_id):
        return _chat_error(403, "session_run_mismatch", "Session run scope does not match requested run_id.")
    if not requested_run_id:
        return _chat_error(409, "no_active_run", "Upload and analyze a dataset before asking a question.")
    try:
        run_dir = _run_directory(requested_run_id)
    except HTTPException as exc:
        return _chat_error(exc.status_code, "run_not_found", str(exc.detail))

    evidence: dict[str, Any] = {"evidence": []}
    try:
        run_context = _cached_ask_run_context(
            *_ask_cache_scope(run_dir),
            str(run_dir),
            _metadata_fingerprint(run_dir),
        )
        summary = run_context.get("analysis_summary") or {}
        summary_kpis = _summary_kpi_facts(summary)
        if summary_kpis:
            evidence["evidence"].append({
                "id": "E1",
                "label": "Stored analysis summary KPIs",
                "facts": {
                    "verified_kpis": {
                        str(item["name"]): {
                            "value": item["value"],
                            **({"unit": item["unit"]} if item.get("unit") else {}),
                        }
                        for item in summary_kpis
                    },
                },
            })
        registry = run_context.get("metrics_registry") or {}
        if isinstance(registry, dict) and registry and not any(
            item.get("label") == "Persisted canonical metrics registry"
            for item in evidence.get("evidence", [])
            if isinstance(item, dict)
        ):
            evidence["evidence"].append({
                "id": f"E{len(evidence['evidence']) + 1}",
                "label": "Persisted canonical metrics registry",
                "facts": {
                    key: registry[key]
                    for key in ("canonical_revenue", "canonical_orders", "canonical_customers", "periods")
                    if key in registry
                },
            })
        audit_items = build_pipeline_audit_evidence(
            run_dir,
            summary=summary,
            quality=run_context.get("quality_report"),
            model_schema=run_context.get("model_schema"),
        )
        for item in audit_items:
            evidence["evidence"].append({
                "id": f"E{len(evidence['evidence']) + 1}",
                "label": item["label"],
                "facts": item["facts"],
            })
    except Exception:
        logger.exception("Could not prepare the stored Ask AI summary after timeout for run %s", run_dir.name)

    try:
        from agent.llm_router import configured_provider_credentials

        settings = load_settings(PROJECT_ROOT / ".env")
        if configured_provider_credentials(settings):
            return _chat_error(
                504,
                "llm_timeout",
                "Configured LLM providers timed out before producing a verified Ask AI answer.",
            )
    except Exception:
        pass

    return _deterministic_chat_fallback(
        run_dir.name,
        filter_internal_agent_columns(evidence),
        reason="The model did not finish in time, so here is the verified run summary.",
        question=request.question.strip(),
    )


ASK_CHAT_BACKEND_TIMEOUT_SECONDS = 45.0


def _with_ask_chat_timeout(handler: Any) -> Any:
    """Keep the HTTP response within the backend budget even on cold-run work."""
    @wraps(handler)
    async def bounded(*args: Any, **kwargs: Any) -> Any:
        request = kwargs.get("request") or (args[0] if args else None)
        try:
            return await asyncio.wait_for(handler(*args, **kwargs), timeout=ASK_CHAT_BACKEND_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            try:
                if isinstance(request, ChatRequest):
                    return await asyncio.to_thread(_ask_chat_timeout_fallback, request)
            except Exception:
                logger.exception("Ask AI timeout fallback failed")
            return {
                "answer": "I could not finish the model response. No verified run summary was available.",
                "provider": "deterministic DuckDB fallback",
                "model": None,
                "citations": [],
                "run_id": (request.session_id or request.run_id) if isinstance(request, ChatRequest) else None,
                "session_id": (request.session_id or request.run_id) if isinstance(request, ChatRequest) else None,
                "evidence": [],
                "charts": [],
                "insights": [],
                "error": None,
            }

    return bounded


_PURE_GREETING_RE = re.compile(
    r"^\s*(?:hi+|hey+|hello+|hola|yo+|sup|howdy|good\s+(?:morning|afternoon|evening)|"
    r"thanks?(?:\s+you)?|thank\s+you|ok(?:ay)?|cool|start|menu|help|\?+|"
    r"what\s+can\s+(?:you|i)\s+(?:do|ask)(?:\s+here)?\??|who\s+are\s+you\??|"
    r"please\s+respond\s+with\s+a\s+greeting\.?|"
    r"what\s+questions\s+can\s+i\s+ask\??)\s*[!.]*\s*$",
    re.IGNORECASE,
)
_ANALYTICAL_KEYWORD_RE = re.compile(
    r"\b(?:total|sum|average|mean|median|min|max|revenue|sales|gmv|freight|price|cost|profit|"
    r"orders?|customers?|states?|country|countries|city|cities|category|categories|"
    r"payment|review|reviews|score|sla|breach|delivery|late|delay|cohort|retention|"
    r"top\s+\d+|bottom\s+\d+|rank|trend|monthly|growth|compare|comparison|correlat\w*|"
    r"how\s+many|which\s+\w+|why\s+\w+|breakdown|percentage|percent|share|ratio)\b",
    re.IGNORECASE,
)
_METADATA_LOOKUP_RE = re.compile(
    r"\b(?:what\s+columns|list\s+columns|show\s+(?:the\s+)?(?:columns|schema|tables)|"
    r"model\s+schema|table\s+(?:list|names|schema)|column\s+(?:list|names|types)|"
    r"data\s+quality\s+score(?:card)?|dq\s+score(?:card)?|quality\s+scorecard|"
    r"metrics?\s+registry|registered\s+metrics?|canonical\s+metrics?\s+registry|"
    r"what\s+currency|which\s+currency|date\s+range\s+of\s+(?:the\s+)?dataset|"
    r"dataset\s+metadata|schema\s+summary|data\s+dictionary)\b",
    re.IGNORECASE,
)


def _classify_chat_intent(question: str) -> str:
    """Classify incoming /api/chat messages in <1ms before SQL generation."""
    cleaned = str(question or "").strip()
    if not cleaned:
        return "GREETING_OR_HELP"
    if _PURE_GREETING_RE.match(cleaned):
        return "GREETING_OR_HELP"
    if len(cleaned) <= 2 and not _ANALYTICAL_KEYWORD_RE.search(cleaned):
        return "GREETING_OR_HELP"
    if _METADATA_LOOKUP_RE.search(cleaned) and not re.search(
        r"\b(?:top\s+\d+|bottom\s+\d+|by\s+\w+|group\s+by|how\s+many|compare|trend|vs)\b",
        cleaned,
        re.IGNORECASE,
    ):
        return "METADATA_OR_REGISTRY_LOOKUP"
    return "ANALYTICAL_QUERY"


def _extract_suggested_questions(
    run_dir: Path,
    run_context: dict[str, Any],
    currency_code: str | None = None,
) -> list[str]:
    """Build 3 clickable analytical questions derived from the active run's insights.csv & registry."""
    suggestions: list[str] = []
    seen: set[str] = set()

    def _add(q: str) -> None:
        cleaned = re.sub(r"\[E\d+\]", "", str(q or ""))
        cleaned = re.sub(r"(?<=\d%)\d+\b", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            return
        if not cleaned.endswith("?"):
            cleaned += "?"
        key = cleaned.casefold()
        if key not in seen and len(cleaned) <= 140:
            seen.add(key)
            suggestions.append(cleaned)

    insights_csv = run_dir / "insights.csv"
    insights_rows: list[dict[str, str]] = []
    if insights_csv.is_file():
        try:
            with insights_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                insights_rows = list(csv.DictReader(handle))
        except (OSError, csv.Error):
            insights_rows = []

    registry = run_context.get("metrics_registry") if isinstance(run_context.get("metrics_registry"), dict) else {}
    canonical = registry.get("canonical_revenue") or {}
    metric_label = str(canonical.get("label") or "primary metric").strip()
    geo_shares = registry.get("geo_shares") or registry.get("country_shares") or {}
    geo_dim = str(geo_shares.get("dimension") or "").replace("_", " ").strip()
    repeat_reg = registry.get("repeat_customer_rate") if isinstance(registry.get("repeat_customer_rate"), dict) else {}
    repeat_display = str(repeat_reg.get("display") or "").strip()

    for row in insights_rows:
        if len(suggestions) >= 3:
            break
        cat = str(row.get("category") or "").strip().casefold()
        title = re.sub(r"(?<=\d%)\d+\b", "", re.sub(r"\[E\d+\]", "", str(row.get("title") or ""))).strip()
        finding = str(row.get("finding") or "").strip()
        if not title:
            continue
        if "segment" in cat or "pareto" in cat or "concentration" in cat:
            dim_name = geo_dim or "top segments"
            _add(f"Which {dim_name} values drive the highest share of {metric_label} ({title[:48]})")
        elif "trend" in cat or "season" in cat or "anomaly" in cat:
            _add(f"Explain the monthly trend and peak period for {metric_label}")
        elif "repeat" in title.casefold() or ("customer" in cat and "repeat" in finding.casefold()):
            rate_hint = f" (currently {repeat_display})" if repeat_display else ""
            _add(f"Why is the repeat customer rate{rate_hint} low and which segments retain best")
        elif "sla" in title.casefold() or "delivery" in title.casefold() or "review" in title.casefold() or "late" in finding.casefold():
            _add("How do delivery delays or SLA breaches impact outcomes and review scores")
        elif "freight" in title.casefold() or "cost" in title.casefold() or "risk" in cat:
            _add("Which segments show the highest cost or risk ratio relative to revenue")
        elif "overview" in cat:
            _add(f"What is the total {metric_label}" + (f" ({currency_code})" if currency_code else "") + " across eligible records")
        else:
            _add(f"Break down the key drivers behind {title[:72]}")

    if len(suggestions) < 3 and metric_label:
        _add(f"What is the total {metric_label}" + (f" in {currency_code}" if currency_code else ""))
    if len(suggestions) < 3 and geo_dim:
        _add(f"Show top 5 {geo_dim} by {metric_label}")
    if len(suggestions) < 3:
        _add(f"What are the top drivers and anomalies affecting {metric_label}")
    return suggestions[:3]


def _read_scorecard_rows(run_dir: Path, limit: int = 15) -> list[dict[str, Any]]:
    scorecard_path = run_dir / "data_quality_scorecard.csv"
    if not scorecard_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with scorecard_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                cleaned: dict[str, Any] = {}
                for k, v in row.items():
                    try:
                        cleaned[k] = float(v) if "." in str(v) else int(v)
                    except (TypeError, ValueError):
                        cleaned[k] = v
                rows.append(cleaned)
                if len(rows) >= limit:
                    break
    except (OSError, csv.Error):
        return []
    return rows


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        jsonable_encoder(_strict_json_value(payload)),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    return f"event: {event}\ndata: {encoded}\n\n"


@app.post("/api/chat", response_model=ChatResponse)
@_with_ask_chat_timeout
async def chat_dataset(request: ChatRequest, http_request: Request) -> Any:
    """Answer using fast-path intent classification, DuckDB SQL, LLM synthesis, and optional SSE streaming."""
    question = request.question.strip()
    if not question:
        return _chat_error(422, "invalid_question", "Enter a message or question.")
    requested_run_id = request.session_id or request.run_id
    if request.run_id and request.session_id and request.session_id != request.run_id and _RUN_ID_RE.fullmatch(request.session_id):
        return _chat_error(403, "session_run_mismatch", "Session run scope does not match requested run_id.")
    if not requested_run_id:
        return _chat_error(409, "no_active_run", "Upload and analyze a dataset before asking a question.")
    try:
        run_dir = _run_directory(requested_run_id)
    except HTTPException as exc:
        return _chat_error(exc.status_code, "run_not_found", str(exc.detail))

    parquet_path = run_dir / "master_analytics.parquet"
    if not parquet_path.exists():
        return _chat_error(409, "analytics_data_missing", "This run has no generated Parquet analytics table. Start a new analysis before using Ask AI.")

    accept_header = str(http_request.headers.get("accept", "") or "").casefold()
    wants_stream = bool(getattr(request, "stream", False)) or ("text/event-stream" in accept_header)
    settings = load_settings(PROJECT_ROOT / ".env")
    dataset_sources = _ask_dataset_sources(run_dir)
    intent = _classify_chat_intent(question)
    normalized_question = re.sub(r"\s+", " ", question).strip().casefold()
    scope_ws, _ = _ask_cache_scope(run_dir)
    cache_key = CHAT_RESPONSE_CACHE.key(f"{scope_ws}:{run_dir.name}", normalized_question)

    async def _run_pipeline_turn(emit_stage: Any | None = None) -> dict[str, Any]:
        cached = CHAT_RESPONSE_CACHE.get(cache_key)
        if cached is not None:
            _remember_chat_follow_up(request.session_id, run_dir.name, question)
            return cached

        resolved_question = _resolve_chat_follow_up(question, run_dir.name, request.session_id)
        if emit_stage:
            await emit_stage("routing", "Routing query...")

        metadata_fingerprint = _metadata_fingerprint(run_dir)
        parquet_fingerprint = _parquet_fingerprint(parquet_path)
        run_context = _cached_ask_run_context(*_ask_cache_scope(run_dir), str(run_dir), metadata_fingerprint)
        registry = run_context.get("metrics_registry") or {}
        relational = run_context.get("relational_analysis") or {}
        summary = run_context.get("analysis_summary") or {}

        # Determine locked currency/unit only when dataset metadata declares or infers a currency
        canonical_rev = registry.get("canonical_revenue") if isinstance(registry, dict) else {}
        raw_rel_currency = relational.get("currency") if isinstance(relational, dict) else None
        currency: dict[str, Any] | None = None
        if isinstance(canonical_rev, dict) and canonical_rev.get("currency_code"):
            currency = {
                "code": str(canonical_rev["currency_code"]).upper(),
                "symbol": canonical_rev.get("currency_symbol") or (raw_rel_currency.get("symbol") if isinstance(raw_rel_currency, dict) else None),
            }
        elif isinstance(raw_rel_currency, dict) and str(raw_rel_currency.get("code") or "").strip():
            currency = dict(raw_rel_currency)
        if isinstance(currency, dict):
            from .currency import dashboard_currency
            currency = dashboard_currency(currency)
        is_mixed_unconverted_chat = bool(isinstance(registry, dict) and registry.get("mixed_currency") and not registry.get("fx_converted"))
        if is_mixed_unconverted_chat:
            currency = None
        currency_code = str(currency.get("code") or "").strip().upper() if isinstance(currency, dict) else ""
        currency_symbol = str(currency.get("symbol") or "").strip() if isinstance(currency, dict) else ""
        mixed_chat_codes = [str(c).upper() for c in (registry.get("currencies") or []) if c] if is_mixed_unconverted_chat else []
        currency_instruction = (
            f"CRITICAL: Dataset contains MIXED UNCONVERTED CURRENCIES ({', '.join(mixed_chat_codes) or 'multiple'}). "
            "NEVER combine or sum amounts across currencies into a single scalar total; always report amounts strictly partitioned by currency using verified currency_partitions or SQL GROUP BY currency."
            if is_mixed_unconverted_chat
            else (
                f"CRITICAL: Dataset currency is {currency_code}"
                + (f" ({currency_symbol})" if currency_symbol else "")
                + (". NEVER output $ or USD." if currency_code != "USD" else ". Format USD amounts with $.")
                if currency_code
                else "Dataset metric unit is numeric/count unless otherwise indicated."
            )
        )
        suggested_questions = _extract_suggested_questions(run_dir, run_context, currency_code or None)

        # ---- Fast Path 1: GREETING_OR_HELP (<300ms target, zero SQL) ----
        if intent == "GREETING_OR_HELP":
            if emit_stage:
                await emit_stage("synthesizing", "Synthesizing dataset overview...")
            periods = (registry.get("periods") or {}) if isinstance(registry, dict) else {}
            canonical_orders = registry.get("canonical_orders") if isinstance(registry, dict) else None
            canonical_customers = registry.get("canonical_customers") if isinstance(registry, dict) else None
            orders_val = canonical_orders.get("value") if isinstance(canonical_orders, dict) else canonical_orders
            row_count_val = (
                orders_val
                or summary.get("source_rows")
                or summary.get("rows_analysed")
                or summary.get("rows_analyzed")
                or summary.get("total_rows")
            )
            date_range = None
            obs_start = periods.get("observation_start")
            obs_end = periods.get("observation_end")
            if obs_start and obs_end:
                date_range = f"{str(obs_start)[:10]} to {str(obs_end)[:10]}"
            else:
                period_vals = periods.get("values") or periods.get("complete_periods") or periods.get("all_periods") or []
                if isinstance(period_vals, list) and period_vals:
                    first_p = period_vals[0].get("period") or period_vals[0].get("label") if isinstance(period_vals[0], dict) else None
                    last_p = period_vals[-1].get("period") or period_vals[-1].get("label") if isinstance(period_vals[-1], dict) else None
                    if first_p and last_p:
                        date_range = f"{first_p} to {last_p}"
            primary_kpi_label = str(canonical_rev.get("label") or "").strip() if isinstance(canonical_rev, dict) else ""
            primary_kpi_val = canonical_rev.get("value") if isinstance(canonical_rev, dict) else None
            currency_partitions = (registry.get("currency_partitions") or []) if isinstance(registry, dict) else []
            primary_kpi_display: str | None = None
            if primary_kpi_val is not None and isinstance(primary_kpi_val, (int, float)):
                sym_or_code = (f"{currency_symbol} " if currency_symbol else (f"{currency_code} " if currency_code else ""))
                primary_kpi_display = f"{sym_or_code}{float(primary_kpi_val):,.2f}".strip()
            elif currency_partitions:
                part_strs = [
                    f"{str(p.get('currency_code') or 'UNSPECIFIED')} {float(p.get('eligible_total') or 0.0):,.2f}"
                    for p in currency_partitions
                    if isinstance(p, dict) and p.get("eligible_total") is not None
                ]
                if part_strs:
                    primary_kpi_display = "; ".join(part_strs) + " (partitioned by currency)"
            cust_count_val = canonical_customers.get("value") if isinstance(canonical_customers, dict) else None
            source_table_count = _overview_source_table_count(run_context, dataset_sources)
            overview_facts: dict[str, Any] = {
                "row_count": int(row_count_val) if isinstance(row_count_val, (int, float)) else row_count_val,
                "entity_count": int(cust_count_val) if isinstance(cust_count_val, (int, float)) else cust_count_val,
                "entity_label": str(canonical_customers.get("label") or "unique entities") if isinstance(canonical_customers, dict) else "unique entities",
                "record_label": str(canonical_orders.get("label") or "records") if isinstance(canonical_orders, dict) else "records",
                "date_range": date_range or "not specified",
                "currency_code": currency_code or ("MIXED" if registry.get("mixed_currency") else "numeric/count"),
                "currency_symbol": currency_symbol or None,
                "table_count": source_table_count,
                "source_table_count": source_table_count,
                "primary_metric": primary_kpi_label or None,
                "primary_metric_display": primary_kpi_display,
                "suggested_questions": suggested_questions,
            }
            ev_list = [{"id": "E1", "label": "Active dataset overview", "facts": overview_facts}]
            greeting_ev = {
                "currency": currency,
                "currency_instruction": currency_instruction,
                "evidence": ev_list,
                "metrics_registry": {
                    key: registry[key]
                    for key in ("canonical_revenue", "canonical_orders", "canonical_customers", "currency_partitions")
                    if isinstance(registry, dict) and key in registry
                },
            }
            greeting_ev["_verified_numeric_values"] = [
                format(value, "f") for value in sorted(_harvest_all_context_numbers(greeting_ev))
            ]
            greeting_ctx_json = json.dumps(
                {
                    "question_evidence": ev_list,
                    "dataset_overview": overview_facts,
                    "currency": currency,
                    "currency_instruction": currency_instruction,
                    "instruction": (
                        "Respond warmly and concisely in 2-3 sentences introducing the active dataset "
                        "(row/entity count, source_table_count source table(s) if > 1, date range if known, "
                        "primary verified KPI with units, and detected currency/unit) and list 3 grounded example questions. Cite [E1]."
                    ),
                },
                ensure_ascii=False,
                default=str,
                allow_nan=False,
            )
            import inspect as _inspect_greet
            route_params = _inspect_greet.signature(route_dataset_chat).parameters
            greet_kwargs: dict[str, Any] = {}
            if "task" in route_params:
                greet_kwargs["task"] = "fast"
            ans_text = ""
            prov_name = "fast-greeting"
            model_name: str | None = None
            try:
                greet_res = await asyncio.wait_for(
                    route_dataset_chat(resolved_question, greeting_ctx_json, settings, **greet_kwargs),
                    timeout=8.0,
                )
                cand = _unwrap_chat_answer(greet_res.get("answer"))
                cand_low = str(cand or "").casefold()
                is_abstention = (
                    str(greet_res.get("provider") or "").casefold() == "local-deterministic"
                    or any(tok in cand_low for tok in (
                        "no external llm", "not configured", "cannot verify", "cannot answer",
                        "could not finish", "no matching aggregate", "abstain", "ask a specific analytical",
                    ))
                )
                if cand and not is_abstention and not unverified_numeric_claims(re.sub(r"\[E\d+\]", "", cand), greeting_ev, allow_rounding=True, question=resolved_question):
                    ans_text = cand
                    if not re.search(r"\[(E\d+)\]", ans_text):
                        ans_text = ans_text.rstrip() + " [E1]"
                    prov_name = str(greet_res.get("provider") or "fast-greeting")
                    model_name = greet_res.get("model")
            except Exception:
                ans_text = ""
            if not ans_text:
                row_txt = f"{int(overview_facts['row_count']):,}" if isinstance(overview_facts.get("row_count"), int) else "the active"
                rec_lbl = str(overview_facts.get("record_label") or "records").lower()
                ent_txt = (
                    f" and **{int(overview_facts['entity_count']):,} {str(overview_facts['entity_label']).lower()}**"
                    if isinstance(overview_facts.get("entity_count"), int) and int(overview_facts["entity_count"]) > 0
                    else ""
                )
                tbl_txt = (
                    f" across **{int(overview_facts['source_table_count'])} source table(s)**"
                    if int(overview_facts.get("source_table_count") or 0) > 1
                    else ""
                )
                date_txt = f" spanning **{date_range}**" if date_range else ""
                kpi_txt = (
                    f" Verified headline **{primary_kpi_label or 'Primary Metric'}**: **{primary_kpi_display}**."
                    if primary_kpi_display
                    else ""
                )
                cur_txt = f" (currency: **{overview_facts['currency_code']}**)" if overview_facts.get("currency_code") not in {None, "", "numeric/count"} and not primary_kpi_display else ""
                ans_text = (
                    f"Hello! I am ready to answer questions on your dataset covering **{row_txt} {rec_lbl}**{ent_txt}{tbl_txt}{date_txt}{cur_txt}.{kpi_txt} [E1]\n\n"
                    f"Try one of these grounded questions:\n" + "\n".join(f"- {q}" for q in suggested_questions)
                )
            cites = list(dict.fromkeys(re.findall(r"\[(E\d+)\]", ans_text))) or ["E1"]
            out_payload = {
                "answer": ans_text,
                "provider": prov_name,
                "model": model_name,
                "active_provider_model": f"{prov_name}:{model_name or 'fast'}",
                "intent": intent,
                "suggested_questions": suggested_questions,
                "citations": cites,
                "run_id": run_dir.name,
                "session_id": run_dir.name,
                "evidence": ev_list,
                "charts": [],
                "insights": [],
                "error": None,
            }
            _remember_chat_follow_up(request.session_id, run_dir.name, question)
            CHAT_RESPONSE_CACHE.set(cache_key, out_payload)
            return out_payload

        # ---- Fast Path 2: METADATA_OR_REGISTRY_LOOKUP (zero SQL, LLM natural phrasing) ----
        if intent == "METADATA_OR_REGISTRY_LOOKUP":
            if emit_stage:
                await emit_stage("synthesizing", "Reading metadata registry...")
            scorecard_rows = _read_scorecard_rows(run_dir)
            model_schema = run_context.get("model_schema") or {}
            meta_ev: list[dict[str, Any]] = [
                {
                    "id": "E1",
                    "label": "Canonical metrics registry",
                    "facts": registry if isinstance(registry, dict) else {},
                },
                {
                    "id": "E2",
                    "label": "Data quality scorecard",
                    "facts": {"scorecard": scorecard_rows},
                },
                {
                    "id": "E3",
                    "label": "Model schema catalog",
                    "facts": {
                        "fact_table": model_schema.get("factTable"),
                        "tables": [
                            {"name": t.get("name"), "rows": t.get("rows"), "columns": [c.get("name") for c in (t.get("columns") or [])[:40]]}
                            for t in (model_schema.get("tables") or []) if isinstance(t, dict)
                        ],
                        "relationships": model_schema.get("relationships", [])[:20],
                    },
                },
            ]
            meta_wrapper: dict[str, Any] = {
                "currency": currency,
                "currency_instruction": currency_instruction,
                "evidence": meta_ev,
                "metrics_registry": registry,
            }
            meta_wrapper["_verified_numeric_values"] = [
                format(v, "f") for v in sorted(_harvest_all_context_numbers(meta_wrapper))
            ]
            meta_ctx_json = json.dumps(
                {
                    "question_evidence": meta_ev,
                    "currency": currency,
                    "currency_instruction": currency_instruction,
                },
                ensure_ascii=False,
                default=str,
                allow_nan=False,
            )
            import inspect as _inspect_meta
            route_params = _inspect_meta.signature(route_dataset_chat).parameters
            meta_kwargs: dict[str, Any] = {}
            if "task" in route_params:
                meta_kwargs["task"] = "fast"
            try:
                meta_res = await asyncio.wait_for(
                    route_dataset_chat(resolved_question, meta_ctx_json, settings, **meta_kwargs),
                    timeout=12.0,
                )
                ans = _unwrap_chat_answer(meta_res.get("answer"))
                if ans and not unverified_numeric_claims(re.sub(r"\[E\d+\]", "", ans), meta_wrapper, allow_rounding=True, question=resolved_question):
                    cites = list(dict.fromkeys(re.findall(r"\[(E\d+)\]", ans))) or ["E1"]
                    out_payload = {
                        "answer": ans,
                        "provider": str(meta_res.get("provider") or "configured provider"),
                        "model": meta_res.get("model"),
                        "active_provider_model": str(meta_res.get("active_provider_model") or f"{meta_res.get('provider')}:{meta_res.get('model')}"),
                        "intent": intent,
                        "suggested_questions": suggested_questions,
                        "citations": cites,
                        "run_id": run_dir.name,
                        "session_id": run_dir.name,
                        "evidence": meta_ev,
                        "charts": [],
                        "insights": [],
                        "error": None,
                    }
                    _remember_chat_follow_up(request.session_id, run_dir.name, question)
                    CHAT_RESPONSE_CACHE.set(cache_key, out_payload)
                    return out_payload
            except Exception:
                pass
            # If metadata lookup couldn't be synthesized by LLM cleanly, fall through cleanly to standard analytical path!

        # ---- Standard ANALYTICAL_QUERY Path ----
        evidence_inner: dict[str, Any] = {"evidence": []}
        try:
            evidence_task = asyncio.to_thread(
                _cached_question_evidence,
                run_dir.name,
                str(parquet_path.resolve()),
                parquet_fingerprint,
                normalized_question,
            )
            context_task = asyncio.to_thread(
                _cached_ask_dataset_context,
                *_ask_cache_scope(run_dir),
                str(run_dir),
                str(parquet_path.resolve()),
                parquet_fingerprint,
                metadata_fingerprint,
                False,
                tuple(
                    (name, str(path), _parquet_fingerprint(path))
                    for name, path in dataset_sources.items()
                    if name != "active_dataset"
                ),
            )
            evidence_inner, compact_context = await asyncio.gather(evidence_task, context_task)
            compact_context = copy.deepcopy(compact_context)
            evidence_inner = json.loads(json.dumps(evidence_inner, ensure_ascii=False, allow_nan=False))
            if currency_code:
                evidence_inner["currency"] = currency
            else:
                evidence_inner.pop("currency", None)
            summary_kpis = _summary_kpi_facts(run_context["analysis_summary"])
            if summary_kpis:
                evidence_inner.setdefault("evidence", []).append({
                    "id": f"E{len(evidence_inner.get('evidence', [])) + 1}",
                    "label": "Stored analysis summary KPIs",
                    "facts": {"kpis": summary_kpis},
                })

            if build_pipeline_audit_evidence is _DEFAULT_BUILD_PIPELINE_AUDIT_EVIDENCE:
                audit_items = copy.deepcopy(_cached_ask_pipeline_audit_evidence(
                    *_ask_cache_scope(run_dir),
                    str(run_dir),
                    metadata_fingerprint,
                ))
            else:
                audit_items = build_pipeline_audit_evidence(
                    run_dir,
                    summary=run_context.get("analysis_summary"),
                    quality=run_context.get("quality_report"),
                    model_schema=run_context.get("model_schema"),
                )
            for item in audit_items:
                evidence_inner.setdefault("evidence", []).append({
                    "id": f"E{len(evidence_inner.get('evidence', [])) + 1}",
                    "label": item["label"],
                    "facts": item["facts"],
                })
            if isinstance(registry, dict) and registry:
                evidence_inner.setdefault("evidence", []).append({
                    "id": f"E{len(evidence_inner.get('evidence', [])) + 1}",
                    "label": "Persisted canonical metrics registry",
                    "facts": {
                        key: registry[key]
                        for key in (
                            "canonical_revenue", "canonical_orders", "canonical_customers",
                            "periods", "custom_kpis",
                            "mixed_currency", "fx_converted", "currencies",
                            "currency_partitions", "mixed_currency_warnings",
                        )
                        if key in registry
                    },
                })
            metric_verification = run_context.get("metric_verification") or {}
            if metric_verification:
                verification_items: list[dict[str, Any]] = []
                if isinstance(metric_verification, dict):
                    candidates = metric_verification.get("tables") or {}
                    if isinstance(candidates, dict):
                        verification_items = [
                            {
                                "table": str(name),
                                "metric_name": value.get("metric_name"),
                                "reportable": value.get("reportable"),
                                "status": value.get("status"),
                                "findings": value.get("findings", [])[:5] if isinstance(value.get("findings"), list) else [],
                            }
                            for name, value in candidates.items()
                            if isinstance(value, dict)
                        ]
                    if not verification_items:
                        verification_items = [{
                            key: metric_verification.get(key)
                            for key in ("metric_name", "reportable", "status", "findings")
                            if key in metric_verification
                        }]
                evidence_inner.setdefault("evidence", []).append({
                    "id": f"E{len(evidence_inner.get('evidence', [])) + 1}",
                    "label": "Metric verification and reportability",
                    "facts": {"metrics": verification_items[:10]},
                })
            cohort_rfm = run_context.get("cohort_rfm") or {}
            rfm = cohort_rfm.get("rfm") if isinstance(cohort_rfm, dict) else None
            if isinstance(rfm, dict):
                evidence_inner.setdefault("evidence", []).append({
                    "id": f"E{len(evidence_inner.get('evidence', [])) + 1}",
                    "label": "Cohort and RFM analysis",
                    "facts": {
                        "status": cohort_rfm.get("status"),
                        "reason": cohort_rfm.get("reason"),
                        "summary": rfm.get("summary"),
                        "segments": rfm.get("segments"),
                        "retention": cohort_rfm.get("retention"),
                        "caveats": cohort_rfm.get("caveats", []),
                    },
                })
            coverage_notes = _partial_period_notes(run_dir)
            if coverage_notes:
                evidence_inner.setdefault("evidence", []).append({
                    "id": f"E{len(evidence_inner.get('evidence', [])) + 1}",
                    "label": "Observed partial-period coverage",
                    "facts": {"coverage_notes": coverage_notes},
                })
            from agent.llm_router import (
                MAX_ASK_AI_ANSWER_ROUTING_SECONDS,
                OLLAMA_LOCAL_ANSWER_TIMEOUT_SECONDS,
                _ask_ai_routing_budget_seconds,
                _ollama_explicitly_suppressed,
                configured_provider_credentials,
            )

            answer_default_budget = (
                OLLAMA_LOCAL_ANSWER_TIMEOUT_SECONDS
                if (not configured_provider_credentials(settings) and not _ollama_explicitly_suppressed(settings))
                else MAX_ASK_AI_ANSWER_ROUTING_SECONDS
            )
            routing_deadline = time.monotonic() + _ask_ai_routing_budget_seconds(
                settings,
                answer_default_budget,
            )
            if emit_stage:
                await emit_stage("duckdb", "Querying DuckDB...")
            try:
                live_query = await asyncio.to_thread(
                    _ask_live_query,
                    resolved_question,
                    run_dir.name,
                    dataset_sources if len(dataset_sources) > 1 else parquet_path.resolve(),
                    compact_context,
                    evidence_inner,
                    settings,
                    run_context.get("metrics_registry"),
                    allow_row_count_query=True,
                    routing_deadline=routing_deadline,
                )
            except Exception:
                logger.exception("Could not run a live Ask AI query for run %s", run_dir.name)
                live_query = {"status": "failed"}
            if live_query and live_query.get("error") == "read_only_sql_blocked":
                return {
                    "answer": str(live_query.get("refusal") or "Read-only guard: data-modification and DDL statements are blocked."),
                    "provider": "read-only-sql-guard",
                    "model": None,
                    "intent": intent,
                    "suggested_questions": suggested_questions,
                    "citations": [],
                    "run_id": run_dir.name,
                    "session_id": run_dir.name,
                    "evidence": evidence_inner.get("evidence", []),
                    "charts": [],
                    "insights": [],
                    "error": None,
                }
            if live_query and live_query.get("status") == "schema_refusal":
                return {
                    "answer": str(live_query.get("message") or "The active dataset does not support this request."),
                    "provider": "schema-validation",
                    "model": None,
                    "intent": intent,
                    "suggested_questions": suggested_questions,
                    "citations": [],
                    "run_id": run_dir.name,
                    "session_id": run_dir.name,
                    "evidence": evidence_inner.get("evidence", []),
                    "charts": [],
                    "insights": [],
                    "error": None,
                }
            if live_query and live_query.get("status") == "unavailable" and live_query.get("intent") == "statistical_unavailable":
                return {
                    "answer": str(
                        live_query.get("message")
                        or "No precomputed statistical significance, driver, or correlation artifact was found, and a safe DuckDB query could not be generated for this question."
                    ),
                    "provider": "statistical-guard",
                    "model": None,
                    "intent": intent,
                    "suggested_questions": suggested_questions,
                    "citations": [],
                    "run_id": run_dir.name,
                    "session_id": run_dir.name,
                    "evidence": evidence_inner.get("evidence", []),
                    "charts": [],
                    "insights": [],
                    "error": None,
                }
            if live_query and live_query.get("status") == "ok":
                live_query = _enrich_entity_labels(run_dir, live_query)
                live_query = _prepare_top_n_query_result(resolved_question, live_query)
                plan_meta = live_query.get("plan") if isinstance(live_query.get("plan"), dict) else {}
                live_facts: dict[str, Any] = {
                    "columns": live_query.get("columns", []),
                    "rows": live_query.get("rows", []),
                    "truncated": live_query.get("truncated", False),
                }
                canonical_orders_info = (run_context.get("metrics_registry") or {}).get("canonical_orders")
                if isinstance(canonical_orders_info, dict) and canonical_orders_info.get("value") is not None:
                    excl_statuses = [str(s).strip() for s in (canonical_orders_info.get("excluded_statuses") or []) if str(s).strip()]
                    if {"canceled", "cancelled"} <= {s.casefold() for s in excl_statuses}:
                        excl_statuses = [s for s in excl_statuses if s.casefold() != "cancelled"]
                    if len(excl_statuses) == 2:
                        excl_phrase = f"{excl_statuses[0]} and {excl_statuses[1]} orders"
                    elif len(excl_statuses) > 2:
                        excl_phrase = f"{', '.join(excl_statuses[:-1])}, and {excl_statuses[-1]} orders"
                    elif len(excl_statuses) == 1:
                        excl_phrase = f"{excl_statuses[0]} orders"
                    else:
                        excl_phrase = ""
                    live_facts["population_scope"] = (
                        f"n = {int(canonical_orders_info['value']):,} eligible records"
                        + (f" (excluding {excl_phrase})" if excl_phrase else "")
                    )
                if plan_meta:
                    live_facts["intent"] = plan_meta.get("intent")
                    live_facts["title"] = plan_meta.get("title")
                    live_facts["unit_hint"] = plan_meta.get("unit_hint")
                    for metadata_key in (
                        "unit_hints", "source_columns", "primary_metric_column", "period_completeness",
                        "prev_period", "curr_period", "cutoff_periods", "total_eligible_value",
                        "denominator_label", "denominator_note", "dimension",
                    ):
                        if plan_meta.get(metadata_key) is not None:
                            live_facts[metadata_key] = plan_meta[metadata_key]
                if live_query.get("top_n_summary"):
                    live_facts["top_n_summary"] = live_query["top_n_summary"]
                if live_query.get("canonical_metrics"):
                    live_facts["canonical_metrics"] = live_query["canonical_metrics"]
                if plan_meta.get("answer_summary") and not re.search(r"\d", str(plan_meta["answer_summary"])):
                    live_facts["summary_hint"] = str(plan_meta["answer_summary"])[:300]
                if plan_meta.get("unit_hints"):
                    live_facts["unit_hints"] = plan_meta["unit_hints"]
                evidence_inner.setdefault("evidence", []).append({
                    "id": f"E{len(evidence_inner.get('evidence', [])) + 1}",
                    "label": "Live DuckDB analytical query result",
                    "facts": live_facts,
                })
            # Resolve env DATAPILOT_CURRENCY for verifier metadata when dataset metadata omitted currency,
            # while only stamping it into LLM prompt context when the query/result itself is monetary.
            from .currency import dashboard_currency as _dash_cur
            env_currency = _dash_cur(None) if (not currency_code and not is_mixed_unconverted_chat) else None
            verifier_currency = currency if currency_code else (
                env_currency if isinstance(env_currency, dict) and str(env_currency.get("code") or "").strip() else None
            )
            prompt_uses_env_currency = bool(
                verifier_currency
                and not currency_code
                and live_query
                and live_query.get("status") == "ok"
                and _ask_context_uses_currency(resolved_question, live_query)
            )
            if prompt_uses_env_currency and isinstance(verifier_currency, dict):
                currency = verifier_currency
                currency_code = str(currency["code"]).strip().upper()
                currency_symbol = str(currency.get("symbol") or "").strip()
                currency_instruction = (
                    f"CRITICAL: Dataset currency is {currency_code}"
                    + (f" ({currency_symbol})" if currency_symbol else "")
                    + (". NEVER output $ or USD." if currency_code != "USD" else ". Format USD amounts with $.")
                )
            evidence_inner = filter_internal_agent_columns(evidence_inner)
            evidence_inner["_verified_active_run_context"] = _verified_active_run_context_facts(
                compact_context.get("context")
            )
            if verifier_currency:
                evidence_inner["currency"] = verifier_currency
            else:
                evidence_inner.pop("currency", None)
            if isinstance(compact_context.get("context"), dict):
                if currency_code:
                    compact_context["context"]["currency"] = {
                        **currency,
                        "usage": currency_instruction,
                    }
                    compact_context["context"]["currency_instruction"] = currency_instruction
                else:
                    compact_context["context"].pop("currency", None)
                    compact_context["context"].pop("currency_instruction", None)
            provider_context = context_with_question_evidence(
                compact_context["context"], evidence_inner, question=resolved_question
            )
            try:
                prompt_context = json.loads(provider_context)
            except (TypeError, json.JSONDecodeError):
                prompt_context = provider_context
            _duckdb_ev = [
                item for item in (evidence_inner.get("evidence") or [])
                if isinstance(item, dict)
                and item.get("label") not in {
                    "Stored analysis summary KPIs",
                    "Metric verification and reportability",
                    "Cohort and RFM analysis",
                    "Observed partial-period coverage",
                }
                and not str(item.get("label") or "").startswith("Pipeline ")
            ]
            _duckdb_stats = (compact_context.get("context") or {}).get("numeric_statistics") if isinstance(compact_context.get("context"), dict) else None
            verification_payload = {
                "metrics_registry": registry,
                **({"currency": currency} if currency_code else {}),
                "query_result": live_query,
                "duckdb_evidence": _duckdb_ev,
                **({"duckdb_numeric_statistics": _duckdb_stats} if _duckdb_stats else {}),
            }
            evidence_inner["_strict_registry_sql_lock"] = True
            evidence_inner["_verified_prompt_numeric_context"] = verification_payload
            evidence_inner["_verified_numeric_values"] = [
                format(value, "f")
                for value in sorted(_harvest_all_context_numbers(verification_payload))
            ]
        except FileNotFoundError:
            return _chat_error(409, "analytics_data_missing", "This run has no generated Parquet analytics table. Start a new analysis before using Ask AI.")
        except Exception:
            logger.exception("Could not prepare Ask AI context for run %s", run_dir.name)
            from agent.llm_router import configured_provider_credentials

            if configured_provider_credentials(settings):
                return _chat_error(500, "context_preparation_error", "Could not prepare Ask AI context for this dataset run.")
            try:
                run_context_fb = _cached_ask_run_context(
                    *_ask_cache_scope(run_dir),
                    str(run_dir),
                    _metadata_fingerprint(run_dir),
                )
                summary_kpis = _summary_kpi_facts(run_context_fb.get("analysis_summary") or {})
                if summary_kpis:
                    evidence_inner["evidence"].append({
                        "id": "E1",
                        "label": "Stored analysis summary KPIs",
                        "facts": {"kpis": summary_kpis},
                    })
                audit_items = build_pipeline_audit_evidence(
                    run_dir,
                    summary=run_context_fb.get("analysis_summary"),
                    quality=run_context_fb.get("quality_report"),
                    model_schema=run_context_fb.get("model_schema"),
                )
                for item in audit_items[:9]:
                    evidence_inner["evidence"].append({
                        "id": f"E{len(evidence_inner['evidence']) + 1}",
                        "label": item["label"],
                        "facts": item["facts"],
                    })
            except Exception:
                logger.exception("Could not load stored Ask AI fallback evidence for run %s", run_dir.name)
            fallback = _deterministic_chat_fallback(
                run_dir.name,
                filter_internal_agent_columns(evidence_inner),
                reason="I could not prepare the full Ask AI context, so I am using stored run evidence.",
                question=resolved_question,
            )
            fallback["intent"] = intent
            fallback["suggested_questions"] = suggested_questions
            CHAT_RESPONSE_CACHE.set(cache_key, fallback)
            return fallback

        from agent.llm_router import configured_provider_credentials
        import inspect as _inspect

        if emit_stage:
            await emit_stage("synthesizing", "Synthesizing answer...")

        has_configured_llm = bool(configured_provider_credentials(settings))
        evidence_ids = {str(item.get("id")) for item in evidence_inner.get("evidence", []) if item.get("id")}
        no_evidence_phrases = r"\b(?:not enough evidence|cannot determine|does not contain|is not available|not available from this data)\b"

        def _prepare_verified_chat_answer(raw_result: dict[str, Any]) -> tuple[str, list[str], list[str], str | None]:
            candidate_ans = _unwrap_chat_answer(raw_result.get("answer"))
            candidate_ans = _format_ask_period_response(candidate_ans, resolved_question)
            candidate_ans = _surface_partial_period_note(candidate_ans, resolved_question, _partial_period_notes(run_dir), evidence_inner)
            candidate_ans = _ensure_mom_drivers_answer(candidate_ans, resolved_question, live_query, evidence_inner)
            candidate_ans = _unwrap_chat_answer(candidate_ans)
            if candidate_ans.lstrip().startswith("{") or re.search(r'"answer"\s*:', candidate_ans):
                m_json = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', candidate_ans, re.DOTALL)
                if m_json:
                    try:
                        candidate_ans = json.loads(f'"{m_json.group(1)}"').strip()
                    except json.JSONDecodeError:
                        candidate_ans = m_json.group(1).replace("\\n", "\n").replace('\\"', '"').strip()
            if not candidate_ans or candidate_ans.lstrip().startswith("{") or re.search(r'"answer"\s*:', candidate_ans):
                return "", [], [], "malformed_or_empty_response"

            cites = list(dict.fromkeys(re.findall(r"\[(E\d+)\]", candidate_ans)))
            if any(citation not in evidence_ids for citation in cites):
                candidate_ans = re.sub(
                    r"\[E\d+\]",
                    lambda m: m.group(0) if m.group(0)[1:-1] in evidence_ids else "",
                    candidate_ans,
                ).strip()
                cites = list(dict.fromkeys(re.findall(r"\[(E\d+)\]", candidate_ans)))
            if evidence_ids and not cites and not re.search(no_evidence_phrases, candidate_ans, re.IGNORECASE):
                first_id = sorted(evidence_ids, key=lambda x: int(x[1:]) if x[1:].isdigit() else 999)[0]
                candidate_ans = candidate_ans.rstrip() + f" [{first_id}]"
                cites = [first_id]

            answer_without_cites = re.sub(r"\[E\d+\]", "", candidate_ans)
            if raw_result.get("provider") in {"local-deterministic-sql", "local-deterministic"}:
                return candidate_ans, cites, [], None
            rejected = unverified_numeric_claims(
                answer_without_cites, evidence_inner, allow_rounding=True, question=resolved_question,
            )
            return candidate_ans, cites, rejected, None

        route_parameters = _inspect.signature(route_dataset_chat).parameters
        accepts_route_kwargs = any(
            parameter.kind == _inspect.Parameter.VAR_KEYWORD
            for parameter in route_parameters.values()
        )
        route_kwargs: dict[str, Any] = {}
        if (
            live_query
            and live_query.get("rate_limited")
            and (accepts_route_kwargs or "skip_groq" in route_parameters)
        ):
            route_kwargs["skip_groq"] = True
        if accepts_route_kwargs or "routing_deadline" in route_parameters:
            route_kwargs["routing_deadline"] = routing_deadline
        if accepts_route_kwargs or "task" in route_parameters:
            route_kwargs["task"] = "fast" if (live_query and live_query.get("status") == "ok") else "synthesis"
        supports_provider_escalation = accepts_route_kwargs or "excluded_providers" in route_parameters
        supports_preferred_provider = accepts_route_kwargs or "preferred_provider" in route_parameters

        exhausted_providers: set[str] = set()
        if live_query and live_query.get("rate_limited"):
            exhausted_providers.add("groq")

        result: dict[str, Any] | None = None
        answer = ""
        cited_ids: list[str] = []
        last_failure_exc: Exception | None = None
        last_rejected_tokens: list[str] = []
        last_format_error: str | None = None

        while time.monotonic() < routing_deadline:
            iter_kwargs = dict(route_kwargs)
            if supports_provider_escalation and exhausted_providers:
                iter_kwargs["excluded_providers"] = set(exhausted_providers)
            try:
                remaining_budget = max(0.01, routing_deadline - time.monotonic())
                candidate_res = await asyncio.wait_for(
                    route_dataset_chat(resolved_question, provider_context, settings, **iter_kwargs),
                    timeout=remaining_budget,
                )
            except (asyncio.TimeoutError, ChatProviderError, Exception) as exc:
                last_failure_exc = exc
                if isinstance(exc, asyncio.TimeoutError):
                    logger.info("Ask AI answer synthesis reached its deadline for run %s", run_dir.name)
                elif isinstance(exc, ChatProviderError):
                    logger.warning("Ask AI providers failed during synthesis for run %s: %s", run_dir.name, exc)
                else:
                    logger.exception("Ask AI provider request failed for run %s", run_dir.name)
                break

            current_provider = str(candidate_res.get("provider") or "").strip()
            diag = candidate_res.get("routing_diagnostics") if isinstance(candidate_res.get("routing_diagnostics"), dict) else {}
            for tried in diag.get("attempted_providers", []):
                if tried and str(tried).casefold() != current_provider.casefold():
                    exhausted_providers.add(str(tried).casefold())

            if current_provider == "local-deterministic":
                if has_configured_llm:
                    last_failure_exc = ChatProviderError(
                        "Configured LLM providers failed without producing a verified AI answer.",
                        [],
                    )
                    break
                from agent.llm_router import deterministic_local_answer

                full_local = deterministic_local_answer(
                    resolved_question,
                    json.dumps(
                        {"question_evidence": filter_internal_agent_columns(evidence_inner).get("evidence", [])},
                        ensure_ascii=False,
                        default=str,
                    ),
                )
                if full_local and (
                    not str(candidate_res.get("answer") or "").strip()
                    or len(full_local) >= len(str(candidate_res.get("answer") or ""))
                ):
                    candidate_res = {**candidate_res, "answer": full_local}
            if current_provider in {"local-deterministic", "local-deterministic-sql"}:
                if has_configured_llm:
                    last_failure_exc = ChatProviderError(
                        "Configured LLM providers failed without producing a verified AI answer.",
                        [],
                    )
                    break
                cand_ans, cand_cites, _cand_rej, _cand_fmt = _prepare_verified_chat_answer(candidate_res)
                result = candidate_res
                answer = cand_ans or str(candidate_res.get("answer") or "")
                cited_ids = cand_cites
                break

            cand_ans, cand_cites, rejected_tokens, format_error = _prepare_verified_chat_answer(candidate_res)
            if cand_ans and not format_error and not rejected_tokens:
                result = candidate_res
                answer = cand_ans
                cited_ids = cand_cites
                break

            if current_provider and provider_context and time.monotonic() < routing_deadline - 1.0:
                if rejected_tokens:
                    logger.warning(
                        "Numeric claim in /api/chat answer not verified (%s) on %s; retrying once with exact SQL/registry context for run %s",
                        rejected_tokens[:6],
                        current_provider,
                        run_dir.name,
                    )
                    correction_detail = (
                        f"Your previous draft contained unverified numeric or currency tokens ({', '.join(rejected_tokens[:8])}). "
                        f"{currency_instruction} "
                        "Rewrite using ONLY exact numbers from the executed DuckDB query result table and verified canonical metrics evidence, citing evidence IDs like [E1]."
                    )
                else:
                    logger.warning(
                        "Empty or malformed /api/chat answer on %s; retrying once for run %s",
                        current_provider,
                        run_dir.name,
                    )
                    correction_detail = (
                        "Your previous response was empty or contained malformed JSON syntax. "
                        'Return JSON only matching {"answer": "..."} using verified evidence and evidence IDs like [E1].'
                    )
                retry_question = f"{resolved_question}\n\n[VERIFICATION CORRECTION REQUIRED: {correction_detail}]"
                retry_kwargs = dict(iter_kwargs)
                if supports_preferred_provider:
                    retry_kwargs["preferred_provider"] = current_provider
                try:
                    retry_result = await asyncio.wait_for(
                        route_dataset_chat(retry_question, provider_context, settings, **retry_kwargs),
                        timeout=max(0.5, routing_deadline - time.monotonic()),
                    )
                    retry_ans, retry_cites, retry_rejected, retry_fmt = _prepare_verified_chat_answer(retry_result)
                    if retry_ans and not retry_fmt and not retry_rejected:
                        result = retry_result
                        answer = retry_ans
                        cited_ids = retry_cites
                        break
                    last_rejected_tokens = retry_rejected or rejected_tokens
                    last_format_error = retry_fmt or format_error
                except Exception as retry_exc:
                    last_failure_exc = retry_exc
                    last_rejected_tokens = rejected_tokens
                    last_format_error = format_error
            else:
                last_rejected_tokens = rejected_tokens
                last_format_error = format_error

            if last_rejected_tokens:
                _log_rejected_numeric_tokens("Ask AI", run_dir.name, last_rejected_tokens)
            if (
                supports_provider_escalation
                and has_configured_llm
                and current_provider
                and current_provider.casefold() not in exhausted_providers
                and time.monotonic() < routing_deadline - 1.0
            ):
                exhausted_providers.add(current_provider.casefold())
                logger.warning(
                    "Provider %s failed verification/formatting for run %s after self-repair; escalating to next configured LLM provider.",
                    current_provider,
                    run_dir.name,
                )
                continue
            break

        if result is None:
            if has_configured_llm:
                if isinstance(last_failure_exc, asyncio.TimeoutError):
                    return _chat_error(
                        504,
                        "llm_timeout",
                        "Configured LLM providers timed out before producing a verified Ask AI answer.",
                    )
                if last_rejected_tokens:
                    return _chat_error(
                        502,
                        "numeric_verification_failed",
                        f"All configured LLM providers failed numeric claim verification ({', '.join(last_rejected_tokens[:5])}).",
                    )
                if isinstance(last_failure_exc, ChatProviderError):
                    return _chat_error(
                        502,
                        "llm_provider_error",
                        str(last_failure_exc),
                        provider_error={"attempts": last_failure_exc.attempts},
                    )
                if last_format_error:
                    return _chat_error(
                        502,
                        "llm_invalid_response",
                        "Configured LLM providers returned an empty or malformed response.",
                    )
                return _chat_error(
                    502,
                    "llm_provider_error",
                    "All configured LLM providers failed to produce a verified Ask AI answer.",
                )

            fallback_reason = "The configured language models were unavailable, so here is the verified run summary."
            last_failover_reason = None
            if isinstance(last_failure_exc, asyncio.TimeoutError):
                fallback_reason = "The model did not finish in time, so here is the verified run summary."
                last_failover_reason = "timeout"
            elif isinstance(last_failure_exc, ChatProviderError) and getattr(last_failure_exc, "attempts", None):
                last_failover_reason = str(last_failure_exc.attempts[-1].get("failure_reason") or "provider_error")
            elif last_rejected_tokens:
                fallback_reason = "The configured model returned a numerical claim that could not be verified."
                last_failover_reason = "numeric_verification_failed"
            elif last_format_error:
                fallback_reason = "The model response was malformed JSON and could not be formatted cleanly."
                last_failover_reason = "malformed_response"
            if emit_stage and last_failover_reason:
                await emit_stage("fallback", f"Fell back to deterministic DuckDB ({last_failover_reason})")
            result = _deterministic_chat_fallback(
                run_dir.name,
                filter_internal_agent_columns(evidence_inner),
                reason=fallback_reason,
                question=resolved_question,
            )
            if last_failover_reason:
                result["failover_reason"] = last_failover_reason
            answer = str(result.get("answer") or "I cannot verify a numerical answer from the active run's evidence.").strip()
            cited_ids = list(dict.fromkeys(re.findall(r"\[(E\d+)\]", answer)))

        payload = {
            "answer": answer,
            "provider": str(result.get("provider") or "configured provider"),
            "model": result.get("model"),
            "active_provider_model": str(
                result.get("active_provider_model")
                or f"{result.get('provider') or 'configured provider'}:{result.get('model') or 'unknown'}"
            ),
            "intent": intent,
            "suggested_questions": suggested_questions,
            "citations": cited_ids,
            "run_id": run_dir.name,
            "session_id": run_dir.name,
            "evidence": evidence_inner.get("evidence", []),
            "charts": [],
            "insights": [],
            "error": None,
        }
        if result.get("failover_reason"):
            payload["failover_reason"] = result["failover_reason"]
        if result.get("routing_diagnostics"):
            payload["routing_diagnostics"] = result["routing_diagnostics"]
        _remember_chat_follow_up(request.session_id, run_dir.name, question)
        CHAT_RESPONSE_CACHE.set(cache_key, payload)
        return payload

    if not wants_stream:
        return await _run_pipeline_turn(None)

    async def _sse_generator():
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        async def _emit_stage(stage: str, message: str) -> None:
            await queue.put(_sse_event("stage", {"stage": stage, "message": message}))

        async def _worker() -> None:
            try:
                outcome = await _run_pipeline_turn(_emit_stage)
                if isinstance(outcome, JSONResponse):
                    body = json.loads(outcome.body.decode("utf-8"))
                    await queue.put(_sse_event("error", body))
                elif isinstance(outcome, dict):
                    full_answer = str(outcome.get("answer") or "")
                    # Stream verified answer tokens in responsive word/phrase chunks
                    tokens = re.findall(r"\S+\s*|\n+", full_answer)
                    chunk_buf = ""
                    for tok in tokens:
                        chunk_buf += tok
                        if len(chunk_buf) >= 18 or "\n" in tok:
                            await queue.put(_sse_event("token", {"delta": chunk_buf}))
                            chunk_buf = ""
                            await asyncio.sleep(0)
                    if chunk_buf:
                        await queue.put(_sse_event("token", {"delta": chunk_buf}))
                    await queue.put(_sse_event("done", outcome))
            except Exception as exc:
                await queue.put(_sse_event("error", {"error": {"code": "stream_error", "message": str(exc)[:300]}}))
            finally:
                await queue.put(None)

        worker_task = asyncio.create_task(_worker())
        try:
            while True:
                chunk = await queue.get()
                if chunk is None:
                    break
                yield chunk
        finally:
            if not worker_task.done():
                worker_task.cancel()

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _chat_error(
    status_code: int,
    code: str,
    message: str,
    *,
    provider_error: dict[str, Any] | None = None,
) -> JSONResponse:
    error: dict[str, Any] = {"code": code, "message": message}
    if provider_error:
        error.update(provider_error)
    return JSONResponse(
        status_code=status_code,
        content={"answer": "", "citations": [], "evidence": [], "charts": [], "insights": [], "error": error, "detail": message},
    )


@app.post("/api/ask", response_model=ChatResponse)
def ask_dataset(request: AskRequest) -> dict[str, Any] | JSONResponse:
    """Answer a question from aggregate-only DuckDB evidence for the explicitly selected run."""
    question = request.question.strip()
    if len(question) < 3:
        return _ask_error(422, "invalid_question", "Enter a question with at least three non-space characters.")
    if not request.run_id:
        return _ask_error(409, "no_active_run", "Upload and analyze a dataset before asking a question.")
    try:
        run_dir = _run_directory(request.run_id)
    except HTTPException as exc:
        return _ask_error(exc.status_code, "run_not_found", str(exc.detail))
    settings = load_settings(PROJECT_ROOT / ".env")
    configuration_error = llm_configuration_error(settings)
    groq_offline_fallback = settings.llm_provider == "groq" and not settings.groq_api_key.strip()
    offline_deterministic_fallback = bool(configuration_error and not groq_offline_fallback)
    dataset_path = _ask_dataset_path(run_dir)
    if dataset_path is None:
        if offline_deterministic_fallback:
            return _ask_error(503, "llm_not_configured", configuration_error)
        return _ask_error(409, "analytics_data_missing", "This run has no cleaned Parquet or CSV analytics table. Start a new analysis before using Ask AI.")
    dataset_sources = _ask_dataset_sources(run_dir)
    try:
        normalized_question = re.sub(r"\s+", " ", question).strip().casefold()
        evidence = _cached_question_evidence(
            run_dir.name,
            str(dataset_path),
            _parquet_fingerprint(dataset_path),
            normalized_question,
        )
        evidence = json.loads(json.dumps(_strict_json_value(evidence), allow_nan=False))
    except FileNotFoundError as exc:
        return _ask_error(409, "analytics_data_missing", "This run has no generated Parquet analytics table. Start a new analysis before using Ask AI.")
    except Exception as exc:
        logger.exception("Could not compute Ask AI evidence for run %s", request.run_id)
        evidence = {"row_count": None, "columns": [], "evidence": []}
    context = _cached_ask_run_context(
        *_ask_cache_scope(run_dir),
        str(run_dir),
        _metadata_fingerprint(run_dir),
    )
    relational_analysis = context["relational_analysis"]
    currency = relational_analysis.get("currency")
    if isinstance(currency, dict) and currency.get("code") and evidence.get("evidence"):
        evidence["currency"] = currency
        evidence["evidence"][0]["facts"]["currency_code"] = currency["code"]
    coverage_notes = _partial_period_notes(run_dir)
    if coverage_notes:
        evidence.setdefault("evidence", []).append({
            "id": f"E{len(evidence.get('evidence', [])) + 1}",
            "label": "Observed partial-period coverage",
            "facts": {"coverage_notes": coverage_notes},
        })

    if offline_deterministic_fallback:
        metadata_fingerprint = _metadata_fingerprint(run_dir)
        compact_context = _cached_ask_dataset_context(
            *_ask_cache_scope(run_dir),
            str(run_dir),
            str(dataset_path),
            _parquet_fingerprint(dataset_path),
            metadata_fingerprint,
            "_agent_" in question.casefold(),
            tuple(
                (name, str(path), _parquet_fingerprint(path))
                for name, path in dataset_sources.items()
                if name != "active_dataset"
            ),
        )
        compact_context = copy.deepcopy(compact_context)
        compact_context.setdefault("context", {})["run_id"] = run_dir.name
        columns = _ask_schema_columns(compact_context)
        query_schema = compact_context.get("query_schema", {})
        table_schemas = query_schema.get("tables", []) if isinstance(query_schema, dict) else []
        categorical_samples = query_schema.get("categorical_samples", {}) if isinstance(query_schema, dict) else {}
        known_values = _ask_known_categorical_values(run_dir, categorical_samples)
        compact_context["known_values"] = sorted(known_values)
        has_forecast_ctx = bool((((compact_context.get("context") or {}).get("summary") or {}).get("forecast") or {}).get("available"))
        unsupported_metric = _ask_missing_metric(
            question,
            columns,
            table_schemas=table_schemas,
            has_forecast=has_forecast_ctx,
            categorical_samples=categorical_samples,
            known_values=known_values,
        )
        if unsupported_metric:
            return {
                "answer": _ask_out_of_schema_answer(unsupported_metric, columns),
                "provider": "schema-validation", "model": None, "citations": [],
                "run_id": run_dir.name, "session_id": run_dir.name,
                "evidence": evidence.get("evidence", []), "charts": [], "insights": [], "error": None,
            }
        query_result = _enrich_entity_labels(
            run_dir,
            _ask_live_query(
                question,
                run_dir.name,
                dataset_sources if len(dataset_sources) > 1 else dataset_path,
                compact_context,
                evidence,
                settings,
                allow_row_count_query=True,
            ),
        )
        query_result = _prepare_top_n_query_result(question, query_result)
        if query_result and query_result.get("status") == "ok":
            query_result = filter_internal_agent_columns(
                query_result,
                include_internal="_agent_" in question.casefold(),
            )
            plan_meta = query_result.get("plan") if isinstance(query_result.get("plan"), dict) else {}
            live_facts: dict[str, Any] = {
                "columns": query_result.get("columns", []),
                "rows": query_result.get("rows", []),
                "truncated": query_result.get("truncated", False),
            }
            if plan_meta:
                live_facts.update({
                    "intent": plan_meta.get("intent"), "title": plan_meta.get("title"),
                    "unit_hint": plan_meta.get("unit_hint"),
                    "unit_hints": plan_meta.get("unit_hints"),
                    "source_columns": plan_meta.get("source_columns"),
                    "primary_metric_column": plan_meta.get("primary_metric_column"),
                })
            if query_result.get("top_n_summary"):
                live_facts["top_n_summary"] = query_result["top_n_summary"]
            evidence_id = f"E{len(evidence.get('evidence', [])) + 1}"
            evidence.setdefault("evidence", []).append({
                "id": evidence_id,
                "label": "Live DuckDB analytical query result",
                "facts": live_facts,
            })
            fallback = _deterministic_chat_fallback(
                run_dir.name,
                evidence,
                reason="No language model is configured; using a verified live DuckDB result.",
                question=question,
            )
            fallback["answer"] = _ask_result_fallback(query_result, evidence_id)
            fallback["citations"] = [evidence_id]
            fallback["evidence"] = evidence["evidence"]
            return fallback
        return _ask_error(503, "llm_not_configured", configuration_error)

    if answer_dataset_question is _ORIGINAL_ANSWER_DATASET_QUESTION:
        query_result: dict[str, Any] | None = None
        query_required = False
        try:
            metadata_fingerprint = _metadata_fingerprint(run_dir)
            compact_context = _cached_ask_dataset_context(
                *_ask_cache_scope(run_dir),
                str(run_dir),
                str(dataset_path),
                _parquet_fingerprint(dataset_path),
                metadata_fingerprint,
                "_agent_" in question.casefold(),
                tuple(
                    (name, str(path), _parquet_fingerprint(path))
                    for name, path in dataset_sources.items()
                    if name != "active_dataset"
                ),
            )
            compact_context = copy.deepcopy(compact_context)
            compact_context.setdefault("context", {})["run_id"] = run_dir.name
            summary_context = compact_context["context"].get("summary")
            if isinstance(summary_context, dict):
                summary_context["run_id"] = run_dir.name
            summary_kpis = _summary_kpi_facts(context["analysis_summary"])
            if summary_kpis:
                evidence.setdefault("evidence", []).append({
                    "id": f"E{len(evidence.get('evidence', [])) + 1}",
                    "label": "Stored analysis summary KPIs",
                    "facts": {"kpis": summary_kpis},
                })
            for item in build_pipeline_audit_evidence(
                run_dir,
                summary=context.get("analysis_summary"),
                quality=context.get("quality_report"),
                model_schema=context.get("model_schema"),
            ):
                evidence.setdefault("evidence", []).append({
                    "id": f"E{len(evidence.get('evidence', [])) + 1}",
                    "label": item["label"],
                    "facts": item["facts"],
                })
            evidence = filter_internal_agent_columns(
                evidence,
                include_internal="_agent_" in question.casefold(),
            )
            columns = _ask_schema_columns(compact_context)
            query_schema = compact_context.get("query_schema", {})
            table_schemas = query_schema.get("tables", []) if isinstance(query_schema, dict) else []
            categorical_samples = query_schema.get("categorical_samples", {}) if isinstance(query_schema, dict) else {}
            known_values = _ask_known_categorical_values(run_dir, categorical_samples)
            compact_context["known_values"] = sorted(known_values)
            query_required = _ask_requires_dynamic_sql(question, columns, categorical_samples, evidence)
            has_forecast_ctx = bool((((compact_context.get("context") or {}).get("summary") or {}).get("forecast") or {}).get("available"))
            unsupported_metric = _ask_missing_metric(
                question,
                columns,
                table_schemas=table_schemas,
                has_forecast=has_forecast_ctx,
                categorical_samples=categorical_samples,
                known_values=known_values,
            )
            if unsupported_metric:
                answer = _ask_out_of_schema_answer(unsupported_metric, columns)
                return {
                    "answer": answer,
                    "provider": "schema-validation",
                    "model": None,
                    "citations": [],
                    "run_id": run_dir.name,
                    "session_id": run_dir.name,
                    "evidence": evidence.get("evidence", []),
                    "charts": [],
                    "insights": [],
                    "error": None,
                }

            query_result = _enrich_entity_labels(
                run_dir,
                _ask_live_query(
                    question,
                    run_dir.name,
                    dataset_sources if len(dataset_sources) > 1 else dataset_path,
                    compact_context,
                    evidence,
                    settings,
                    context.get("metrics_registry"),
                    allow_row_count_query=True,
                ),
            )
            if query_result and query_result.get("status") == "schema_refusal":
                return {
                    "answer": str(query_result.get("message") or "The active dataset does not support this request."),
                    "provider": "schema-validation",
                    "model": None,
                    "citations": [],
                    "run_id": run_dir.name,
                    "session_id": run_dir.name,
                    "evidence": evidence.get("evidence", []),
                    "charts": [],
                    "insights": [],
                    "error": None,
                }
            query_result = _prepare_top_n_query_result(question, query_result)
            if query_result and query_result.get("status") == "ok":
                query_result = filter_internal_agent_columns(
                    query_result,
                    include_internal="_agent_" in question.casefold(),
                )
                plan_meta = query_result.get("plan") if isinstance(query_result.get("plan"), dict) else {}
                live_facts: dict[str, Any] = {
                    "columns": query_result.get("columns", []),
                    "rows": query_result.get("rows", []),
                    "truncated": query_result.get("truncated", False),
                }
                if plan_meta:
                    live_facts["intent"] = plan_meta.get("intent")
                    live_facts["title"] = plan_meta.get("title")
                    live_facts["unit_hint"] = plan_meta.get("unit_hint")
                    for metadata_key in (
                        "unit_hints", "source_columns", "primary_metric_column", "period_completeness",
                        "prev_period", "curr_period", "cutoff_periods", "total_eligible_value",
                        "denominator_label", "denominator_note", "dimension",
                    ):
                        if plan_meta.get(metadata_key) is not None:
                            live_facts[metadata_key] = plan_meta[metadata_key]
                if query_result.get("top_n_summary"):
                    live_facts["top_n_summary"] = query_result["top_n_summary"]
                evidence.setdefault("evidence", []).append({
                    "id": f"E{len(evidence.get('evidence', [])) + 1}",
                    "label": "Live DuckDB analytical query result",
                    "facts": live_facts,
                })
            provider_context = context_with_question_evidence(
                compact_context["context"], evidence, question=question
            )
            try:
                _prompt_obj = json.loads(provider_context)
            except (TypeError, json.JSONDecodeError):
                _prompt_obj = provider_context
            _ask_verification_payload = {
                "active_run_context": compact_context.get("context"),
                "prompt_context": _prompt_obj,
                "metrics_registry": context.get("metrics_registry"),
                "query_result": query_result,
                "evidence": evidence.get("evidence", []),
                "question": question,
            }
            evidence["_verified_prompt_numeric_context"] = _ask_verification_payload
            evidence["_verified_numeric_values"] = [
                format(value, "f")
                for value in sorted(_harvest_all_context_numbers(_ask_verification_payload))
            ]
            if (
                query_required
                and query_result
                and query_result.get("status") != "ok"
                and not groq_offline_fallback
            ):
                provider_payload = json.loads(provider_context)
                provider_payload["analytical_query"] = {
                    "required": True,
                    "status": query_result["status"],
                    "statement": "No verified live result is available; do not make exact data claims.",
                }
                provider_context = json.dumps(provider_payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            ask_route_kwargs: dict[str, Any] = {}
            if query_result and query_result.get("rate_limited") and "skip_groq" in inspect.signature(route_dataset_chat).parameters:
                ask_route_kwargs["skip_groq"] = True
            result = _run_coro_sync(route_dataset_chat(
                question,
                provider_context,
                settings,
                **ask_route_kwargs,
            ))
            if result.get("provider") == "local-deterministic":
                from agent.llm_router import deterministic_local_answer

                full_local = deterministic_local_answer(
                    question,
                    json.dumps(
                        {"question_evidence": filter_internal_agent_columns(evidence).get("evidence", [])},
                        ensure_ascii=False,
                        default=str,
                    ),
                )
                if full_local and (
                    not str(result.get("answer") or "").strip()
                    or len(full_local) >= len(str(result.get("answer") or ""))
                ):
                    result = {**result, "answer": full_local}
        except ChatProviderError as exc:
            logger.warning("Ask AI providers failed for run %s: %s", run_dir.name, exc)
            result = _deterministic_chat_fallback(
                run_dir.name,
                filter_internal_agent_columns(evidence),
                reason="The configured language models were unavailable, so here is the verified run summary.",
                question=question,
            )
        except Exception as exc:
            logger.exception("Ask AI request failed for run %s", run_dir.name)
            return _ask_error(502, "llm_provider_error", f"{type(exc).__name__}: {str(exc)[:1000]}")

        answer = _format_ask_period_response(_unwrap_chat_answer(result.get("answer")), question)
        answer = _surface_partial_period_note(answer, question, _partial_period_notes(run_dir), evidence)
        answer = _ensure_mom_drivers_answer(answer, question, query_result, evidence)
        if query_result and query_result.get("status") == "ok" and _ASK_QUERY_DEFERRAL.search(answer):
            live_item = next(
                (
                    item for item in evidence.get("evidence", [])
                    if item.get("label") == "Live DuckDB analytical query result"
                ),
                None,
            )
            if live_item is not None and live_item.get("id"):
                answer = _ask_result_fallback(query_result, str(live_item["id"]))
        if not answer:
            return _ask_error(502, "empty_answer", "The configured model returned an empty answer. Try rephrasing the question.")
        evidence_ids = {str(item.get("id")) for item in evidence.get("evidence", []) if item.get("id")}
        citations = list(dict.fromkeys(re.findall(r"\[(E\d+)\]", answer)))
        if any(citation not in evidence_ids for citation in citations):
            answer = re.sub(
                r"\[E\d+\]",
                lambda match: match.group(0) if match.group(0)[1:-1] in evidence_ids else "",
                answer,
            ).strip()
            citations = list(dict.fromkeys(re.findall(r"\[(E\d+)\]", answer)))
        if evidence_ids and not citations:
            first_id = sorted(evidence_ids, key=lambda value: int(value[1:]) if value[1:].isdigit() else 999)[0]
            answer = answer.rstrip() + f" [{first_id}]"
            citations = [first_id]
        rejected_tokens = unverified_numeric_claims(answer, evidence, allow_rounding=True, question=question)
        if (
            result.get("provider") not in {"local-deterministic-sql", "local-deterministic"}
            and rejected_tokens
            and provider_context
        ):
            logger.warning("Numeric claim in Ask AI answer not verified (%s); retrying once with exact SQL/registry context for run %s", rejected_tokens[:6], run_dir.name)
            try:
                retry_q = (
                    f"{question}\n\n[VERIFICATION CORRECTION REQUIRED: Your previous draft contained unverified numeric "
                    f"tokens ({', '.join(rejected_tokens[:8])}). Rewrite using ONLY exact numbers from the executed DuckDB "
                    f"query result table and verified canonical metrics evidence, citing evidence IDs like [E1].]"
                )
                retry_res = _run_coro_sync(route_dataset_chat(retry_q, provider_context, settings, **ask_route_kwargs))
                retry_ans = _ensure_mom_drivers_answer(
                    _surface_partial_period_note(
                        _format_ask_period_response(_unwrap_chat_answer(retry_res.get("answer")), question),
                        question,
                        _partial_period_notes(run_dir),
                        evidence,
                    ),
                    question,
                    query_result,
                    evidence,
                )
                if retry_ans:
                    if evidence_ids and not re.findall(r"\[(E\d+)\]", retry_ans):
                        first_id = sorted(evidence_ids, key=lambda value: int(value[1:]) if value[1:].isdigit() else 999)[0]
                        retry_ans = retry_ans.rstrip() + f" [{first_id}]"
                    if not unverified_numeric_claims(retry_ans, evidence, allow_rounding=True, question=question):
                        result = retry_res
                        answer = retry_ans
                        citations = list(dict.fromkeys(re.findall(r"\[(E\d+)\]", answer)))
                        rejected_tokens = []
            except Exception:
                pass
        if result.get("provider") != "local-deterministic-sql" and rejected_tokens:
            logger.warning("Numeric claim in Ask AI answer not verified for run %s", run_dir.name)
            _log_rejected_numeric_tokens("Ask AI", run_dir.name, rejected_tokens)
            live_evidence = next((item for item in evidence.get("evidence", []) if item.get("label") == "Live DuckDB analytical query result"), None)
            if query_result and query_result.get("status") == "ok" and live_evidence:
                answer = _ask_result_fallback(query_result, str(live_evidence.get("id") or "E1"))
                result = {**result, "provider": "deterministic DuckDB fallback", "model": None}
                citations = list(dict.fromkeys(re.findall(r"\[(E\d+)\]", answer)))
            else:
                safe = _deterministic_chat_fallback(run_dir.name, evidence, question=question)
                answer = str(safe.get("answer") or "I cannot verify a numerical answer from the active run's evidence.")
                result = {**result, **safe}
                citations = list(dict.fromkeys(re.findall(r"\[(E\d+)\]", answer)))
        answer = filter_internal_agent_columns(
            answer,
            include_internal="_agent_" in question.casefold(),
        )
        return {
            **result,
            "answer": answer,
            "citations": citations,
            "run_id": run_dir.name,
            "evidence": evidence["evidence"],
        }

    try:
        result = answer_dataset_question(
            question,
            evidence,
            settings,
            None,
        )
    except LLMConfigurationError as exc:
        return _ask_error(503, "llm_not_configured", str(exc))
    except NumericClaimVerificationError as exc:
        _log_rejected_numeric_tokens("Gemini/provider Ask AI", run_dir.name, exc.tokens)
        fallback = _deterministic_chat_fallback(
            run_dir.name,
            evidence,
            reason="The model returned a numerical claim that could not be verified; using stored run evidence.",
            question=question,
        )
        return {**fallback, "run_id": run_dir.name, "evidence": evidence.get("evidence", [])}
    except LLMUpstreamError as exc:
        logger.warning("Ask AI provider error for run %s: %s", request.run_id, exc.code)
        if exc.status_code in _TRANSIENT_PROVIDER_STATUSES:
            logger.info(
                "Ask AI provider returned transient HTTP %s for run %s; using deterministic evidence fallback.",
                exc.status_code,
                run_dir.name,
            )
            fallback = _deterministic_chat_fallback(
                run_dir.name,
                evidence,
                reason="The language model is temporarily unavailable; using verified run evidence.",
                question=question,
            )
            return {**fallback, "run_id": run_dir.name, "evidence": evidence.get("evidence", [])}
        return _ask_error(
            502,
            exc.code,
            str(exc),
            provider_error={
                "provider": exc.provider,
                "status_code": exc.status_code,
                "reason": exc.reason,
                "attempts": exc.attempts,
            },
        )
    except ValueError as exc:
        logger.warning("Ask AI validation rejected a provider response for run %s", request.run_id)
        return _ask_error(502, "answer_validation_failed", str(exc))
    except Exception as exc:
        logger.exception("Ask AI request failed for run %s (%s)", request.run_id, type(exc).__name__)
        status_value = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        try:
            upstream_status = int(status_value) if status_value is not None else None
        except (TypeError, ValueError):
            upstream_status = None
        reason = str(getattr(exc, "message", "") or exc).strip() or type(exc).__name__
        for secret in (settings.gemini_api_key, settings.openai_api_key, settings.anthropic_api_key, settings.llm_api_key):
            if secret:
                reason = reason.replace(secret, "[redacted]")
        reason = reason[:1200]
        status_label = getattr(getattr(exc, "status", None), "name", None) or getattr(exc, "status", None)
        if upstream_status is not None:
            upstream_message = f"{settings.llm_provider.title()} API returned HTTP {upstream_status}"
            if status_label:
                upstream_message += f" {status_label}"
            upstream_message += f": {reason}"
        else:
            upstream_message = f"{settings.llm_provider.title()} request failed ({type(exc).__name__}): {reason}"
        return _ask_error(
            502,
            "llm_provider_error",
            upstream_message,
            provider_error={
                "provider": settings.llm_provider,
                "status_code": upstream_status,
                "reason": reason,
                "attempts": [],
            },
        )
    return {**result, "run_id": run_dir.name, "evidence": evidence["evidence"]}


def _ask_error(
    status_code: int,
    code: str,
    message: str,
    *,
    provider_error: dict[str, Any] | None = None,
) -> JSONResponse:
    error = {"code": code, "message": message}
    if provider_error:
        error.update(provider_error)
    return JSONResponse(
        status_code=status_code,
        content={"answer": "", "citations": [], "evidence": [], "charts": [], "insights": [], "error": error, "detail": message},
    )

@app.get("/api/runs/{run_id}")

def get_run(run_id: str) -> dict[str, Any]:

    return _summary(_run_directory(run_id))


@app.delete("/api/runs/{run_id}")

def delete_run(run_id: str) -> dict[str, str]:
    """Delete an analysis run and all its files from disk."""
    run_dir = _run_directory(run_id)
    close_run_duckdb_connections(run_id, run_dir)
    gc.collect()
    try:
        _rmtree_safe(run_dir)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not delete run directory: {exc}")
    _cached_ask_run_context.cache_clear()
    _cached_question_evidence.cache_clear()
    _cached_ask_dataset_context.cache_clear()
    _cached_dashboard_model.cache_clear()
    with _ASK_POPULATION_METRICS_LOCK:
        for key in [k for k in _ASK_POPULATION_METRICS_CACHE if k[1] == run_id or str(run_dir) in k[0]]:
            _ASK_POPULATION_METRICS_CACHE.pop(key, None)
    CHAT_RESPONSE_CACHE.clear()
    return {"status": "deleted", "run_id": run_id}

@app.get("/api/runs/{run_id}/model-schema")

def get_model_schema(run_id: str) -> Any:

    run_dir = _run_directory(run_id)
    value = _read_json(run_dir / "model_schema.json")

    if value is None:

        raise HTTPException(status_code=404, detail="The model schema is not available for this run.")

    if isinstance(value, dict):
        prompt_schema = value
        profile_doc = _read_json(run_dir / "profile.json", {}) or {}
        profile_tables = profile_doc.get("tables", {}) if isinstance(profile_doc, dict) else {}
        semantic_profiles = profile_doc.get("semantic_profiles", {}) if isinstance(profile_doc, dict) else {}
        from src.analytics_guardrails import classify_column_role, is_internal_column

        def table_profile(table_name: str) -> dict[str, Any]:
            if isinstance(profile_tables, dict) and isinstance(profile_tables.get(table_name), dict):
                return profile_tables[table_name]
            if isinstance(profile_doc.get(table_name), dict):
                return profile_doc[table_name]
            return {}

        for table in value.get("tables", []) or []:
            if not isinstance(table, dict):
                continue
            table_name = str(table.get("name") or "")
            profiled = table_profile(table_name)
            profile_columns = {
                str(column.get("name")): column
                for column in (profiled.get("columns") or [])
                if isinstance(column, dict) and column.get("name")
            }
            semantic = semantic_profiles.get(table_name, {}) if isinstance(semantic_profiles, dict) else {}
            semantic_columns = {
                str(column.get("name")): column
                for column in (semantic.get("columns") or [])
                if isinstance(column, dict) and column.get("name")
            } if isinstance(semantic, dict) else {}
            columns = []
            for raw_column in table.get("columns", []) or []:
                if not isinstance(raw_column, dict):
                    continue
                column = dict(raw_column)
                name = str(column.get("name") or "")
                if is_internal_column(name):
                    continue
                stats = profile_columns.get(name, {})
                semantic_column = semantic_columns.get(name, {})
                col_type = str(column.get("type") or stats.get("type") or "")
                stats_role = str(stats.get("semantic_role") or "").strip().lower()
                sem_role = str(semantic_column.get("role") or "").strip().lower()
                classified_role = classify_column_role(name, dtype=col_type)
                if sem_role == "metric":
                    role = "numeric_measure"
                elif stats_role in {
                    "free_text", "identifier", "datetime", "numeric_measure",
                    "internal_metadata", "pii", "sensitive", "bounded_ordinal",
                    "geographic_identifier", "geolocation_coordinate",
                }:
                    if stats_role in {"identifier", "geographic_identifier"} and classified_role in {"geography", "lifecycle_status", "business_lever", "categorical", "categorical_dimension"}:
                        role = classified_role
                    else:
                        role = stats_role
                elif classified_role in {
                    "free_text", "identifier", "datetime", "internal_metadata",
                    "pii", "sensitive", "numeric_measure", "geography",
                    "lifecycle_status", "business_lever", "categorical",
                }:
                    role = classified_role
                else:
                    role = sem_role or stats_role or column.get("semantic_role") or classified_role
                column.update({
                    "semantic_role": str(role),
                    "null_percent": stats.get("null_percent", stats.get("null_pct")),
                    "distinct_count": stats.get("distinct_count", stats.get("distinct")),
                    "min": stats.get("min"),
                    "max": stats.get("max"),
                    "business_meaning": semantic_column.get("meaning") or semantic_column.get("description") or "",
                })
                columns.append(column)
            table["columns"] = columns
        parquet_path = run_dir / "master_analytics.parquet"
        if parquet_path.is_file():
            try:
                prompt_schema = {
                    **value,
                    "tables": [*value.get("tables", []), {"name": "master_analytics", "columns": _ask_parquet_columns(parquet_path)}],
                }
            except Exception:
                logger.warning("Could not read final-table columns for Ask AI prompts in run %s", run_id, exc_info=True)
        value["suggested_questions"] = _ask_starter_questions(prompt_schema)

    return value


def _ask_parquet_columns(path: Path) -> list[dict[str, str]]:
    """Read final-table column names and types from Parquet metadata only."""
    import duckdb

    connection = duckdb.connect(database=":memory:", config=duckdb_connection_config())
    try:
        description = connection.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)",
            [str(path)],
        ).fetchall()
        return [{"name": str(row[0]), "type": str(row[1])} for row in description]
    finally:
        connection.close()


def _ask_starter_questions(schema: dict[str, Any]) -> list[str]:
    """Build useful Ask AI prompts from business measures and safe dimensions."""
    columns: dict[str, dict[str, str]] = {}
    for table in schema.get("tables", []):
        if not isinstance(table, dict):
            continue
        for column in table.get("columns", []):
            if not isinstance(column, dict) or not column.get("name"):
                continue
            name = str(column["name"]).strip()
            normalized = re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")
            tokens = set(normalized.split("_"))
            role = str(column.get("semantic_role", "")).casefold()
            if (
                tokens.intersection({"id", "key", "zip", "postal", "prefix", "lat", "latitude", "lng", "lon", "longitude"})
                or normalized.endswith(("id", "key"))
                or role in {"identifier", "geographic_identifier", "geolocation_coordinate"}
            ):
                continue
            columns.setdefault(name.casefold(), {
                "name": name,
                "type": str(column.get("type", "")),
                "role": role,
                "normalized": normalized,
            })

    all_columns = [column for table in schema.get("tables", []) if isinstance(table, dict)
                   for column in table.get("columns", []) if isinstance(column, dict) and column.get("name")]
    has_order_entity = any(
        "order" in re.sub(r"[^a-z0-9]+", "_", str(column.get("name", "")).casefold()).split("_")
        for column in all_columns
    )
    numeric_types = re.compile(r"int|float|double|decimal|numeric|real|number", re.IGNORECASE)
    measures = [column for column in columns.values() if numeric_types.search(column["type"])]
    measure_priorities = (
        ("gmv", "GMV"),
        ("revenue", "revenue"),
        ("sales", "sales"),
        ("payment_value", "payment value"),
        ("freight_value", "freight"),
    )
    preferred_measures: list[tuple[dict[str, str], str]] = []
    used_measures: set[str] = set()
    for fragment, label in measure_priorities:
        for column in measures:
            if fragment in column["normalized"] and column["name"].casefold() not in used_measures:
                preferred_measures.append((column, label))
                used_measures.add(column["name"].casefold())
    for column in measures:
        if column["name"].casefold() not in used_measures:
            preferred_measures.append((column, column["name"].replace("_", " ")))
    dimensions = [column for column in columns.values() if (
        re.search(r"char|text|string|enum|varchar", column["type"], re.IGNORECASE)
        or column["role"] in {"categorical", "business_lever"}
    )]
    dimension_priorities = (
        ("payment_method", "payment method"),
        ("payment_type", "payment type"),
        ("category", "product category"),
        ("state", "state"),
    )
    preferred_dimensions: list[tuple[dict[str, str], str]] = []
    used_dimensions: set[str] = set()
    for fragment, label in dimension_priorities:
        for column in dimensions:
            if fragment in column["normalized"] and column["name"].casefold() not in used_dimensions:
                preferred_dimensions.append((column, label))
                used_dimensions.add(column["name"].casefold())
    preferred_dimensions.extend(
        (column, column["name"].replace("_", " "))
        for column in dimensions
        if column["name"].casefold() not in used_dimensions
    )

    prompts: list[str] = []
    gmv = next(((column, label) for column, label in preferred_measures if "gmv" in column["normalized"] or "revenue" in column["normalized"]), None)
    if gmv and has_order_entity:
        prompts.append(f"What are the total {gmv[1]} and total orders?")
    elif gmv:
        prompts.append(f"What are the total and average {gmv[1]}?")
    elif has_order_entity:
        prompts.append("How many distinct orders are in this dataset?")

    payment_measure = next(((column, label) for column, label in preferred_measures if "payment_value" in column["normalized"]), None)
    payment_dimension = next(((column, label) for column, label in preferred_dimensions if "payment" in column["normalized"]), None)
    if payment_measure and payment_dimension:
        prompts.append(f"Which {payment_dimension[1]} contributes the most {payment_measure[1]}?")
    elif payment_measure:
        prompts.append(f"What is the total and average {payment_measure[1]}?")

    category_dimension = next(((column, label) for column, label in preferred_dimensions if "categor" in column["normalized"]), None)
    top_measure = gmv or (preferred_measures[0] if preferred_measures else None)
    if category_dimension and top_measure:
        prompts.append(f"Which {category_dimension[1]} generates the most {top_measure[1]}?")
    elif preferred_measures and preferred_dimensions:
        dimension, dimension_label = preferred_dimensions[0]
        measure, measure_label = preferred_measures[0]
        prompts.append(f"How does {measure_label} vary by {dimension_label}?")

    if not prompts and preferred_measures:
        prompts.append(f"What are the total and average {preferred_measures[0][1]}?")
    return list(dict.fromkeys(prompts))[:3]

@app.get("/api/runs/{run_id}/eda")

def get_eda(run_id: str) -> Any:

    value = _read_json(_run_directory(run_id) / "eda.json")

    if value is None:

        raise HTTPException(status_code=404, detail="EDA results are not available for this run.")

    return _sanitize_public_payload(value)

@app.get("/api/runs/{run_id}/preview/{filename}")

def preview_csv(
    run_id: str,
    filename: str,
    page: int = 1,
    page_size: int = 100,
    sheet: str | None = None,
) -> dict[str, Any]:

    run_dir = _run_directory(run_id)

    if Path(filename).name != filename:

        raise HTTPException(status_code=400, detail="Choose a generated output file to preview.")

    target = (run_dir / filename).resolve()

    if not target.is_relative_to(run_dir.resolve()) or target.parent != run_dir.resolve() or not target.is_file():

        raise HTTPException(status_code=404, detail="Output file was not found.")

    suffix = target.suffix.lower()

    page = max(1, page)

    page_size = max(1, min(page_size, 250))

    if suffix == ".docx":

        try:

            from docx import Document

            document = Document(target)

            blocks = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]

            for table in document.tables:

                for row in table.rows:

                    blocks.append(" | ".join(cell.text.replace("\n", " ").strip() for cell in row.cells))

            return {"preview_type": "text", "filename": filename, "text": "\n".join(blocks)}

        except Exception as exc:

            raise HTTPException(status_code=422, detail=f"Could not render this Word document preview: {exc}") from exc

    if suffix == ".zip":

        try:

            with zipfile.ZipFile(target) as archive:

                files = [

                    {"name": item.filename, "size": item.file_size}

                    for item in archive.infolist()

                    if not item.is_dir() and item.filename and not item.filename.startswith("/")

                ][:300]

            return {"preview_type": "archive", "filename": filename, "files": files}

        except (OSError, zipfile.BadZipFile) as exc:

            raise HTTPException(status_code=422, detail=f"Could not read this ZIP preview: {exc}") from exc

    if suffix in {".xlsx", ".xlsm"}:

        try:

            from openpyxl import load_workbook

            with suppress_openpyxl_extension_warnings():
                workbook = load_workbook(target, read_only=True, data_only=True)

            try:

                if not workbook.worksheets:

                    return {"preview_type": "table", "filename": filename, "columns": [], "rows": [],

                            "page": 1, "page_size": page_size, "page_count": 1, "total_rows": 0,

                            "has_previous": False, "has_next": False, "sheet_name": "", "available_sheets": []}

                available_sheets = [ws.title for ws in workbook.worksheets]

                def _find_header_row(ws: Any) -> tuple[int, tuple[Any, ...]]:
                    best_row_idx = 1
                    best_header: tuple[Any, ...] = ()
                    best_score = (-1, -1, 0)
                    for r_idx, row_vals in enumerate(ws.iter_rows(min_row=1, max_row=20, values_only=True), start=1):
                        vals = tuple(row_vals or ())
                        non_empty = [v for v in vals if v is not None and str(v).strip() != ""]
                        str_count = sum(1 for v in non_empty if isinstance(v, str))
                        score = (1 if len(non_empty) >= 2 else 0, str_count + len(non_empty), -r_idx)
                        if non_empty and score > best_score:
                            best_score = score
                            best_row_idx = r_idx
                            best_header = vals
                    return best_row_idx, best_header

                if sheet and sheet in workbook.sheetnames:
                    selected_sheet = workbook[sheet]
                    header_row_idx, raw_header = _find_header_row(selected_sheet)
                else:
                    selected_sheet = workbook.worksheets[0]
                    header_row_idx, raw_header = _find_header_row(selected_sheet)
                    best_sheet_score = (-1, -1)
                    for idx, ws in enumerate(workbook.worksheets):
                        h_idx, h_vals = _find_header_row(ws)
                        non_empty_h = sum(1 for v in h_vals if v is not None and str(v).strip() != "")
                        has_data = any(
                            any(cell is not None and str(cell).strip() != "" for cell in r)
                            for r in ws.iter_rows(min_row=h_idx + 1, max_row=h_idx + 5, values_only=True)
                        )
                        is_cover = ws.title.strip().lower() in {"cover", "title", "readme", "index"}
                        sheet_score = (
                            1 if (not is_cover and non_empty_h >= 2 and has_data) else (0 if (non_empty_h >= 2 and has_data) else -1),
                            min(non_empty_h, 12) * 10 - idx,
                        )
                        if sheet_score > best_sheet_score:
                            best_sheet_score = sheet_score
                            selected_sheet = ws
                            header_row_idx = h_idx
                            raw_header = h_vals

                last_non_empty_col = 0
                for col_i, val in enumerate(raw_header):
                    if val is not None and str(val).strip() != "":
                        last_non_empty_col = col_i + 1
                trimmed_header = raw_header[:last_non_empty_col] if last_non_empty_col > 0 else ()
                columns = [
                    str(value).strip() if value is not None and str(value).strip() != "" else f"column_{index + 1}"
                    for index, value in enumerate(trimmed_header)
                ]

                non_empty_rows: list[tuple[Any, ...]] = []
                if columns:
                    for row in selected_sheet.iter_rows(min_row=header_row_idx + 1, max_row=header_row_idx + 5000, values_only=True):
                        row_tuple = tuple(row or ())
                        if any(cell is not None and str(cell).strip() != "" for cell in row_tuple[:len(columns)]):
                            non_empty_rows.append(row_tuple)

                total_rows = len(non_empty_rows)
                page_count = max(1, (total_rows + page_size - 1) // page_size)
                page = min(page, page_count)
                offset = (page - 1) * page_size
                page_slice = non_empty_rows[offset:offset + page_size]

                rows = [
                    {
                        column: "" if column_index >= len(row) or row[column_index] is None else str(row[column_index])
                        for column_index, column in enumerate(columns)
                    }
                    for row in page_slice
                ]

                return {"preview_type": "table", "filename": filename, "columns": columns, "rows": rows,

                        "page": page, "page_size": page_size, "page_count": page_count,

                        "total_rows": total_rows, "has_previous": page > 1, "has_next": page < page_count,

                        "sheet_name": selected_sheet.title, "available_sheets": available_sheets}

            finally:

                workbook.close()

        except Exception as exc:

            raise HTTPException(status_code=422, detail=f"Could not read this spreadsheet preview: {exc}") from exc

    if suffix != ".csv":

        raise HTTPException(status_code=415, detail="This output type does not have a table preview.")

    try:

        file_stat = target.stat()

        total_rows = _csv_row_count(str(target), file_stat.st_size, file_stat.st_mtime_ns)

        page_count = max(1, (total_rows + page_size - 1) // page_size)

        page = min(page, page_count)

        offset = (page - 1) * page_size

        with target.open("r", encoding="utf-8-sig", newline="") as handle:

            reader = csv.DictReader(handle)

            columns = reader.fieldnames or []

            rows = []

            for index, row in enumerate(reader):

                if index < offset:

                    continue

                if len(rows) >= page_size:

                    break

                rows.append(row)

    except (OSError, UnicodeError, csv.Error) as exc:

        raise HTTPException(status_code=422, detail=f"Could not read this CSV preview: {exc}") from exc

    return {

        "preview_type": "table",

        "filename": filename,

        "columns": columns,

        "rows": rows,

        "page": page,

        "page_size": page_size,

        "page_count": page_count,

        "total_rows": total_rows,

        "has_previous": page > 1,

        "has_next": page < page_count,

    }

@lru_cache(maxsize=128)

def _csv_row_count(path: str, size: int, modified_ns: int) -> int:

    """Cache row counts by file identity so page navigation doesn't recount the CSV."""

    del size, modified_ns  # Values are cache keys and invalidate the count after a file changes.

    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:

        return sum(1 for _ in csv.DictReader(handle))

@app.get("/api/runs/{run_id}/files/{filename}")

def download_file(run_id: str, filename: str, inline: bool = False) -> FileResponse:

    run_dir = _run_directory(run_id)

    if Path(filename).name != filename or filename in {"", ".", ".."}:

        raise HTTPException(status_code=400, detail="Invalid output filename.")

    gate_message = _delivery_gate(run_dir)
    if gate_message:
        raise HTTPException(status_code=409, detail=gate_message)

    target = (run_dir / filename).resolve()

    if not target.is_relative_to(run_dir.resolve()) or target.parent != run_dir.resolve() or not target.is_file():

        raise HTTPException(status_code=404, detail="Output file was not found.")

    if inline and target.suffix.lower() == ".pdf":
        return FileResponse(
            target,
            filename=target.name,
            media_type="application/pdf",
            content_disposition_type="inline",
            headers={
                "X-Frame-Options": "SAMEORIGIN",
                "Content-Security-Policy": "frame-ancestors 'self'",
            },
        )

    if inline and target.suffix.lower() in {".html", ".htm"}:
        return FileResponse(target, filename=target.name, media_type="text/html; charset=utf-8", content_disposition_type="inline")

    if target.suffix.lower() == ".zip":
        return FileResponse(
            target,
            filename=target.name,
            media_type="application/zip",
            content_disposition_type="attachment",
            headers={
                "Content-Disposition": f'attachment; filename="{target.name}"',
                "Content-Type": "application/zip",
            },
        )

    headers = {"Content-Disposition": f'attachment; filename="{target.name}"'}
    if target.name == "dashboard_payload.json":
        headers["Cache-Control"] = "private, max-age=300, stale-while-revalidate=300"
    return FileResponse(
        target,
        filename=target.name,
        content_disposition_type="attachment",
        headers=headers,
    )

@app.get("/api/runs/{run_id}/archive")
def download_archive(run_id: str) -> StreamingResponse:
    """
    Stream a zip archive of all deliverables for a run.
    Uses low-level DEFLATE compression to reduce archive size with a small CPU cost.
    """
    run_dir = _run_directory(run_id)
    package_status_path = run_dir / "analyst_package_status.json"
    package_status = _read_json(package_status_path) if package_status_path.is_file() else None
    verification = package_status.get("verification") if isinstance(package_status, dict) else None
    if isinstance(verification, dict):
        required_files = (
            "00_README_deliverables_index.md", "advanced_metrics.csv", "analysis_notebook.ipynb",
            "analysis_queries.sql", "analysis_summary.json", "analysis_workbook.xlsx",
            "analyst_package_status.json", "assumptions_and_limitations.md", "business_report.docx",
            "executive_insight_report.pdf", "quality_report.pdf",
        )
        absent_or_empty = [
            name for name in required_files
            if not (run_dir / name).is_file() or (run_dir / name).stat().st_size <= 0
        ]
        incomplete = any(verification.get(key) for key in ("missing", "empty", "invalid")) or bool(absent_or_empty)
        if package_status.get("status") != "completed" or incomplete:
            raise HTTPException(
                status_code=409,
                detail="The analyst deliverable package has not passed completeness checks. Review analyst_package_status.json before downloading the archive.",
            )

    gate_message = _delivery_gate(run_dir)
    if gate_message:
        raise HTTPException(status_code=409, detail=gate_message)

    # Build inventory of files to include
    run_root = run_dir.resolve()
    inventory: list[tuple[Path, Path, os.stat_result]] = []
    for item in sorted(run_dir.rglob("*"), key=lambda path: path.as_posix().casefold()):
        if not item.is_file() or item.is_symlink() or item.suffix.lower() == ".zip":
            continue
        relative = item.relative_to(run_dir)
        if any(part.startswith(".") for part in relative.parts):
            continue
        resolved_item = item.resolve()
        if resolved_item != run_root and run_root not in resolved_item.parents:
            continue
        inventory.append((item, relative, item.stat()))

    if not inventory:
        raise FileNotFoundError("This run has no downloadable deliverables yet.")

    # Compute content hash for caching
    signature_payload = [(relative.as_posix(), stat_result.st_size, stat_result.st_mtime_ns)
                         for _, relative, stat_result in inventory]
    signature = hashlib.sha256(json.dumps(signature_payload, separators=(",", ":")).encode("utf-8")).hexdigest()
    archive_path = run_dir / f".datapilot-deliverables-{signature}.zip"

    # Create or reuse cached archive
    temp_zip: Path | None = None
    try:
        with _archive_lock:
            if not archive_path.is_file() or archive_path.stat().st_size == 0 or not zipfile.is_zipfile(archive_path):
                descriptor, raw_temp_path = tempfile.mkstemp(prefix=".datapilot-archive-", suffix=".tmp", dir=run_dir)
                os.close(descriptor)
                temp_zip = Path(raw_temp_path)
                with zipfile.ZipFile(temp_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
                    for item, relative, _ in inventory:
                        archive.write(item, arcname=relative.as_posix())
                if temp_zip.stat().st_size == 0:
                    raise zipfile.BadZipFile("The archive writer produced an empty file.")
                os.replace(temp_zip, archive_path)
                temp_zip = None
                # Clean stale archives
                for stale_archive in run_dir.glob(".datapilot-deliverables-*.zip"):
                    if stale_archive != archive_path:
                        try:
                            stale_archive.unlink(missing_ok=True)
                        except OSError:
                            logger.debug("A prior run archive is still in use: %s", stale_archive)
    except Exception as exc:
        if temp_zip is not None:
            _remove_temp_archive(temp_zip)
        logger.exception("Could not package deliverables for run %s", run_id)
        status = 404 if isinstance(exc, FileNotFoundError) else 500
        detail = str(exc) if status == 404 else f"Could not package deliverables for this run ({type(exc).__name__}). Retry the download or inspect the run files."
        raise HTTPException(status_code=status, detail=detail) from exc

    # Stream the archive file with proper headers
    file_size = archive_path.stat().st_size
    filename = f"{run_id}_deliverables.zip"

    def file_iterator(path: Path, chunk_size: int = 1024 * 1024):
        """Yield file chunks for streaming response while ignoring clean client aborts."""
        try:
            with open(path, "rb") as f:
                while chunk := f.read(chunk_size):
                    yield chunk
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            logger.debug("Client disconnected during archive download for run %s", run_id)
            return

    return StreamingResponse(
        file_iterator(archive_path),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Type": "application/zip",
            "Content-Length": str(file_size),
            "Cache-Control": "no-cache, no-store, must-revalidate",
        },
    )


def _remove_temp_archive(path: Path) -> None:
    """Remove a streamed temporary archive after the response closes, retrying Windows locks."""
    for attempt in range(6):
        try:
            path.unlink(missing_ok=True)
            return
        except PermissionError:
            if attempt < 5:
                time.sleep(0.15 * (attempt + 1))
        except OSError:
            logger.warning("Could not remove temporary archive file %s", path, exc_info=True)
            return
    logger.warning("Temporary archive file remained locked after retries: %s", path)

@app.get("/api/runs/{run_id}/images/{filename}")

def view_run_image(run_id: str, filename: str) -> Response:

    run_dir = _run_directory(run_id)

    suffix = Path(filename).suffix.lower()

    if Path(filename).name != filename or suffix not in {".png", ".jpg", ".jpeg"}:

        raise HTTPException(status_code=400, detail="Choose a generated PNG or JPEG image.")

    target = (run_dir / filename).resolve()

    if not target.is_relative_to(run_dir.resolve()) or target.parent != run_dir.resolve():
        raise HTTPException(status_code=404, detail="Generated image was not found.")

    if target.is_file():
        gate_message = _preview_delivery_gate(run_id, run_dir)
        if gate_message:
            raise HTTPException(status_code=409, detail=gate_message)

        media_type = "image/png" if suffix == ".png" else "image/jpeg"
        return FileResponse(target, media_type=media_type, headers={"Cache-Control": "private, no-cache"})

    if _run_exports_pending(run_id, run_dir):
        return JSONResponse(
            status_code=202,
            content={"status": "pending", "detail": "Generated image is not ready yet."},
            headers={"Retry-After": "1", "Cache-Control": "no-store"},
        )

    gate_message = _delivery_gate(run_dir)
    if gate_message:
        raise HTTPException(status_code=409, detail=gate_message)

    raise HTTPException(status_code=404, detail="Generated image was not found.")

@app.get("/api/runs/{run_id}/model-diagram")

def model_diagram(run_id: str) -> Response:

    run_dir = _run_directory(run_id)

    target = (run_dir / "model_schema.png").resolve()
    if not target.is_relative_to(run_dir.resolve()) or target.parent != run_dir.resolve():
        raise HTTPException(status_code=404, detail="The model diagram is not available for this run.")

    if target.is_file():
        gate_message = _preview_delivery_gate(run_id, run_dir)
        if gate_message:
            raise HTTPException(status_code=409, detail=gate_message)

        return FileResponse(target, media_type="image/png", headers={"Cache-Control": "private, no-cache"})

    if _run_exports_pending(run_id, run_dir):
        return JSONResponse(
            status_code=202,
            content={"status": "pending", "detail": "The model diagram is not ready yet."},
            headers={"Retry-After": "1", "Cache-Control": "no-store"},
        )

    gate_message = _delivery_gate(run_dir)
    if gate_message:
        raise HTTPException(status_code=409, detail=gate_message)

    raise HTTPException(status_code=404, detail="The model diagram is not available for this run.")


def _run_exports_pending(run_id: str, run_dir: Path) -> bool:
    """Recognize the initial package marker and asynchronous API export phase."""
    package_state = _read_json(run_dir / "analyst_package_status.json", {})
    package_warnings = package_state.get("warnings", []) if isinstance(package_state, dict) else []
    package_pending = (
        isinstance(package_state, dict)
        and (
            package_state.get("status") in {"pending", "running", "building"}
            or (
                package_state.get("status") == "partial"
                and any("analyst-package verification is pending" in str(warning).casefold() for warning in package_warnings)
            )
        )
    )
    if package_pending:
        return True

    with _jobs_lock:
        for job in _jobs.values():
            result = job.get("result") or {}
            if result.get("run_id") != run_id:
                continue
            if job.get("phase") == "core_ready":
                return True
            if job.get("status") in {"queued", "running", "completed"} and job.get("exports_status") in {"pending", "running", "building"}:
                return True
    return False


def _preview_delivery_gate(run_id: str, run_dir: Path) -> str | None:
    """Serve previews during export unless QA has explicitly failed."""
    if not _run_exports_pending(run_id, run_dir):
        return _delivery_gate(run_dir)

    package_state = _read_json(run_dir / "analyst_package_status.json", {})
    if not isinstance(package_state, dict):
        return _delivery_gate(run_dir)
    qa = package_state.get("qa_audit") or {}
    from .analyst_package.qa_gate import blocking_failures

    failed = blocking_failures(qa) if qa else []
    if package_state.get("delivery_blocked") or failed:
        return _delivery_gate(run_dir) or "Delivery blocked: package integrity checks did not pass."
    return None

def _run_email_job(email_job_id: str, run_id: str, run_dir: Path,

                   recipients: list[str], attachments: list[Path]) -> None:

    with _email_jobs_lock:

        _email_jobs[email_job_id].update(

            status="running", phase="prepare", progress=0,

            message="Preparing the delivery package…",

            started_at=datetime.now(timezone.utc).isoformat(),

        )

    def report_progress(phase: str, current: int, total: int, message: str) -> None:

        ratio = current / total if total else 0.0

        if phase == "package":

            progress = round(5 + 15 * ratio)

        elif phase == "drive_upload":

            progress = round(20 + 65 * ratio)

        elif phase == "drive_share":

            progress = round(85 + 10 * ratio)

        elif phase == "email_submit":

            progress = round(95 + 5 * ratio)

        else:

            progress = round(5 * ratio)

        with _email_jobs_lock:

            job = _email_jobs.get(email_job_id)

            if job is not None:

                job.update(phase=phase, progress=max(0, min(progress, 100)), message=message)

    try:

        result = submit_email(

            recipients, attachments, run_dir, False,

            progress_callback=report_progress,

        )

        drive = result.get("drive_delivery") or {}

        if drive.get("bundled"):

            access = "viewable by anyone with its link" if drive.get("sharing") == "anyone_with_link_reader" else "shared with the listed recipients"

            message = (

                f"Email submitted. {drive['file_count']} output files are in "

                f"{drive['archive_name']} in a Drive folder {access}."

            )

        else:

            message = "Email submitted with the available output files attached."

        with _email_jobs_lock:

            _email_jobs[email_job_id].update(

                status="completed", phase="complete", progress=100,

                message=message, result=result,

                finished_at=datetime.now(timezone.utc).isoformat(),

            )

    except Exception as exc:

        logger.exception("Email delivery failed for run %s", run_id)

        with _email_jobs_lock:

            _email_jobs[email_job_id].update(

                status="failed", phase="failed", progress=0,

                message=f"{type(exc).__name__}: {exc}",

                drive_folder_url=getattr(exc, "drive_folder_url", None),

                finished_at=datetime.now(timezone.utc).isoformat(),

            )

def _delivery_gate(run_dir: Path) -> str | None:
    """Return a refusal message when the package QA gate has not passed (None = delivery allowed)."""
    path = run_dir / "analyst_package_status.json"
    status = _read_json(path, {}) if path.is_file() else {}
    if not isinstance(status, dict) or not status:
        return "This run has no analyst_package_status.json, so its deliverables cannot be verified for delivery."
    if status.get("status") != "completed":
        return "Delivery blocked: the analyst package has not completed its privacy and quality checks."
    from .analyst_package.qa_gate import blocking_failures
    qa = status.get("qa_audit") or {}
    failed = blocking_failures(qa) if qa else ["qa_gate_did_not_run"]
    if status.get("delivery_blocked") or failed:
        return ("Delivery blocked: package integrity checks did not pass"
                + (f" ({', '.join(failed)})" if failed else "")
                + ". Review qa_audit_report.json and re-run before sending to stakeholders.")
    return None


@app.post("/api/runs/{run_id}/email", status_code=202)

def email_run(run_id: str, request: EmailRequest) -> dict[str, str]:

    run_dir = _run_directory(run_id)

    try:

        recipients = parse_recipients(request.recipients)

    except ValueError as exc:

        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if len(recipients) > 50:
        raise HTTPException(status_code=422, detail="Send to at most 50 recipients per delivery.")

    if not os.getenv("SMTP_USER", "").strip() or not os.getenv("SMTP_PASS", "").strip():
        raise HTTPException(
            status_code=503,
            detail="Email delivery is not configured. Set SMTP_USER and SMTP_PASS (a Google App Password) in .env, then restart the backend.",
        )

    gate_message = _delivery_gate(run_dir)
    if gate_message:
        raise HTTPException(status_code=409, detail=gate_message)

    attachments = [
        path for path in run_dir.iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and path.name != "email_status.json"
        and path.suffix.lower() != ".zip"
    ]

    if not attachments:

        raise HTTPException(status_code=404, detail="This run has no output files to send.")

    with _email_jobs_lock:

        active = any(

            job.get("run_id") == run_id and job.get("status") in {"queued", "running"}

            for job in _email_jobs.values()

        )

        if active:

            raise HTTPException(status_code=409, detail="Email delivery is already running for this analysis.")

        email_job_id = str(uuid.uuid4())

        _email_jobs[email_job_id] = {

            "job_id": email_job_id,

            "run_id": run_id,

            "status": "queued",

            "phase": "queued",

            "progress": 0,

            "message": "Email delivery is queued.",

            "created_at": datetime.now(timezone.utc).isoformat(),

        }

        worker = threading.Thread(

            target=_run_email_job,

            args=(email_job_id, run_id, run_dir, recipients, attachments),

            name=f"datapilot-email-{email_job_id[:8]}",

            daemon=True,

        )

        worker.start()

    return {"job_id": email_job_id, "status": "queued"}

@app.get("/api/email-jobs/{email_job_id}")

def get_email_job(email_job_id: str) -> dict[str, Any]:

    with _email_jobs_lock:

        job = _email_jobs.get(email_job_id)

        if not job:

            raise HTTPException(status_code=404, detail="Email status was not found.")

        return {

            key: value for key, value in job.items()

            if key not in {"run_id", "created_at", "started_at", "finished_at"}

        }

@app.api_route("/api/{api_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
async def unknown_api_route(api_path: str) -> JSONResponse:
    """Return JSON for unknown API paths instead of serving the frontend shell."""
    return JSONResponse(status_code=404, content={"error": "not_found", "detail": f"API endpoint /api/{api_path} was not found."})


if FRONTEND_DIST.is_dir() and (FRONTEND_DIST / "index.html").is_file():

    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="dashboard")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "agent.api:app",
        host=os.getenv("DATAPILOT_HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8787")),
    )

