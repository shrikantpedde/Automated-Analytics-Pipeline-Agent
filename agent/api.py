from __future__ import annotations

import csv

import json

import logging

import re

import shutil

import stat

import tempfile

import threading

import uuid

import zipfile

from datetime import datetime, timezone

from functools import lru_cache

from pathlib import Path, PurePosixPath

from typing import Any

from dotenv import load_dotenv

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from fastapi.middleware.cors import CORSMiddleware

from fastapi.responses import FileResponse

from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel, Field

from agent.config import load_settings

from agent.emailer import parse_recipients, submit_email

from agent.multi_pipeline import run_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_ROOT = PROJECT_ROOT / "outputs"

UPLOAD_ROOT = PROJECT_ROOT / "work" / "web_uploads"

STAGED_UPLOAD_ROOT = UPLOAD_ROOT / "staged"

STAGED_UPLOAD_TTL_SECONDS = 6 * 60 * 60

FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

MAX_FILE_BYTES = 200 * 1024 * 1024

MAX_TOTAL_UPLOAD_BYTES = 1024 * 1024 * 1024

MAX_UPLOAD_COUNT = 100

ALLOWED_EXTENSIONS = {

    ".csv", ".xlsx", ".xls", ".xlsm", ".tsv", ".json", ".jsonl",

    ".parquet", ".sqlite", ".db", ".sql", ".feather", ".orc",

    ".h5", ".hdf5", ".sav", ".sas7bdat", ".dta", ".pkl", ".pickle",

    ".txt", ".xml",

}

load_dotenv(PROJECT_ROOT / ".env")

logger = logging.getLogger("datapilot.api")

app = FastAPI(title="DataPilot AI local API", version="1.0.0")

app.add_middleware(

    CORSMiddleware,

    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],

    allow_credentials=False,

    allow_methods=["GET", "POST"],

    allow_headers=["Content-Type"],

)

_jobs: dict[str, dict[str, Any]] = {}

_jobs_lock = threading.RLock()

_active_job_id: str | None = None

_email_jobs: dict[str, dict[str, Any]] = {}

_email_jobs_lock = threading.RLock()

class EmailRequest(BaseModel):

    recipients: str = Field(min_length=3, max_length=2000)

def _read_json(path: Path, default: Any = None) -> Any:

    try:

        return json.loads(path.read_text(encoding="utf-8"))

    except (OSError, json.JSONDecodeError):

        return default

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

def _cleanup_staged_uploads() -> None:

    """Remove upload selections abandoned for more than six hours."""

    if not STAGED_UPLOAD_ROOT.is_dir():

        return

    cutoff = datetime.now().timestamp() - STAGED_UPLOAD_TTL_SECONDS

    for path in STAGED_UPLOAD_ROOT.iterdir():

        try:

            if path.is_dir() and not path.is_symlink() and path.stat().st_mtime < cutoff:

                shutil.rmtree(path, ignore_errors=True)

        except OSError:

            logger.warning("Could not clean expired staged upload %s", path)

def _run_directory(run_id: str) -> Path:

    if not re.fullmatch(r"run_\d{8}_\d{6}", run_id):

        raise HTTPException(status_code=404, detail="Analysis run was not found.")

    path = (OUTPUT_ROOT / run_id).resolve()

    if path.parent != OUTPUT_ROOT.resolve() or not path.is_dir():

        raise HTTPException(status_code=404, detail="Analysis run was not found.")

    return path

def _summary(run_dir: Path, quality: dict[str, Any] | None = None) -> dict[str, Any]:

    quality = quality if quality is not None else (_read_json(run_dir / "quality_report.json", {}) or {})

    eda = _read_json(run_dir / "eda.json", {}) or {}

    manifest = _read_json(run_dir / "manifest.json", {}) or {}

    tables = quality.get("tables", {})

    rows_in = sum(int(item.get("raw_rows", 0) or 0) for item in tables.values())

    rows_kept = sum(int(item.get("cleaned_rows", 0) or 0) for item in tables.values())

    files = []

    for path in sorted(run_dir.iterdir(), key=lambda item: item.name.casefold()):

        if path.is_file():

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

        "minimum_retention": quality.get("minimum_retention"),

        "table_count": len(tables),

        "rows_in": rows_in,

        "rows_kept": rows_kept,

        "retention": (rows_kept / rows_in) if rows_in else 0,

        "kpis": eda.get("kpis", {}),

        "joined_dataset": eda.get("joined_dataset"),

        "key_insights": eda.get("key_insights", []),

        "quality": quality,

        "files": files,

        "llm_calls": manifest.get("llm_calls"),

    }

def _job_result(run_dir: Path, result: dict[str, Any]) -> dict[str, Any]:

    item = _summary(run_dir, result.get("quality"))

    item["domain_analysis"] = result.get("domain_analysis", {})

    return item

def _run_pipeline_job(job_id: str, input_dir: Path, min_retention: float, use_ai: bool,

                      allow_pickle: bool, memory_limit: str) -> None:

    global _active_job_id

    with _jobs_lock:

        _jobs[job_id].update(

            status="running",

            phase="analysis",

            message="Analyzing tables, validating quality, and building reports.",

            started_at=datetime.now(timezone.utc).isoformat(),

        )

    try:

        result = run_pipeline(

            input_dir=input_dir,

            output_dir=OUTPUT_ROOT,

            min_retention=min_retention,

            use_ai=use_ai,

            allow_pickle=allow_pickle,

            memory_limit=memory_limit,

        )

        run_dir = Path(result["output_dir"]).resolve()

        payload = _job_result(run_dir, result)

        with _jobs_lock:

            _jobs[job_id].update(

                status="completed",

                phase="complete",

                message="Analysis complete. Outputs are ready.",

                finished_at=datetime.now(timezone.utc).isoformat(),

                result=payload,

            )

    except Exception as exc:

        logger.exception("Analytics job %s failed", job_id)

        with _jobs_lock:

            _jobs[job_id].update(

                status="failed",

                phase="failed",

                message=f"{type(exc).__name__}: {exc}",

                finished_at=datetime.now(timezone.utc).isoformat(),

            )

    finally:

        shutil.rmtree(input_dir, ignore_errors=True)

        with _jobs_lock:

            if _active_job_id == job_id:

                _active_job_id = None

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    from fastapi.responses import Response
    return Response(status_code=204)

@app.get("/api/health")

def health() -> dict[str, Any]:

    settings = load_settings(PROJECT_ROOT / ".env")

    return {

        "status": "ok",

        "product": "DataPilot AI",

        "llm_provider": settings.llm_provider,

        "llm_configured": settings.llm_provider != "disabled",

    }

@app.post("/api/uploads", status_code=201)

async def stage_upload(

    files: list[UploadFile] = File(...),

    allow_pickle: bool = Form(False),

) -> dict[str, Any]:

    """Save selected files locally so users can upload first, then start analysis."""

    if not files:

        raise HTTPException(status_code=400, detail="Choose at least one supported data file.")

    if len(files) > MAX_UPLOAD_COUNT:

        raise HTTPException(status_code=413, detail=f"Upload at most {MAX_UPLOAD_COUNT} files per selection.")

    _cleanup_staged_uploads()

    STAGED_UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)

    upload_id = uuid.uuid4().hex

    stage_dir = STAGED_UPLOAD_ROOT / upload_id

    stage_dir.mkdir(parents=True, exist_ok=False)

    total_bytes = 0

    accepted = 0

    seen_paths: set[str] = set()

    try:

        for upload in files:

            relative = _safe_relative_path((upload.filename or "").replace("\\", "/"))

            suffix = Path(relative.name).suffix.lower()

            if suffix != ".zip" and suffix not in ALLOWED_EXTENSIONS:

                continue

            if suffix in {".pkl", ".pickle"} and not allow_pickle:

                raise HTTPException(status_code=400, detail="Pickle files can execute embedded code. Enable the trusted pickle option only for files you trust.")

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

                    if file_bytes > MAX_FILE_BYTES:

                        raise HTTPException(status_code=413, detail=f"{relative.name} exceeds the 200 MB per-file limit.")

                    if total_bytes > MAX_TOTAL_UPLOAD_BYTES:

                        raise HTTPException(status_code=413, detail="The total selected size exceeds the 1 GB per-run limit.")

                    target.write(chunk)

            accepted += 1

        if accepted == 0:

            raise HTTPException(status_code=400, detail="No supported data files were found. Choose a folder, supported data files, or a ZIP archive.")

        return {"upload_id": upload_id, "file_count": accepted, "size_bytes": total_bytes}

    except Exception:

        shutil.rmtree(stage_dir, ignore_errors=True)

        raise

    finally:

        for upload in files:

            await upload.close()

@app.post("/api/runs", status_code=202)

async def start_run(

    files: list[UploadFile] | None = File(default=None),

    upload_id: str = Form(""),

    min_retention: float = Form(0.80),

    use_ai: bool = Form(True),

    allow_pickle: bool = Form(False),

    memory_limit: str = Form("2GB"),

) -> dict[str, str]:

    global _active_job_id

    if not 0.50 <= min_retention <= 1.0:

        raise HTTPException(status_code=422, detail="Minimum row retention must be between 0.50 and 1.00.")

    if memory_limit not in {"1GB", "2GB", "4GB", "8GB"}:

        raise HTTPException(status_code=422, detail="Choose a supported memory limit: 1GB, 2GB, 4GB, or 8GB.")

    uploads = files or []

    staged_dir: Path | None = None

    staged_paths: list[tuple[Path, PurePosixPath]] = []

    if upload_id:

        if uploads:

            raise HTTPException(status_code=400, detail="Send either a staged upload or files, not both.")

        if not re.fullmatch(r"[0-9a-fA-F]{32}", upload_id):

            raise HTTPException(status_code=400, detail="The staged upload has expired or is invalid. Upload the files again.")

        STAGED_UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)

        staged_root = STAGED_UPLOAD_ROOT.resolve()

        staged_dir = (STAGED_UPLOAD_ROOT / upload_id).resolve()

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

        if _active_job_id is not None:

            active = _jobs.get(_active_job_id, {})

            if active.get("status") in {"queued", "running"}:

                raise HTTPException(status_code=409, detail="An analysis is already running. Wait for it to finish before starting another.")

        _active_job_id = job_id

    input_dir = UPLOAD_ROOT / job_id

    input_dir.mkdir(parents=True, exist_ok=False)

    total_upload_bytes = 0

    total_dataset_bytes = 0

    saved_paths: set[str] = set()

    accepted = 0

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

                if file_bytes > MAX_FILE_BYTES:

                    raise HTTPException(status_code=413, detail=f"{upload.filename or destination.name} exceeds the 200 MB per-file limit.")

                if total_upload_bytes > MAX_TOTAL_UPLOAD_BYTES:

                    raise HTTPException(status_code=413, detail="The total uploaded size exceeds the 1 GB per-run limit.")

                if not is_archive:

                    total_dataset_bytes += len(chunk)

                    if total_dataset_bytes > MAX_TOTAL_UPLOAD_BYTES:

                        raise HTTPException(status_code=413, detail="The total uncompressed dataset size exceeds the 1 GB per-run limit.")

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

                    with zipfile.ZipFile(temp_archive) as archive:

                        for member in archive.infolist():

                            if member.is_dir():

                                continue

                            if stat.S_ISLNK((member.external_attr >> 16) & 0xFFFF):

                                raise HTTPException(status_code=400, detail="ZIP archives containing symbolic links are not accepted.")

                            member_path = _safe_relative_path(member.filename)

                            if any(part == "__MACOSX" or part.startswith("._") for part in member_path.parts) or member_path.name == ".DS_Store":

                                continue

                            member_suffix = Path(member_path.name).suffix.lower()

                            if member_suffix not in ALLOWED_EXTENSIONS:

                                continue

                            if member_suffix in {".pkl", ".pickle"} and not allow_pickle:

                                raise HTTPException(status_code=400, detail="The ZIP contains a pickle file. Enable the trusted pickle option only if you trust every file in the archive.")

                            if member.file_size > MAX_FILE_BYTES:

                                raise HTTPException(status_code=413, detail=f"{member_path.name} inside the ZIP exceeds the 200 MB per-file limit.")

                            if total_dataset_bytes + member.file_size > MAX_TOTAL_UPLOAD_BYTES:

                                raise HTTPException(status_code=413, detail="The uncompressed ZIP contents exceed the 1 GB per-run dataset limit.")

                            target_relative = archive_root / member_path

                            destination = destination_for(target_relative)

                            written = 0

                            with archive.open(member, "r") as source, destination.open("wb") as target:

                                while chunk := source.read(1024 * 1024):

                                    written += len(chunk)

                                    total_dataset_bytes += len(chunk)

                                    if written > MAX_FILE_BYTES or total_dataset_bytes > MAX_TOTAL_UPLOAD_BYTES:

                                        raise HTTPException(status_code=413, detail="The uncompressed ZIP contents exceed the configured per-file or per-run limit.")

                                    target.write(chunk)

                            if written != member.file_size:

                                raise HTTPException(status_code=400, detail=f"ZIP member {member_path.name} has an invalid size record.")

                            accepted += 1

                            if accepted > MAX_UPLOAD_COUNT:

                                raise HTTPException(status_code=413, detail=f"A run may contain at most {MAX_UPLOAD_COUNT} data files, including files inside ZIP archives.")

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

            if suffix in {".pkl", ".pickle"} and not allow_pickle:

                raise HTTPException(status_code=400, detail="Pickle files can execute embedded code. Enable the trusted pickle option only for files you trust.")

            destination = destination_for(relative)

            await save_upload(upload, destination, is_archive=False)

            await upload.close()

            accepted += 1

            if accepted > MAX_UPLOAD_COUNT:

                raise HTTPException(status_code=413, detail=f"Upload at most {MAX_UPLOAD_COUNT} supported data files per run.")

        if accepted == 0:

            raise HTTPException(status_code=400, detail="No supported table files were found. Choose a folder, supported CSV/Excel/JSON/database/statistical/text files, or a ZIP archive containing them.")

        with _jobs_lock:

            _jobs[job_id] = {

                "job_id": job_id,

                "status": "queued",

                "phase": "queued",

                "message": "Files uploaded. Analysis is queued.",

                "created_at": datetime.now(timezone.utc).isoformat(),

                "uploaded_file_count": accepted,

            }

        worker = threading.Thread(

            target=_run_pipeline_job,

            args=(job_id, input_dir, min_retention, use_ai, allow_pickle, memory_limit),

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

            if _active_job_id == job_id:

                _active_job_id = None

        raise

    except Exception:

        shutil.rmtree(input_dir, ignore_errors=True)

        with _jobs_lock:

            if _active_job_id == job_id:

                _active_job_id = None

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

    # Fallback: if the server restarted (e.g. uvicorn --reload) and lost
    # the in-memory job dict, recover the latest completed run from disk.

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    candidates = sorted(
        (p for p in OUTPUT_ROOT.glob("run_*") if p.is_dir() and re.fullmatch(r"run_\d{8}_\d{6}", p.name)),
        key=lambda p: p.name,
        reverse=True,
    )

    if candidates:

        latest = candidates[0]

        summary = _summary(latest)

        return {
            "job_id": job_id,
            "status": "completed",
            "phase": "complete",
            "message": "Analysis complete. Outputs are ready.",
            "result": summary,
        }

    raise HTTPException(status_code=404, detail="No analysis runs found. Start a new analysis.")

@app.get("/api/runs")

def list_runs() -> dict[str, Any]:

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    runs = []

    for path in OUTPUT_ROOT.glob("run_*"):

        if path.is_dir() and re.fullmatch(r"run_\d{8}_\d{6}", path.name):

            summary = _summary(path)

            runs.append({

                key: summary[key]

                for key in ("run_id", "created_at", "gate_status", "table_count", "rows_in", "rows_kept", "retention", "files")

            })

    runs.sort(key=lambda item: item["created_at"], reverse=True)

    return {"runs": runs[:25]}

@app.get("/api/dashboard-data")
def get_dashboard_data(run_id: str | None = None) -> dict[str, Any]:
    """Return the latest (or selected run's) machine-readable analytics for the UI."""
    if run_id:
        run_dir = _run_directory(run_id)
    else:
        if not OUTPUT_ROOT.is_dir():
            return {
                "available": False, "run_id": None, "summary": None,
                "missing_values_handled": 0,
                "metrics": {"columns": [], "rows": [], "total_rows": 0, "truncated": False},
            }
        candidates = [
            path for path in OUTPUT_ROOT.glob("run_*")
            if path.is_dir() and re.fullmatch(r"run_\d{8}_\d{6}", path.name)
        ]
        if not candidates:
            return {
                "available": False, "run_id": None, "summary": None,
                "missing_values_handled": 0,
                "metrics": {"columns": [], "rows": [], "total_rows": 0, "truncated": False},
            }
        run_dir = max(candidates, key=lambda path: (path.name, path.stat().st_mtime_ns))

    summary = _read_json(run_dir / "analysis_summary.json")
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
        "available": bool(summary is not None or metric_rows),
        "run_id": run_dir.name,
        "summary": summary,
        "missing_values_handled": missing_values_handled,
        "metrics": {
            "columns": metric_columns,
            "rows": metric_rows,
            "total_rows": total_metrics,
            "truncated": truncated,
        },
    }

@app.get("/api/runs/{run_id}")

def get_run(run_id: str) -> dict[str, Any]:

    return _summary(_run_directory(run_id))


@app.delete("/api/runs/{run_id}")

def delete_run(run_id: str) -> dict[str, str]:
    """Delete an analysis run and all its files from disk."""
    run_dir = _run_directory(run_id)
    try:
        shutil.rmtree(run_dir, ignore_errors=False)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not delete run directory: {exc}")
    return {"status": "deleted", "run_id": run_id}

@app.get("/api/runs/{run_id}/model-schema")

def get_model_schema(run_id: str) -> Any:

    value = _read_json(_run_directory(run_id) / "model_schema.json")

    if value is None:

        raise HTTPException(status_code=404, detail="The model schema is not available for this run.")

    return value

@app.get("/api/runs/{run_id}/eda")

def get_eda(run_id: str) -> Any:

    value = _read_json(_run_directory(run_id) / "eda.json")

    if value is None:

        raise HTTPException(status_code=404, detail="EDA results are not available for this run.")

    return value

@app.get("/api/runs/{run_id}/preview/{filename}")

def preview_csv(run_id: str, filename: str, page: int = 1, page_size: int = 100) -> dict[str, Any]:

    run_dir = _run_directory(run_id)

    if Path(filename).name != filename:

        raise HTTPException(status_code=400, detail="Choose a generated output file to preview.")

    target = (run_dir / filename).resolve()

    if target.parent != run_dir.resolve() or not target.is_file():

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

            workbook = load_workbook(target, read_only=True, data_only=True)

            try:

                if not workbook.worksheets:

                    return {"preview_type": "table", "filename": filename, "columns": [], "rows": [],

                            "page": 1, "page_size": page_size, "page_count": 1, "total_rows": 0,

                            "has_previous": False, "has_next": False, "sheet_name": ""}

                sheet = workbook.worksheets[0]

                total_rows = max(0, sheet.max_row - 1)

                page_count = max(1, (total_rows + page_size - 1) // page_size)

                page = min(page, page_count)

                values = sheet.iter_rows(min_row=1, max_row=min(sheet.max_row, page * page_size + 1),

                                         values_only=True)

                header = next(values, ())

                columns = [str(value) if value is not None else f"column_{index + 1}"

                           for index, value in enumerate(header)]

                offset = (page - 1) * page_size

                rows = []

                for index, row in enumerate(values):

                    if index < offset:

                        continue

                    if len(rows) >= page_size:

                        break

                    rows.append({

                        column: "" if row[column_index] is None else str(row[column_index])

                        for column_index, column in enumerate(columns)

                    })

                return {"preview_type": "table", "filename": filename, "columns": columns, "rows": rows,

                        "page": page, "page_size": page_size, "page_count": page_count,

                        "total_rows": total_rows, "has_previous": page > 1, "has_next": page < page_count,

                        "sheet_name": sheet.title}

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

    target = (run_dir / filename).resolve()

    if target.parent != run_dir.resolve() or not target.is_file():

        raise HTTPException(status_code=404, detail="Output file was not found.")

    if inline and target.suffix.lower() == ".pdf":
        return FileResponse(target, filename=target.name, media_type="application/pdf", content_disposition_type="inline")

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

    return FileResponse(
        target,
        filename=target.name,
        content_disposition_type="attachment",
        headers={"Content-Disposition": f'attachment; filename="{target.name}"'},
    )

@app.get("/api/runs/{run_id}/archive")
def download_archive(run_id: str) -> FileResponse:
    run_dir = _run_directory(run_id)
    zip_path = run_dir / f"{run_id}_deliverables.zip"
    temp_zip = run_dir / f".{run_id}_{uuid.uuid4().hex[:8]}.zip"
    try:
        with zipfile.ZipFile(temp_zip, "w", zipfile.ZIP_DEFLATED) as archive:
            for item in sorted(run_dir.rglob("*"), key=lambda p: p.as_posix().casefold()):
                if not item.is_file() or item.is_symlink() or item.suffix.lower() == ".zip":
                    continue
                relative = item.relative_to(run_dir)
                if any(part.startswith(".") for part in relative.parts):
                    continue
                archive.write(item, arcname=relative.as_posix())
        temp_zip.replace(zip_path)
    except OSError as exc:
        temp_zip.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Could not package run deliverables: {exc}") from exc
    return FileResponse(
        zip_path,
        filename=f"{run_id}_deliverables.zip",
        media_type="application/zip",
        content_disposition_type="attachment",
        headers={
            "Content-Disposition": f'attachment; filename="{run_id}_deliverables.zip"',
            "Content-Type": "application/zip",
        },
    )

@app.get("/api/runs/{run_id}/images/{filename}")

def view_run_image(run_id: str, filename: str) -> FileResponse:

    run_dir = _run_directory(run_id)

    suffix = Path(filename).suffix.lower()

    if Path(filename).name != filename or suffix not in {".png", ".jpg", ".jpeg"}:

        raise HTTPException(status_code=400, detail="Choose a generated PNG or JPEG image.")

    target = (run_dir / filename).resolve()

    if target.parent != run_dir.resolve() or not target.is_file():

        raise HTTPException(status_code=404, detail="Generated image was not found.")

    media_type = "image/png" if suffix == ".png" else "image/jpeg"

    return FileResponse(target, media_type=media_type)

@app.get("/api/runs/{run_id}/model-diagram")

def model_diagram(run_id: str) -> FileResponse:

    run_dir = _run_directory(run_id)

    target = run_dir / "model_schema.png"

    if not target.is_file():

        raise HTTPException(status_code=404, detail="The model diagram is not available for this run.")

    return FileResponse(target, media_type="image/png")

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

            message = (

                f"Email submitted. {drive['file_count']} output files are in "

                f"{drive['archive_name']} in a Drive folder viewable by anyone with its link."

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

@app.post("/api/runs/{run_id}/email", status_code=202)

def email_run(run_id: str, request: EmailRequest) -> dict[str, str]:

    run_dir = _run_directory(run_id)

    try:

        recipients = parse_recipients(request.recipients)

    except ValueError as exc:

        raise HTTPException(status_code=422, detail=str(exc)) from exc

    attachments = [path for path in run_dir.iterdir() if path.is_file() and path.name != "email_status.json"]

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

if FRONTEND_DIST.is_dir() and (FRONTEND_DIST / "index.html").is_file():

    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="dashboard")

