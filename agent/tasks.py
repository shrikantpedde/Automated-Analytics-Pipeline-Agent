"""Task state manager for async pipeline execution."""
from __future__ import annotations

import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field


class TaskStatus(str, Enum):
    QUEUED = "queued"
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskPhase(str, Enum):
    QUEUE = "queue"
    UPLOAD = "upload"
    CLEANING = "cleaning"
    ANALYSIS = "analysis"
    REPORTING = "reporting"
    COMPLETE = "complete"
    FAILED_PHASE = "failed"


@dataclass
class TaskMetadata:
    job_id: str
    status: TaskStatus = TaskStatus.QUEUED
    phase: TaskPhase = TaskPhase.QUEUE
    message: str = "Task created"
    progress: int = 0
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    result: Optional[dict[str, Any]] = None
    error_code: Optional[str] = None


class TaskManager:
    """Thread-safe task state manager for pipeline jobs."""

    def __init__(self):
        self._tasks: dict[str, TaskMetadata] = {}
        self._lock = threading.RLock()
        self._active_task: Optional[str] = None

    def create_task(self, job_id: str) -> TaskMetadata:
        """Create a new task with initial state."""
        with self._lock:
            task = TaskMetadata(job_id=job_id)
            self._tasks[job_id] = task
            return task

    def get_task(self, job_id: str) -> Optional[TaskMetadata]:
        """Get task by ID."""
        with self._lock:
            return self._tasks.get(job_id)

    def update_task(
        self,
        job_id: str,
        *,
        status: Optional[TaskStatus] = None,
        phase: Optional[TaskPhase] = None,
        message: Optional[str] = None,
        progress: Optional[int] = None,
        started_at: Optional[str] = None,
        finished_at: Optional[str] = None,
        result: Optional[dict[str, Any]] = None,
        error_code: Optional[str] = None,
    ) -> bool:
        """Update task state. Returns True if task was found."""
        with self._lock:
            task = self._tasks.get(job_id)
            if not task:
                return False
            if status:
                task.status = status
            if phase:
                task.phase = phase
            if message is not None:
                task.message = message
            if progress is not None:
                task.progress = progress
            if started_at:
                task.started_at = started_at
            if finished_at:
                task.finished_at = finished_at
            if result is not None:
                task.result = result
            if error_code:
                task.error_code = error_code
            return True

    def complete_task(self, job_id: str, result: dict[str, Any]) -> bool:
        """Mark task as completed with result."""
        with self._lock:
            task = self._tasks.get(job_id)
            if not task:
                return False
            task.status = TaskStatus.COMPLETED
            task.phase = TaskPhase.COMPLETE
            task.finished_at = datetime.now(timezone.utc).isoformat()
            task.result = result
            task.progress = 100
            return True

    def fail_task(self, job_id: str, error: Exception) -> bool:
        """Mark task as failed."""
        with self._lock:
            task = self._tasks.get(job_id)
            if not task:
                return False
            task.status = TaskStatus.FAILED
            task.phase = TaskPhase.FAILED_PHASE
            task.finished_at = datetime.now(timezone.utc).isoformat()
            task.error_code = type(error).__name__
            task.message = f"{type(error).__name__}: {error}"
            return True

    def set_active_task(self, job_id: str) -> bool:
        """Set the currently active task (for mutual exclusion)."""
        with self._lock:
            if self._active_task is not None and self._active_task != job_id:
                current = self._tasks.get(self._active_task, {})
                if current.get("status") in {TaskStatus.QUEUED, TaskStatus.IN_PROGRESS, TaskStatus.PENDING}:
                    return False
            self._active_task = job_id
            return True

    def clear_active_task(self, job_id: str) -> None:
        """Clear the active task when complete."""
        with self._lock:
            if self._active_task == job_id:
                self._active_task = None

    def get_active_task_id(self) -> Optional[str]:
        """Get the currently active task ID."""
        with self._lock:
            return self._active_task

    def is_running(self) -> bool:
        """Check if there's an active running task."""
        with self._lock:
            if self._active_task is None:
                return False
            task = self._tasks.get(self._active_task)
            return task is not None and task.status == TaskStatus.IN_PROGRESS

    def to_dict(self, job_id: str) -> dict[str, Any]:
        """Convert task metadata to dict for API response."""
        with self._lock:
            task = self._tasks.get(job_id)
            if not task:
                return {}
            return {
                "job_id": task.job_id,
                "status": task.status.value,
                "phase": task.phase.value,
                "message": task.message,
                "progress": task.progress,
                "created_at": task.created_at,
                "started_at": task.started_at,
                "finished_at": task.finished_at,
                "result": task.result,
            }

    def list_tasks(self, limit: int = 25) -> list[dict[str, Any]]:
        """List recent tasks."""
        with self._lock:
            sorted_tasks = sorted(
                self._tasks.values(),
                key=lambda t: t.created_at,
                reverse=True,
            )[:limit]
            return [self.to_dict(t.job_id) for t in sorted_tasks]


# Global task manager instance
_task_manager = TaskManager()


def get_task_manager() -> TaskManager:
    """Get the global task manager."""
    return _task_manager


def cleanup_old_outputs(run_dir: Path, max_age_hours: int = 24) -> int:
    """Remove output directories older than max_age_hours. Returns count of removed dirs."""
    removed = 0
    if not run_dir.exists():
        return removed

    cutoff = time.time() - (max_age_hours * 3600)

    for item in run_dir.iterdir():
        if item.is_dir() and not item.is_symlink():
            try:
                if item.stat().st_mtime < cutoff:
                    shutil.rmtree(item, ignore_errors=True)
                    removed += 1
            except OSError:
                pass

    return removed


def update_pipeline_progress(
    job_id: str,
    phase: str,
    step: int,
    total: int,
    message: str,
) -> None:
    """Update pipeline progress during execution."""
    progress = int((step / total) * 100) if total > 0 else 0
    tm = get_task_manager()
    tm.update_task(job_id, phase=TaskPhase.ANALYSIS, progress=progress, message=message)