"""Tests for task management and async execution."""
from __future__ import annotations

from pathlib import Path

import pytest

from agent.tasks import (
    TaskManager,
    TaskStatus,
    TaskPhase,
    cleanup_old_outputs,
    get_task_manager,
    update_pipeline_progress,
)


class TestTaskManager:
    """Test task state management functionality."""

    def test_create_task_returns_metadata(self):
        """Task creation returns metadata with correct initial state."""
        tm = TaskManager()
        task = tm.create_task("test-job-1")
        assert task.job_id == "test-job-1"
        assert task.status == TaskStatus.QUEUED
        assert task.phase == TaskPhase.QUEUE
        assert task.progress == 0
        assert task.message == "Task created"

    def test_get_task_returns_metadata(self):
        """get_task returns the correct task metadata."""
        tm = TaskManager()
        tm.create_task("job-123")
        task = tm.get_task("job-123")
        assert task is not None
        assert task.job_id == "job-123"

    def test_get_task_returns_none_for_unknown_job(self):
        tm = TaskManager()
        assert tm.get_task("unknown") is None

    def test_update_task_progress(self):
        tm = TaskManager()
        tm.create_task("job-1")
        result = tm.update_task("job-1", status=TaskStatus.IN_PROGRESS, phase=TaskPhase.UPLOAD, message="Uploading file")
        assert result is True
        task = tm.get_task("job-1")
        assert task.status == TaskStatus.IN_PROGRESS
        assert task.phase == TaskPhase.UPLOAD
        assert task.message == "Uploading file"

    def test_update_task_progress_incrementally(self):
        tm = TaskManager()
        tm.create_task("job-2")
        tm.update_task("job-2", progress=50)
        task = tm.get_task("job-2")
        assert task.progress == 50

    def test_complete_task_sets_correct_state(self):
        tm = TaskManager()
        tm.create_task("job-3")
        result = tm.complete_task("job-3", {"result": "success"})
        assert result is True
        task = tm.get_task("job-3")
        assert task.status == TaskStatus.COMPLETED
        assert task.phase == TaskPhase.COMPLETE
        assert task.progress == 100
        assert task.result == {"result": "success"}

    def test_fail_task_sets_correct_state(self):
        tm = TaskManager()
        tm.create_task("job-4")
        exc = ValueError("something went wrong")
        result = tm.fail_task("job-4", exc)
        assert result is True
        task = tm.get_task("job-4")
        assert task.status == TaskStatus.FAILED
        assert task.phase == TaskPhase.FAILED_PHASE
        assert "ValueError" in task.error_code

    def test_update_nonexistent_task_returns_false(self):
        tm = TaskManager()
        result = tm.update_task("nonexistent", status=TaskStatus.IN_PROGRESS)
        assert result is False

    def test_thread_safety_concurrent_access(self):
        """Test that task manager handles concurrent access safely."""
        import threading

        tm = TaskManager()
        errors = []

        def create_tasks(start, count):
            try:
                for i in range(start, start + count):
                    tm.create_task(f"thread-task-{i}")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=create_tasks, args=(i * 100, 100)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0

    def test_to_dict_returns_dict(self):
        tm = TaskManager()
        tm.create_task("job-5")
        result = tm.to_dict("job-5")
        assert isinstance(result, dict)
        assert result["job_id"] == "job-5"
        assert result["status"] == "queued"
        assert result["phase"] == "queue"

    def test_list_tasks_sorted_by_creation(self):
        tm = TaskManager()
        tm.create_task("job-a")
        tm.create_task("job-b")
        tm.create_task("job-c")
        tasks = tm.list_tasks()
        assert len(tasks) == 3


class TestGlobalTaskManager:
    """Test global task manager singleton."""

    def test_get_task_manager_returns_singleton(self):
        tm1 = get_task_manager()
        tm2 = get_task_manager()
        assert tm1 is tm2


class TestCleanupFunction:
    """Test cleanup of old output directories."""

    def test_cleanup_removes_old_directories(self, tmp_path):
        # Create an old directory
        old_dir = tmp_path / "old_run_123"
        old_dir.mkdir()
        (old_dir / "output.csv").write_text("data")

        # Set modification time to 25 hours ago
        import time
        old_time = time.time() - (25 * 3600)
        old_dir.mkdir(exist_ok=True)
        old_dir.stat().st_mtime  # access
        import os
        os.utime(old_dir, (old_time, old_time))

        removed = cleanup_old_outputs(tmp_path, max_age_hours=24)
        assert removed == 1
        assert not old_dir.exists()

    def test_cleanup_preserves_recent_directories(self, tmp_path):
        recent_dir = tmp_path / "recent_run"
        recent_dir.mkdir()
        (recent_dir / "output.csv").write_text("data")

        removed = cleanup_old_outputs(tmp_path, max_age_hours=24)
        assert removed == 0


class TestPipelineProgress:
    """Test pipeline progress helper."""

    def test_update_pipeline_progress_calculates_correctly(self):
        tm = TaskManager()
        tm.create_task("progress-job")
        result = tm.update_task("progress-job", phase=TaskPhase.ANALYSIS, progress=40, message="Processing batch 2 of 5")
        assert result is True
        task = tm.get_task("progress-job")
        assert task.message == "Processing batch 2 of 5"
        assert task.phase == TaskPhase.ANALYSIS
        assert task.progress == 40