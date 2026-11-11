from __future__ import annotations
import time
import json
from pathlib import Path
from typing import Any
import psutil

class PerformanceLogger:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.metrics = {"start_time": time.time(), "latencies": {}}
        self.process = psutil.Process()

    def start_step(self, step_name: str):
        self.metrics["latencies"][step_name] = {"start": time.perf_counter()}

    def end_step(self, step_name: str, records_processed: int = 0):
        end = time.perf_counter()
        start = self.metrics["latencies"][step_name]["start"]
        latency = end - start

        self.metrics["latencies"][step_name].update({
            "end": end,
            "latency_seconds": latency,
            "records_processed": records_processed,
            "records_per_sec": records_processed / latency if latency > 0 else 0
        })

    def finalize(self):
        self.metrics["end_time"] = time.time()
        self.metrics["total_duration_seconds"] = self.metrics["end_time"] - self.metrics["start_time"]
        self.metrics["memory_usage_mb"] = self.process.memory_info().rss / (1024 * 1024)

        output_path = self.run_dir / "pipeline_sla_metrics.json"
        output_path.write_text(json.dumps(self.metrics, indent=2), encoding="utf-8")
