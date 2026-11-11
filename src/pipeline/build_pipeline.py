#!/usr/bin/env python3
"""Production-ready build script for DataPilot AI Pipeline.

This script orchestrates the complete data pipeline execution,
from data ingestion to executive report generation.

Usage:
    python build_pipeline.py [--input INPUT_DIR] [--output OUTPUT_DIR] [--config CONFIG_PATH]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def setup_logging(log_level: int = logging.INFO) -> None:
    """Configure comprehensive logging."""
    handlers: List[logging.Handler] = [
        logging.StreamHandler(sys.stdout)
    ]

    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(
        log_dir / f"build_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    handlers.append(file_handler)

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers
    )


logger = logging.getLogger(__name__)


def run_pipeline(
    source_dir: str,
    output_dir: Optional[str] = None,
    config_path: Optional[str] = None,
    skip_dq: bool = False
) -> Dict[str, Any]:
    """
    Run the complete production data pipeline.

    Args:
        source_dir: Directory containing source data files
        output_dir: Directory for output files
        config_path: Path to optional YAML config

    Returns:
        Pipeline execution results
    """
    from src.pipeline.dynamic_pipeline import DynamicDataPipeline

    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

    pipeline = DynamicDataPipeline(config_path=config_path)

    results = pipeline.run_full_pipeline(
        source_dir=source_dir,
        skip_dq=skip_dq
    )

    if output_dir and results["status"] == "success":
        results_path = Path(output_dir) / "pipeline_results.json"
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Results written to {results_path}")

    return results


def generate_executive_report(
    silver_db: str,
    vault_db: str,
    gold_path: str,
    output_dir: str
) -> Dict[str, Any]:
    """
    Generate executive report from pipeline outputs.

    Args:
        silver_db: Path to Silver layer DuckDB
        vault_db: Path to Vault DuckDB
        gold_path: Path to Gold layer Parquet
        output_dir: Output directory for reports

    Returns:
        Report generation results
    """
    from src.reporting.executive_report import ExecutiveReportGenerator

    generator = ExecutiveReportGenerator(
        silver_db=silver_db,
        vault_db=vault_db,
        gold_path=gold_path,
        output_dir=output_dir
    )

    result = generator.generate()

    return result


def build_project(
    input_dir: str,
    output_dir: str,
    config_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Build the complete project: pipeline run + executive report.

    Args:
        input_dir: Source data directory
        output_dir: Output directory for all artifacts

    Returns:
        Complete build results
    """
    logger.info("=" * 70)
    logger.info("DATAPILOT AI - PRODUCTION BUILD INITIATED")
    logger.info("=" * 70)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    build_results = {
        "build_start": datetime.now(timezone.utc).isoformat(),
        "pipeline": None,
        "report": None,
        "errors": [],
        "status": "in_progress"
    }

    try:
        logger.info("Phase 1: Running data pipeline...")
        pipeline_results = run_pipeline(
            source_dir=input_dir,
            output_dir=output_dir,
            config_path=config_path
        )
        build_results["pipeline"] = pipeline_results

        if pipeline_results["status"] != "success":
            logger.warning(f"Pipeline status: {pipeline_results['status']}")
            build_results["status"] = "partial_success"

        logger.info("Phase 2: Generating executive report...")
        report_results = generate_executive_report(
            silver_db="data/silver/silver.db",
            vault_db="data/vault/vault.db",
            gold_path="data/gold",
            output_dir=output_dir
        )
        build_results["report"] = report_results

        build_results["status"] = "success"

    except Exception as e:
        logger.error(f"Build failed: {e}", exc_info=True)
        build_results["errors"].append(str(e))
        build_results["status"] = "failed"

    build_results["build_end"] = datetime.now(timezone.utc).isoformat()
    build_results["duration_seconds"] = (
        datetime.now(timezone.utc) -
        datetime.fromisoformat(build_results["build_start"].replace("Z", "+00:00"))
    ).total_seconds() if build_results["build_start"] else 0

    summary_path = output_path / "build_results.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(build_results, f, indent=2, default=str)

    logger.info("=" * 70)
    logger.info(f"BUILD COMPLETE: {build_results['status']} | Duration: {build_results['duration_seconds']:.2f}s")
    logger.info(f"Results: {summary_path}")
    logger.info("=" * 70)

    return build_results


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Build DataPilot AI Pipeline - Full Production Execution"
    )

    parser.add_argument(
        "--input", "-i",
        default="sample_data",
        help="Input directory containing source data"
    )

    parser.add_argument(
        "--output", "-o",
        default="outputs",
        help="Output directory for results and reports"
    )

    parser.add_argument(
        "--config", "-c",
        default=None,
        help="Optional configuration YAML file"
    )

    parser.add_argument(
        "--pipeline-only",
        action="store_true",
        help="Run only the pipeline, skip report generation"
    )

    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Generate report only (requires pipeline already run)"
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )

    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    setup_logging(log_level)

    if args.report_only:
        result = generate_executive_report(
            silver_db="data/silver/silver.db",
            vault_db="data/vault/vault.db",
            gold_path="data/gold",
            output_dir=args.output
        )
        print(f"Report generated: {result.get('report_files', {})}")
        return 0

    results = build_project(
        input_dir=args.input,
        output_dir=args.output,
        config_path=args.config
    )

    print(f"\nBuild Status: {results['status']}")
    print(f"Pipeline: {results.get('pipeline', {}).get('status', 'N/A')}")
    if results.get('pipeline', {}).get('bronze'):
        print(f"Bronze: {results['pipeline']['bronze'].get('ingested_count', 0)} files ingested")
    print(f"Report: {results.get('report', {}).get('status', 'N/A')}")
    print(f"Duration: {results['duration_seconds']:.2f}s")

    return 0 if results['status'] == 'success' else 1


if __name__ == "__main__":
    sys.exit(main())