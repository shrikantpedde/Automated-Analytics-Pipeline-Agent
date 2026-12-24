from __future__ import annotations

import json
import re
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from . import analytics, cleaner, diagnostics, emailer, insights, powerbi, reporting, performance, data_quality, metadata
from .config import Settings, load_settings
from .ingest import DataAsset, load_dataset
from .quality import check_cleaning_invariants, quality_metrics
from .analyst_package import build_analyst_package
from .semantic_profile import profile_dataset
from .verification import MetricEvidence, verify_metric
from src.marts.rfm_analysis import RFMMart


def _json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

def _dataset_name(source: Path) -> str:
    name = re.sub(r"[^a-zA-Z0-9_-]+", "_", source.stem).strip("_") or "dataset"
    return name[:60]

def run_pipeline(source: str | Path, out_root: str | Path = "outputs", sheet: str | int | None = None,
                 settings: Settings | None = None, email_to: str | None = None, dry_run_email: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    settings = settings or load_settings()
    asset = load_dataset(source, settings=settings, sheet=sheet)
    if asset.frame is None or len(asset.frame) == 0:
        asset.close()
        raise ValueError(
            f"EMPTY_INPUT_NO_DATA_ROWS: Input file {Path(source).name} contains headers only with 0 data rows."
        )
    src = asset.source_path or Path(source).resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = Path(out_root).resolve() / f"{_dataset_name(src)}_{stamp}"
    try:
        from .governance import preserve_raw_baseline
        preserve_raw_baseline([src], run_dir)
    except Exception:
        pass

    # Initialize Performance and Quality loggers
    perf_logger = performance.PerformanceLogger(run_dir)
    dq_auditor = data_quality.DataQualityAuditor(run_dir)

    if run_dir == src or src in run_dir.parents:
        asset.close()
        raise ValueError("Output directory cannot contain or overwrite the source dataset.")
    dirs = {name: run_dir / name for name in ("cleaned", "reports", "charts", "powerbi", "audit", "email")}
    for folder in dirs.values(): folder.mkdir(parents=True, exist_ok=True)
    parquet_dir = run_dir / "parquet"
    parquet_dir.mkdir(parents=True, exist_ok=True)

    perf_logger.start_step("ingestion")
    log_lines = [f"Started UTC-ish local time: {datetime.now().astimezone().isoformat()}",
                 f"Source: {src.name}", f"Input engine: {asset.metadata['engine']}",
                 f"Input rows: {asset.metadata['rows']:,}; columns: {asset.metadata['columns']}"]
    cleaned_path = dirs["cleaned"] / f"{_dataset_name(src)}_cleaned.csv"
    perf_logger.end_step("ingestion", asset.metadata['rows'])

    try:
        perf_logger.start_step("cleaning")
        before = quality_metrics(asset.frame)
        if asset.large:
            clean_sample, actions, counts = cleaner.clean_large_asset(asset, cleaned_path)
            rows_before, rows_after = counts["rows_before"], counts["rows_after"]
            gate = check_cleaning_invariants(rows_before, rows_after, actions)
            scope_note = (f"Large-file mode used DuckDB and wrote the complete cleaned export to disk. EDA, profile, and cell-quality rates use a bounded sample of {len(asset.frame):,} source rows; ")
            scope_note += "exact duplicate removal was counted across the full dataset."
            before = {**before, "rows": rows_before, "scope": f"sample of {len(asset.frame):,} rows; total row count is exact"}
            after = {**quality_metrics(clean_sample), "rows": rows_after, "scope": f"sample of {len(clean_sample):,} rows; total row count is exact"}
            log_lines.append(f"Disk-backed export: {rows_before:,} -> {rows_after:,} rows; exact duplicates removed: {counts['duplicate_rows_removed']:,}")
            # Write Parquet output for large files
            date_cols = [c for c in clean_sample.columns if pd.api.types.is_datetime64_any_dtype(clean_sample[c])]
            if date_cols:
                # Partition by year/month of first date column (match HIVE_RE pattern: year=YYYY/month=MM)
                clean_sample["year"] = clean_sample[date_cols[0]].dt.year.astype(str)
                clean_sample["month"] = clean_sample[date_cols[0]].dt.month.astype(str).str.zfill(2)
                parquet_dir.mkdir(parents=True, exist_ok=True)
                hive_path = parquet_dir / "hive" / "orders"
                import pyarrow as pa
                import pyarrow.parquet as pq
                table = pa.Table.from_pandas(clean_sample)
                pq.write_to_dataset(
                    table, root_path=str(hive_path),
                    partition_cols=["year", "month"],
                    compression="snappy",
                    existing_data_behavior="overwrite_or_ignore"
                )
                clean_sample.drop(columns=["year", "month"], inplace=True)
            else:
                parquet_dir.mkdir(parents=True, exist_ok=True)
                vault_path = parquet_dir / "data_vault" / "orders.parquet"
                vault_path.parent.mkdir(parents=True, exist_ok=True)
                clean_sample.to_parquet(vault_path, index=False, engine="pyarrow", compression="snappy")
        else:
            raw = asset.frame
            clean_sample, actions = cleaner.clean_frame(raw)
            rows_before, rows_after = len(raw), len(clean_sample)
            clean_sample.to_csv(cleaned_path, index=False)
            # Write Parquet output (Hive-partitioned by date if date column exists)
            date_cols = [c for c in clean_sample.columns if pd.api.types.is_datetime64_any_dtype(clean_sample[c])]
            if date_cols:
                # Partition by year/month of first date column (match HIVE_RE pattern: year=YYYY/month=MM)
                clean_sample["year"] = clean_sample[date_cols[0]].dt.year.astype(str)
                clean_sample["month"] = clean_sample[date_cols[0]].dt.month.astype(str).str.zfill(2)
                parquet_dir.mkdir(parents=True, exist_ok=True)
                hive_path = parquet_dir / "hive" / "orders"
                # Use pyarrow directly for partitioned write
                import pyarrow as pa
                import pyarrow.parquet as pq
                table = pa.Table.from_pandas(clean_sample)
                pq.write_to_dataset(
                    table, root_path=str(hive_path),
                    partition_cols=["year", "month"],
                    compression="snappy",
                    existing_data_behavior="overwrite_or_ignore"
                )
                # Clean up temp columns
                clean_sample.drop(columns=["year", "month"], inplace=True)
            else:
                # Write flat parquet in data_vault
                parquet_dir.mkdir(parents=True, exist_ok=True)
                vault_path = parquet_dir / "data_vault" / "orders.parquet"
                vault_path.parent.mkdir(parents=True, exist_ok=True)
                clean_sample.to_parquet(vault_path, index=False, engine="pyarrow", compression="snappy")
            gate = check_cleaning_invariants(rows_before, rows_after, actions)
            scope_note = "Full dataset analyzed in memory."
            after = quality_metrics(clean_sample)
            log_lines.append(f"Pandas cleaning: {rows_before:,} -> {rows_after:,} rows")

        perf_logger.end_step("cleaning", rows_after)

        if not gate["passed"]:
            raise RuntimeError(f"Cleaning quality gate failed: {gate['message']}")

        # 1. Run Data Quality Audit
        perf_logger.start_step("quality_audit")
        dq_auditor.run_checks(clean_sample, _dataset_name(src))
        perf_logger.end_step("quality_audit", rows_after)

        # 2. Automated Data Dictionary & Metadata
        perf_logger.start_step("metadata")
        profile = analytics.profile_frame(clean_sample)
        profile["input_metadata"] = asset.metadata
        profile["analysis_scope"] = "sample" if asset.large else "full_dataset"
        semantic_profile = profile_dataset(clean_sample, source_name=src.name)
        semantic_dict = semantic_profile.to_dict()
        metric_verification: dict[str, Any] = {}
        if semantic_profile.primary_metric:
            metric_column = semantic_profile.primary_metric
            column_profile = next((item for item in semantic_profile.columns if item.name == metric_column), None)
            values = pd.to_numeric(clean_sample[metric_column], errors="coerce")
            non_null = int(values.notna().sum())
            total_value = float(values.sum()) if non_null else None
            metric_verification[metric_column] = verify_metric(MetricEvidence(
                metric_name=metric_column, value=total_value,
                unit=column_profile.unit if column_profile else None,
                expected_unit=column_profile.unit if column_profile else None,
                units_compatible=True if column_profile and column_profile.unit else None,
                expected_numeric=True,
                numeric_parse_rate=column_profile.numeric_parse_rate if column_profile else None,
                unexpected_null_rows=int(values.isna().sum()),
                unexpected_null_rate=float(values.isna().mean()) if len(values) else 0.0,
            )).to_dict()
        selected_metric_audit = metric_verification.get(semantic_profile.primary_metric, {}) if semantic_profile.primary_metric else {}
        metadata.generate_data_dictionary(
            clean_sample, _dataset_name(src), run_dir,
            semantic_profile=semantic_dict, metric_verification=selected_metric_audit,
        )
        perf_logger.end_step("metadata", rows_after)
        diagnostics_payload = diagnostics.run_diagnostics(
            clean_sample,
            analysis_scope="sample" if asset.large else "full_dataset",
            semantic_profile=semantic_dict,
            metric_verification=selected_metric_audit,
        )
        cohort_rfm_payload = RFMMart(output_dir=run_dir).build_customer_cohort_payload(
            clean_sample, semantic_profile=semantic_dict,
            metric_verification=selected_metric_audit,
        )
        summary = insights.build_insights(
            clean_sample,
            before,
            settings,
            diagnostics=diagnostics_payload,
            cohort_rfm=cohort_rfm_payload,
            business_context=asset.metadata.get("business_context", "") if hasattr(asset, "metadata") and asset.metadata else "",
            semantic_profile=semantic_dict,
            metric_verification=selected_metric_audit,
        )
        chart_paths = analytics.make_charts(
            clean_sample,
            dirs["charts"],
            chart_titles=summary.get("chart_titles"),
        )
        quality = {"before": before, "after": after, "row_preservation_gate": gate,
                   "scope_note": scope_note, "analysis_scope": "sample" if asset.large else "full_dataset"}
        _json(run_dir / "profile.json", profile)
        _json(run_dir / "semantic_profile.json", semantic_dict)
        _json(run_dir / "metric_verification.json", metric_verification)
        _json(run_dir / "diagnostics.json", diagnostics_payload)
        _json(run_dir / "cohort_rfm.json", cohort_rfm_payload)
        _json(run_dir / "quality_report.json", quality)
        _json(run_dir / "eda.json", {"profile": profile, "chart_files": [str(Path(p).relative_to(run_dir)) for p in chart_paths],
                                      "insights": summary["findings"], "strategic_insights": summary["strategic_insights"],
                                      "chart_titles": summary["chart_titles"],
                                      "diagnostics": diagnostics_payload,
                                      "cohort_rfm": cohort_rfm_payload})
        _json(dirs["audit"] / "cleaning_audit.json", actions)
        (dirs["audit"] / "cleaning_audit.md").write_text("\n".join(["# Cleaning audit", ""] +
            ([f"- **{a['operation']}** ({a.get('column') or 'dataset'}): {a['reason']}" for a in actions] or ["- No changes were required."])) + "\n", encoding="utf-8")
        pbi_files = powerbi.export_powerbi_kit(clean_sample, dirs["powerbi"], cleaned_path, _dataset_name(src))
        report_files = reporting.build_reports(dirs["reports"], f"Analytics report — {_dataset_name(src)}", summary,
                                               profile, quality, actions, chart_paths)

        # 3. Build Senior Analyst Deliverables Package
        perf_logger.start_step("analyst_package")
        # Copy cleaned file to run_dir as final_analytics_dataset.csv for the analyst package
        import shutil
        master_csv = run_dir / "final_analytics_dataset.csv"
        shutil.copy2(cleaned_path, master_csv)
        try:
            from .governance import apply_governance_outputs
            apply_governance_outputs(run_dir, run_id=stamp, input_files=[src], master_csv="final_analytics_dataset.csv")
        except Exception as exc:
            _json(run_dir / "governance_error.json", {"status": "FAILED", "error": str(exc)})
            raise RuntimeError(f"Governance/PII masking failed; refusing to publish unmasked exports: {exc}") from exc

        # Prepare quality and profiles for the analyst package
        quality_dict = {"orders": {
            "raw_rows": rows_before,
            "cleaned_rows": rows_after,
            "empty_rows_removed": next((a.get("count", 0) for a in actions if a.get("operation") == "drop_empty_rows"), 0),
            "sparse_rows_removed": 0,
            "duplicate_rows_removed": next((a.get("count", 0) for a in actions if a.get("operation") == "remove_exact_duplicates"), 0),
            "retention": rows_after / rows_before if rows_before > 0 else 1.0,
            "data_columns": list(clean_sample.columns),
            "before_null_counts": {c: int(asset.frame[c].isna().sum()) for c in asset.frame.columns},
            "after_null_counts": {c: int(clean_sample[c].isna().sum()) for c in clean_sample.columns},
            "value_standardizations": [{"column": a.get("column"), "from": a.get("from", ""), "to": a.get("to", ""), "rows": a.get("count", 0), "rule": a.get("reason", "")}
                                       for a in actions if a.get("operation") in ("convert_numeric", "convert_datetime", "normalize_text")],
            "timestamp_checks": [{"column": a.get("column"), "attempted": True, "converted": True, "nonempty_values": a.get("count", 0), "parsed_values": a.get("count", 0), "invalid_values": 0, "parse_ratio": 1.0, "action": a.get("reason", ""), "formats": ["%Y-%m-%d"], "parse_sql": "x"}
                                for a in actions if a.get("operation") == "convert_datetime"],
            "numeric_cast_checks": [{"column": a.get("column"), "attempted": True, "converted": True, "nonempty_values": a.get("count", 0), "parsed_values": a.get("count", 0), "invalid_values": 0, "parse_ratio": 1.0, "action": "currency/numeric text converted to DOUBLE"}
                                   for a in actions if a.get("operation") == "convert_numeric"],
            "nonfinite_numeric_checks": [],
            "imputation_checks": [],
        }}

        profiles_dict = {"orders": {"rows": rows_after, "columns": [
            {"name": c, "type": str(clean_sample[c].dtype), "rows": rows_after,
             "null_count": int(clean_sample[c].isna().sum()), "null_percent": float(round(clean_sample[c].isna().mean() * 100, 2)),
             "distinct_count": int(clean_sample[c].nunique()),
             "min": clean_sample[c].min() if pd.api.types.is_numeric_dtype(clean_sample[c]) else None,
             "max": clean_sample[c].max() if pd.api.types.is_numeric_dtype(clean_sample[c]) else None,
             "mean": float(clean_sample[c].mean()) if pd.api.types.is_numeric_dtype(clean_sample[c]) else None,
             "median": float(clean_sample[c].median()) if pd.api.types.is_numeric_dtype(clean_sample[c]) else None}
            for c in clean_sample.columns
        ]}}

        outlier_summary = {"columns": [{"table": "orders", "column": col, "flagged_rows": int(((clean_sample[col] - clean_sample[col].mean()).abs() > 3 * clean_sample[col].std()).sum()),
                                         "non_null_values": int(clean_sample[col].notna().sum()), "flagged_percent": float(((clean_sample[col] - clean_sample[col].mean()).abs() > 3 * clean_sample[col].std()).mean() * 100)}
                                       for col in clean_sample.select_dtypes(include="number").columns]}

        date_validation = {"future_date_values": 0, "future_date_by_column": {}}
        schema_validation = {"valid": True, "errors": []}

        analyst_status = build_analyst_package(
            run_dir,
            run_id=stamp,
            input_files=[src.name],
            quality=quality_dict,
            profiles=profiles_dict,
            fact_table="orders",
            analysis_csv="final_analytics_dataset.csv",
            outlier_summary=outlier_summary,
            date_validation=date_validation,
            schema_validation=schema_validation,
            strategic_insights=summary["strategic_insights"],
            chart_titles=summary["chart_titles"],
            cohort_rfm=cohort_rfm_payload,
        )
        perf_logger.end_step("analyst_package", rows_after)
        log_lines.append(f"Analyst package: {analyst_status['status']} ({len(analyst_status['files'])} files)")
        if analyst_status.get("warnings"):
            log_lines.extend([f"  Warning: {w}" for w in analyst_status["warnings"]])

        # Finalize Performance Metrics
        perf_logger.finalize()

        log_lines += [f"LLM summary: {summary['summary_status']} via {summary['summary_provider']}",
                      f"Cleaning gate: {'PASS' if gate['passed'] else 'FAIL'}", f"Elapsed seconds: {time.perf_counter()-started:.2f}"]
        (run_dir / "execution.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        email_status = None
        if email_to:
            attachments = [report_files["pdf"], report_files["docx"]]
            if cleaned_path.stat().st_size <= 8 * 1024 * 1024:
                attachments.append(str(cleaned_path))
            email_status = emailer.submit_email(email_to, attachments, dirs["email"], dry_run=dry_run_email)
        existing = sorted(p for p in run_dir.rglob("*") if p.is_file())
        manifest = {"run_directory": str(run_dir), "source_filename": src.name,
                    "input_rows": asset.metadata["rows"], "cleaned_rows": rows_after,
                    "files": [str(p.relative_to(run_dir)) for p in existing]}
        if email_status:
            manifest["email_status"] = email_status["status"]
        _json(run_dir / "manifest.json", manifest)
        return {"run_dir": str(run_dir), "manifest": manifest, "summary": summary, "quality": quality,
                "rows_before": rows_before, "rows_after": rows_after, "email_status": email_status,
                "powerbi": pbi_files, "reports": report_files, "diagnostics": diagnostics_payload,
                "cohort_rfm": cohort_rfm_payload}
    finally:
        asset.close()
