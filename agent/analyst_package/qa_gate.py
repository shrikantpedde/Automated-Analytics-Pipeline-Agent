"""Automated pre-delivery quality assurance gate for DataPilot AI."""
import json
import re
from pathlib import Path
from typing import Any
import pandas as pd
from ..excel_warnings import suppress_openpyxl_extension_warnings


def run_qa_audit(run_dir: Path, fact_table: pd.DataFrame, context: Any) -> dict[str, Any]:
    """
    Runs a mandatory automated pre-delivery quality audit.

    Returns audit dict with 4 checks:
    1. Formula Integrity - No #REF!, #VALUE!, #DIV/0! in Excel outputs
    2. Reconciliation - Headline KPIs match full DuckDB totals
    3. Non-Empty Visuals & Tables - All charts and tables have data
    4. Narrative Check - No placeholder text ("TBC", "lorem", etc.) in reports

    Returns overall PASS/FAIL and detailed results.
    """
    audit = {
        "overall": "PASS",
        "checks": {
            "formula_integrity": {"status": "PASS", "details": []},
            "reconciliation": {"status": "PASS", "details": []},
            "visuals_tables": {"status": "PASS", "details": []},
            "narrative": {"status": "PASS", "details": []},
            "canonical_revenue_consistency": {"status": "PASS", "details": []},
        },
        "summary": []
    }

    all_pass = True

    # 1. Formula Integrity Check
    try:
        formula_issues = _check_formula_integrity(run_dir)
        if formula_issues:
            audit["checks"]["formula_integrity"]["status"] = "FAIL"
            audit["checks"]["formula_integrity"]["details"] = formula_issues
            all_pass = False
        else:
            audit["checks"]["formula_integrity"]["details"] = ["No formula errors found in Excel outputs"]
    except Exception as e:
        audit["checks"]["formula_integrity"]["status"] = "ERROR"
        audit["checks"]["formula_integrity"]["details"] = [f"Formula check failed: {e}"]
        all_pass = False

    # 2. Full-Data Reconciliation
    try:
        recon_issues = _check_reconciliation(run_dir, fact_table, context)
        if recon_issues:
            audit["checks"]["reconciliation"]["status"] = "FAIL"
            audit["checks"]["reconciliation"]["details"] = recon_issues
            all_pass = False
        else:
            audit["checks"]["reconciliation"]["details"] = ["All KPIs reconcile with full-table totals"]
    except Exception as e:
        audit["checks"]["reconciliation"]["status"] = "ERROR"
        audit["checks"]["reconciliation"]["details"] = [f"Reconciliation check failed: {e}"]
        all_pass = False

    # 3. Non-Empty Visuals & Tables
    try:
        visual_issues = _check_visuals_tables(run_dir)
        if visual_issues:
            audit["checks"]["visuals_tables"]["status"] = "FAIL"
            audit["checks"]["visuals_tables"]["details"] = visual_issues
            all_pass = False
        else:
            audit["checks"]["visuals_tables"]["details"] = ["All charts and tables contain data"]
    except Exception as e:
        audit["checks"]["visuals_tables"]["status"] = "ERROR"
        audit["checks"]["visuals_tables"]["details"] = [f"Visual check failed: {e}"]
        all_pass = False

    # 4. Executive Narrative Check
    try:
        narrative_issues = _check_narrative(run_dir)
        if narrative_issues:
            audit["checks"]["narrative"]["status"] = "FAIL"
            audit["checks"]["narrative"]["details"] = narrative_issues
            all_pass = False
        else:
            audit["checks"]["narrative"]["details"] = ["No placeholder text found in reports"]
    except Exception as e:
        audit["checks"]["narrative"]["status"] = "ERROR"
        audit["checks"]["narrative"]["details"] = [f"Narrative check failed: {e}"]
        all_pass = False

    # 5. The canonical primary metric must agree in every executive deliverable.
    try:
        revenue_issues = _check_canonical_revenue_consistency(run_dir, context)
        if revenue_issues:
            audit["checks"]["canonical_revenue_consistency"]["status"] = "FAIL"
            audit["checks"]["canonical_revenue_consistency"]["details"] = revenue_issues
            all_pass = False
        else:
            audit["checks"]["canonical_revenue_consistency"]["details"] = [
                "Canonical primary metric label and value match across generated deliverables"
            ]
    except Exception as e:
        audit["checks"]["canonical_revenue_consistency"]["status"] = "ERROR"
        audit["checks"]["canonical_revenue_consistency"]["details"] = [
            f"Canonical metric consistency check failed: {type(e).__name__}: {e}"
        ]
        all_pass = False

    audit["overall"] = "PASS" if all_pass else "FAIL"

    # Build summary
    for check_name, check_data in audit["checks"].items():
        audit["summary"].append(f"{check_name}: {check_data['status']}")

    # Write audit report
    audit_file = run_dir / "qa_audit_report.json"
    audit_file.write_text(json.dumps(audit, indent=2))

    return audit


def _check_canonical_revenue_consistency(run_dir: Path, context: Any) -> list[str]:
    """Require one verified primary metric label/value across all executive exports."""
    reconciliation = (getattr(context, "audit", {}) or {}).get("dataset_reconciliation") or {}
    totals = reconciliation.get("metric_totals") or {}
    expected_label = totals.get("primary_revenue_label")
    expected_value = totals.get("primary_revenue_value")
    if not totals or (expected_value is None and not reconciliation.get("metric_column")):
        # The dataset has no monetary primary metric (e.g. an HR, ops or survey table): there is no canonical figure
        # to cross-check, so this check is not applicable. It is a hard FAIL only when a metric exists but its
        # canonical value is missing.
        return []
    if expected_label is None or expected_value is None:
        return ["Canonical primary metric is missing from dataset reconciliation."]
    expected_value = float(expected_value)
    issues: list[str] = []

    def check_value(name: str, label_value: Any, metric_value: Any) -> None:
        try:
            actual = float(metric_value)
        except (TypeError, ValueError):
            issues.append(f"{name}: canonical metric value is missing or nonnumeric.")
            return
        if str(label_value) != str(expected_label) or abs(actual - expected_value) >= 0.005:
            issues.append(
                f"{name}: expected {expected_label}={expected_value:.2f}; "
                f"found {label_value}={actual:.2f}."
            )

    # Structured sources are compared exactly (to cents), rather than by text search.
    signoff = run_dir / "metric_reconciliation_signoff.csv"
    if signoff.is_file():
        try:
            row = pd.read_csv(signoff).to_dict(orient="records")[0]
            check_value(signoff.name, row.get("primary_revenue_label"), row.get("primary_revenue_value"))
        except (OSError, IndexError, pd.errors.ParserError) as exc:
            issues.append(f"{signoff.name}: could not read canonical metric ({exc}).")
    else:
        issues.append(f"{signoff.name}: required deliverable is missing.")

    for filename in ("analysis_summary.json", "dashboard_payload.json"):
        path = run_dir / filename
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if filename == "analysis_summary.json":
                item = payload.get("primary_revenue") or {}
                label_value, metric_value = item.get("label"), item.get("value")
            else:
                item = payload.get("metadata") or {}
                label_value, metric_value = item.get("primary_revenue_label"), item.get("primary_revenue_value")
            check_value(filename, label_value, metric_value)
        except (OSError, ValueError, TypeError) as exc:
            issues.append(f"{filename}: required canonical metric unavailable ({exc}).")

    # Reports must contain the canonical label and amount in the same text block.
    text_sources: dict[str, str] = {}
    md = run_dir / "executive_insight_report.md"
    try:
        text_sources[md.name] = md.read_text(encoding="utf-8")
    except OSError as exc:
        issues.append(f"{md.name}: required report missing or unreadable ({exc}).")
    docx = run_dir / "business_report.docx"
    try:
        from docx import Document
        text_sources[docx.name] = "\n".join(p.text for p in Document(docx).paragraphs) + "\n" + "\n".join(
            " ".join(cell.text for cell in row.cells)
            for table in Document(docx).tables for row in table.rows
        )
    except Exception as exc:
        issues.append(f"{docx.name}: required report missing or unreadable ({type(exc).__name__}).")
    pptx = run_dir / "executive_presentation.pptx"
    try:
        from pptx import Presentation
        presentation = Presentation(pptx)
        text_sources[pptx.name] = "\n".join(
            shape.text for slide in presentation.slides for shape in slide.shapes if getattr(shape, "has_text_frame", False)
        )
    except Exception as exc:
        issues.append(f"{pptx.name}: required presentation missing or unreadable ({type(exc).__name__}).")
    for filename in ("executive_insight_report.pdf", "business_report.pdf"):
        path = run_dir / filename
        try:
            try:
                from pypdf import PdfReader
            except ImportError:
                from PyPDF2 import PdfReader
            reader = PdfReader(str(path))
            text_sources[filename] = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            issues.append(f"{filename}: required PDF missing or unreadable ({type(exc).__name__}).")
    # The shorter summary PDF is created by the pipeline before package QA.
    # Validate its bridge when present without making the package-only builder
    # depend on that upstream artifact.
    summary_pdf = run_dir / "executive_summary.pdf"
    if summary_pdf.is_file():
        try:
            try:
                from pypdf import PdfReader
            except ImportError:
                from PyPDF2 import PdfReader
            reader = PdfReader(str(summary_pdf))
            text_sources[summary_pdf.name] = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            issues.append(f"{summary_pdf.name}: could not validate canonical bridge ({type(exc).__name__}).")

    numeric_pattern = re.compile(r"(?<![A-Za-z0-9])[-+]?\s*(?:[$£€₹¥]\s*)?\d[\d,]*(?:\.\d+)?")
    for filename, content in text_sources.items():
        matched = False
        for label_match in re.finditer(re.escape(str(expected_label)), content, re.IGNORECASE):
            nearby = content[max(0, label_match.start() - 100):label_match.end() + 180]
            for token in numeric_pattern.findall(nearby):
                cleaned = re.sub(r"[^0-9.+-]", "", token)
                try:
                    if abs(float(cleaned) - expected_value) < 0.005:
                        matched = True
                        break
                except ValueError:
                    continue
            if matched:
                break
        if not matched:
            issues.append(f"{filename}: canonical label/value {expected_label}={expected_value:.2f} not found together.")

    workbook = run_dir / "analysis_workbook.xlsx"
    try:
        import openpyxl
        with suppress_openpyxl_extension_warnings():
            wb = openpyxl.load_workbook(workbook, data_only=True, read_only=True)
        found = False
        for ws in wb.worksheets:
            for row in ws.iter_rows(values_only=True):
                for index, value in enumerate(row):
                    if str(value) == str(expected_label) and index + 1 < len(row):
                        try:
                            cell = row[index + 1]
                            number = float(re.sub(r"[^0-9.+-]", "", cell)) if isinstance(cell, str) else float(cell)
                            found = abs(number - expected_value) < 0.005
                        except (TypeError, ValueError):
                            found = False
                        if found:
                            break
                if found:
                    break
            if found:
                break
        wb.close()
        if not found:
            issues.append(f"{workbook.name}: canonical label/value {expected_label}={expected_value:.2f} not found together.")
    except Exception as exc:
        issues.append(f"{workbook.name}: required workbook missing or unreadable ({type(exc).__name__}).")
    return issues


def _check_formula_integrity(run_dir: Path) -> list[str]:
    """Check Excel files for formula errors (#REF!, #VALUE!, #DIV/0!, #N/A, #NAME?, #NULL!, #NUM!)."""
    issues = []
    error_patterns = ["#REF!", "#VALUE!", "#DIV/0!", "#N/A", "#NAME?", "#NULL!", "#NUM!"]

    excel_files = list(run_dir.glob("*.xlsx")) + list(run_dir.glob("*.xls"))

    for excel_file in excel_files:
        try:
            import openpyxl
            with suppress_openpyxl_extension_warnings():
                wb = openpyxl.load_workbook(excel_file, data_only=False)
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                for row in ws.iter_rows():
                    for cell in row:
                        if cell.value and isinstance(cell.value, str):
                            for err in error_patterns:
                                if err in cell.value:
                                    issues.append(f"{excel_file.name}/{sheet_name}/{cell.coordinate}: Found formula error '{err}'")
        except ImportError:
            issues.append("openpyxl not available for formula checking")
            break
        except Exception as e:
            issues.append(f"Error checking {excel_file.name}: {e}")

    return issues


def _check_reconciliation(run_dir: Path, fact_table: pd.DataFrame, context: Any) -> list[str]:
    """Verify headline KPIs match full DuckDB totals."""
    issues = []

    reconciliation_rows = getattr(context, "reconciliation", None) or []
    for row in reconciliation_rows:
        if not isinstance(row, dict):
            continue
        difference = row.get("difference")
        if row.get("status") == "FAIL" or (
            isinstance(difference, (int, float)) and abs(float(difference)) >= 0.01
        ):
            issues.append(
                f"Reconciliation check failed: {row.get('check', '(unnamed check)')} "
                f"(difference={difference}; expected={row.get('expected')}; actual={row.get('actual')})."
            )

    reconciliation_path = run_dir / "reconciliation_report.csv"
    if reconciliation_path.is_file():
        try:
            recon = pd.read_csv(reconciliation_path)
            for row in recon.to_dict(orient="records"):
                difference = pd.to_numeric(row.get("difference"), errors="coerce")
                if str(row.get("status", "")).upper() == "FAIL" or (
                    pd.notna(difference) and abs(float(difference)) >= 0.01
                ):
                    message = (
                        f"Reconciliation CSV failed: {row.get('check', '(unnamed check)')} "
                        f"(difference={row.get('difference')})."
                    )
                    if message not in issues:
                        issues.append(message)
        except (OSError, UnicodeError, pd.errors.ParserError) as exc:
            issues.append(f"Could not audit reconciliation_report.csv: {exc}")

    # Load analysis_summary.json for reported KPIs
    summary_path = run_dir / "analysis_summary.json"
    if not summary_path.exists():
        return ["analysis_summary.json not found for reconciliation"]

    import json
    with open(summary_path) as f:
        summary = json.load(f)

    kpis = summary.get("kpis", [])

    # Get metric column and aggregation from context
    metric_col = None
    metric_agg = "sum"
    order_col = None
    if hasattr(context, 'analysis') and context.analysis:
        metric_col = context.analysis.fields.metric
        metric_agg = getattr(context.analysis.fields, 'metric_agg', 'sum')
        order_col = getattr(context.analysis.fields, 'order', None)

    if metric_col and metric_col in fact_table.columns:
        # Compute full table metric based on aggregation
        series = pd.to_numeric(fact_table[metric_col], errors="coerce")
        full_sum = float(series.sum())
        full_mean = float(series.mean())
        full_median = float(series.median())
        p90 = float(series.quantile(0.9))

        for kpi in kpis:
            # A run may expose valid secondary totals (freight, cost, quantity,
            # etc.). Reconcile each only against its own source columns; comparing
            # every "Total ..." KPI with the primary measure creates false FAILs.
            raw_sources = kpi.get("source_columns")
            if isinstance(raw_sources, str):
                source_columns = {item.strip() for item in raw_sources.split(",") if item.strip()}
            elif isinstance(raw_sources, list):
                source_columns = {str(item).strip() for item in raw_sources if str(item).strip()}
            else:
                source_columns = set()
            if source_columns and metric_col not in source_columns:
                continue

            # Only compare KPIs that match the aggregation type
            kpi_def = kpi.get("definition", "").lower()
            kpi_name = kpi.get("name", "").lower()
            kpi_key = kpi.get("key", "").lower()
            # Check key for count-type KPIs first (more reliable than name)
            is_count_kpi = "count" in kpi_def or "distinct" in kpi_def or "number of" in kpi_name or kpi_key in ("records", "orders", "total_rows", "customers", "unique_customers", "repeat_rate")
            is_avg_kpi = "mean" in kpi_def or "average" in kpi_def or "avg" in kpi_name or kpi_key in ("avg_per_record", "average", "mean")
            is_median_kpi = "median" in kpi_def or "median" in kpi_name or kpi_key == "median"
            is_p90_kpi = "90th" in kpi_name or "90th" in kpi_def or kpi_key in ("p90", "p90_value")
            is_missing_kpi = "missing" in kpi_name or kpi_key in ("metric_missing", "missing_share")
            # A KPI whose name/definition/key names a non-sum statistic must be
            # compared against that statistic. "Total" in the name (e.g. "Average
            # Totalcharges per Record") must not override an explicit mean/median/
            # p90/missing classification.
            is_sum_kpi = ("sum" in kpi_def or "total" in kpi_name) and not is_count_kpi and not is_avg_kpi and not is_median_kpi and not is_p90_kpi and not is_missing_kpi

            # Determine which full-table statistic this KPI should match.
            # A KPI is compared against the statistic its own definition names, not
            # against the pipeline's primary aggregation (which may be 'sum' for a
            # dataset whose headline KPIs include mean/median/p90).
            full_total = None
            headline_key = kpi.get("key") in ("metric_total", "total_gmv", "Total Revenue")
            if is_missing_kpi:
                full_total = float(series.isna().mean())
            elif is_sum_kpi or (headline_key and metric_agg not in ("mean", "average", "median")):
                full_total = full_sum
            elif is_avg_kpi or (headline_key and metric_agg in ("mean", "average")):
                # Headline of a non-additive measure (unit price, rate, score) is its mean, not its sum.
                full_total = full_mean
            elif is_median_kpi or (headline_key and metric_agg == "median"):
                full_total = full_median
            elif is_p90_kpi:
                full_total = p90
            # Anything else (month-over-month change, growth, shares, counts) is not a statistic of the metric column
            # and is verified by its own checks, never against the metric's mean or sum.

            if full_total is None:
                continue
            reported = kpi.get("value")
            if reported is not None:
                reported_val = float(reported)
                # Allow 0.1% tolerance
                diff_pct = abs(reported_val - full_total) / max(abs(full_total), 1)
                if diff_pct > 0.001:
                    issues.append(f"KPI {kpi.get('key')}: reported {reported_val:,.2f} vs full table {full_total:,.2f} ({diff_pct:.2%} diff)")

    # Check row count reconciliation - compare COUNT(DISTINCT order_id) with reported records/orders
    if order_col and order_col in fact_table.columns:
        distinct_orders = fact_table[order_col].nunique()
        total_rows = len(fact_table)

        for kpi in kpis:
            if kpi.get("key") in ("records", "orders"):
                reported = kpi.get("value")
                if reported is not None:
                    reported_val = float(reported)
                    # Allow 0.1% tolerance
                    diff_pct = abs(reported_val - distinct_orders) / max(abs(distinct_orders), 1)
                    if diff_pct > 0.001:
                        issues.append(f"KPI {kpi.get('key')}: reported {reported_val:,.0f} vs full table distinct {order_col} {distinct_orders:,.0f} ({diff_pct:.2%} diff)")
            elif kpi.get("key") in ("total_rows",):
                reported = kpi.get("value")
                if reported is not None:
                    reported_val = float(reported)
                    diff_pct = abs(reported_val - total_rows) / max(abs(total_rows), 1)
                    if diff_pct > 0.001:
                        issues.append(f"KPI {kpi.get('key')}: reported {reported_val:,.0f} vs full table rows {total_rows:,.0f} ({diff_pct:.2%} diff)")

    # Check product revenue if available
    product_rev_path = run_dir / "product_revenue.csv"
    if product_rev_path.exists():
        try:
            prod_df = pd.read_csv(product_rev_path)
            if "Total Revenue" in prod_df.columns:
                prod_total = float(prod_df["Total Revenue"].sum())
                # Compare with summary if available
                for kpi in kpis:
                    if kpi.get("key") == "total_gmv":
                        reported = float(kpi.get("value", 0))
                        # Product revenue is subset (merchandise only), so should be <= total
                        if prod_total > reported * 1.01:
                            issues.append(f"Product revenue sum {prod_total:,.2f} exceeds total GMV {reported:,.2f}")
        except Exception:
            pass

    return issues


def _check_visuals_tables(run_dir: Path) -> list[str]:
    """Check that all expected charts and tables have data."""
    issues = []

    # Required PNG charts
    required_charts = [
        "category_pareto.png",
        "product_pareto.png",
        "chart_correlation.png",
        "chart_data_quality.png",
        "chart_distribution.png",
        "chart_trend.png"
    ]

    for chart in required_charts:
        chart_path = run_dir / chart
        if not chart_path.exists():
            issues.append(f"Missing required chart: {chart}")
        elif chart_path.stat().st_size == 0:
            issues.append(f"Empty chart file: {chart}")
        else:
            # Try to verify it's a valid image
            try:
                from PIL import Image
                with Image.open(chart_path) as img:
                    img.verify()
            except Exception:
                issues.append(f"Invalid/corrupt chart: {chart}")

    # Check segment charts exist
    segment_charts = list(run_dir.glob("chart_segment_*.png"))
    if not segment_charts:
        issues.append("No segment charts found (chart_segment_*.png)")

    # Required CSV tables
    required_csvs = [
        "category_revenue.csv",
        "category_performance.csv",
        "recommendations.csv",
        "insights.csv",
        "kpi_definitions.csv",
        "data_quality_scorecard.csv",
        "column_quality.csv",
        "cleaning_log.csv",
        "data_issues_register.csv",
        "data_dictionary.csv",
        "reconciliation_report.csv",
        "advanced_metrics.csv",
    ]

    for csv_file in required_csvs:
        csv_path = run_dir / csv_file
        if not csv_path.exists():
            issues.append(f"Missing required CSV: {csv_file}")
        else:
            try:
                df = pd.read_csv(csv_path)
                if df.empty:
                    issues.append(f"Empty CSV table: {csv_file}")
                elif df.dropna(how="all").empty:
                    issues.append(f"CSV has only NaN rows: {csv_file}")
            except Exception as e:
                issues.append(f"Unreadable CSV {csv_file}: {e}")

    return issues


def _check_narrative(run_dir: Path) -> list[str]:
    """Scan reports for placeholder text."""
    issues = []

    # Placeholder patterns to detect
    # More specific patterns that avoid false positives in code (e.g., df[DATE], monthly["partial"])
    placeholders = [
        r"\bTBC\b", r"\bTODO\b", r"\bFIXME\b", r"\bXXX\b",
        r"\blorem\s+ipsum\b", r"\bplaceholder\b", r"\bcoming\s+soon\b",
        r"\binsert\s+text\b", r"\badd\s+content\b", r"\bwrite\s+here\b",
        r"\[\s*[A-Z_]+\s*\]",  # [PLACEHOLDER] style - uppercase/underscore words in brackets
        r"\{\s*[A-Z_]+\s*\}",  # {PLACEHOLDER} style - uppercase/underscore words in braces
        r"__[A-Z_]+__",        # __PLACEHOLDER__ style - uppercase/underscore with double underscore
    ]

    # Files to check - exclude notebook since it contains code with variable names
    report_files = [
        "executive_insight_report.md",
        "business_report.docx",
        "assumptions_and_limitations.md",
        "00_README_deliverables_index.md",
        "analysis_summary.json",
    ]

    # Also check all markdown files
    for md_file in run_dir.glob("*.md"):
        report_files.append(md_file.name)

    seen = set()
    for fname in report_files:
        fpath = run_dir / fname
        if not fpath.exists():
            continue

        try:
            if fname.endswith(".docx"):
                import zipfile
                with zipfile.ZipFile(fpath) as z:
                    content = z.read("word/document.xml").decode("utf-8")
            elif fname.endswith(".json"):
                with open(fpath) as f:
                    content = json.dumps(json.load(f))
            else:
                content = fpath.read_text(encoding="utf-8", errors="ignore")

            for pattern in placeholders:
                matches = list(re.finditer(pattern, content, re.IGNORECASE))
                for match in matches:
                    # Get context
                    start = max(0, match.start() - 50)
                    end = min(len(content), match.end() + 50)
                    context = content[start:end].replace("\n", " ")
                    key = f"{fname}:{match.group()}:{context[:80]}"
                    if key not in seen:
                        seen.add(key)
                        issues.append(f"{fname}: Found placeholder '{match.group()}' near '...{context}...'")
        except Exception as e:
            issues.append(f"Error scanning {fname}: {e}")

    return issues


# Backward compatibility
def run_qa_gate(run_dir: Path, fact_table: pd.DataFrame, context: Any) -> dict[str, Any]:
    """Alias for run_qa_audit."""
    return run_qa_audit(run_dir, fact_table, context)


# Checks whose failure means the NUMBERS in the package cannot be trusted. They block delivery (ZIP download, e-mail,
# Drive). Cosmetic completeness checks (empty optional chart, placeholder wording) are reported but do not block.
BLOCKING_CHECKS = ("formula_integrity", "reconciliation", "canonical_revenue_consistency")


def blocking_failures(qa_result: dict | None) -> list[str]:
    """Names of blocking checks that did not PASS. A missing/crashed gate returns ['qa_gate_did_not_run']."""
    if not qa_result:
        return ["qa_gate_did_not_run"]
    checks = qa_result.get("checks") or {}
    return [name for name in BLOCKING_CHECKS if (checks.get(name) or {}).get("status") not in (None, "PASS")]
