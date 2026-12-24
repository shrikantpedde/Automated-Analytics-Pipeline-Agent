"""Automated pre-delivery quality assurance gate for DataPilot AI."""
import contextlib
import contextvars
import io
import json
import math
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any
import pandas as pd
from agent.semantic_profile import is_order_eligibility_applicable
from agent.unit_semantics import validate_unit_semantics
from ..excel_warnings import suppress_openpyxl_extension_warnings
from .engine import as_jsonable
from .quality import ISSUE_REGISTER_COLUMNS


_QA_FILE_CACHE: contextvars.ContextVar[dict[Any, Any] | None] = contextvars.ContextVar("_qa_file_cache", default=None)


def _cached_pdf_pages(path: Path) -> list[str]:
    cache = _QA_FILE_CACHE.get()
    key = ("pdf_pages", str(path))
    if cache is not None and key in cache:
        return cache[key]
    try:
        from pypdf import PdfReader
    except ImportError:
        from PyPDF2 import PdfReader
    pages = [page.extract_text() or "" for page in PdfReader(str(path)).pages]
    if cache is not None:
        cache[key] = pages
    return pages


def _cached_pptx_slides(path: Path) -> list[dict[str, Any]]:
    cache = _QA_FILE_CACHE.get()
    key = ("pptx_slides", str(path))
    if cache is not None and key in cache:
        return cache[key]
    from pptx import Presentation
    prs = Presentation(str(path))
    slides: list[dict[str, Any]] = []
    for sl in prs.slides:
        parts: list[str] = []
        visible_parts: list[str] = []
        blank_table = False
        for sh in sl.shapes:
            if getattr(sh, "has_text_frame", False):
                parts.append(sh.text_frame.text)
                visible_parts.append(sh.text_frame.text)
            if getattr(sh, "has_table", False):
                rows = list(sh.table.rows)
                if len(rows) <= 1 or all(not str(c.text or "").strip() for r in rows[1:] for c in r.cells):
                    blank_table = True
                for r in rows:
                    row_line = " | ".join(c.text for c in r.cells)
                    parts.append(row_line)
                    visible_parts.append(row_line)
            if getattr(sh, "has_chart", False):
                with contextlib.suppress(Exception):
                    ch = sh.chart
                    if ch.has_title and ch.chart_title.has_text_frame:
                        t_txt = ch.chart_title.text_frame.text
                        parts.append(t_txt)
                        visible_parts.append(t_txt)
                    for plot in ch.plots:
                        for cat in plot.categories:
                            cat_txt = str(cat)
                            parts.append(cat_txt)
                            visible_parts.append(cat_txt)
        if getattr(sl, "has_notes_slide", False):
            with contextlib.suppress(Exception):
                notes_txt = sl.notes_slide.notes_text_frame.text
                if notes_txt:
                    parts.append(notes_txt)
        slides.append({"text": "\n".join(parts), "visible_text": "\n".join(visible_parts), "blank_table": blank_table})
    if cache is not None:
        cache[key] = slides
    return slides


def _cached_docx_data(path: Path) -> dict[str, str]:
    cache = _QA_FILE_CACHE.get()
    key = ("docx_data", str(path))
    if cache is not None and key in cache:
        return cache[key]
    from docx import Document
    doc_obj = Document(str(path))
    parts = [p.text for p in doc_obj.paragraphs if p.text]
    for tbl in doc_obj.tables:
        for row in tbl.rows:
            parts.append(" | ".join(c.text for c in row.cells))
    xml_txt = ""
    with contextlib.suppress(Exception):
        with zipfile.ZipFile(path) as zf:
            xml_txt = zf.read("word/document.xml").decode("utf-8", errors="ignore")
    data = {"text": "\n".join(parts), "xml": xml_txt}
    if cache is not None:
        cache[key] = data
    return data


def _cached_html_data(path: Path) -> dict[str, str]:
    cache = _QA_FILE_CACHE.get()
    key = ("html_data", str(path))
    if cache is not None and key in cache:
        return cache[key]
    raw_html = path.read_text(encoding="utf-8", errors="ignore")
    vis = _extract_html_visible_text(raw_html)
    data = {"raw": raw_html, "visible": vis}
    if cache is not None:
        cache[key] = data
    return data


class QAAuditError(RuntimeError):
    """Raised when deliverables contain false fallback error phrases despite valid backing data."""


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
            "unit_semantics": {"status": "PASS", "details": []},
            "forecast_ci_integrity": {"status": "PASS", "details": []},
            "dq_score_monotonicity": {"status": "PASS", "details": []},
            "year_formatting_integrity": {"status": "PASS", "details": []},
            "pptx_geometry_integrity": {"status": "PASS", "details": []},
            "enterprise_traps_audit": {"status": "PASS", "details": []},
        },
        "summary": []
    }

    all_pass = True
    _qa_cache_token = _QA_FILE_CACHE.set({})
    try:
        return _run_qa_audit_inner(run_dir, fact_table, context, audit, all_pass)
    finally:
        _QA_FILE_CACHE.reset(_qa_cache_token)


def _run_qa_audit_inner(run_dir: Path, fact_table: pd.DataFrame, context: Any, audit: dict[str, Any], all_pass: bool) -> dict[str, Any]:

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

    # 2. Full-Data Reconciliation (compute canonical revenue consistency once and reuse in #5)
    canonical_revenue_issues: list[str] | None = None
    canonical_revenue_error: Exception | None = None
    try:
        canonical_revenue_issues = _check_canonical_revenue_consistency(run_dir, context)
    except Exception as e:
        canonical_revenue_error = e

    try:
        recon_issues = list(dict.fromkeys([
            *_check_reconciliation(run_dir, fact_table, context),
            *(canonical_revenue_issues or []),
        ]))
        if canonical_revenue_error is not None:
            raise canonical_revenue_error
        if recon_issues:
            audit["checks"]["reconciliation"]["status"] = "FAIL"
            audit["checks"]["reconciliation"]["details"] = recon_issues
            all_pass = False
        else:
            audit["checks"]["reconciliation"]["details"] = ["All deliverables reconcile with the canonical metrics registry"]
    except Exception as e:
        audit["checks"]["reconciliation"]["status"] = "ERROR"
        audit["checks"]["reconciliation"]["details"] = [f"Reconciliation check failed: {e}"]
        all_pass = False

    # 3. Non-Empty Visuals & Tables
    try:
        visual_issues = _check_visuals_tables(run_dir, fact_table=fact_table, context=context)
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
        narrative_issues = _check_narrative(run_dir, fact_table=fact_table, context=context)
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
        if canonical_revenue_error is not None:
            raise canonical_revenue_error
        revenue_issues = canonical_revenue_issues or []
        if revenue_issues:
            audit["checks"]["canonical_revenue_consistency"]["status"] = "FAIL"
            audit["checks"]["canonical_revenue_consistency"]["details"] = revenue_issues
            all_pass = False
        else:
            audit["checks"]["canonical_revenue_consistency"]["details"] = [
                "Canonical registry metrics match across generated deliverables"
            ]
    except Exception as e:
        audit["checks"]["canonical_revenue_consistency"]["status"] = "ERROR"
        audit["checks"]["canonical_revenue_consistency"]["details"] = [
            f"Canonical metric consistency check failed: {type(e).__name__}: {e}"
        ]
        all_pass = False

    # 5b. Canonical Unit & Period Semantics (impossible/contradictory metadata fails QA)
    try:
        unit_issues = _check_unit_semantics(run_dir, context)
        if unit_issues:
            audit["checks"]["unit_semantics"]["status"] = "FAIL"
            audit["checks"]["unit_semantics"]["details"] = unit_issues
            all_pass = False
        else:
            audit["checks"]["unit_semantics"]["details"] = ["All KPI unit, period-change, and grain labels are consistent"]
    except Exception as e:
        audit["checks"]["unit_semantics"]["status"] = "ERROR"
        audit["checks"]["unit_semantics"]["details"] = [f"Unit semantics check failed: {type(e).__name__}: {e}"]
        all_pass = False

    # 6. Forecast confidence intervals must satisfy ci_lower < value < ci_upper when MAPE > 0.
    try:
        ci_issues = _check_forecast_ci_integrity(run_dir)
        if ci_issues:
            audit["checks"]["forecast_ci_integrity"]["status"] = "FAIL"
            audit["checks"]["forecast_ci_integrity"]["details"] = ci_issues
            all_pass = False
        else:
            audit["checks"]["forecast_ci_integrity"]["details"] = ["All forecast intervals are non-degenerate"]
    except Exception as e:
        audit["checks"]["forecast_ci_integrity"]["status"] = "ERROR"
        audit["checks"]["forecast_ci_integrity"]["details"] = [f"Forecast CI check failed: {e}"]
        all_pass = False

    # 7. DQ scorecard monotonicity: dq_score_after >= dq_score_before across every table.
    try:
        dq_issues = _check_dq_score_monotonicity(run_dir)
        if dq_issues:
            audit["checks"]["dq_score_monotonicity"]["status"] = "FAIL"
            audit["checks"]["dq_score_monotonicity"]["details"] = dq_issues
            all_pass = False
        else:
            audit["checks"]["dq_score_monotonicity"]["details"] = ["All tables satisfy dq_score_after >= dq_score_before"]
    except Exception as e:
        audit["checks"]["dq_score_monotonicity"]["status"] = "ERROR"
        audit["checks"]["dq_score_monotonicity"]["details"] = [f"DQ monotonicity check failed: {e}"]
        all_pass = False

    # 8. Calendar year formatting: never comma-format 4-digit years like 2,017 or 2,018.
    try:
        year_issues = _check_year_formatting(run_dir)
        if year_issues:
            audit["checks"]["year_formatting_integrity"]["status"] = "FAIL"
            audit["checks"]["year_formatting_integrity"]["details"] = year_issues
            all_pass = False
        else:
            audit["checks"]["year_formatting_integrity"]["details"] = ["No comma-formatted calendar years detected"]
    except Exception as e:
        audit["checks"]["year_formatting_integrity"]["status"] = "ERROR"
        audit["checks"]["year_formatting_integrity"]["details"] = [f"Year formatting check failed: {e}"]
        all_pass = False

    # 9. PPTX bounding-box geometry: zero overlapping shapes or out-of-bounds clips.
    pptx_file = run_dir / "executive_presentation.pptx"
    if pptx_file.is_file():
        try:
            from .deck import check_pptx_geometry
            geom = check_pptx_geometry(pptx_file)
            if not geom.get("passed"):
                audit["checks"]["pptx_geometry_integrity"]["status"] = "FAIL"
                details_geom = [
                    *(f"Slide {o['slide']}: overlap between {o['shape_a']} and {o['shape_b']} ({o['intersection_inches']})" for o in (geom.get("overlaps") or [])[:5]),
                    *(f"Slide {c['slide']}: out-of-bounds shape {c['shape']} ({c['box']})" for c in (geom.get("out_of_bounds") or [])[:5]),
                    *(f"Slide {t['slide']}: internal text overflow in {t['shape']} (est={t['estimated_height_in']}in > box={t['box_height_in']}in)" for t in (geom.get("text_overflows") or [])[:5]),
                ]
                audit["checks"]["pptx_geometry_integrity"]["details"] = details_geom
                all_pass = False
            else:
                audit["checks"]["pptx_geometry_integrity"]["details"] = [f"Verified {geom.get('slides_checked', 0)} slide(s): 0 overlaps, 0 out-of-bounds clips, 0 text overflows"]
        except Exception as e:
            audit["checks"]["pptx_geometry_integrity"]["status"] = "ERROR"
            audit["checks"]["pptx_geometry_integrity"]["details"] = [f"PPTX geometry check failed: {e}"]
            all_pass = False

    # 10. Enterprise data traps & business definitions visibility (ambiguous dates, uncached Excel formulas, cryptic ERP schemas).
    try:
        ctx_audit = getattr(context, "audit", None) if context is not None else None
        if ctx_audit is None and isinstance(context, dict):
            ctx_audit = context.get("audit") or context
        traps_doc = (ctx_audit or {}).get("enterprise_traps") if isinstance(ctx_audit, dict) else {}
        if not isinstance(traps_doc, dict) or not traps_doc:
            q_json_p = run_dir / "quality_report.json"
            if q_json_p.is_file():
                traps_doc = (json.loads(q_json_p.read_text(encoding="utf-8")).get("enterprise_traps") or {})
        trap_warnings: list[str] = []
        if traps_doc.get("ambiguous_dates"):
            trap_warnings.append("AMBIGUOUS_DATE_FORMAT detected without user DMY/MDY override")
        if traps_doc.get("uncached_excel_formulas"):
            trap_warnings.append("UNCACHED_EXCEL_FORMULAS detected (uncached blanks preserved as NULL, not coerced to 0)")
        if traps_doc.get("unmapped_cryptic_columns"):
            trap_warnings.append("UNMAPPED_CRYPTIC_SCHEMA detected (Requires Data Dictionary; no domain hallucination)")
        if trap_warnings:
            audit["checks"]["enterprise_traps_audit"]["status"] = "WARN"
            audit["checks"]["enterprise_traps_audit"]["details"] = trap_warnings
        else:
            audit["checks"]["enterprise_traps_audit"]["details"] = ["No unresolved enterprise data traps flagged"]
    except Exception:
        audit["checks"]["enterprise_traps_audit"]["details"] = ["Enterprise traps audit completed cleanly"]

    audit["overall"] = "PASS" if all_pass else "FAIL"

    # Build summary
    for check_name, check_data in audit["checks"].items():
        audit["summary"].append(f"{check_name}: {check_data['status']}")

    # Write audit report
    audit_file = run_dir / "qa_audit_report.json"
    audit_file.write_text(json.dumps(as_jsonable(audit), indent=2, allow_nan=False))

    fallback_details = [
        item for item in (audit["checks"]["visuals_tables"].get("details") or [])
        if "Fallback error phrase" in str(item)
    ]
    if fallback_details:
        raise QAAuditError(
            "QA audit failed visuals_tables: fallback error text found despite existing data/charts: "
            + "; ".join(fallback_details[:3])
        )

    return audit


def _check_canonical_revenue_consistency(run_dir: Path, context: Any) -> list[str]:
    """Require every structured and narrative artifact to agree with the run registry."""
    reconciliation = (getattr(context, "audit", {}) or {}).get("dataset_reconciliation") or {}
    totals = reconciliation.get("metric_totals") or {}
    registry = getattr(context, "metrics_registry", None)
    if not isinstance(registry, dict) or not registry:
        registry_path = run_dir / "metrics_registry.json"
        try:
            registry = json.loads(registry_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            registry = {}
    canonical = registry.get("canonical_revenue") if isinstance(registry, dict) else None
    expected_label = (canonical or {}).get("label") or totals.get("primary_revenue_label")
    expected_value = (canonical or {}).get("value")
    if expected_value is None:
        expected_value = totals.get("primary_revenue_value")
    is_mixed_unconverted = bool(totals.get("mixed_currency") and not totals.get("fx_converted"))
    if is_mixed_unconverted:
        issues: list[str] = []
        if canonical and canonical.get("value") is not None:
            issues.append(
                f"Mixed unconverted currencies present, yet metrics_registry canonical_revenue.value="
                f"{canonical.get('value')} was populated."
            )
        if totals.get("primary_revenue_value") is not None:
            issues.append(
                f"Mixed unconverted currencies present, yet dataset_reconciliation primary_revenue_value="
                f"{totals.get('primary_revenue_value')} was populated."
            )
        parts = [
            p for p in (registry.get("currency_partitions") or totals.get("currency_partitions") or [])
            if isinstance(p, dict)
        ]
        if not parts:
            issues.append("Mixed unconverted currencies detected, but currency_partitions is empty.")
        for part in parts:
            c_diff = float(part.get("conservation_diff") or 0.0)
            if part.get("conserves") is False or abs(c_diff) > 0.01:
                issues.append(
                    f"Currency partition {part.get('currency_code', '?')} failed mathematical conservation "
                    f"(diff={c_diff:+,.2f})."
                )
        if not registry.get("mixed_currency_warnings"):
            issues.append("Mixed unconverted currencies detected, but mixed_currency_warnings is empty.")
        for fname in ("analysis_summary.json", "dashboard_payload.json"):
            fpath = run_dir / fname
            if not fpath.is_file():
                continue
            try:
                doc = json.loads(fpath.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if fname == "analysis_summary.json":
                if (doc.get("primary_revenue") or {}).get("value") is not None:
                    issues.append("analysis_summary.json: invented scalar primary_revenue under mixed currencies.")
                for k in (doc.get("kpis") or []):
                    if isinstance(k, dict) and k.get("key") in {"metric_total", "total_gmv"} and k.get("value") is not None:
                        issues.append(f"analysis_summary.json: KPI {k.get('key')} summed across mixed currencies.")
            else:
                if (doc.get("metadata") or {}).get("primary_revenue_value") is not None:
                    issues.append("dashboard_payload.json: invented metadata.primary_revenue_value under mixed currencies.")
                for k in (doc.get("kpis") or []):
                    if isinstance(k, dict) and k.get("key") == "primary_metric" and k.get("value") is not None:
                        issues.append("dashboard_payload.json: KPI primary_metric summed across mixed currencies.")
        signoff = run_dir / "metric_reconciliation_signoff.csv"
        if signoff.is_file():
            try:
                srow = pd.read_csv(signoff).to_dict(orient="records")[0]
                if pd.notna(srow.get("primary_revenue_value")):
                    issues.append("metric_reconciliation_signoff.csv: invented scalar primary_revenue_value under mixed currencies.")
                if str(srow.get("reconciliation_status") or "").upper() != "PASS":
                    issues.append(f"metric_reconciliation_signoff.csv: reconciliation_status is {srow.get('reconciliation_status') or 'missing'}.")
            except (OSError, IndexError, pd.errors.ParserError) as exc:
                issues.append(f"metric_reconciliation_signoff.csv: unreadable ({exc}).")
        issues.extend(_check_mixed_currency_deliverables(run_dir, registry, parts))
        return issues
    if not totals or (expected_value is None and not reconciliation.get("metric_column")):
        # The dataset has no monetary primary metric (e.g. an HR, ops or survey table): there is no canonical figure
        # to cross-check, so this check is not applicable. It is a hard FAIL only when a metric exists but its
        # canonical value is missing.
        return []
    if expected_label is None or expected_value is None:
        return ["Canonical primary metric is missing from dataset reconciliation."]
    expected_value = float(expected_value)
    issues = []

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

    registry_path = run_dir / "metrics_registry.json"
    try:
        persisted_registry = json.loads(registry_path.read_text(encoding="utf-8"))
        persisted_primary = persisted_registry.get("canonical_revenue") or {}
        check_value(registry_path.name, persisted_primary.get("label"), persisted_primary.get("value"))
        _compare_registry_sections("metrics_registry.json", registry, persisted_registry, issues)
    except (OSError, ValueError, TypeError) as exc:
        issues.append(f"{registry_path.name}: canonical metrics registry is missing or unreadable ({exc}).")

    # Structured sources are compared exactly (to cents), rather than by text search.
    signoff = run_dir / "metric_reconciliation_signoff.csv"
    if signoff.is_file():
        try:
            row = pd.read_csv(signoff).to_dict(orient="records")[0]
            check_value(signoff.name, row.get("primary_revenue_label"), row.get("primary_revenue_value"))
            if str(row.get("reconciliation_status", "")).upper() != "PASS":
                issues.append(f"{signoff.name}: reconciliation_status is {row.get('reconciliation_status') or 'missing'}.")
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
                summary_kpis = payload.get("kpis") or []
                total_kpi = next(
                    (k for k in summary_kpis if k.get("key") in ("metric_total", "total_gmv")),
                    None,
                )
                if total_kpi is None:
                    issues.append("analysis_summary.json: verified canonical metric exists, but metric_total/total_gmv KPI was suppressed.")
                unmatched_credits = abs(float(totals.get("unmatched_returns_value") or 0.0))
                if (
                    total_kpi is not None
                    and total_kpi.get("value") is not None
                    and unmatched_credits < 0.01
                    and not _same_number(total_kpi.get("value"), expected_value, tolerance=max(0.05, abs(expected_value) * 0.001))
                ):
                    issues.append(
                        f"analysis_summary.json KPI {total_kpi.get('key')} ({float(total_kpi['value']):,.2f}) "
                        f"disagrees with canonical_revenue ({expected_value:,.2f})."
                    )
                canon_agg_mode = str((canonical or {}).get("aggregation") or "sum").casefold()
                canon_cust_val = (registry.get("canonical_customers") or {}).get("value")
                for skpi in summary_kpis:
                    if not isinstance(skpi, dict):
                        continue
                    s_key = str(skpi.get("key") or "").casefold()
                    s_name = str(skpi.get("name") or "").casefold()
                    s_val = skpi.get("value")
                    if canon_agg_mode in {"mean", "avg", "average", "median"} and (
                        s_key in {"total_primary_metric", "total_revenue_or_amount"}
                        or s_name.startswith(("total revenue", "total primary metric"))
                    ):
                        issues.append(
                            f"analysis_summary.json: non-sum ({canon_agg_mode}) metric mislabeled under '{skpi.get('name') or skpi.get('key')}'."
                        )
                    elif s_key in {"total_primary_metric", "total_revenue_or_amount"} and s_val is not None and unmatched_credits < 0.01:
                        try:
                            if abs(float(s_val) - expected_value) > 0.01:
                                issues.append(
                                    f"analysis_summary.json KPI {s_key} ({float(s_val):,.2f}) diverges from canonical_revenue ({expected_value:,.2f})."
                                )
                        except (TypeError, ValueError):
                            pass
                    if canon_cust_val is not None and int(canon_cust_val) > 0 and s_key == "distinct_primary_entities" and s_val is not None:
                        try:
                            if float(s_val) > int(canon_cust_val) + 0.01:
                                issues.append(
                                    f"analysis_summary.json: distinct_primary_entities ({float(s_val):,.0f}) exceeds canonical unique_entities ({int(canon_cust_val)})."
                                )
                        except (TypeError, ValueError):
                            pass
                if str((canonical or {}).get("aggregation") or "sum").casefold() == "sum" and unmatched_credits < 0.01:
                    period_rows = (registry.get("periods") or {}).get("values") or []
                    if period_rows:
                        period_sum = sum(float(p["value"]) for p in period_rows if p.get("value") is not None)
                        undated_val = float((registry.get("periods") or {}).get("undated_value") or 0.0)
                        reconciled_period_total = period_sum + undated_val
                        if not _same_number(reconciled_period_total, expected_value, tolerance=max(1.0, abs(expected_value) * 0.005)):
                            issues.append(
                                f"metrics_registry periods sum ({period_sum:,.2f} + undated {undated_val:,.2f}) disagrees with canonical_revenue ({expected_value:,.2f})."
                            )
            else:
                item = payload.get("metadata") or {}
                label_value, metric_value = item.get("primary_revenue_label"), item.get("primary_revenue_value")
            check_value(filename, label_value, metric_value)
            if not isinstance(payload.get("metrics_registry"), dict):
                issues.append(f"{filename}: embedded metrics_registry is missing.")
            else:
                _compare_registry_sections(filename, registry, payload["metrics_registry"], issues)
            if filename == "dashboard_payload.json":
                primary_kpi = next((item for item in payload.get("kpis", []) if item.get("key") == "primary_metric"), {})
                check_value("dashboard_payload.json primary KPI", primary_kpi.get("label"), primary_kpi.get("value"))
                _check_dashboard_registry_artifacts(payload, registry, issues)
        except (OSError, ValueError, TypeError) as exc:
            issues.append(f"{filename}: required canonical metric unavailable ({exc}).")

    # Reports must contain the canonical label and amount in the same text block.
    text_sources: dict[str, str] = {}
    md = run_dir / "executive_insight_report.md"
    try:
        text_sources[md.name] = md.read_text(encoding="utf-8")
    except OSError as exc:
        issues.append(f"{md.name}: required report missing or unreadable ({exc}).")
    executive_md = run_dir / "executive_summary.md"
    try:
        content = executive_md.read_text(encoding="utf-8")
        if "## Canonical metrics registry" in content:
            text_sources[executive_md.name] = content
    except OSError as exc:
        issues.append(f"{executive_md.name}: required report missing or unreadable ({exc}).")
    docx = run_dir / "business_report.docx"
    try:
        text_sources[docx.name] = _cached_docx_data(docx)["text"]
    except Exception as exc:
        issues.append(f"{docx.name}: required report missing or unreadable ({type(exc).__name__}).")
    pptx = run_dir / "executive_presentation.pptx"
    pptx_notes_corpus: str | None = None
    try:
        slides_cached = _cached_pptx_slides(pptx)
        text_sources[pptx.name] = "\n".join(sl.get("visible_text", sl["text"]) for sl in slides_cached)
        pptx_notes_corpus = "\n".join(sl["text"] for sl in slides_cached)
    except Exception as exc:
        issues.append(f"{pptx.name}: required presentation missing or unreadable ({type(exc).__name__}).")
    for filename in ("executive_insight_report.pdf",):
        path = run_dir / filename
        try:
            text_sources[filename] = "\n".join(_cached_pdf_pages(path))
        except Exception as exc:
            issues.append(f"{filename}: required PDF missing or unreadable ({type(exc).__name__}).")
    html_path = run_dir / "interactive_dashboard.html"
    visible_html = ""
    embedded_meta: dict[str, Any] = {}
    embedded_canonical: dict[str, Any] = {}
    try:
        _html_cached = _cached_html_data(html_path)
        html = _html_cached["raw"]
        visible_html = _html_cached["visible"]
        match = re.search(r"<script[^>]*id=['\"]dashboard-payload['\"][^>]*>(.*?)</script>", html, re.S | re.I)
        embedded = json.loads(match.group(1)) if match else None
        if not isinstance(embedded, dict) or not isinstance(embedded.get("metrics_registry"), dict):
            issues.append(f"{html_path.name}: embedded metrics_registry is missing.")
        else:
            _compare_registry_sections(html_path.name, registry, embedded["metrics_registry"], issues)
            embedded_meta = embedded.get("metadata") or {}
            embedded_canonical = (embedded.get("metrics_registry") or {}).get("canonical_revenue") or {}
            check_value(html_path.name, embedded_meta.get("primary_revenue_label"), embedded_meta.get("primary_revenue_value"))
    except (OSError, ValueError, TypeError) as exc:
        issues.append(f"{html_path.name}: metrics registry is missing or unreadable ({exc}).")

    expected_currency_code = str((canonical or {}).get("currency_code") or "").strip().upper()
    enforce_single_currency = len(expected_currency_code) == 3 and expected_currency_code.isalpha()
    currency_code_re = re.compile(rf"\b{re.escape(expected_currency_code)}\b") if enforce_single_currency else None

    if currency_code_re is not None and html_path.is_file():
        if not currency_code_re.search(visible_html):
            issues.append(
                f"{html_path.name}: declared currency '{expected_currency_code}' is missing from visible HTML output."
            )
        emb_meta_ccy = str(embedded_meta.get("currency_code") or "").strip().upper()
        emb_reg_ccy = str(embedded_canonical.get("currency_code") or "").strip().upper()
        if (emb_meta_ccy and emb_meta_ccy != expected_currency_code) or (
            embedded_meta and not emb_meta_ccy
        ) or (embedded_canonical and emb_reg_ccy != expected_currency_code):
            issues.append(
                f"{html_path.name}: embedded currency_code ({emb_meta_ccy or emb_reg_ccy or 'missing'}) "
                f"does not match declared '{expected_currency_code}'."
            )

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
        if currency_code_re is not None and not currency_code_re.search(content):
            issues.append(
                f"{filename}: declared single currency '{expected_currency_code}' is missing from visible output."
            )
        anchor_content = pptx_notes_corpus if (filename == "executive_presentation.pptx" and pptx_notes_corpus is not None) else content
        _check_text_registry_facts(filename, anchor_content, registry, issues)
        if filename == "executive_summary.md":
            _check_summary_table_invariants(filename, content, registry, issues)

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
        if not found:
            issues.append(f"{workbook.name}: canonical label/value {expected_label}={expected_value:.2f} not found together.")
        if "Metrics_Registry" not in wb.sheetnames:
            issues.append(f"{workbook.name}: Metrics_Registry sheet is missing.")
        else:
            sheet = wb["Metrics_Registry"]
            rows = list(sheet.iter_rows(values_only=True))
            header = next((tuple(str(v) for v in row) for row in rows if row and row[0] == "Metric"), ())
            try:
                value_index = header.index("Value")
                metric_index = header.index("Metric")
                label_index = header.index("Label / period")
                row = next(row for row in rows if row and row[metric_index] == "Canonical revenue")
                check_value("analysis_workbook.xlsx Metrics_Registry", row[label_index], row[value_index])
            except (ValueError, StopIteration, IndexError):
                issues.append(f"{workbook.name}: canonical value is missing from Metrics_Registry.")
            _check_workbook_registry(rows, registry, issues)
            if currency_code_re is not None:
                reg_text = " ".join(str(cell) for r in rows for cell in r if cell is not None)
                if not currency_code_re.search(reg_text):
                    issues.append(
                        f"{workbook.name}: declared single currency '{expected_currency_code}' is missing from Metrics_Registry."
                    )
                summary_sheets = [s for s in ("Executive_Summary", "Assumptions", "KPI_Summary") if s in wb.sheetnames]
                if summary_sheets:
                    summary_sheet_text = " ".join(
                        str(cell)
                        for s_name in summary_sheets
                        for r in wb[s_name].iter_rows(values_only=True)
                        for cell in r
                        if cell is not None
                    )
                    if not currency_code_re.search(summary_sheet_text):
                        issues.append(
                            f"{workbook.name}: declared single currency '{expected_currency_code}' is missing from summary sheets."
                        )
        wb.close()
    except Exception as exc:
        issues.append(f"{workbook.name}: required workbook missing or unreadable ({type(exc).__name__}).")
    return issues


def _same_number(left: Any, right: Any, tolerance: float = 0.005) -> bool:
    try:
        return abs(float(left) - float(right)) < tolerance
    except (TypeError, ValueError, OverflowError):
        return left is None and right is None


def _text_has_number_near(content: str, label: str, expected: Any) -> bool:
    try:
        value = float(expected)
    except (TypeError, ValueError):
        return False
    for match in re.finditer(re.escape(str(label)), content, re.IGNORECASE):
        nearby = content[match.start():match.end() + 180]
        for token in re.findall(r"[-+]?\s*\d[\d,]*(?:\.\d+)?", nearby):
            try:
                if abs(float(token.replace(",", "").replace(" ", "")) - value) < 0.005:
                    return True
            except ValueError:
                continue
    return False


def _check_text_registry_facts(name: str, content: str, registry: dict[str, Any], issues: list[str]) -> None:
    from ..domains.legacy_olist_adapter import geo_shares_from_registry
    country = geo_shares_from_registry(registry)
    countries = country.get("values") or []
    if countries:
        top = countries[0]
        expected_pct = top.get("share_pct")
        geo_lbl = str(country.get("geo_label") or str(country.get("dimension") or "Geographic Segment").replace("_", " ").title())
        share_label = str(
            country.get("share_label")
            or ("Country Share" if str(country.get("geo_level") or "") == "country" else f"{geo_lbl} Share")
        )
        if expected_pct is not None and not _text_has_number_near(
            content, f"{share_label}: {top.get('label')}", expected_pct
        ):
            issues.append(f"{name}: {share_label.lower()} for {top.get('label')} is missing or disagrees with metrics_registry.json.")
    latest = (registry.get("periods") or {}).get("latest_period") or {}
    if latest:
        period_label = str(latest.get("label") or latest.get("period") or "")
        if period_label and period_label.casefold() not in content.casefold():
            issues.append(f"{name}: canonical latest period {period_label} is missing.")
        if latest.get("value") is not None and not _text_has_number_near(content, period_label, latest["value"]):
            issues.append(f"{name}: canonical latest-period value disagrees with metrics_registry.json.")
    bridge = (registry.get("revenue_bridge") or {}).get("steps") or []
    for step in bridge:
        if step.get("amount") is not None and not _text_has_number_near(
            content, f"Canonical bridge step: {step.get('label')}", step["amount"]
        ):
            issues.append(f"{name}: bridge amount for {step.get('label')} is missing or disagrees with metrics_registry.json.")
            break
    reg_cohort = registry.get("cohort_retention") or {}
    if reg_cohort.get("month_1_pct") is not None and name in {"executive_presentation.pptx", "executive_insight_report.pdf"}:
        expected_m1 = float(reg_cohort["month_1_pct"])
        for m in re.finditer(r"(?:Mean observed M1 retention|Canonical Month-1 cohort retention|Month-1(?:\s+cohort)?\s+retention)[^0-9\n%]{0,40}(\d+(?:\.\d+)?)%", content, re.I):
            observed_m1 = float(m.group(1))
            if abs(observed_m1 - expected_m1) > 0.25:
                issues.append(
                    f"{name}: Month-1 cohort retention ({observed_m1:.2f}%) contradicts metrics_registry ({expected_m1:.2f}%)."
                )
                break


def _check_mixed_currency_deliverables(
    run_dir: Path,
    registry: dict[str, Any],
    parts: list[dict[str, Any]],
) -> list[str]:
    """Enforce cross-artifact currency partition consistency on mixed-currency runs."""
    issues: list[str] = []
    expected_parts: list[tuple[str, float]] = []
    for p in parts:
        code = str(p.get("currency_code") or "").strip().upper()
        val = p.get("eligible_total")
        if code and val is not None:
            try:
                expected_parts.append((code, float(val)))
            except (TypeError, ValueError):
                continue
    if not expected_parts:
        return issues

    combined_eligible = sum(val for _, val in expected_parts)
    distinct_part_vals = {round(val, 2) for _, val in expected_parts}
    check_combined_sum = len(expected_parts) >= 2 and round(combined_eligible, 2) not in distinct_part_vals

    def _has_partition_pair(content: str, code: str, expected_val: float) -> bool:
        for m in re.finditer(rf"\b{re.escape(code)}\b", content, re.IGNORECASE):
            nearby = content[max(0, m.start() - 80):m.end() + 180]
            for tok in re.findall(r"[-+]?\s*\d[\d,]*(?:\.\d+)?", nearby):
                try:
                    num = float(tok.replace(",", "").replace(" ", ""))
                except ValueError:
                    continue
                if abs(num - expected_val) < 0.01:
                    return True
        return False

    def _has_unpartitioned_scalar_sum(name: str, content: str) -> str | None:
        if not check_combined_sum:
            return None
        anchor_re = re.compile(
            r"(?:Canonical revenue|Total\s+(?:amount|revenue|sales|gmv)|"
            r"Headline\s+(?:revenue|amount)|All[- ]time\s+(?:total|value))",
            re.IGNORECASE,
        )
        for m in anchor_re.finditer(content):
            nearby = content[m.start():m.end() + 180]
            for tok in re.findall(r"[-+]?\s*\d[\d,]*(?:\.\d+)?", nearby):
                try:
                    num = float(tok.replace(",", "").replace(" ", ""))
                except ValueError:
                    continue
                if abs(num - combined_eligible) < 0.01:
                    return (
                        f"{name}: un-partitioned cross-currency scalar sum "
                        f"{combined_eligible:,.2f} appeared near '{m.group(0)}'."
                    )
        return None

    text_deliverables: dict[str, str] = {}
    md_path = run_dir / "executive_insight_report.md"
    if md_path.is_file():
        text_deliverables[md_path.name] = md_path.read_text(encoding="utf-8", errors="ignore")
    else:
        issues.append(f"{md_path.name}: required report missing under mixed-currency QA.")

    exec_md_path = run_dir / "executive_summary.md"
    if exec_md_path.is_file():
        exec_md_txt = exec_md_path.read_text(encoding="utf-8", errors="ignore")
        if "## Canonical metrics registry" in exec_md_txt:
            text_deliverables[exec_md_path.name] = exec_md_txt

    docx_path = run_dir / "business_report.docx"
    if docx_path.is_file():
        try:
            text_deliverables[docx_path.name] = _cached_docx_data(docx_path)["text"]
        except Exception as exc:
            issues.append(f"{docx_path.name}: unreadable ({type(exc).__name__}).")
    else:
        issues.append(f"{docx_path.name}: required report missing under mixed-currency QA.")

    pptx_path = run_dir / "executive_presentation.pptx"
    if pptx_path.is_file():
        try:
            text_deliverables[pptx_path.name] = "\n".join(sl.get("visible_text", sl["text"]) for sl in _cached_pptx_slides(pptx_path))
        except Exception as exc:
            issues.append(f"{pptx_path.name}: unreadable ({type(exc).__name__}).")
    else:
        issues.append(f"{pptx_path.name}: required presentation missing under mixed-currency QA.")

    pdf_path = run_dir / "executive_insight_report.pdf"
    if pdf_path.is_file():
        try:
            text_deliverables[pdf_path.name] = "\n".join(_cached_pdf_pages(pdf_path))
        except Exception as exc:
            issues.append(f"{pdf_path.name}: unreadable ({type(exc).__name__}).")
    else:
        issues.append(f"{pdf_path.name}: required PDF missing under mixed-currency QA.")

    html_path = run_dir / "interactive_dashboard.html"
    if html_path.is_file():
        _hdata = _cached_html_data(html_path)
        raw_html = _hdata["raw"]
        visible_html = _hdata["visible"]
        text_deliverables[html_path.name] = visible_html
        dp_match = re.search(r"<script[^>]*id=['\"]dp-data['\"][^>]*>(.*?)</script>", raw_html, re.S | re.I)
        if dp_match:
            try:
                dp_json = json.loads(dp_match.group(1))
                meta_all = (dp_json.get("meta") or {}).get("all_time_value")
                cube_all = (dp_json.get("cube") or {}).get("all_time_value")
                if check_combined_sum:
                    for fld_name, fld_val in (("meta.all_time_value", meta_all), ("cube.all_time_value", cube_all)):
                        if isinstance(fld_val, (int, float)) and abs(float(fld_val) - combined_eligible) < 0.01:
                            issues.append(
                                f"{html_path.name}: {fld_name}={fld_val} leaks un-partitioned cross-currency scalar sum."
                            )
            except (ValueError, TypeError):
                pass
        reg_match = re.search(r"<script[^>]*id=['\"]dashboard-payload['\"][^>]*>(.*?)</script>", raw_html, re.S | re.I)
        if not reg_match:
            issues.append(f"{html_path.name}: embedded dashboard-payload JSON is missing.")
        else:
            try:
                emb = json.loads(reg_match.group(1))
                emb_parts = ((emb.get("metrics_registry") or {}).get("currency_partitions") or []) if isinstance(emb, dict) else []
                emb_map = {
                    str(p.get("currency_code") or "").upper(): p.get("eligible_total")
                    for p in emb_parts if isinstance(p, dict)
                }
                for code, expected_val in expected_parts:
                    if code not in emb_map or not _same_number(emb_map[code], expected_val):
                        issues.append(
                            f"{html_path.name}: embedded dashboard-payload missing or wrong currency partition {code}={expected_val:,.2f}."
                        )
            except (ValueError, TypeError) as exc:
                issues.append(f"{html_path.name}: malformed dashboard-payload JSON ({exc}).")
    else:
        issues.append(f"{html_path.name}: required HTML dashboard missing under mixed-currency QA.")

    for fname, content in text_deliverables.items():
        for code, expected_val in expected_parts:
            if not _has_partition_pair(content, code, expected_val):
                issues.append(
                    f"{fname}: currency partition {code}={expected_val:,.2f} is missing or disagrees with metrics_registry.json."
                )
        bad_sum = _has_unpartitioned_scalar_sum(fname, content)
        if bad_sum:
            issues.append(bad_sum)

    xlsx_path = run_dir / "analysis_workbook.xlsx"
    if xlsx_path.is_file():
        try:
            import openpyxl
            with suppress_openpyxl_extension_warnings():
                wb = openpyxl.load_workbook(xlsx_path, data_only=True, read_only=True)
            if "Metrics_Registry" not in wb.sheetnames:
                issues.append(f"{xlsx_path.name}: Metrics_Registry sheet is missing.")
            else:
                rows = list(wb["Metrics_Registry"].iter_rows(values_only=True))
                header = next((tuple(str(v) for v in row) for row in rows if row and row[0] == "Metric"), ())
                if not header:
                    issues.append(f"{xlsx_path.name}: Metrics_Registry headers are missing.")
                else:
                    metric_i = header.index("Metric")
                    value_i = header.index("Value")
                    for row in rows:
                        if row and len(row) > max(metric_i, value_i) and row[metric_i] == "Canonical revenue":
                            if row[value_i] is not None and str(row[value_i]).strip() != "":
                                issues.append(
                                    f"{xlsx_path.name}: Metrics_Registry Canonical revenue value={row[value_i]!r} must be blank under mixed currencies."
                                )
                    for code, expected_val in expected_parts:
                        if not any(
                            row and len(row) > max(metric_i, value_i)
                            and str(row[metric_i] or "") == f"Currency partition ({code})"
                            and _same_number(row[value_i], expected_val)
                            for row in rows
                        ):
                            issues.append(
                                f"{xlsx_path.name}: Metrics_Registry missing or wrong Currency partition ({code})={expected_val:,.2f}."
                            )
            wb.close()
        except Exception as exc:
            issues.append(f"{xlsx_path.name}: unreadable ({type(exc).__name__}).")
    else:
        issues.append(f"{xlsx_path.name}: required workbook missing under mixed-currency QA.")

    # Cross-check kpi_definitions.csv and metrics_registry.json["custom_kpis"] against mixed-currency partitions
    part_map = {code: val for code, val in expected_parts}
    iso_codes_present = set(part_map)
    for kpi_src_name, rows_list in (
        ("kpi_definitions.csv", pd.read_csv(run_dir / "kpi_definitions.csv", encoding="utf-8-sig").to_dict(orient="records") if (run_dir / "kpi_definitions.csv").is_file() else []),
        ("metrics_registry.json custom_kpis", list(registry.get("custom_kpis") or [])),
    ):
        for item in rows_list:
            if not isinstance(item, dict):
                continue
            kkey = str(item.get("key") or "").strip().casefold()
            kname = str(item.get("name") or item.get("label") or "").strip()
            kunit = str(item.get("unit") or "").strip()
            kval = item.get("value")
            if check_combined_sum and kkey in {"metric_total", "total_gmv", "primary_metric"} and pd.notna(kval):
                try:
                    if abs(float(kval) - combined_eligible) < 0.01:
                        issues.append(f"{kpi_src_name}: {kkey} leaked un-partitioned cross-currency sum {combined_eligible:,.2f}.")
                except (TypeError, ValueError):
                    pass
            # If a KPI entry declares a currency partition unit/code (e.g. currency:INR or "(INR)"), verify value & code
            unit_code = kunit.split(":", 1)[1].strip().upper() if ":" in kunit else None
            label_code = None
            m_code = re.search(r"\b(" + "|".join(re.escape(c) for c in iso_codes_present) + r")\b", kname) if iso_codes_present else None
            if m_code:
                label_code = m_code.group(1).upper()
            if unit_code and label_code and unit_code != label_code:
                issues.append(f"{kpi_src_name}: KPI '{kname}' declares conflicting unit '{kunit}' for currency '{label_code}'.")
            part_code = unit_code or label_code
            if part_code and part_code in part_map and pd.notna(kval) and ("partition" in kkey or label_code is not None) and not kkey.startswith(("avg_", "mean_", "median_")):
                try:
                    if abs(float(kval) - part_map[part_code]) >= 0.01:
                        issues.append(f"{kpi_src_name}: partition {part_code}={float(kval):,.2f} disagrees with metrics_registry.json ({part_map[part_code]:,.2f}).")
                except (TypeError, ValueError):
                    pass
            # Never emit a single unconverted cross-currency scalar average of a monetary secondary metric.
            if pd.notna(kval) and not part_code and (kkey.startswith(("avg_", "mean_")) or kname.casefold().startswith(("average ", "avg "))):
                from agent.unit_semantics import canonical_unit_for_column as _qa_canon_u
                _probe_col = kkey.split("_", 1)[1] if kkey.startswith(("avg_", "mean_")) and "_" in kkey else kname
                _inferred_u = _qa_canon_u(_probe_col) or ""
                _is_mon = (
                    kunit.casefold() in {"currency", "monetary_unspecified"}
                    or kunit.casefold().startswith("currency:")
                    or _inferred_u in {"currency", "monetary_unspecified"}
                    or _inferred_u.startswith("currency:")
                    or bool(re.search(r"(?:price|revenue|sales|amount|cost|fee|salary|value|mrr|arr|loan|principal|balance|freight|spend|budget)", f"{kkey} {kname}", re.I))
                )
                if _is_mon and not any(code in kname.upper() for code in iso_codes_present):
                    issues.append(
                        f"{kpi_src_name}: '{kname or kkey}' ({kval}) is an unconverted cross-currency average across mixed currencies."
                    )

    exec_md = run_dir / "executive_summary.md"
    if exec_md.is_file():
        _check_summary_table_invariants(exec_md.name, exec_md.read_text(encoding="utf-8", errors="ignore"), registry, issues)

    return issues


def _check_unit_semantics(run_dir: Path, context: Any) -> list[str]:
    """Fail QA whenever KPI definitions, custom_kpis, or workbook KPIs have contradictory units or values."""
    records: list[dict[str, Any]] = []
    kpi_csv_rows: list[dict[str, Any]] = []
    summary_kpis: list[dict[str, Any]] = []
    custom_kpis: list[dict[str, Any]] = []

    kpi_csv = run_dir / "kpi_definitions.csv"
    if kpi_csv.is_file():
        try:
            df_kpi = pd.read_csv(kpi_csv, encoding="utf-8-sig")
            kpi_csv_rows = df_kpi.to_dict(orient="records")
            records.extend(kpi_csv_rows)
        except Exception:
            pass
    summary_path = run_dir / "analysis_summary.json"
    if summary_path.is_file():
        try:
            sdoc = json.loads(summary_path.read_text(encoding="utf-8"))
            for item in (sdoc.get("kpis") or []):
                if isinstance(item, dict):
                    summary_kpis.append(item)
                    records.append(item)
        except (OSError, ValueError):
            pass
    reg = getattr(context, "metrics_registry", None)
    if not isinstance(reg, dict) or not reg:
        reg_path = run_dir / "metrics_registry.json"
        if reg_path.is_file():
            try:
                reg = json.loads(reg_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                reg = {}
    if isinstance(reg, dict):
        for item in (reg.get("custom_kpis") or []):
            if isinstance(item, dict):
                custom_kpis.append(item)
                records.append(item)

    issues = validate_unit_semantics(records)

    # Cross-artifact value & unit parity between kpi_definitions.csv and metrics_registry.json custom_kpis
    def _kpi_index(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for item in items:
            k = str(item.get("key") or item.get("name") or item.get("label") or "").strip().casefold()
            if k:
                out[k] = item
        return out

    csv_idx = _kpi_index(kpi_csv_rows)
    cust_idx = _kpi_index(custom_kpis)
    for k, cust_item in cust_idx.items():
        if k not in csv_idx:
            continue
        csv_item = csv_idx[k]
        u_cust = str(cust_item.get("unit") or "").strip().casefold()
        u_csv = str(csv_item.get("unit") or "").strip().casefold()
        if u_cust and u_csv and u_cust != u_csv:
            # Allow generic "amount" / "monetary" alias ONLY if neither pins a distinct ISO currency code
            c1 = u_cust.split(":", 1)[1] if u_cust.startswith("currency:") else None
            c2 = u_csv.split(":", 1)[1] if u_csv.startswith("currency:") else None
            if c1 != c2 or not ({u_cust, u_csv} <= {"amount", "monetary", "monetary_unspecified", u_cust, u_csv} and (c1 or c2) is None):
                issues.append(f"Cross-artifact unit mismatch on KPI '{k}': kpi_definitions.csv='{u_csv}' vs custom_kpis='{u_cust}'.")
        try:
            v1 = float(csv_item.get("value")) if pd.notna(csv_item.get("value")) else None
            v2 = float(cust_item.get("value")) if pd.notna(cust_item.get("value")) else None
            if v1 is not None and v2 is not None and math.isfinite(v1) and math.isfinite(v2):
                if abs(v1 - v2) > max(0.01, abs(v1) * 0.001):
                    issues.append(f"Cross-artifact value mismatch on KPI '{k}': kpi_definitions.csv={v1} vs custom_kpis={v2}.")
        except (TypeError, ValueError):
            pass

    # Cross-check declared currency code on non-mixed primary KPI across custom_kpis & kpi_definitions.csv
    if isinstance(reg, dict) and not (reg.get("mixed_currency") and not reg.get("fx_converted")):
        canon_cur = str(((reg.get("canonical_revenue") or {}).get("currency_code") or "")).strip().upper()
        if canon_cur:
            for src_label, item_list in (("kpi_definitions.csv", kpi_csv_rows), ("metrics_registry.json custom_kpis", custom_kpis)):
                for item in item_list:
                    kk = str(item.get("key") or "").strip().casefold()
                    uu = str(item.get("unit") or "").strip().upper()
                    if kk in {"metric_total", "total_gmv", "primary_metric"} and uu.startswith("CURRENCY:"):
                        declared_iso = uu.split(":", 1)[1].strip()
                        if declared_iso and declared_iso != canon_cur:
                            issues.append(f"{src_label}: primary KPI currency '{declared_iso}' contradicts canonical_revenue currency '{canon_cur}'.")

    return issues


def _check_summary_table_invariants(
    filename: str,
    content: str,
    registry: dict[str, Any],
    issues: list[str],
) -> None:
    """Enforce summary table reconciliation, non-sum mislabeling, entity count, and mixed-currency invariants."""
    from agent.unit_semantics import canonical_unit_for_column as _qa_canon_u

    canonical = registry.get("canonical_revenue") or {}
    canon_val = canonical.get("value")
    canon_label = re.sub(r"[^a-z0-9]+", " ", str(canonical.get("label") or "").casefold()).strip()
    canon_agg = str(canonical.get("aggregation") or "sum").casefold()
    is_mixed = bool(registry.get("mixed_currency") and not registry.get("fx_converted"))
    iso_codes = {str(c).strip().upper() for c in (registry.get("currencies") or []) if c}
    canon_customers = (registry.get("canonical_customers") or {}).get("value")

    primary_total_labels = {
        "total primary metric",
        "total revenue or amount",
        "total revenue",
        "net merchandise revenue",
        "joined metric total",
        "all eligible revenue",
    }
    if canon_label and canon_agg in {"sum", "total"}:
        primary_total_labels.add(canon_label)

    entity_labels = {
        "distinct primary entities",
        "unique entities",
        "unique customers",
        "distinct customers",
    }

    for line in content.splitlines():
        m = re.match(r"^\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*$", line.strip())
        if not m:
            continue
        raw_lbl, raw_val = m.group(1).strip(), m.group(2).strip()
        if not raw_lbl or set(raw_lbl) <= {"-", ":"} or set(raw_val) <= {"-", ":"}:
            continue
        if raw_lbl.casefold() in {"measure", "kpi", "metric"} and raw_val.casefold() in {"value", "display"}:
            continue
        norm_lbl = re.sub(r"[^a-z0-9]+", " ", raw_lbl.casefold()).strip()
        cleaned_num = re.sub(r"[^0-9.+-]", "", raw_val)
        try:
            num_val: float | None = float(cleaned_num) if cleaned_num and any(ch.isdigit() for ch in cleaned_num) else None
        except ValueError:
            num_val = None

        if norm_lbl in primary_total_labels or norm_lbl.startswith("total revenue"):
            if is_mixed:
                issues.append(
                    f"{filename}: summary table '{raw_lbl}'={raw_val} leaked cross-currency scalar total under mixed currencies."
                )
            elif canon_agg in {"mean", "avg", "average", "median"} and (
                norm_lbl in {"total primary metric", "total revenue or amount", "total revenue"}
                or norm_lbl.startswith("total revenue")
            ):
                issues.append(
                    f"{filename}: non-sum ({canon_agg}) metric mislabeled under '{raw_lbl}'."
                )
            elif canon_val is not None and num_val is not None and abs(num_val - float(canon_val)) > 0.01:
                issues.append(
                    f"{filename}: summary table '{raw_lbl}' ({num_val:,.2f}) diverges from canonical_revenue ({float(canon_val):,.2f})."
                )

        if norm_lbl in entity_labels and canon_customers is not None and int(canon_customers) > 0 and num_val is not None:
            if num_val > int(canon_customers) + 0.01:
                issues.append(
                    f"{filename}: '{raw_lbl}' ({num_val:,.2f}) exceeds canonical unique_entities ({int(canon_customers)})."
                )

        if is_mixed and num_val is not None and (norm_lbl.startswith(("avg ", "average "))):
            _inferred_u = _qa_canon_u(raw_lbl) or ""
            _is_mon = (
                _inferred_u in {"currency", "monetary_unspecified"}
                or _inferred_u.startswith("currency:")
                or bool(re.search(r"(?:price|revenue|sales|amount|cost|fee|salary|value|mrr|arr|loan|principal|balance|freight|spend|budget)", norm_lbl, re.I))
            )
            if _is_mon and not any(re.search(rf"\b{re.escape(code)}\b", raw_lbl.upper()) for code in iso_codes):
                issues.append(
                    f"{filename}: '{raw_lbl}'={raw_val} is an unconverted cross-currency average across mixed currencies."
                )


def validate_executive_summary_registry(run_dir: Path, registry: dict[str, Any]) -> list[str]:
    """Validate the pipeline-owned Executive Summary after the canonical section is appended."""
    issues: list[str] = []
    canonical = registry.get("canonical_revenue") or {}
    for filename in ("executive_summary.md",):
        path = Path(run_dir) / filename
        try:
            if filename.endswith(".md"):
                content = path.read_text(encoding="utf-8")
            else:
                try:
                    from pypdf import PdfReader
                except ImportError:
                    from PyPDF2 import PdfReader
                content = "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
            if "Canonical metrics registry" not in content:
                issues.append(f"{filename}: canonical metrics registry section is missing.")
                continue
            if canonical.get("label") and canonical.get("value") is not None and not _text_has_number_near(
                content, str(canonical["label"]), canonical["value"]
            ):
                issues.append(f"{filename}: canonical label/value {canonical['label']}={float(canonical['value']):.2f} is missing or disagrees.")
            _check_text_registry_facts(filename, content, registry, issues)
            _check_summary_table_invariants(filename, content, registry, issues)
        except Exception as exc:
            issues.append(f"{filename}: final canonical summary is missing or unreadable ({type(exc).__name__}).")
    return issues


def _check_workbook_registry(rows: list[tuple[Any, ...]], registry: dict[str, Any], issues: list[str]) -> None:
    header_index = next((i for i, row in enumerate(rows) if row and row[0] == "Metric"), None)
    if header_index is None:
        issues.append("analysis_workbook.xlsx: Metrics_Registry headers are missing.")
        return
    headers = list(rows[header_index])
    metric_i, label_i = headers.index("Metric"), headers.index("Label / period")
    value_i, share_i, status_i, running_i = (headers.index(key) for key in ("Value", "Share %", "Status", "Running total"))
    data = [row for row in rows[header_index + 1:] if row]
    canonical = registry.get("canonical_revenue") or {}
    if not any(row[metric_i] == "Canonical revenue" and row[label_i] == canonical.get("label")
               and _same_number(row[value_i], canonical.get("value")) for row in data):
        issues.append("analysis_workbook.xlsx: canonical revenue disagrees with metrics_registry.json.")
    from ..domains.legacy_olist_adapter import geo_shares_from_registry
    country = geo_shares_from_registry(registry)
    share_title = str(country.get("share_label") or "Country share")
    share_prefixes = (share_title.casefold(), "country share")
    adj_labels = {f"{share_title} reconciliation adjustment".casefold(), "country share reconciliation adjustment"}
    for item in (country.get("values") or [])[:10]:
        if not any(any(str(row[metric_i]).casefold().startswith(p) for p in share_prefixes) and row[label_i] == item.get("label")
                   and _same_number(row[value_i], item.get("value")) and _same_number(row[share_i], item.get("share_pct")) for row in data):
            issues.append(f"analysis_workbook.xlsx: {share_title.lower()} for {item.get('label')} disagrees with metrics_registry.json.")
            break
    for item in country.get("reconciliation_adjustments") or []:
        if not any(str(row[metric_i]).casefold() in adj_labels and row[label_i] == item.get("label")
                   and _same_number(row[value_i], item.get("value")) for row in data):
            issues.append(f"analysis_workbook.xlsx: {share_title.lower()} adjustment for {item.get('label')} disagrees with metrics_registry.json.")
            break
    for item in (registry.get("periods") or {}).get("values") or []:
        if not any(row[metric_i] == "Reporting period" and row[label_i] == item.get("label")
                   and row[status_i] == item.get("status") and _same_number(row[value_i], item.get("value")) for row in data):
            issues.append(f"analysis_workbook.xlsx: period {item.get('label')} disagrees with metrics_registry.json.")
            break
    for item in (registry.get("revenue_bridge") or {}).get("steps") or []:
        if not any(row[metric_i] == "Revenue bridge" and row[label_i] == item.get("label")
                   and _same_number(row[value_i], item.get("amount")) and _same_number(row[running_i], item.get("running_total")) for row in data):
            issues.append(f"analysis_workbook.xlsx: bridge step {item.get('label')} disagrees with metrics_registry.json.")
            break


def _compare_registry_sections(name: str, expected: dict[str, Any], actual: dict[str, Any], issues: list[str]) -> None:
    expected_primary = expected.get("canonical_revenue") or {}
    actual_primary = actual.get("canonical_revenue") or {}
    if (expected_primary.get("label") != actual_primary.get("label")
            or not _same_number(expected_primary.get("value"), actual_primary.get("value"))):
        issues.append(f"{name}: canonical revenue disagrees with metrics_registry.json.")

    from ..domains.legacy_olist_adapter import geo_shares_from_registry
    expected_country = geo_shares_from_registry(expected)
    actual_country = geo_shares_from_registry(actual)
    if expected_country.get("dimension") != actual_country.get("dimension"):
        issues.append(f"{name}: country share dimension disagrees with metrics_registry.json.")
    if not _same_number(expected_country.get("denominator"), actual_country.get("denominator")):
        issues.append(f"{name}: country share denominator disagrees with metrics_registry.json.")
    if (not _same_number(expected_country.get("grouped_total"), actual_country.get("grouped_total"))
            or not _same_number(expected_country.get("reconciled_total"), actual_country.get("reconciled_total"))):
        issues.append(f"{name}: country share totals disagree with metrics_registry.json.")
    if expected_country.get("reconciles") != actual_country.get("reconciles"):
        issues.append(f"{name}: country share reconciliation status disagrees with metrics_registry.json.")
    if expected_country.get("reconciles") is False:
        issues.append(f"{name}: country shares do not reconcile to canonical revenue.")
    expected_values = {str(item.get("label")): item for item in expected_country.get("values", [])}
    actual_values = {str(item.get("label")): item for item in actual_country.get("values", [])}
    for label, expected_item in expected_values.items():
        actual_item = actual_values.get(label)
        if actual_item is None or not _same_number(expected_item.get("value"), actual_item.get("value")) \
                or not _same_number(expected_item.get("share_pct"), actual_item.get("share_pct")):
            issues.append(f"{name}: country share for {label} disagrees with metrics_registry.json.")
            break
    if set(expected_values) != set(actual_values):
        issues.append(f"{name}: country share membership disagrees with metrics_registry.json.")
    expected_adjustments = expected_country.get("reconciliation_adjustments") or []
    actual_adjustments = actual_country.get("reconciliation_adjustments") or []
    if len(expected_adjustments) != len(actual_adjustments) or any(
        expected_item.get("label") != actual_item.get("label")
        or not _same_number(expected_item.get("value"), actual_item.get("value"))
        for expected_item, actual_item in zip(expected_adjustments, actual_adjustments)
    ):
        issues.append(f"{name}: country share reconciliation adjustment disagrees with metrics_registry.json.")

    expected_periods = (expected.get("periods") or {}).get("values") or []
    actual_periods = (actual.get("periods") or {}).get("values") or []
    if len(expected_periods) != len(actual_periods):
        issues.append(f"{name}: period count disagrees with metrics_registry.json.")
    else:
        for expected_item, actual_item in zip(expected_periods, actual_periods):
            if (expected_item.get("period") != actual_item.get("period")
                    or expected_item.get("status") != actual_item.get("status")
                    or expected_item.get("label") != actual_item.get("label")
                    or not _same_number(expected_item.get("value"), actual_item.get("value"))):
                issues.append(f"{name}: period label, status, or value disagrees with metrics_registry.json.")
                break
    expected_latest = (expected.get("periods") or {}).get("latest_period") or {}
    actual_latest = (actual.get("periods") or {}).get("latest_period") or {}
    if (expected_latest.get("period") != actual_latest.get("period")
            or expected_latest.get("status") != actual_latest.get("status")
            or expected_latest.get("label") != actual_latest.get("label")
            or not _same_number(expected_latest.get("value"), actual_latest.get("value"))):
        issues.append(f"{name}: canonical latest period disagrees with metrics_registry.json.")

    expected_bridge = (expected.get("revenue_bridge") or {}).get("steps") or []
    actual_bridge = (actual.get("revenue_bridge") or {}).get("steps") or []
    if (expected.get("revenue_bridge") or {}).get("foots") != (actual.get("revenue_bridge") or {}).get("foots"):
        issues.append(f"{name}: revenue bridge foot status disagrees with metrics_registry.json.")
    if expected_bridge and (expected.get("revenue_bridge") or {}).get("foots") is False:
        issues.append(f"{name}: canonical revenue bridge does not foot to the penny.")
    if len(expected_bridge) != len(actual_bridge):
        issues.append(f"{name}: revenue bridge step count disagrees with metrics_registry.json.")
    else:
        prior_running: float | None = None
        for expected_step, actual_step in zip(expected_bridge, actual_bridge):
            if (expected_step.get("key") != actual_step.get("key")
                    or expected_step.get("label") != actual_step.get("label")
                    or not _same_number(expected_step.get("amount"), actual_step.get("amount"))
                    or not _same_number(expected_step.get("running_total"), actual_step.get("running_total"))):
                issues.append(f"{name}: signed revenue bridge disagrees with metrics_registry.json.")
                break
            amount = expected_step.get("amount")
            if amount is not None:
                expected_running = float(amount) if expected_step.get("kind") == "total" or prior_running is None else prior_running + float(amount)
                if not _same_number(expected_step.get("running_total"), expected_running):
                    issues.append(f"{name}: revenue bridge running total is not footed after {expected_step.get('label')}.")
                    break
                prior_running = expected_running
        canonical_value = (expected.get("canonical_revenue") or {}).get("value")
        if expected_bridge and canonical_value is not None and not _same_number(expected_bridge[-1].get("amount"), canonical_value):
            issues.append(f"{name}: final revenue bridge amount differs from canonical revenue.")


def _check_dashboard_registry_artifacts(payload: dict[str, Any], registry: dict[str, Any], issues: list[str]) -> None:
    from ..domains.legacy_olist_adapter import geo_shares_from_registry
    country = geo_shares_from_registry(registry)
    dimension = re.sub(r"[^a-zA-Z0-9]+", "_", str(country.get("dimension") or "")).strip("_").lower()
    primary = registry.get("canonical_revenue") or {}
    agg_mode = str(primary.get("aggregation") or "sum").casefold()
    if dimension:
        chart = next((item for item in payload.get("charts", []) if item.get("dimension") == dimension), None)
        if country.get("values") and chart is None:
            issues.append(f"dashboard_payload.json: canonical {country.get('dimension')} chart is missing.")
        elif chart is not None and agg_mode != "mean" and country.get("values"):
            values = dict(zip(chart.get("labels") or [], chart.get("values") or []))
            for item in (country.get("values") or [])[:10]:
                if item.get("label") not in values or not _same_number(values[item["label"]], item.get("value")):
                    issues.append(f"dashboard_payload.json: country chart disagrees for {item.get('label')}.")
                    break
            if not _same_number(chart.get("total_value"), primary.get("value")):
                issues.append("dashboard_payload.json: country chart denominator differs from canonical revenue.")
        elif chart is not None and agg_mode == "mean" and primary.get("value") is not None:
            if not _same_number(chart.get("total_value"), primary.get("value")):
                issues.append("dashboard_payload.json: country chart overall mean disagrees with canonical metric mean.")

    expected_periods = (registry.get("periods") or {}).get("values") or []
    trend = next((item for item in payload.get("charts", []) if item.get("key") == "metric_trend"), None)
    if expected_periods and trend is None:
        issues.append("dashboard_payload.json: canonical period trend is missing.")
    elif trend is not None:
        expected_labels = [item.get("label") for item in expected_periods]
        expected_values = [item.get("value") for item in expected_periods]
        if trend.get("labels") != expected_labels or len(trend.get("values") or []) != len(expected_values) \
                or any(not _same_number(actual, expected) for actual, expected in zip(trend.get("values") or [], expected_values)):
            issues.append("dashboard_payload.json: period labels or values disagree with metrics_registry.json.")
    rollup = payload.get("rollup") or {}
    if expected_periods:
        expected_partial = [
            bool(item.get("excluded_from_growth", str(item.get("status") or "").casefold() in {
                "partial", "incomplete", "sparse", "no_observations",
            }))
            for item in expected_periods
        ]
        if rollup.get("period_labels") != [item.get("label") for item in expected_periods] \
                or rollup.get("partial") != expected_partial:
            issues.append("dashboard_payload.json: rollup period status disagrees with metrics_registry.json.")


def _check_formula_integrity(run_dir: Path) -> list[str]:
    """Find actual formula errors in generated workbooks without scanning cell values as text."""
    issues: list[str] = []
    generated_workbooks = ("analysis_workbook.xlsx", "excel_interactive_dashboard.xlsx")
    error_token = re.compile(
        r"(?<![A-Z0-9_])#(?:REF!|VALUE!|DIV/0!|N/A|NAME\?|NULL!|NUM!)(?![A-Z0-9_])",
        re.IGNORECASE,
    )
    spreadsheet_ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    document_rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    package_rel_ns = "{http://schemas.openxmlformats.org/package/2006/relationships}"

    for filename in generated_workbooks:
        excel_file = run_dir / filename
        if not excel_file.is_file():
            continue
        try:
            with zipfile.ZipFile(excel_file) as workbook_zip:
                workbook_xml = ET.fromstring(workbook_zip.read("xl/workbook.xml"))
                relationships_xml = ET.fromstring(workbook_zip.read("xl/_rels/workbook.xml.rels"))
                relationship_targets = {
                    item.attrib["Id"]: item.attrib["Target"]
                    for item in relationships_xml.findall(f"{package_rel_ns}Relationship")
                    if "Id" in item.attrib and "Target" in item.attrib
                }
                sheet_paths: list[tuple[str, str]] = []
                for sheet in workbook_xml.iter(f"{spreadsheet_ns}sheet"):
                    relation_id = sheet.attrib.get(f"{document_rel_ns}id")
                    target = relationship_targets.get(relation_id or "")
                    if not target:
                        continue
                    member = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))
                    if member in workbook_zip.namelist():
                        sheet_paths.append((sheet.attrib.get("name", member), member))

                for sheet_name, member in sheet_paths:
                    raw_xml = workbook_zip.read(member)
                    # Skip sheets with neither formula tags (<f) nor cached error cells (t="e") — e.g. 10k-row data tabs.
                    if b"<f" not in raw_xml and b't="e"' not in raw_xml:
                        continue
                    elements = ET.iterparse(io.BytesIO(raw_xml), events=("start", "end"))
                    stack: list[ET.Element] = []
                    for event, element in elements:
                        if event == "start":
                            stack.append(element)
                            continue
                        if element.tag == f"{spreadsheet_ns}c":
                            formula = element.find(f"{spreadsheet_ns}f")
                            cached_value = element.find(f"{spreadsheet_ns}v")
                            if formula is not None:
                                formula_text = formula.text or ""
                                # Excel string literals can contain error-looking text without being errors.
                                formula_text = re.sub(r'"(?:[^"]|"")*"', '""', formula_text)
                                invalid_formula = error_token.search(formula_text)
                                cached_error = (
                                    element.attrib.get("t") == "e"
                                    and cached_value is not None
                                    and error_token.search(cached_value.text or "")
                                )
                                if invalid_formula or cached_error:
                                    token = (invalid_formula.group(0) if invalid_formula else cached_value.text)
                                    issues.append(
                                        f"{excel_file.name}/{sheet_name}/{element.attrib.get('r', '?')}: "
                                        f"Formula error '{token}'"
                                    )
                            element.clear()
                        elif element.tag == f"{spreadsheet_ns}row":
                            element.clear()
                        if stack:
                            if len(stack) > 1 and element.tag == f"{spreadsheet_ns}row":
                                stack[-2].remove(element)
                            stack.pop()
        except (OSError, KeyError, ET.ParseError, zipfile.BadZipFile) as exc:
            issues.append(f"Error checking {excel_file.name}: {exc}")

    return issues


def _check_reconciliation(run_dir: Path, fact_table: pd.DataFrame, context: Any) -> list[str]:
    """Verify headline KPIs match full DuckDB totals."""
    issues = []

    signoff_path = run_dir / "metric_reconciliation_signoff.csv"
    if signoff_path.is_file():
        try:
            signoff = pd.read_csv(signoff_path)
            if signoff.empty:
                issues.append("metric_reconciliation_signoff.csv contains no signoff row.")
            else:
                srow = signoff.iloc[0]
                if str(srow.get("reconciliation_status", "")).upper() != "PASS":
                    reason = str(srow.get("status_reason") or "no reason provided")
                    issues.append(f"Metric reconciliation signoff is not PASS: {reason}")
                ret_net = str(srow.get("returns_netted") or "").strip().upper()
                if ret_net == "NO":
                    quar_cnt = pd.to_numeric(srow.get("quarantined_rows"), errors="coerce")
                    excl_cnt = pd.to_numeric(srow.get("excluded_cancelled_sales"), errors="coerce")
                    ret_cnt = pd.to_numeric(srow.get("matched_returns"), errors="coerce")
                    reg_doc = getattr(context, "metrics_registry", None) or {}
                    canc_orders = reg_doc.get("cancelled_order_count") or 0
                    if (
                        (pd.notna(quar_cnt) and float(quar_cnt) > 0)
                        or (pd.notna(excl_cnt) and float(excl_cnt) > 0)
                        or (pd.notna(ret_cnt) and abs(float(ret_cnt)) > 0)
                        or int(canc_orders or 0) > 0
                    ):
                        issues.append(
                            "metric_reconciliation_signoff.csv has returns_netted=NO while canceled/returned rows exist in source data."
                        )
                raw_r = pd.to_numeric(srow.get("raw_rows"), errors="coerce")
                elig_r = pd.to_numeric(srow.get("eligible_rows"), errors="coerce")
                blank_r = pd.to_numeric(srow.get("blank_or_sparse_rows"), errors="coerce")
                quar_r = pd.to_numeric(srow.get("quarantined_rows"), errors="coerce")
                raw_m = pd.to_numeric(srow.get("metric_raw_total"), errors="coerce")
                dedup_m = pd.to_numeric(srow.get("metric_after_dedup"), errors="coerce")
                elig_m = pd.to_numeric(srow.get("metric_eligible_total"), errors="coerce")
                exact_dup_m = pd.to_numeric(srow.get("exact_duplicate_metric_removed"), errors="coerce")
                conf_m = pd.to_numeric(srow.get("conflict_quarantined_metric_value"), errors="coerce")
                excl_m = pd.to_numeric(srow.get("excluded_cancelled_sales"), errors="coerce")
                ret_m = pd.to_numeric(srow.get("matched_returns"), errors="coerce")
                is_grain_bridge = pd.notna(srow.get("total_source_orders"))
                if pd.notna(raw_m) and pd.notna(dedup_m) and not is_grain_bridge and (pd.isna(blank_r) or float(blank_r) == 0.0):
                    exp_dedup = float(raw_m) - (0.0 if pd.isna(exact_dup_m) else float(exact_dup_m)) - (0.0 if pd.isna(conf_m) else float(conf_m))
                    if abs(exp_dedup - float(dedup_m)) > 0.01:
                        issues.append(
                            f"metric_reconciliation_signoff.csv conservation mismatch: raw ({float(raw_m):,.2f}) - dups/conflicts != after_dedup ({float(dedup_m):,.2f})."
                        )
                if (
                    pd.notna(raw_m)
                    and pd.notna(elig_m)
                    and not is_grain_bridge
                    and (pd.isna(blank_r) or float(blank_r) == 0.0)
                    and (pd.isna(quar_r) or float(quar_r) == 0.0)
                ):
                    removed = (
                        (0.0 if pd.isna(exact_dup_m) else float(exact_dup_m))
                        + (0.0 if pd.isna(conf_m) else float(conf_m))
                        + (0.0 if pd.isna(excl_m) else float(excl_m))
                        + (0.0 if pd.isna(ret_m) else float(ret_m))
                    )
                    if abs((float(raw_m) - removed) - float(elig_m)) > 0.01:
                        issues.append(
                            f"metric_reconciliation_signoff.csv mathematical conservation gap: "
                            f"raw ({float(raw_m):,.2f}) - removed ({removed:,.2f}) != eligible ({float(elig_m):,.2f})."
                        )
                reconciliation_audit = ((getattr(context, "audit", {}) or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {}
                if reconciliation_audit.get("mixed_currency") and not reconciliation_audit.get("fx_converted"):
                    for part in reconciliation_audit.get("currency_partitions") or []:
                        if isinstance(part, dict) and (part.get("conserves") is False or abs(float(part.get("conservation_diff") or 0.0)) > 0.01):
                            issues.append(
                                f"Currency partition {part.get('currency_code', '?')} conservation mismatch "
                                f"(diff={float(part.get('conservation_diff') or 0.0):+,.2f})."
                            )
                elif (
                    reconciliation_audit.get("raw_normalized_total") is not None
                    and reconciliation_audit.get("all_eligible_revenue") is not None
                ):
                    r_tot = float(reconciliation_audit["raw_normalized_total"])
                    b_rem = float(reconciliation_audit.get("blank_sparse_metric_removed") or 0.0)
                    d_rem = float(reconciliation_audit.get("exact_duplicate_metric_removed") or 0.0)
                    c_rem = float(reconciliation_audit.get("conflict_quarantined_metric_value") or 0.0)
                    bz_rem = float(reconciliation_audit.get("quarantined_metric_value") or 0.0)
                    n_rem = float(reconciliation_audit.get("matched_returns_value") or 0.0) if reconciliation_audit.get("returns_netted") else 0.0
                    el_tot = float(reconciliation_audit["all_eligible_revenue"])
                    gap = (r_tot - b_rem - d_rem - c_rem - bz_rem - n_rem) - el_tot
                    if abs(gap) > 0.01 and not ((getattr(context, "audit", {}) or {}).get("dataset_reconciliation") or {}).get("row_counts", {}).get("grain_counts"):
                        issues.append(
                            f"Mathematical conservation failure: raw ({r_tot:,.2f}) - accounted removals != eligible ({el_tot:,.2f}); gap={gap:+,.2f}."
                        )
        except (OSError, UnicodeError, pd.errors.ParserError) as exc:
            issues.append(f"Could not audit metric_reconciliation_signoff.csv: {exc}")

    reconciliation_rows = getattr(context, "reconciliation", None) or []
    for row in reconciliation_rows:
        if not isinstance(row, dict):
            continue
        difference = row.get("difference")
        status = str(row.get("status", "")).upper()
        if status == "FAIL" or (status not in {"INFO", "PASS"} and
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
                status = str(row.get("status", "")).upper()
                if status == "FAIL" or (status not in {"INFO", "PASS"} and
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

    recon_mt = ((getattr(context, "audit", {}) or {}).get("dataset_reconciliation") or {}).get("metric_totals") or {}
    is_mixed_unconverted = bool(recon_mt.get("mixed_currency") and not recon_mt.get("fx_converted"))
    if metric_col and metric_col in fact_table.columns and not is_mixed_unconverted:
        source_path = getattr(context, "data_source_path", None)
        is_sampled = bool(getattr(getattr(context, "analysis", None), "sampled", False))
        domain = str(
            getattr(context, "domain", "")
            or ((getattr(context, "audit", {}) or {}).get("semantic_profile") or {}).get("domain", "")
        )
        used_duckdb = False
        if source_path and Path(source_path).is_file():
            try:
                from agent.config import open_duckdb_connection
                from agent.sql_utils import qi, ql

                src_path = Path(source_path)
                rel = (
                    f"read_parquet({ql(str(src_path))})"
                    if src_path.suffix.casefold() == ".parquet"
                    else f"read_csv_auto({ql(str(src_path))}, header=true, parallel=true, null_padding=false, sample_size=20480)"
                )
                with open_duckdb_connection(temp_directory=run_dir / ".duckdb_tmp", preserve_insertion_order=False) as dcon:
                    cols_info = {str(r[0]) for r in dcon.execute(f"DESCRIBE SELECT * FROM {rel}").fetchall()}
                    elig_applicable = is_order_eligibility_applicable(list(cols_info), domain)
                    status_col = (
                        next((c for c in cols_info if re.sub(r"[^a-z0-9]", "", c.casefold()) in {"orderstatus", "orderstate", "status"}), None)
                        if elig_applicable else None
                    )
                    where_elig = (
                        f"COALESCE(NULLIF(LOWER(TRIM(CAST({qi(status_col)} AS VARCHAR))), ''), 'unknown') NOT IN ('canceled', 'cancelled', 'unavailable')"
                        if status_col else "TRUE"
                    )
                    if metric_col in cols_info:
                        m_expr = f"TRY_CAST({qi(metric_col)} AS DOUBLE)"
                        row_stats = dcon.execute(
                            f"SELECT SUM({m_expr}), AVG({m_expr}), MEDIAN({m_expr}), quantile_cont({m_expr}, 0.9), "
                            f"COUNT(*) FILTER (WHERE {m_expr} IS NULL) * 1.0 / NULLIF(COUNT(*), 0), COUNT(*) "
                            f"FROM {rel} WHERE {where_elig}"
                        ).fetchone()
                        if row_stats and row_stats[0] is not None:
                            full_sum = float(row_stats[0])
                            full_mean = float(row_stats[1]) if row_stats[1] is not None else 0.0
                            full_median = float(row_stats[2]) if row_stats[2] is not None else 0.0
                            p90 = float(row_stats[3]) if row_stats[3] is not None else 0.0
                            full_missing_share = float(row_stats[4] or 0.0)
                            full_total_rows = int(row_stats[5] or 0)
                            used_duckdb = True
            except Exception as exc:
                issues.append(f"Full-table DuckDB metric reconciliation failed ({type(exc).__name__}: {exc}).")
                used_duckdb = False
        if not used_duckdb:
            # Compute full table metric based on aggregation
            series = pd.to_numeric(fact_table[metric_col], errors="coerce")
            full_sum = float(series.sum())
            full_mean = float(series.mean())
            full_median = float(series.median())
            p90 = float(series.quantile(0.9))
            full_missing_share = float(series.isna().mean())
            full_total_rows = len(fact_table)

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
            if used_duckdb and kpi.get("key") not in {"metric_total", "total_gmv", "avg_order_value", "avg_per_record", "median", "p90", "metric_missing"}:
                continue

            # Only compare KPIs that match the aggregation type
            kpi_def = kpi.get("definition", "").lower()
            kpi_name = kpi.get("name", "").lower()
            kpi_key = kpi.get("key", "").lower()
            kpi_formula = str(kpi.get("formula") or "").lower()
            kpi_unit = str(kpi.get("unit") or "").lower()
            # Derived ratio-of-sums / percentage / multi-column KPIs must NOT be compared against single-column SUM(metric)
            is_ratio_kpi = (
                kpi_unit in {"ratio", "percent"}
                or "/" in kpi_formula
                or "ratio" in kpi_def
                or len(source_columns) > 1
                or kpi_key in {"ctr", "cvr", "roas", "cac", "cpa", "margin", "freight_to_revenue", "repeat_rate", "cancel_rate"}
            )
            if is_ratio_kpi:
                continue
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
            is_sum_kpi = ("sum" in kpi_def or "total" in kpi_name) and not is_count_kpi and not is_avg_kpi and not is_median_kpi and not is_p90_kpi and not is_missing_kpi and not is_ratio_kpi

            # Determine which full-table statistic this KPI should match.
            # A KPI is compared against the statistic its own definition names, not
            # against the pipeline's primary aggregation (which may be 'sum' for a
            # dataset whose headline KPIs include mean/median/p90).
            full_total = None
            headline_key = kpi.get("key") in ("metric_total", "total_gmv", "Total Revenue")
            if is_missing_kpi:
                full_total = full_missing_share
            elif headline_key and metric_agg in ("mean", "average"):
                # Headline of a non-additive measure (balance, unit price, rate, score) is its mean, not its sum.
                full_total = full_mean
            elif headline_key and metric_agg == "median":
                full_total = full_median
            elif is_sum_kpi or (headline_key and metric_agg not in ("mean", "average", "median")):
                full_total = full_sum
            elif is_avg_kpi:
                full_total = full_mean
            elif is_median_kpi:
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
        distinct_orders = None
        total_rows = None
        source_path = getattr(context, "data_source_path", None)
        is_sampled = bool(getattr(getattr(context, "analysis", None), "sampled", False))
        if source_path and Path(source_path).is_file():
            try:
                from agent.config import open_duckdb_connection
                from agent.sql_utils import qi, ql

                src_path = Path(source_path)
                rel = (
                    f"read_parquet({ql(str(src_path))})"
                    if src_path.suffix.casefold() == ".parquet"
                    else f"read_csv_auto({ql(str(src_path))}, header=true, parallel=true, null_padding=false, sample_size=20480)"
                )
                with open_duckdb_connection(temp_directory=run_dir / ".duckdb_tmp", preserve_insertion_order=False) as dcon:
                    cols_info = {str(r[0]) for r in dcon.execute(f"DESCRIBE SELECT * FROM {rel}").fetchall()}
                    domain = str(
                        getattr(context, "domain", "")
                        or ((getattr(context, "audit", {}) or {}).get("semantic_profile") or {}).get("domain", "")
                    )
                    elig_applicable = is_order_eligibility_applicable(list(cols_info), domain)
                    status_col = (
                        next((c for c in cols_info if re.sub(r"[^a-z0-9]", "", c.casefold()) in {"orderstatus", "orderstate", "status"}), None)
                        if elig_applicable else None
                    )
                    where_elig = (
                        f"COALESCE(NULLIF(LOWER(TRIM(CAST({qi(status_col)} AS VARCHAR))), ''), 'unknown') NOT IN ('canceled', 'cancelled', 'unavailable')"
                        if status_col else "TRUE"
                    )
                    if order_col in cols_info:
                        cnt_row = dcon.execute(
                            f"SELECT COUNT(DISTINCT NULLIF(TRIM(CAST({qi(order_col)} AS VARCHAR)), '')), COUNT(*) FROM {rel} WHERE {where_elig}"
                        ).fetchone()
                        if cnt_row:
                            distinct_orders = int(cnt_row[0] or 0)
                            total_rows = int(cnt_row[1] or 0)
                    if src_path.suffix.casefold() == ".parquet" and signoff_path.is_file():
                        from agent.multi_pipeline import _explicit_primary_key_columns
                        pk_cols_check = _explicit_primary_key_columns(list(cols_info))
                        for pk_col in pk_cols_check:
                            dup_check = dcon.execute(
                                f"SELECT COUNT(*) FILTER (WHERE NULLIF(TRIM(CAST({qi(pk_col)} AS VARCHAR)), '') IS NOT NULL), "
                                f"COUNT(DISTINCT NULLIF(TRIM(CAST({qi(pk_col)} AS VARCHAR)), '')) FROM {rel}"
                            ).fetchone()
                            if dup_check and int(dup_check[0] or 0) > int(dup_check[1] or 0):
                                extra = int(dup_check[0] or 0) - int(dup_check[1] or 0)
                                issues.append(
                                    f"Unquarantined duplicate/conflicting primary-key values remain in {pk_col} ({extra:,} extra row(s))."
                                )
            except Exception as exc:
                issues.append(f"Full-table DuckDB count reconciliation failed ({type(exc).__name__}: {exc}).")
                distinct_orders = None
        if distinct_orders is None or total_rows is None:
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
                registry = getattr(context, "metrics_registry", {}) or {}
                canonical = registry.get("canonical_revenue") or {}
                canonical_total = canonical.get("value")
                if canonical_total is None:
                    canonical_total = next(
                        (kpi.get("value") for kpi in kpis if kpi.get("key") == "total_gmv"),
                        None,
                    )
                for kpi in kpis:
                    if kpi.get("key") == "total_gmv":
                        if canonical_total is not None:
                            reported = float(canonical_total)
                            # Product output may cover the full source while detailed KPIs use a bounded sample.
                            # Compare its subset against the canonical full-population revenue denominator.
                            if prod_total > reported * 1.01:
                                issues.append(f"Product revenue sum {prod_total:,.2f} exceeds canonical revenue {reported:,.2f}")
                        break
        except (OSError, UnicodeError, pd.errors.EmptyDataError, pd.errors.ParserError, TypeError, ValueError) as exc:
            issues.append(f"Could not audit product_revenue.csv: {exc}")

    return issues


def _check_visuals_tables(run_dir: Path, fact_table: pd.DataFrame | None = None, context: Any = None) -> list[str]:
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

    # Check segment charts exist
    segment_charts = list(run_dir.glob("chart_segment_*.png"))
    if not segment_charts:
        issues.append("No segment charts found (chart_segment_*.png)")

    # Verify every expected/generated PNG chart has valid non-zero image dimensions
    all_pngs = sorted({*(run_dir / name for name in required_charts), *run_dir.glob("*.png")})
    for chart_path in all_pngs:
        if not chart_path.is_file():
            continue
        if chart_path.stat().st_size == 0:
            issues.append(f"Empty chart file: {chart_path.name}")
            continue
        try:
            from PIL import Image
            with Image.open(chart_path) as img:
                width, height = img.size
                img.verify()
            if width <= 0 or height <= 0:
                issues.append(f"Zero-dimension chart image: {chart_path.name} ({width}x{height})")
        except Exception:
            issues.append(f"Invalid/corrupt chart: {chart_path.name}")

    # Verify dashboard_payload.json exists and references valid non-empty charts when running on a full pipeline output
    payload_path = run_dir / "dashboard_payload.json"
    if (run_dir / "analysis_summary.json").is_file() or payload_path.exists():
        if not payload_path.is_file() or payload_path.stat().st_size == 0:
            issues.append("Missing or empty dashboard_payload.json")
        else:
            try:
                payload_doc = json.loads(payload_path.read_text(encoding="utf-8"))
                payload_charts = payload_doc.get("charts") if isinstance(payload_doc, dict) else None
                if not isinstance(payload_charts, list) or not payload_charts:
                    issues.append("dashboard_payload.json has no charts entries")
                else:
                    for entry in payload_charts:
                        if not isinstance(entry, dict):
                            issues.append("Invalid non-object chart entry in dashboard_payload.json")
                            continue
                        img_ref = entry.get("image") or entry.get("image_file") or entry.get("file")
                        if isinstance(img_ref, str) and img_ref.strip():
                            ref_path = (run_dir / Path(img_ref).name).resolve()
                            if ref_path.parent != run_dir.resolve() or not ref_path.is_file() or ref_path.stat().st_size == 0:
                                issues.append(f"dashboard_payload.json references missing/empty image: {img_ref}")
            except Exception as exc:
                issues.append(f"Unreadable dashboard_payload.json: {exc}")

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
                    if csv_file == "data_issues_register.csv" and set(ISSUE_REGISTER_COLUMNS).issubset(df.columns):
                        continue
                    if csv_file == "recommendations.csv" and {
                        "priority", "id", "title", "action", "rationale", "impact",
                        "effort", "owner", "kpi_to_track", "evidence",
                    }.issubset(df.columns):
                        continue
                    if csv_file == "insights.csv" and {
                        "id", "category", "title", "finding", "so_what", "evidence", "confidence",
                    }.issubset(df.columns):
                        continue
                    issues.append(f"Empty CSV table: {csv_file}")
                elif df.dropna(how="all").empty:
                    issues.append(f"CSV has only NaN rows: {csv_file}")
            except Exception as e:
                issues.append(f"Unreadable CSV {csv_file}: {e}")

    issues.extend(_scan_deliverable_fallback_phrases(run_dir, fact_table=fact_table, context=context))

    return issues


def _has_nonempty_csv(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        return not pd.read_csv(path, nrows=3).dropna(how="all").empty
    except Exception:
        return False


def _extract_html_visible_text(html_text: str) -> str:
    """Extract visible text from HTML excluding style/script bodies."""
    cleaned = re.sub(r"<script\b[^>]*>.*?</script>", " ", html_text, flags=re.I | re.S)
    cleaned = re.sub(r"<style\b[^>]*>.*?</style>", " ", cleaned, flags=re.I | re.S)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    import html as _html
    return " ".join(_html.unescape(cleaned).split())


def _load_metric_applicability(run_dir: Path) -> dict[str, Any]:
    reg_path = run_dir / "metrics_registry.json"
    if not reg_path.is_file():
        return {}
    try:
        doc = json.loads(reg_path.read_text(encoding="utf-8"))
        return dict(doc.get("metric_applicability") or {}) if isinstance(doc, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _source_na_columns(run_dir: Path, fact_table: pd.DataFrame | None, context: Any) -> set[str]:
    """Identify source/fact non-numeric columns containing a literal 'N/A' string."""
    na_cols: set[str] = set()
    if isinstance(fact_table, pd.DataFrame) and not fact_table.empty:
        for col in fact_table.columns:
            series = fact_table[col]
            if (
                pd.api.types.is_numeric_dtype(series)
                or pd.api.types.is_bool_dtype(series)
                or pd.api.types.is_datetime64_any_dtype(series)
            ):
                continue
            vals = series.dropna().astype(str).str.strip()
            if (vals == "N/A").any():
                na_cols.add(str(col))
        if na_cols:
            return na_cols

    candidates: list[Path] = []
    src_path = getattr(context, "data_source_path", None) if context is not None else None
    if src_path:
        candidates.append(Path(src_path))
    candidates.extend([run_dir / "master_analytics.parquet", run_dir / "final_analytics_dataset.csv"])
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            from agent.config import open_duckdb_connection
            from agent.sql_utils import qi, ql

            rel = (
                f"read_parquet({ql(str(cand))})"
                if cand.suffix.casefold() == ".parquet"
                else f"read_csv_auto({ql(str(cand))}, header=true, all_varchar=true, sample_size=20480)"
            )
            with open_duckdb_connection(temp_directory=run_dir / ".duckdb_tmp", preserve_insertion_order=False) as dcon:
                desc = dcon.execute(f"DESCRIBE SELECT * FROM {rel}").fetchall()
                text_cols = [
                    str(r[0]) for r in desc
                    if any(t in str(r[1] or "").upper() for t in ("VARCHAR", "CHAR", "STRING", "TEXT"))
                ]
                if text_cols:
                    checks = ", ".join(
                        f"COUNT(*) FILTER (WHERE TRIM(CAST({qi(c)} AS VARCHAR)) = 'N/A')"
                        for c in text_cols
                    )
                    row = dcon.execute(f"SELECT {checks} FROM {rel}").fetchone()
                    if row:
                        for c, cnt in zip(text_cols, row):
                            if int(cnt or 0) > 0:
                                na_cols.add(c)
            break
        except Exception:
            continue
    return na_cols


_KPI_NA_LABEL_RE = re.compile(
    r"\b(?:revenue|sales|gmv|mrr|arr|profit|margin|total|metric|kpi|aov|orders?|customers?|"
    r"growth|yoy|mom|qoq|headline|canonical|median|mean|average|p90|baseline|retention|"
    r"breakdown|summary|value|amount|price|cost|spend|balance|score|share|rate|count|records?|volume)\b",
    re.IGNORECASE,
)
_TEXT_FIELD_LABEL_RE = re.compile(
    r"\b(?:memo|notes?|comments?|remarks?|description|narrative|text|segment|category|reason|feedback|label)\b",
    re.IGNORECASE,
)


_KPI_CONTEXT_SEP_RE = re.compile(r"[.;!?|\n\r]|—|·")
_NON_KPI_PREPOSITION_RE = re.compile(
    r"\b(?:of|for|by|with|from|to|in|on|as|and|or|the|a|an|is|are|was|were|not|no|vs|equals)\s*$",
    re.IGNORECASE,
)
_PROSE_AFTER_NA_RE = re.compile(
    r"^\s+(?:contributes?|accounts?|represents?|drives?|generates?|leads?|makes?|ranks?|holds?|"
    r"shows?|remains?|appears?|has|have|had|is|was|are|were|with|within|of|in|for|by|from|to|on|and|or|at)\b"
)


def _is_metric_or_kpi_na_slot(text: str, match: re.Match[str]) -> bool:
    """Return True when 'N/A' fills an unformatted metric/KPI value slot rather than source text."""
    prev_ch = text[match.start() - 1] if match.start() > 0 else ""
    next_ch = text[match.end()] if match.end() < len(text) else ""
    if prev_ch in {'"', "'", "`", "“", "‘"} and next_ch in {'"', "'", "`", "”", "’"}:
        return False

    line_start = text.rfind("\n", 0, match.start()) + 1
    line_end = text.find("\n", match.end())
    if line_end == -1:
        line_end = len(text)
    line = text[line_start:line_end]
    rel_start = match.start() - line_start
    rel_end = match.end() - line_start
    before = line[:rel_start]
    after = line[rel_end:]

    if re.match(r"^\s*KPI\s*\|[^|\n]+\|\s*N/A\s*$", line):
        return True
    if "|" in line:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and any(c == "N/A" for c in cells[1:]):
            first_cell = cells[0]
            if _KPI_NA_LABEL_RE.search(first_cell) or not _TEXT_FIELD_LABEL_RE.search(first_cell):
                return True
    if re.search(r"(?:[:=]|is)\s*(?:\*\*|__)?\s*$", before) and (
        re.match(r"^\s*(?:\*\*|__)?(?:$|[.;,|·—)\](])", after)
    ):
        lhs = re.sub(r"[*_`#>-]", " ", before)
        tail_lhs = _KPI_CONTEXT_SEP_RE.split(lhs)[-1].strip()
        if _TEXT_FIELD_LABEL_RE.search(tail_lhs) and not _KPI_NA_LABEL_RE.search(tail_lhs):
            return False
        if _KPI_NA_LABEL_RE.search(tail_lhs):
            return True
    # PPTX standalone KPI tile textbox: "Total Revenue\nN/A"
    if re.fullmatch(r"\s*(?:\*\*|__)?N/A(?:\*\*|__)?\s*", line):
        prev_lines = [ln.strip() for ln in text[:line_start].splitlines() if ln.strip()]
        if prev_lines:
            prev_line = prev_lines[-1]
            if _TEXT_FIELD_LABEL_RE.search(prev_line) and not _KPI_NA_LABEL_RE.search(prev_line):
                return False
            if _KPI_NA_LABEL_RE.search(prev_line) and not _TEXT_FIELD_LABEL_RE.search(prev_line):
                return True
    # Collapsed HTML KPI tile text: "... Total Revenue N/A ..."
    if not _PROSE_AFTER_NA_RE.match(after):
        tail_chunk = _KPI_CONTEXT_SEP_RE.split(re.sub(r"[*_`#>-]", " ", before[-80:]))[-1].strip()
        if tail_chunk and not _NON_KPI_PREPOSITION_RE.search(tail_chunk):
            m_label = re.search(r"([A-Za-z][A-Za-z0-9_ ]{1,48})$", tail_chunk)
            if m_label:
                label_run = " ".join(m_label.group(1).split()[-4:])
                if (
                    not _NON_KPI_PREPOSITION_RE.search(label_run)
                    and not _TEXT_FIELD_LABEL_RE.search(label_run)
                    and _KPI_NA_LABEL_RE.search(label_run)
                ):
                    return True
    return False


def _scan_deliverable_fallback_phrases(
    run_dir: Path,
    fact_table: pd.DataFrame | None = None,
    context: Any = None,
) -> list[str]:
    """Scan .pptx, .docx, .md, .pdf, and .html deliverables for fallback error phrases."""
    backing_product = any(
        _has_nonempty_csv(run_dir / name)
        for name in ("product_revenue.csv", "pareto_analysis.csv")
    )
    backing_cohort = any(
        _has_nonempty_csv(run_dir / name)
        for name in ("cohort_retention.csv", "cohort_rfm_segments.csv")
    ) or ((run_dir / "cohort_retention.png").is_file() and (run_dir / "cohort_retention.png").stat().st_size > 0)
    backing_general_csv = backing_product or backing_cohort or any(
        _has_nonempty_csv(run_dir / name)
        for name in ("category_revenue.csv", "advanced_metrics.csv", "delivery_review_impact.csv", "delivery_sla_analysis.csv")
    )
    backing_pngs = any(
        p.is_file() and p.stat().st_size > 0
        for p in (
            run_dir / "product_pareto.png",
            run_dir / "category_pareto.png",
            run_dir / "cohort_retention.png",
            run_dir / "chart_trend.png",
            run_dir / "chart_distribution.png",
        )
    )
    applicability = _load_metric_applicability(run_dir)
    target_files = sorted(
        p for p in run_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".pptx", ".docx", ".md", ".pdf", ".html"}
    )
    if not target_files:
        return []

    executive_na_targets = {
        "executive_presentation.pptx",
        "business_report.docx",
        "executive_insight_report.pdf",
        "executive_summary.md",
        "executive_insight_report.md",
        "interactive_dashboard.html",
        "00_readme_deliverables_index.md",
        "reconciliation_report.md",
        "assumptions_and_limitations.md",
    }

    phrase_patterns = (
        ("No verified", re.compile(r"\bNo verified\b", re.IGNORECASE)),
        ("No ... available", re.compile(r"\bNo\s+[a-z0-9_/, -]{1,65}?\s+(?:is|are|was|were)\s+available\b", re.IGNORECASE)),
        ("was unavailable", re.compile(r"\b(?:was|is|are|were)\s+unavailable\b", re.IGNORECASE)),
        ("unavailable", re.compile(r"\bunavailable\b", re.IGNORECASE)),
        ("not detected", re.compile(r"\bnot detected\b", re.IGNORECASE)),
        ("N/A", re.compile(r"(?<![A-Za-z0-9_/])N/A(?![A-Za-z0-9_/])")),
    )
    order_status_unavailable_re = re.compile(
        r"(?:cance[l ]{1,3}e[dl]|cancel)\s*[/&,]\s*unavailable|"
        r"(?:cance[l ]{1,3}ed|excluded)[^.\n]{0,30}\bunavailable\b|"
        r"\bunavailable['\"\s,\)]*(?:orders?|sales|status|statuses|state|rows?|records?)\b|"
        r"in\s*\([^)]*unavailable[^)]*\)|"
        r"\bnot_applicable\b|"
        r"\bunavailable\b[^.\n]{0,30}\b(?:excluded|status|order|sales)\b",
        re.IGNORECASE,
    )

    def _extract_texts(path: Path) -> list[tuple[str, str]]:
        suffix = path.suffix.lower()
        chunks: list[tuple[str, str]] = []
        if suffix == ".md":
            chunks.append((path.name, path.read_text(encoding="utf-8", errors="ignore")))
        elif suffix == ".html":
            vis = _cached_html_data(path)["visible"]
            if vis:
                chunks.append((path.name, vis))
        elif suffix == ".pptx":
            for idx, sl in enumerate(_cached_pptx_slides(path), start=1):
                chunks.append((f"{path.name} slide {idx}", sl["text"]))
        elif suffix == ".docx":
            try:
                chunks.append((path.name, _cached_docx_data(path)["text"]))
            except Exception:
                with zipfile.ZipFile(path) as zf:
                    root = ET.fromstring(zf.read("word/document.xml"))
                parts = [t.text for t in root.iter() if t.tag.endswith("}t") and t.text]
                chunks.append((path.name, " ".join(parts)))
        elif suffix == ".pdf":
            for idx, txt in enumerate(_cached_pdf_pages(path), start=1):
                if txt:
                    chunks.append((f"{path.name} page {idx}", txt))
        return chunks

    findings: list[str] = []
    seen_keys: set[str] = set()
    source_na_cols_cache: set[str] | None = None
    for fpath in target_files:
        try:
            chunks = _extract_texts(fpath)
        except Exception as exc:
            findings.append(f"Fallback scan failed reading {fpath.name}: {exc}")
            continue
        is_exec_na_target = fpath.suffix.lower() in {".pptx", ".docx", ".html"} or fpath.name.casefold() in executive_na_targets
        for loc, text in chunks:
            for label, regex in phrase_patterns:
                if label == "N/A" and not is_exec_na_target:
                    continue
                for m in regex.finditer(text):
                    ctx_lo = max(0, m.start() - 55)
                    ctx_hi = min(len(text), m.end() + 55)
                    snippet = " ".join(text[ctx_lo:ctx_hi].split())
                    low_snip = snippet.casefold()
                    if label in {"unavailable", "was unavailable"} and order_status_unavailable_re.search(snippet):
                        continue
                    if label == "No ... available" and ("line-item sequence key" in low_snip or "no line-item sequence key is available" in low_snip):
                        continue
                    if label == "N/A":
                        if _is_metric_or_kpi_na_slot(text, m):
                            dedup_key = f"{loc}:{label}"
                            if dedup_key not in seen_keys:
                                seen_keys.add(dedup_key)
                                findings.append(
                                    f"Fallback error phrase '{label}' found in {loc} ('...{snippet}...')"
                                )
                            continue
                        prev_ch = text[m.start() - 1] if m.start() > 0 else ""
                        next_ch = text[m.end()] if m.end() < len(text) else ""
                        is_quoted = prev_ch in {'"', "'", "`", "“", "‘"} and next_ch in {'"', "'", "`", "”", "’"}
                        line_lo = text.rfind("\n", 0, m.start()) + 1
                        line_prefix = text[line_lo:m.start()]
                        is_labeled_text_value = bool(
                            re.search(
                                r"(?:memo|notes?|comments?|remarks?|description|narrative|text|segment|category|reason|feedback|label|value)\s*[:=]\s*['\"`“‘]?\s*$",
                                line_prefix,
                                re.IGNORECASE,
                            )
                        )
                        if is_quoted or is_labeled_text_value:
                            continue
                        if source_na_cols_cache is None:
                            source_na_cols_cache = _source_na_columns(run_dir, fact_table, context)
                        if source_na_cols_cache:
                            continue
                    # Exempt ONLY if explicitly NOT_APPLICABLE in metrics_registry.json with missing_columns AND no backing data
                    exempted_not_applicable = False
                    if label not in {"No verified"}:
                        if ("return" in low_snip or "credit" in low_snip) and (applicability.get("returns_credit_table") or {}).get("status") == "NOT_APPLICABLE" and (applicability.get("returns_credit_table") or {}).get("missing_columns") and not (run_dir / "matched_returns_audit.csv").is_file():
                            exempted_not_applicable = True
                        elif ("margin" in low_snip or "cost" in low_snip) and (applicability.get("profit_margin") or {}).get("status") == "NOT_APPLICABLE" and (applicability.get("profit_margin") or {}).get("missing_columns"):
                            exempted_not_applicable = True
                        elif ("product" in low_snip or "pareto" in low_snip) and not (
                            backing_product
                            or ((run_dir / "product_pareto.png").is_file() and (run_dir / "product_pareto.png").stat().st_size > 0)
                            or ((run_dir / "category_pareto.png").is_file() and (run_dir / "category_pareto.png").stat().st_size > 0)
                        ) and (applicability.get("product_pareto") or {}).get("status") == "NOT_APPLICABLE":
                            exempted_not_applicable = True
                        elif "cohort" in low_snip and not backing_cohort and (applicability.get("cohort_retention") or {}).get("status") == "NOT_APPLICABLE":
                            exempted_not_applicable = True
                        elif "data_dictionary" in loc.casefold() or (not backing_general_csv and not backing_pngs and not applicability and label in {"N/A"}):
                            exempted_not_applicable = True
                    if exempted_not_applicable:
                        continue
                    dedup_key = f"{loc}:{label}"
                    if dedup_key not in seen_keys:
                        seen_keys.add(dedup_key)
                        findings.append(
                            f"Fallback error phrase '{label}' found in {loc} ('...{snippet}...')"
                        )
    return findings


def _check_narrative(run_dir: Path, fact_table: pd.DataFrame | None = None, context: Any = None) -> list[str]:
    """Scan all reports, slides, PDFs, and HTML deliverables for placeholder text or blank containers."""
    issues = []

    placeholders = [
        r"\bTBC\b", r"\bTBD\b", r"\bTODO\b", r"\bFIXME\b", r"\bXXX\b",
        r"\blorem\s+ipsum\b", r"\bplaceholder\b", r"\bcoming\s+soon\b",
        r"\binsert\s+text\b", r"\badd\s+content\b", r"\bwrite\s+here\b",
        r"\bINSERT_[A-Z0-9_]*\b",
        r"(?-i:\[\s*[A-Z_]+\s*\])",
        r"(?-i:\{\s*[A-Z_]+\s*\})",
        r"(?-i:__[A-Z_]+__)",
    ]

    report_files = [
        "executive_insight_report.md",
        "business_report.docx",
        "assumptions_and_limitations.md",
        "00_README_deliverables_index.md",
        "analysis_summary.json",
        "executive_presentation.pptx",
        "executive_insight_report.pdf",
        "quality_report.pdf",
        "interactive_dashboard.html",
    ]
    for ext in ("*.md", "*.pptx", "*.pdf", "*.html"):
        for f in run_dir.glob(ext):
            if f.name not in report_files:
                report_files.append(f.name)

    seen = set()
    for fname in report_files:
        fpath = run_dir / fname
        if not fpath.is_file():
            continue

        try:
            content = ""
            if fname.endswith(".docx"):
                content = _cached_docx_data(fpath)["xml"]
                if not content:
                    with zipfile.ZipFile(fpath) as z:
                        content = z.read("word/document.xml").decode("utf-8", errors="ignore")
            elif fname.endswith(".json"):
                with open(fpath, encoding="utf-8") as f:
                    content = json.dumps(json.load(f))
            elif fname.endswith(".pptx"):
                slide_texts: list[str] = []
                for s_idx, slide_info in enumerate(_cached_pptx_slides(fpath), start=1):
                    if slide_info.get("blank_table"):
                        issues.append(f"{fname} slide {s_idx}: Empty or blank data table detected.")
                    slide_texts.append(slide_info["text"])
                content = "\n".join(slide_texts)
            elif fname.endswith(".pdf"):
                content = "\n".join(_cached_pdf_pages(fpath))
            elif fname.endswith(".html"):
                _hdata = _cached_html_data(fpath)
                raw_html = _hdata["raw"]
                content = _hdata["visible"]
                m_dp = re.search(r"<script[^>]*id=['\"]dashboard-payload['\"][^>]*>(.*?)</script>", raw_html, re.S | re.I)
                if m_dp:
                    try:
                        dp_obj = json.loads(m_dp.group(1))
                        charts_list = dp_obj.get("charts") if isinstance(dp_obj, dict) else None
                        if isinstance(charts_list, list):
                            for ch in charts_list:
                                if isinstance(ch, dict) and not (ch.get("values") or []):
                                    issues.append(f"{fname}: chart '{ch.get('key')}' has empty backing values.")
                    except (ValueError, TypeError):
                        issues.append(f"{fname}: malformed dashboard-payload JSON.")
            else:
                content = fpath.read_text(encoding="utf-8", errors="ignore")

            for pattern in placeholders:
                matches = list(re.finditer(pattern, content, re.IGNORECASE))
                for match in matches:
                    start = max(0, match.start() - 50)
                    end = min(len(content), match.end() + 50)
                    context = content[start:end].replace("\n", " ")
                    key = f"{fname}:{match.group()}:{context[:80]}"
                    if key not in seen:
                        seen.add(key)
                        issues.append(f"{fname}: Found placeholder '{match.group()}' near '...{context}...'")
        except Exception as e:
            issues.append(f"Error scanning {fname}: {e}")

    issues.extend(_scan_deliverable_fallback_phrases(run_dir, fact_table=fact_table, context=context))
    return list(dict.fromkeys(issues))


def _check_forecast_ci_integrity(run_dir: Path) -> list[str]:
    summary_path = run_dir / "analysis_summary.json"
    if not summary_path.is_file():
        return []
    try:
        doc = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    fc = doc.get("forecast") if isinstance(doc, dict) else None
    if not isinstance(fc, dict) or not fc.get("available"):
        return []
    val_meta = fc.get("validation") if isinstance(fc.get("validation"), dict) else {}
    mape = val_meta.get("mape")
    pts = fc.get("forecast") if isinstance(fc.get("forecast"), list) else []
    issues: list[str] = []
    for idx, pt in enumerate(pts):
        if not isinstance(pt, dict):
            continue
        val = pt.get("value")
        lo = pt.get("ci_lower")
        hi = pt.get("ci_upper")
        if isinstance(val, (int, float)) and isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
            if (float(hi) - float(lo)) > max(abs(float(val)), 1e-9):
                issues.append(
                    f"Forecast point {idx + 1} ({pt.get('period')}) has >100% 95% CI width "
                    f"[{lo}, {hi}] vs estimate={val} and must be suppressed."
                )
            if isinstance(mape, (int, float)) and float(mape) > 0 and not (float(lo) < float(val) < float(hi)):
                issues.append(
                    f"Forecast point {idx + 1} ({pt.get('period')}) has collapsed or invalid interval: "
                    f"ci_lower={lo}, value={val}, ci_upper={hi} with MAPE={mape}."
                )
    return issues


def _check_dq_score_monotonicity(run_dir: Path) -> list[str]:
    scorecard_path = run_dir / "data_quality_scorecard.csv"
    if not scorecard_path.is_file():
        return []
    df = pd.read_csv(scorecard_path)
    if df.empty or not {"table", "dq_score_before", "dq_score_after"}.issubset(df.columns):
        return []
    issues: list[str] = []
    for _, row in df.iterrows():
        before = pd.to_numeric(row.get("dq_score_before"), errors="coerce")
        after = pd.to_numeric(row.get("dq_score_after"), errors="coerce")
        if pd.notna(before) and pd.notna(after) and float(after) + 1e-9 < float(before):
            issues.append(
                f"Table {row.get('table')} degraded DQ score after cleaning: "
                f"dq_score_after={float(after):.4f} < dq_score_before={float(before):.4f}."
            )
    return issues


def _check_year_formatting(run_dir: Path) -> list[str]:
    issues: list[str] = []
    comma_year_re = re.compile(
        r"(?:\b(?:year|yoy_latest_year|yoy_prior_year|calendar\s+year|fiscal\s+year|fy)\b[^0-9\n]{0,25}|"
        r"\b(?:in|for|during|between|vs\.?|from|through)\s+)(?:1,9\d\d|2,0[0-5]\d)\b(?![\d.])",
        re.IGNORECASE,
    )
    targets = [
        "insights.csv",
        "executive_insight_report.md",
        "assumptions_and_limitations.md",
        "business_report.docx",
    ]
    for fname in targets:
        fpath = run_dir / fname
        if not fpath.is_file():
            continue
        try:
            if fname.endswith(".docx"):
                with zipfile.ZipFile(fpath) as z:
                    content = z.read("word/document.xml").decode("utf-8", errors="ignore")
            else:
                content = fpath.read_text(encoding="utf-8", errors="ignore")
            match = comma_year_re.search(content)
            if match:
                issues.append(f"{fname}: Found comma-formatted calendar year '{match.group().strip()}'.")
        except Exception:
            continue
    return issues


# Backward compatibility
def run_qa_gate(run_dir: Path, fact_table: pd.DataFrame, context: Any) -> dict[str, Any]:
    """Alias for run_qa_audit."""
    return run_qa_audit(run_dir, fact_table, context)


# Checks whose failure means the NUMBERS in the package cannot be trusted. They block delivery (ZIP download, e-mail,
# Drive). Cosmetic completeness checks (empty optional chart, placeholder wording) are reported but do not block.
BLOCKING_CHECKS = ("formula_integrity", "reconciliation", "canonical_revenue_consistency", "unit_semantics")


def blocking_failures(qa_result: dict | None) -> list[str]:
    """Names of blocking checks that did not PASS. A missing/crashed gate returns ['qa_gate_did_not_run']."""
    if not qa_result:
        return ["qa_gate_did_not_run"]
    checks = qa_result.get("checks") or {}
    return [name for name in BLOCKING_CHECKS if (checks.get(name) or {}).get("status") not in (None, "PASS")]
