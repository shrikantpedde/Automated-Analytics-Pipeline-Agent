"""Senior-analyst deliverables package.

`build_analyst_package()` is called by the pipeline after cleaning/joining. It reads the files the
pipeline wrote (cleaned analysis table + the quality/profile structures) and produces the
artifacts an enterprise analyst would hand over with a dataset:

    analysis_workbook.xlsx          multi-tab Excel workbook (summary, KPIs, trend, segments, quality, ...)
    interactive_dashboard.html      self-contained interactive dashboard
    excel_interactive_dashboard.xlsx  drop-down driven Excel dashboard (KPI cards, trend, segment charts)
    executive_insight_report.pdf/.md  written business report with findings, charts, recommendations
    analysis_notebook.ipynb         commented, re-runnable Jupyter notebook of the analysis
    executive_presentation.pptx     stakeholder deck (needs python-pptx; skipped with a notice otherwise)
    recommendations.csv / insights.csv / kpi_definitions.csv
    data_quality_scorecard.csv / column_quality.csv / cleaning_log.csv / data_issues_register.csv
    reconciliation_report.csv / data_dictionary.csv / analysis_queries.sql / data_lineage.md
    assumptions_and_limitations.md / analysis_summary.json / chart_*.png
    00_README_deliverables_index.md

Each deliverable is built independently: a failure in one is recorded and reported, never fatal.
"""
from __future__ import annotations

import json
import logging
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from . import deck as _deck
from .context import PackageContext
from .dashboard_html import build_dashboard_html
from .docs import (analysis_sql, build_assumptions, build_dictionary, deliverables_index, kpi_definitions, lineage_md, make_charts,
                   reconcile)
from .engine import (Analysis, analyze, as_jsonable, detect_fields, impact_effort_lines, is_sensitive)
from .quality import cleaning_log, column_quality, issues_register, overall_score, table_scorecard
from .excel_dashboard import build_excel_dashboard
from .notebook import build_notebook
from .report import build_executive_report
from .workbook import build_workbook

log = logging.getLogger(__name__)
__all__ = ["build_analyst_package", "impact_effort_lines"]

# Deliverables that must succeed for the package to be considered successful.
# If any mandatory deliverable fails, the overall status becomes "failed" (not "partial").
MANDATORY_DELIVERABLES: tuple[str, ...] = ("interactive_dashboard.html",)

MAX_ANALYSIS_ROWS = 2_000_000


def _csv_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Neutralise spreadsheet formula injection in text cells that originate from uploaded data."""
    out = df.copy()
    for c in out.columns:
        if not pd.api.types.is_numeric_dtype(out[c]) and not pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].map(lambda v: "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r") else v)
    return out


def _load_frame(path: Path) -> tuple[pd.DataFrame, bool]:
    df = pd.read_csv(path, low_memory=False, nrows=MAX_ANALYSIS_ROWS + 1)
    if len(df) > MAX_ANALYSIS_ROWS:
        return df.iloc[:MAX_ANALYSIS_ROWS].copy(), True
    return df, False


def _quality_recommendations(ctx: PackageContext) -> None:
    """Add governance actions that come from the data-quality results (they rank with the business ones)."""
    recs = ctx.analysis.recommendations
    iss = ctx.issues
    if iss is not None and not iss.empty:
        high = iss[iss["severity"] == "High"]
        src = iss[iss["status"].astype(str).str.contains("source fix open|Open", case=False, regex=True)]
        if len(high) or len(src) >= 3:
            cats = ", ".join(sorted(set((high if len(high) else src)["category"]))[:4])
            start = f"starting with the {len(high)} high-severity item(s) ({cats})" if len(high) else f"{len(src)} item(s) still need a source-system fix (mainly {cats})"
            recs.append({"title": "Fix the highest-severity data issues at source" if len(high) else "Fix recurring data defects at source",
                         "action": f"Work through data_issues_register.csv with the data owners, {start}; add validation at capture so the same defects do not recur.",
                         "rationale": f"{len(iss)} issues recorded ({len(high)} high); cleaning mitigates them in this copy but not in the source system.",
                         "impact": "High" if len(high) else "Medium", "effort": "Medium", "owner": "Data engineering / data owners",
                         "kpi_to_track": "Data-quality score; open high-severity issues", "evidence": "Issues_Register"})
    rank = {"High": 3, "Medium": 2, "Low": 1}
    recs.sort(key=lambda r: (-(rank[r["impact"]] * 2 - rank[r["effort"]]), r["title"]))
    for i, r in enumerate(recs, 1):
        r["id"], r["priority"], r["quadrant"] = f"REC-{i:02d}", i, f"{r['impact']} Impact / {r['effort']} Effort"
    o = ctx.overall_dq
    if o.get("after") is not None:
        ctx.analysis.insights.append({
            "id": f"INS-{len(ctx.analysis.insights) + 1:02d}", "category": "Quality", "priority": 64, "confidence": "High",
            "title": f"Data quality score {o['after']:.0f}/100 ({o['rag']}) after cleaning",
            "finding": f"Row-weighted data-quality score rose from {o['before']:.1f} to {o['after']:.1f}; {0 if iss.empty else int((iss['severity'] == 'High').sum())} high-severity issue(s) remain in the register.",
            "so_what": "Safe to analyse, but issues that need a source-system fix are listed with owners.", "evidence": "DQ_Scorecard"})


def build_analyst_package(
    run_dir: str | Path,
    *,
    run_id: str,
    input_files: list[str] | None = None,
    quality: dict[str, Any] | None = None,
    profiles: dict[str, Any] | None = None,
    fact_table: str = "",
    analysis_csv: str = "master_analytics.csv",
    hints: dict[str, Any] | None = None,
    applied_relationships: list[dict[str, Any]] | None = None,
    outlier_summary: dict[str, Any] | None = None,
    date_validation: dict[str, Any] | None = None,
    schema_validation: dict[str, Any] | None = None,
    drift: list[dict[str, Any]] | None = None,
    business_warnings: list[str] | None = None,
    min_retention: float = 0.8,
    gate_status: str = "",
    quality_status: str = "",
    domain: str = "",
    extra_insights: list[str] | None = None,
) -> dict[str, Any]:
    """Build every analyst deliverable into ``run_dir``. Never raises; returns a status dict."""
    run_dir = Path(run_dir)
    started = time.time()
    quality, profiles = quality or {}, profiles or {}
    status: dict[str, Any] = {"status": "ok", "files": [], "warnings": [], "failed": {}}

    src = run_dir / analysis_csv
    if not src.exists():
        status.update(status="skipped", warnings=[f"{analysis_csv} not found; analyst package skipped."])
        return status
    try:
        df, sampled = _load_frame(src)
        analysis: Analysis = analyze(df, hints, sampled=sampled)
        frame = detect_fields(df, hints)[1]        # same parsed frame the analysis used
    except Exception as exc:  # the analysis itself failed: nothing else can be built
        log.exception("analyst package: analysis failed")
        status.update(status="failed", warnings=[f"Analysis failed: {type(exc).__name__}: {exc}"])
        (run_dir / "analyst_package_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        return status
    if frame is None or frame.empty:
        status.update(status="skipped", warnings=["Analysis table is empty."])
        return status

    ctx = PackageContext(
        run_dir=run_dir, run_id=run_id, generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"), input_files=list(input_files or []),
        analysis=analysis, frame=frame, safe_columns=[c for c in frame.columns if not is_sensitive(c)], gate_status=gate_status or "n/a",
        quality_status=quality_status or "n/a", fact_table=fact_table, domain=domain, relationships=list(applied_relationships or []),
        table_rows={t: (int(q.get("raw_rows", 0) or 0), int(q.get("cleaned_rows", 0) or 0)) for t, q in quality.items()},
    )
    if extra_insights:
        ctx.extra_insights = [{"id": f"PIP-{i:02d}", "category": "Pipeline", "title": str(t)[:80], "finding": str(t), "so_what": "Domain finding from the pipeline analysis.",
                               "evidence": "business_report", "priority": 40, "confidence": "High"} for i, t in enumerate(extra_insights[:8], 1)]

    def guard(name: str, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:
            log.exception("analyst package: %s failed", name)
            status["failed"][name] = f"{type(exc).__name__}: {exc}"
            status["warnings"].append(f"{name} could not be built ({type(exc).__name__}: {exc}).")
            (run_dir / "analyst_package_errors.log").open("a", encoding="utf-8").write(f"--- {name}\n{traceback.format_exc()}\n")
            return None

    def write_csv(name: str, data: pd.DataFrame) -> None:
        _csv_safe(data).to_csv(run_dir / name, index=False, encoding="utf-8")
        status["files"].append(name)

    # ---- governance tables ---------------------------------------------------------------
    ctx.scorecard = guard("DQ scorecard", lambda: table_scorecard(quality, profiles, date_validation)) if quality else pd.DataFrame()
    ctx.scorecard = ctx.scorecard if ctx.scorecard is not None else pd.DataFrame()
    ctx.overall_dq = overall_score(ctx.scorecard) if not ctx.scorecard.empty else {}
    ctx.column_quality = guard("Column quality", lambda: column_quality(quality, profiles)) if profiles else pd.DataFrame()
    ctx.column_quality = ctx.column_quality if ctx.column_quality is not None else pd.DataFrame()
    ctx.cleaning_log = guard("Cleaning log", lambda: cleaning_log(quality, applied_relationships, outlier_summary, date_validation)) if quality else pd.DataFrame()
    ctx.cleaning_log = ctx.cleaning_log if ctx.cleaning_log is not None else pd.DataFrame()
    ctx.issues = guard("Issues register", lambda: issues_register(
        quality, profiles, min_retention=min_retention, outlier_summary=outlier_summary, date_validation=date_validation, schema_validation=schema_validation,
        applied_relationships=applied_relationships, drift=drift, business_warnings=business_warnings, colq=ctx.column_quality)) if quality else pd.DataFrame()
    ctx.issues = ctx.issues if ctx.issues is not None else pd.DataFrame()
    ctx.dictionary = guard("Data dictionary", lambda: build_dictionary(profiles, quality, analysis)) if profiles else pd.DataFrame()
    ctx.dictionary = ctx.dictionary if ctx.dictionary is not None else pd.DataFrame()
    fact_rows = ctx.table_rows.get(fact_table, (None, None))[1] if fact_table else None
    ctx.reconciliation = guard("Reconciliation", lambda: reconcile(ctx, fact_rows)) or []
    ctx.assumptions = build_assumptions(ctx)
    guard("Quality recommendations", lambda: _quality_recommendations(ctx))

    # ---- charts first (the deck/index reference them) --------------------------------------
    charts = guard("Charts", lambda: make_charts(ctx, run_dir)) or []
    ctx.chart_files = [p.name for p in charts]
    status["files"] += ctx.chart_files

    # ---- headline deliverables -------------------------------------------------------------
    if guard("Excel workbook", lambda: build_workbook(run_dir / "analysis_workbook.xlsx", ctx)):
        status["files"].append("analysis_workbook.xlsx")
    if guard("Interactive dashboard", lambda: build_dashboard_html(run_dir / "interactive_dashboard.html", ctx)):
        status["files"].append("interactive_dashboard.html")
    if guard("Excel interactive dashboard", lambda: build_excel_dashboard(run_dir / "excel_interactive_dashboard.xlsx", ctx)):
        status["files"].append("excel_interactive_dashboard.xlsx")
    for fn in guard("Executive insight report", lambda: build_executive_report(run_dir, ctx)) or []:
        status["files"].append(fn)
    if guard("Analysis notebook", lambda: build_notebook(run_dir / "analysis_notebook.ipynb", ctx, analysis_csv)):
        status["files"].append("analysis_notebook.ipynb")
    if _deck.available():
        if guard("Presentation", lambda: _deck.build_deck(run_dir / "executive_presentation.pptx", ctx)):
            status["files"].append("executive_presentation.pptx")
    else:
        status["warnings"].append("executive_presentation.pptx was skipped: install python-pptx (pip install python-pptx) to enable it.")

    # ---- tables & documents ------------------------------------------------------------------
    recs = pd.DataFrame(ctx.recommendations)
    if not recs.empty:
        write_csv("recommendations.csv", recs[["priority", "id", "title", "action", "rationale", "impact", "effort", "owner", "kpi_to_track", "evidence"]])
    ins = pd.DataFrame(ctx.insights + ctx.extra_insights)
    if not ins.empty:
        write_csv("insights.csv", ins[["id", "category", "title", "finding", "so_what", "evidence", "confidence"]])
    write_csv("kpi_definitions.csv", kpi_definitions(analysis))
    for name, d in (("data_quality_scorecard.csv", ctx.scorecard), ("column_quality.csv", ctx.column_quality), ("cleaning_log.csv", ctx.cleaning_log),
                    ("data_issues_register.csv", ctx.issues), ("data_dictionary.csv", ctx.dictionary), ("reconciliation_report.csv", pd.DataFrame(ctx.reconciliation))):
        if d is not None and not d.empty:
            guard(name, lambda name=name, d=d: write_csv(name, d))
    guard("analysis_queries.sql", lambda: (run_dir / "analysis_queries.sql").write_text(analysis_sql(ctx, analysis_csv), encoding="utf-8"))
    status["files"].append("analysis_queries.sql")
    (run_dir / "assumptions_and_limitations.md").write_text("# Assumptions and limitations\n\n" + "\n".join(f"{i}. {t}" for i, t in enumerate(ctx.assumptions, 1)) + "\n", encoding="utf-8")
    status["files"].append("assumptions_and_limitations.md")
    summary = {
        "run_id": run_id, "generated_at": ctx.generated_at, "rows_analysed": analysis.n_rows, "sampled": sampled,
        "fields": {"metric": analysis.fields.metric, "aggregation": analysis.fields.metric_agg, "date": analysis.fields.date, "dimensions": analysis.fields.dims[:3],
                   "entity": analysis.fields.entity, "order": analysis.fields.order},
        "kpis": [{k: v for k, v in x.items()} for x in analysis.kpis], "insights": analysis.insights, "recommendations": analysis.recommendations,
        "data_quality": ctx.overall_dq, "reconciliation": ctx.reconciliation, "issues_by_severity": (ctx.issues["severity"].value_counts().to_dict() if not ctx.issues.empty else {}),
    }
    guard("analysis_summary.json", lambda: (run_dir / "analysis_summary.json").write_text(json.dumps(as_jsonable(summary), indent=2, default=str), encoding="utf-8"))
    status["files"].append("analysis_summary.json")
    existing = sorted(p.name for p in run_dir.iterdir() if p.is_file())
    guard("lineage", lambda: (run_dir / "data_lineage.md").write_text(lineage_md(ctx, list(applied_relationships or []), list(input_files or []), existing), encoding="utf-8"))
    status["files"].append("data_lineage.md")
    present = set(status["files"]) | set(existing)
    (run_dir / "00_README_deliverables_index.md").write_text(deliverables_index(ctx, present), encoding="utf-8")
    status["files"].append("00_README_deliverables_index.md")

    status.update(
        recommendations=ctx.recommendations, impact_effort_lines=impact_effort_lines(ctx.recommendations),
        insights=[i["finding"] for i in ctx.insights[:10]], data_quality=ctx.overall_dq,
        reconciliation_failures=[r for r in ctx.reconciliation if r["status"] == "FAIL"], seconds=round(time.time() - started, 2),
    )
    # Check if any mandatory deliverables failed
    mandatory_failed = [d for d in MANDATORY_DELIVERABLES if d in status["failed"]]
    if mandatory_failed:
        status["status"] = "failed"
        status["warnings"].append(f"Mandatory deliverable(s) failed: {', '.join(mandatory_failed)}; package cannot be considered complete.")
    elif status["failed"]:
        status["status"] = "partial"
    try:
        (run_dir / "analyst_package_status.json").write_text(json.dumps(as_jsonable({k: v for k, v in status.items() if k != "recommendations"}), indent=2, default=str), encoding="utf-8")
    except Exception:  # pragma: no cover
        pass
    return status
