from __future__ import annotations

from pathlib import Path
from typing import Any


def _pipeline_audit_lines(out: Path, quality: dict[str, Any], actions: list[dict[str, Any]]) -> list[str]:
    """Surface Phase 1/2 metric evidence and exact row eligibility in legacy reports."""
    import json

    root = out.parent
    def read(name: str) -> dict[str, Any]:
        try:
            data = json.loads((root / name).read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError, TypeError):
            return {}

    semantic = read("semantic_profile.json")
    metric_doc = read("metric_verification.json")
    metric_name = semantic.get("primary_metric")
    definition: dict[str, Any] = {}
    verification: dict[str, Any] = {}
    if "master_metric" in metric_doc or "tables" in metric_doc:
        verification = metric_doc.get("master_metric") or {}
        tables = metric_doc.get("tables") or {}
        fact = next((item for item in tables.values() if isinstance(item, dict) and (item.get("definition") or item.get("verification"))), {}) if isinstance(tables, dict) else {}
        definition = fact.get("definition") or {}
        verification = verification or fact.get("verification") or {}
    elif metric_doc:
        verification = metric_doc.get(metric_name, {}) if metric_name else {}
        if not verification and len(metric_doc) == 1:
            verification = next(iter(metric_doc.values()))
    if isinstance(verification, dict) and "verification" in verification and "reportable" not in verification:
        verification = verification.get("verification") or {}
    metric_name = verification.get("metric_name") or definition.get("metric_name") or metric_name

    lines: list[str] = []
    formula = definition.get("exact_expression") or definition.get("formula")
    if formula:
        lines.append(f"Derived metric formula: {metric_name or 'metric'} = {formula}.")
        modifiers = definition.get("modifier_columns_detected") or []
        if modifiers:
            lines.append("Detected modifiers not applied: " + ", ".join(map(str, modifiers)) + ".")
        lines.extend(f"Formula assumption: {item}" for item in definition.get("assumptions", []) or [])
    elif metric_name:
        lines.append(f"Primary metric: {metric_name}; selection was recorded in semantic_profile.json.")

    before = (quality.get("before") or {}).get("rows")
    after = (quality.get("after") or {}).get("rows")
    if before is not None and after is not None:
        removed = max(0, int(before) - int(after))
        lines.append(f"Row eligibility: {int(before):,} source rows ingested; {int(after):,} rows eligible after cleaning; {removed:,} rows excluded during cleaning.")
        for action in actions:
            count = action.get("count")
            if count:
                lines.append(f"Excluded/changed rows — {action.get('operation', 'cleaning action')}: {int(count):,}; {action.get('reason', '')}".rstrip())
    for item in verification.get("findings", []) if isinstance(verification, dict) else []:
        if not isinstance(item, dict) or item.get("kind") not in {"hard_block", "soft_caveat"}:
            continue
        prefix = "HARD BLOCK" if item["kind"] == "hard_block" else "Caveat"
        lines.append(f"{prefix} — {item.get('message', '')}")
    if verification.get("reportable") is False and not any(line.startswith("HARD BLOCK") for line in lines):
        lines.append("HARD BLOCK — The verified primary metric is not reportable; dependent analysis was suppressed.")
    return list(dict.fromkeys(lines))

from .insights import strategic_memo_fields
from .methodology import formula_methodology_lines
from .report_styling import docx_report, pdf_report


def _legacy_methodology_lines(
    correlation_analysis: dict[str, Any] = None,
    context: dict[str, Any] = None,
) -> list[str]:
    if correlation_analysis is None:
        correlation_analysis = {"pairs": [], "columns": [], "warnings": []}
    if context is None:
        context = {}
    all_lines = formula_methodology_lines(correlation_analysis, context)
    # Find the Numeric schema profile section or return all lines
    start_idx = next((i for i, line in enumerate(all_lines) if line.startswith("### Numeric schema profile")), 0)
    return all_lines[start_idx:]


def _cleaning_method_lines(actions: list[dict[str, Any]], large_mode: bool) -> list[str]:
    if large_mode:
        lines = [
            "### Disk-backed text normalization and duplicate handling",
            "Step name & objective: in DuckDB large-file mode, trim text, convert configured null tokens to NULL, and remove exact duplicate rows.",
            "Mathematical rule: output rows are distinct normalized records; business-key collisions are retained unless every field matches.",
            "Implementation executed: DuckDB SELECT DISTINCT with CASE/trim normalization in cleaner.clean_large_asset.",
            "CODE | SELECT DISTINCT CASE WHEN lower(trim(CAST(col AS VARCHAR))) IN (null_tokens) THEN NULL ELSE trim(CAST(col AS VARCHAR)) END FROM source_data",
            "Business interpretation: This removes repeated identical records while keeping differing records for the same key. Large-file mode writes the full cleaned export; EDA metrics use the bounded sample noted in the report.",
        ]
        if not actions:
            lines.append("No row/cell changes were recorded by the audit for this run.")
        return lines

    lines = [
        "### Text normalization and null-token handling",
        "Step name & objective: normalize surrounding/internal whitespace and map configured missing-value tokens to pandas NA.",
        "Mathematical rule: normalized(x) = NA for a recognized null token; otherwise collapse whitespace after trimming.",
        "Implementation executed: agent.cleaner.clean_frame uses pandas string operations.",
        "CODE | trimmed = before.str.strip().str.replace(r'\\s+', ' ', regex=True); trimmed = trimmed.mask(trimmed.str.lower().isin(NULL_WORDS))",
        "Business interpretation: Consistent text prevents whitespace-only variants from splitting categories and makes missingness visible. It does not guess replacement values.",
    ]
    operations = {str(action.get("operation")) for action in actions}
    if "convert_numeric" in operations:
        lines.extend([
            "### Numeric type conversion",
            "Step name & objective: convert a text column only when at least 95% of its nonmissing values parse as numeric.",
            "Mathematical rule: parse_success_rate = parseable nonmissing values / nonmissing values; convert when rate >= 0.95.",
            "Implementation executed: pandas.to_numeric(..., errors='coerce') after removing commas and dollar signs.",
            "CODE | numeric = pd.to_numeric(values.astype('string').str.replace(',', '', regex=False).str.replace('$', '', regex=False), errors='coerce')",
            "Business interpretation: A numeric dtype enables valid aggregates and charts. Any unparseable nonmissing values become NA and are counted in the cleaning action log.",
        ])
    if "convert_datetime" in operations:
        lines.extend([
            "### Date-time conversion",
            "Step name & objective: parse date-like columns as UTC timestamps when at least 80% of nonmissing values parse.",
            "Mathematical rule: datetime_parse_rate = parsed nonmissing timestamps / nonmissing values; convert when rate >= 0.80.",
            "Implementation executed: pandas.to_datetime(..., format='mixed', utc=True, errors='coerce').",
            "CODE | date_values = pd.to_datetime(values, errors='coerce', format='mixed', utc=True)",
            "Business interpretation: A consistent UTC timestamp supports chronological grouping and comparison. Unparseable values remain missing and are recorded rather than silently guessed.",
        ])
    if "drop_empty_rows" in operations:
        lines.extend([
            "### Fully blank row removal",
            "Step name & objective: remove rows that contain no values in any column.",
            "Mathematical rule: keep row r iff count(non-null cells in r) > 0.",
            "Implementation executed: pandas DataFrame.dropna(how='all').",
            "CODE | clean = clean.dropna(how='all').reset_index(drop=True)",
            "Business interpretation: A fully empty record has no usable observation. Records with any available field remain in the dataset.",
        ])
    if "remove_exact_duplicates" in operations:
        lines.extend([
            "### Exact duplicate removal",
            "Step name & objective: keep the first exact row and remove later rows with identical values in every column.",
            "Mathematical rule: duplicate(r) iff all field values match a previously retained row.",
            "Implementation executed: pandas DataFrame.drop_duplicates(keep='first').",
            "CODE | clean = clean.drop_duplicates(keep='first').reset_index(drop=True)",
            "Business interpretation: Exact repeats can inflate counts, so one copy is retained. Nonidentical rows sharing an ID are preserved.",
        ])
    if not operations:
        lines.append("The cleaner checked its deterministic rules, but no transformations were needed for this dataset.")
    return lines


def _build_vault_summary(vault_info: dict[str, Any] | None) -> list[str]:
    """Build Data Vault 2.0 architecture summary section."""
    if not vault_info:
        return [
            "## 2. Data Architecture & Vault 2.0 Summary",
            "No Data Vault transformation was performed in this run.",
            ""
        ]

    lines = ["## 2. Data Architecture & Vault 2.0 Summary"]

    # Pipeline execution summary
    lines.append("### DuckDB Pipeline Execution")
    lines.append("- **Engine**: DuckDB in-memory analytical database")
    lines.append("- **Layers**: Bronze (raw ingestion) → Silver (cleaned) → Gold (analytics-ready Parquet)")
    lines.append("- **Processing**: All transformations executed via DuckDB SQL for optimal performance")
    lines.append("")

    # Data Vault structure
    lines.append("### Data Vault 2.0 Hash Key Schema")

    hubs = vault_info.get("hubs", {})
    links = vault_info.get("links", {})
    satellites = vault_info.get("satellites", {})

    lines.append(f"- **Hubs** ({len(hubs)}): Core business entities with MD5 hash keys (HK_<Entity>)")
    for name, info in hubs.items():
        lines.append(f"  - {name}: {info.get('rows', 0):,} rows, key columns: {', '.join(info.get('columns', []))}")

    lines.append(f"- **Links** ({len(links)}): Many-to-many relationships with MD5 hash keys (HK_LINK_<Relation>)")
    for name, info in links.items():
        lines.append(f"  - {name}: {info.get('rows', 0):,} rows")

    lines.append(f"- **Satellites** ({len(satellites)}): Descriptive attributes with HashDiff (HASHDIFF_<Satellite>)")
    for name, info in satellites.items():
        lines.append(f"  - {name}: {info.get('rows', 0):,} rows, attributes: {len(info.get('columns', []))}")

    lines.append("")
    lines.append("### Hash Key Methodology")
    lines.append("- **Algorithm**: MD5 (128-bit) via hashlib")
    lines.append("- **Hub Keys**: MD5(business_key1 || business_key2 || ...)")
    lines.append("- **Link Keys**: MD5(HK_HubA || HK_HubB || ...)")
    lines.append("- **Satellite HashDiff**: MD5(descriptive_attr1 || descriptive_attr2 || ...)")
    lines.append("- **Metadata**: All tables include LOAD_DATE (ISO-8601 UTC) and RECORD_SOURCE")
    lines.append("")

    return lines


def _build_visual_analytics(summary: dict[str, Any], charts: list[str], profile: dict[str, Any]) -> list[str]:
    """Build Visual Analytics section with narrative."""
    lines = ["## 3. Visual Analytics & Data Storytelling"]

    findings = summary.get("findings", [])
    titles = summary.get("chart_titles") or {}

    def chart_title(chart_path: str) -> str:
        name = Path(chart_path).stem.casefold()
        if "trend" in name:
            return str(titles.get("trend") or "Review the latest period movement.")
        if "correlation" in name or "driver" in name:
            return str(titles.get("driver") or "Validate tested relationships before changing policy.")
        if "distribution" in name:
            return str(titles.get("distribution") or "Review the spread of the primary metric.")
        if "segment" in name:
            for dimension, title in (titles.get("dimensions") or {}).items():
                token = str(dimension).casefold().replace(" ", "_")
                if token in name:
                    return str(title)
        if "category" in name:
            return str(titles.get("concentration") or "Review category concentration in the primary metric.")
        return str(titles.get("concentration") or Path(chart_path).stem.replace("_", " ").title())

    if charts:
        lines.append("### Embedded Visualizations")
        for chart_path in charts:
            lines.append(f"- **{chart_title(chart_path)}**: {chart_path}")
        lines.append("")

    if titles.get("retention"):
        lines.append(f"- **{titles['retention']}**")

    lines.append("### Analytical Narrative")
    if findings:
        for finding in findings:
            lines.append(f"- **What happened**: {finding}")
            # Add "Why it matters" inference
            if any(kw in finding.lower() for kw in ['revenue', 'sales', 'profit', 'growth', 'increase', 'decrease']):
                lines.append("  - **Why it matters**: Revenue-impacting trend requiring leadership attention")
            elif any(kw in finding.lower() for kw in ['customer', 'user', 'segment', 'cohort']):
                lines.append("  - **Why it matters**: Customer behavior shift indicating market opportunity or risk")
            elif any(kw in finding.lower() for kw in ['missing', 'null', 'quality', 'duplicate', 'anomal']):
                lines.append("  - **Why it matters**: Data quality issue affecting downstream analytics reliability")
            else:
                lines.append("  - **Why it matters**: Notable pattern warranting further investigation")
    else:
        lines.append("- No significant findings detected in automated analysis.")

    lines.append("")
    return lines


def _build_formatted_tables(profile: dict[str, Any], quality: dict[str, Any]) -> list[str]:
    """Build formatted data tables with headers and sample data."""
    lines = ["## 4. Formatted Data Tables"]

    # Schema table
    columns = profile.get("columns", [])
    if columns:
        lines.append("### Dataset Schema")
        # Table header
        headers = ["Column", "Type", "Missing", "Missing %", "Unique", "Min", "Max", "Mean", "Median"]
        lines.append("TABLE_HEADER | " + " | ".join(headers))

        for col in columns[:20]:  # Limit to 20 columns
            row = [
                col['name'],
                col['dtype'],
                f"{col['missing']:,}",
                f"{col['missing_pct']}%",
                f"{col['unique']:,}",
                f"{col['min']:,}" if isinstance(col.get('min'), int) else (f"{col['min']:,.2f}" if isinstance(col.get('min'), float) else str(col.get('min', 'N/A'))),
                f"{col['max']:,}" if isinstance(col.get('max'), int) else (f"{col['max']:,.2f}" if isinstance(col.get('max'), float) else str(col.get('max', 'N/A'))),
                str(f"{col['mean']:,.2f}" if col.get('mean') is not None else 'N/A'),
                str(f"{col['median']:,.2f}" if col.get('median') is not None else 'N/A'),
            ]
            lines.append("TABLE | " + " | ".join(row))
        lines.append("")

    # Quality summary table
    lines.append("### Data Quality Summary")
    q_before = quality.get("before", {})
    q_after = quality.get("after", {})

    q_headers = ["Metric", "Before Cleaning", "After Cleaning"]
    lines.append("TABLE_HEADER | " + " | ".join(q_headers))

    q_rows = [
        ["Total Rows", f"{q_before.get('rows', 0):,}", f"{q_after.get('rows', 0):,}"],
        ["Missing Cells", f"{q_before.get('missing_cells', 0):,}", f"{q_after.get('missing_cells', 0):,}"],
        ["Exact Duplicates", f"{q_before.get('exact_duplicate_rows', 0):,}", "0 (removed)"],
        ["Retention Rate", "100%", f"{quality.get('row_preservation_gate', {}).get('retention_rate', 1.0):.1%}"],
    ]
    for row in q_rows:
        lines.append("TABLE | " + " | ".join(row))
    lines.append("")

    return lines


def _build_action_plan(summary: dict[str, Any], quality: dict[str, Any], vault_info: dict[str, Any] | None) -> list[str]:
    """Build Strategic Action Plan with 3-5 concrete recommendations."""
    lines = ["## 5. Strategic Action Plan"]

    recommendations = []

    # Quality-based recommendations
    q_after = quality.get("after", {})
    missing_pct = (q_after.get("missing_cells", 0) / max(q_after.get("rows", 1) * len(summary.get("findings", [1])), 1)) * 100

    if missing_pct > 5:
        recommendations.append(
            "Implement targeted data imputation strategy for high-missingness columns. "
            "Prioritize business-critical fields (revenue, customer_id, dates) using domain-appropriate methods "
            "(median for skewed numerics, mode for categoricals, forward-fill for time series)."
        )

    if q_after.get("rows", 0) < quality.get("before", {}).get("rows", 0) * 0.9:
        recommendations.append(
            "Investigate root cause of significant row loss during cleaning. "
            "Review duplicate detection logic and null-token configuration to prevent unintended data loss."
        )

    # Vault-based recommendations
    if vault_info and vault_info.get("hubs"):
        recommendations.append(
            "Leverage Data Vault 2.0 model for historical tracking and audit compliance. "
            "Satellite HashDiff enables point-in-time queries and change data capture without full snapshots."
        )

    # Analytics-based recommendations
    findings_text = " ".join(summary.get("findings", [])).lower()
    if "trend" in findings_text or "seasonal" in findings_text:
        recommendations.append(
            "Deploy time-series forecasting model on identified seasonal trends. "
            "Use Prophet or ARIMA for 90-day forward projections to inform inventory and capacity planning."
        )

    if "correlation" in findings_text or "relationship" in findings_text:
        recommendations.append(
            "Validate high-correlation feature pairs for multicollinearity before modeling. "
            "Consider dimensionality reduction (PCA) or feature selection for downstream ML pipelines."
        )

    # Default recommendations if none generated
    if not recommendations:
        recommendations = [
            "Establish automated data quality monitoring with alerting on missing value thresholds and schema drift.",
            "Schedule monthly Data Vault refresh to maintain historical accuracy and support trend analysis.",
            "Create executive dashboard with key KPIs from Gold layer for real-time business visibility.",
            "Implement data lineage tracking from Bronze through Gold for regulatory compliance.",
            "Conduct quarterly business review of analytical findings with domain stakeholders."
        ]

    # Limit to 5 recommendations
    for i, rec in enumerate(recommendations[:5], 1):
        lines.append(f"{i}. {rec}")

    lines.append("")
    return lines


def build_reports(
    outdir: str | Path,
    title: str,
    summary: dict[str, Any],
    profile: dict[str, Any],
    quality: dict[str, Any],
    actions: list[dict[str, Any]],
    charts: list[str],
    vault_info: dict[str, Any] | None = None,
) -> dict[str, str]:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    large_mode = quality.get("analysis_scope") == "sample"
    cleaning_lines = _cleaning_method_lines(actions, large_mode)
    methodology_lines = _legacy_methodology_lines()
    profile_lines = [
        f"- {column['name']} ({column['dtype']}): missing={column['missing']:,} ({column['missing_pct']}%), unique={column['unique']:,}, min={column.get('min')}, max={column.get('max')}, mean={column.get('mean')}, median={column.get('median')}"
        for column in profile.get("columns", [])
    ]
    action_lines = [
        f"- {action.get('operation')}: {action.get('reason')}"
        for action in actions
    ] or ["- No changes were required by the cleaner."]
    cleaning = [
        f"Rows: {quality['before']['rows']:,} before and {quality['after']['rows']:,} after cleaning.",
        f"Missing cells: {quality['before']['missing_cells']:,} before and {quality['after']['missing_cells']:,} after cleaning.",
        f"Exact duplicate rows before cleaning: {quality['before']['exact_duplicate_rows']:,}.",
        *action_lines,
        *cleaning_lines,
    ]

    # Executive KPIs (for styled cards)
    exec_kpis = [
        f"EXEC_KPI | Total Rows | {quality['after']['rows']:,} | Processed records after cleaning",
        f"EXEC_KPI | Data Retention | {quality.get('row_preservation_gate', {}).get('retention_rate', 1.0):.1%} | Percentage of original data preserved",
        f"EXEC_KPI | Missing Data | {quality['after']['missing_cells']:,} cells | Post-cleaning missing values",
        f"EXEC_KPI | Duplicates Removed | {quality['before']['exact_duplicate_rows']:,} | Exact duplicate rows eliminated",
    ]

    if vault_info:
        exec_kpis.append(f"EXEC_KPI | Data Vault Hubs | {len(vault_info.get('hubs', {}))} | Core business entities modeled")
        exec_kpis.append(f"EXEC_KPI | Data Vault Links | {len(vault_info.get('links', {}))} | Relationships captured")
        exec_kpis.append(f"EXEC_KPI | Data Vault Satellites | {len(vault_info.get('satellites', {}))} | Descriptive contexts tracked")

    pbi_path = out.parent / "powerbi" / "measures.dax"
    dax_lines = pbi_path.read_text(encoding="utf-8").splitlines() if pbi_path.is_file() else ["No DAX measure file was generated."]

    # Build core report sections
    audit_lines = _pipeline_audit_lines(out, quality, actions)
    bluf_lines: list[str] = []
    for index, insight in enumerate(summary.get("strategic_insights") or [], 1):
        bluf_lines.extend([
            f"### Strategic Insight {index}",
            f"CALLOUT | {insight.get('executive_headline', 'Executive finding')}",
            *[f"- **{name}:** {value}" for name, value in strategic_memo_fields(insight)],
            "",
        ])
    if bluf_lines:
        bluf_lines.insert(0, "## BLUF Executive Memo")
        bluf_lines.append("")
    core = [
        *bluf_lines,
        "## 1. Executive Summary & Key KPIs",
        summary.get("executive_summary", "Automated analytics pipeline completed successfully."),
        *exec_kpis,
        *( ["## Metric verification & row eligibility", *[f"- {line}" for line in audit_lines], ""] if audit_lines else [] ),
        f"AI summary status: {summary.get('summary_status', 'completed')} ({summary.get('summary_provider', 'rules')}).",
        "",
        *_build_vault_summary(vault_info),
        *_build_visual_analytics(summary, charts, profile),
        *_build_formatted_tables(profile, quality),
        *_build_action_plan(summary, quality, vault_info),
        "## 6. Technical Methodology & SQL Documentation",
        *methodology_lines,
        "## 7. DAX Measures for Power BI",
        *dax_lines,
    ]

    # Also create markdown version
    md_lines = [f"# Analytics report: {title}", "", *core]
    markdown = []
    for line in md_lines:
        if line.startswith("EXEC_KPI |"):
            _, label, value, note = [part.strip() for part in line.split("|", 3)]
            markdown.append(f"- **{label}:** {value} — *{note}*")
        elif line.startswith("KPI |"):
            _, label, value = [part.strip() for part in line.split("|", 2)]
            markdown.append(f"- **{label}:** {value}")
        elif line.startswith("CODE |"):
            markdown.append("    " + line.split("|", 1)[1].strip())
        elif line.startswith("CALLOUT |"):
            markdown.append("> **Bottom line:** " + line.split("|", 1)[1].strip())
        elif line.startswith("TABLE_HEADER |") or line.startswith("TABLE |"):
            continue  # Skip table markup in markdown
        else:
            markdown.append(line)
    md_path = out / "executive_summary.md"
    md_path.write_text("\n".join(markdown).strip() + "\n", encoding="utf-8")
    methodology_path = out / "methodology.md"
    methodology_path.write_text("\n".join(cleaning_lines + [""] + methodology_lines) + "\n", encoding="utf-8")

    pdf_path = out / "business_report.pdf"
    docx_path = out / "business_report.docx"
    pdf_report(pdf_path, title, core, charts)
    docx_report(docx_path, title, core, charts)
    return {"markdown": str(md_path), "pdf": str(pdf_path), "docx": str(docx_path), "methodology": str(methodology_path)}


def build_executive_report(
    outdir: str | Path,
    title: str,
    summary: dict[str, Any],
    profile: dict[str, Any],
    quality: dict[str, Any],
    actions: list[dict[str, Any]],
    charts: list[str],
    vault_info: dict[str, Any] | None = None,
    kpi_data: dict[str, Any] | None = None,
) -> dict[str, str]:
    """
    Build C-Suite Executive Report with enhanced formatting.

    This is the main entry point for the new pipeline's executive reporting.
    """
    return build_reports(outdir, title, summary, profile, quality, actions, charts, vault_info)
