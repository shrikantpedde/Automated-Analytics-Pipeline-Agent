from __future__ import annotations

from typing import Any
import math
import re

try:
    import duckdb
except Exception:
    duckdb = None  # type: ignore


def _is_numeric_type(dtype: str) -> bool:
    return any(tok in dtype.upper() for tok in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "HUGEINT"))


def _identifier_like(name: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", str(name).casefold())
    words = set(re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(name)).casefold()))
    return bool(
        words.intersection({"id", "uuid", "guid", "key", "code", "zip", "postal", "phone", "sku", "invoice", "port", "protocol", "status"})
        or normalized in {"id", "uuid", "guid", "key", "code", "sku", "zipcode", "postalcode", "postcode"}
        or normalized.endswith((
            "customerid", "orderid", "productid", "userid", "invoiceid", "transactionid",
            "recordid", "accountid", "employeeid", "vendorid", "storeid", "sessionid",
            "eventid", "rowid", "lineid", "customerkey", "productkey", "orderkey",
        ))
    )


def numeric_correlation_analysis(
    con: Any,
    table: str,
    columns: list[dict[str, str]],
    quote_identifier: Any,
) -> dict[str, Any]:
    """
    Compute Pearson correlation coefficients between numeric columns in a table.

    Args:
        con: DuckDB connection
        table: Table name to analyze
        columns: List of column dicts with 'name' and 'type' keys
        quote_identifier: Function to safely quote identifiers

    Returns:
        Dictionary with correlation pairs, columns analyzed, and any warnings
    """
    result: dict[str, Any] = {
        "pairs": [],
        "columns": [],
        "warnings": [],
    }

    # Filter for numeric columns
    numeric_columns = [
        col for col in columns
        if _is_numeric_type(str(col.get("type", ""))) and not _identifier_like(str(col.get("name", "")))
    ]

    if len(numeric_columns) < 2:
        result["warnings"].append("Need at least 2 numeric columns for correlation analysis")
        return result

    qi = quote_identifier
    table_q = qi(table)
    variance_sql = "SELECT " + ", ".join(
        f"VAR_SAMP({qi(str(column['name']))})" for column in numeric_columns
    ) + f" FROM {table_q}"
    try:
        variances = con.execute(variance_sql).fetchone() or ()
    except Exception as exc:
        result["warnings"].append(f"Numeric variance ranking failed: {exc}")
        return result

    ranked = []
    for column, variance in zip(numeric_columns, variances):
        if variance is None:
            continue
        value = float(variance)
        if math.isfinite(value):
            ranked.append((value, str(column["name"])))
    col_names = [name for _, name in sorted(ranked, key=lambda item: item[0], reverse=True)[:15]]
    result["columns"] = col_names
    if len(col_names) < 2:
        result["warnings"].append("Need at least 2 non-identifier numeric columns with variance for correlation analysis")
        return result

    pairs = [(col_a, col_b) for index, col_a in enumerate(col_names) for col_b in col_names[index + 1:]]
    expressions: list[str] = []
    for index, (col_a, col_b) in enumerate(pairs):
        a_q, b_q = qi(col_a), qi(col_b)
        expressions.extend((
            f"CORR({a_q}, {b_q}) AS corr_{index}",
            f"COUNT(*) FILTER (WHERE {a_q} IS NOT NULL AND {b_q} IS NOT NULL) AS n_{index}",
        ))
    try:
        aggregate = con.execute(f"SELECT {', '.join(expressions)} FROM {table_q}").fetchone() or ()
    except Exception as exc:
        result["warnings"].append(f"Batched correlation analysis failed: {exc}")
        return result

    for index, (col_a, col_b) in enumerate(pairs):
        pearson_value, paired_count = aggregate[index * 2:index * 2 + 2]
        if pearson_value is None:
            continue
        pearson_r = float(pearson_value)
        n = int(paired_count or 0)
        if n < 2 or not math.isfinite(pearson_r):
            continue
        pairs_data = {
            "x": col_a,
            "y": col_b,
            "pearson_r": pearson_r,
            "n": n,
            "paired_rows": n,
        }
        if abs(pearson_r) >= 0.7:
            pairs_data["strength"] = "strong"
        elif abs(pearson_r) >= 0.3:
            pairs_data["strength"] = "moderate"
        else:
            pairs_data["strength"] = "weak"
        pairs_data["direction"] = "positive" if pearson_r > 0 else "negative" if pearson_r < 0 else "none"
        result["pairs"].append(pairs_data)

    # Sort by absolute correlation descending
    result["pairs"].sort(key=lambda p: abs(p.get("pearson_r", 0)), reverse=True)

    return result


def formula_methodology_lines(
    correlation_analysis: dict[str, Any],
    context: dict[str, Any],
) -> list[str]:
    """
    Generate methodology documentation lines for the report.

    Args:
        correlation_analysis: Result from numeric_correlation_analysis
        context: Dictionary with keys:
            - quality: Table quality metrics
            - outlier_summary: Outlier detection results
            - relationships: Applied relationships
            - business_analysis: Business analysis results

    Returns:
        List of methodology lines (strings)
    """
    lines: list[str] = []

    lines.append("### Analytical Methodology")
    lines.append("")
    lines.append("This section documents the deterministic, reproducible analytical methods applied in this run.")
    lines.append("")

    # 1. Data Quality & Cleaning
    lines.append("### 1. Data Quality & Cleaning")
    lines.append("")
    quality = context.get("quality", {})
    if quality:
        total_tables = len(quality)
        total_rows_raw = sum(q.get("raw_rows", 0) for q in quality.values())
        total_rows_clean = sum(q.get("cleaned_rows", 0) for q in quality.values())
        avg_retention = sum(q.get("retention", 1.0) for q in quality.values()) / total_tables if total_tables else 1.0

        lines.append(f"- **Tables processed**: {total_tables}")
        lines.append(f"- **Raw rows**: {total_rows_raw:,}")
        lines.append(f"- **Cleaned rows**: {total_rows_clean:,}")
        lines.append(f"- **Average retention**: {avg_retention:.1%}")
        lines.append("")

        # Cleaning rules applied
        lines.append("**Cleaning rules (deterministic, no canonical-table imputation):**")
        lines.append("- Trim whitespace from text columns and convert empty strings to NULL")
        lines.append("- Remove completely empty rows (all columns NULL)")
        lines.append("- Remove duplicate rows only when an explicit row-level key repeats or exact records overlap across source sheets; retain repeated rows within a source when no key establishes duplication")
        lines.append("- Text standardization: collapse internal whitespace, consistent casing where applicable")
        lines.append("- Numeric parsing: remove currency symbols, commas; convert when ≥95% parseable")
        lines.append("- Date parsing: try multiple formats; convert when ≥80% parseable")
        lines.append("- Missing values remain NULL in the canonical analysis table; aggregates report their observed non-null population rather than substituting mean, median, or mode values.")
        lines.append("")

    # 2. Schema Validation & Relationship Detection
    lines.append("### 2. Schema Validation & Relationship Detection")
    lines.append("")
    relationships = context.get("relationships", [])
    lines.append(f"- **Validated many-to-one relationships**: {len(relationships)}")
    lines.append("- Each relationship validated for:")
    lines.append("  - Dimension key uniqueness (primary key is unique and non-null)")
    lines.append("  - Foreign key coverage (percentage of fact keys that match)")
    lines.append("  - Only relationships with >0% FK coverage are applied")
    lines.append("")

    # Show relationship summary
    if relationships:
        for rel in relationships:
            coverage = rel.get("fkValueCoverage", 0)
            lines.append(f"  - {rel.get('fromTable', '')}.{rel.get('fromColumn', '')} → "
                        f"{rel.get('toTable', '')}.{rel.get('toColumn', '')} "
                        f"(FK coverage: {coverage:.1%})")
        lines.append("")

    # 3. Numeric Correlation Analysis
    lines.append("### 3. Numeric Correlation Analysis")
    lines.append("")
    pairs = correlation_analysis.get("pairs", [])
    if pairs:
        lines.append(f"- **Numeric columns analyzed**: {', '.join(correlation_analysis.get('columns', []))}")
        lines.append(f"- **Pairs evaluated**: {len(pairs)}")
        lines.append("")
        lines.append("**Top correlations (|r| ≥ 0.3):**")

        strong_pairs = [p for p in pairs if abs(p.get("pearson_r", 0)) >= 0.3]
        if strong_pairs:
            for p in strong_pairs[:10]:  # Top 10
                r = p.get("pearson_r", 0)
                strength = p.get("strength", "")
                direction = p.get("direction", "")
                lines.append(f"  - {p.get('x', '')} ↔ {p.get('y', '')}: r = {r:.3f} "
                           f"({strength} {direction}, n={p.get('n', 0)})")
        else:
            lines.append("  No correlations with |r| ≥ 0.3 found.")
        lines.append("")
    else:
        lines.append("- No numeric columns available for correlation analysis")
        lines.append("")

    # 4. Outlier Detection (IQR method)
    lines.append("### 4. Outlier Detection (IQR Method)")
    lines.append("")
    outlier_summary = context.get("outlier_summary", {})
    flagged_rows = outlier_summary.get("flagged_rows", 0)
    columns_flagged = outlier_summary.get("columns", [])

    lines.append(f"- **Method**: Tukey's fences (IQR × 1.5)")
    lines.append(f"- **Total flagged values**: {flagged_rows:,}")
    lines.append(f"- **Columns with outliers**: {len(columns_flagged)}")
    lines.append("- **Action**: Outliers are FLAGGED but RETAINED; not removed automatically")
    lines.append("")

    if columns_flagged:
        lines.append("**Top outlier columns:**")
        for col in columns_flagged[:5]:
            lines.append(f"  - {col.get('table', '')}.{col.get('column', '')}: "
                        f"{col.get('flagged_rows', 0):,} flagged ({col.get('flagged_percent', 0):.2f}%)")
        lines.append("")

    # 5. Business Analysis Framework
    lines.append("### 5. Business Analysis Framework")
    lines.append("")
    business = context.get("business_analysis", {})
    kpis = business.get("kpis", {})
    if kpis:
        lines.append("**Key Performance Indicators computed:**")
        for k, v in kpis.items():
            if v is not None:
                lines.append(f"  - {k}: {v}")
        lines.append("")

    findings = business.get("findings", [])
    if findings:
        lines.append("**Key findings:**")
        for f in findings[:5]:
            lines.append(f"  - {f}")
        lines.append("")

    recommendations = business.get("recommendations", [])
    if recommendations:
        lines.append("**Recommendations:**")
        for r in recommendations[:5]:
            lines.append(f"  - {r}")
        lines.append("")

    # 6. Impact/Effort Matrix
    lines.append("### 6. Impact/Effort Prioritization")
    lines.append("")
    lines.append("**High Impact / Low Effort:**")
    lines.append("- Fix data quality issues at source (trimming, null tokens)")
    lines.append("- Add foreign key constraints in source systems")
    lines.append("- Standardize date formats upstream")
    lines.append("")
    lines.append("**High Impact / High Effort:**")
    lines.append("- Build automated data quality monitoring")
    lines.append("- Implement master data management for key dimensions")
    lines.append("- Create data contracts between producers and consumers")
    lines.append("")
    lines.append("**Low Impact / Low Effort:**")
    lines.append("- Add column descriptions to data dictionary")
    lines.append("- Schedule periodic correlation re-evaluation")
    lines.append("")
    lines.append("**Low Impact / High Effort:**")
    lines.append("- Full schema migration to typed schema")
    lines.append("- Implement real-time anomaly detection")
    lines.append("")

    # 7. Limitations & Assumptions
    lines.append("### 7. Limitations & Assumptions")
    lines.append("")
    lines.append("- **Correlation ≠ Causation**: Pearson correlation measures linear association only")
    lines.append("- **Sample bias**: Analysis uses available data; may not represent full population")
    lines.append("- **Deterministic cleaning**: No ML imputation or probabilistic matching")
    lines.append("- **Join semantics**: LEFT JOIN preserves all fact rows; unmatched dimension keys become NULL")
    lines.append("- **Retention gate**: Tables below threshold are flagged but not excluded")
    lines.append("- **No time-series modeling**: Trend detection is descriptive, not predictive")
    lines.append("")

    lines.append("---")
    lines.append("*This methodology is reproducible: same inputs → same outputs. No random seeds, no LLM inference in analytical computations.*")
    lines.append("")

    return lines
