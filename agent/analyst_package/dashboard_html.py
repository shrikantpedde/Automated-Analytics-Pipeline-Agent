"""Self-contained interactive HTML dashboard (no CDN, no external requests).

The page embeds a compact pre-aggregated "cube" (period x up to 3 dimensions) and recomputes
every KPI and chart in the browser when a filter changes, so the numbers always agree with each
other. All data is embedded as JSON and rendered with textContent (never innerHTML) so values
from the upload can never inject markup.
"""
from __future__ import annotations

from contextlib import ExitStack
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .context import PackageContext
from .dashboard_payload import create_dashboard_payload
from .engine import as_jsonable, fmt_num, fmt_pct, label
from .presentation import dashboard_dimensions
from agent.config import open_duckdb_connection
from agent.insights import strategic_memo_fields

MAX_CUBE_ROWS = 100_000
TOP_VALUES = 12


def _build_cube_duckdb(ctx: PackageContext, metrics_registry: dict[str, Any]) -> dict[str, Any] | None:
    """Aggregate the full dashboard cube in DuckDB and return only bounded groups."""
    source_path = getattr(ctx, "data_source_path", None)
    if not source_path or not Path(source_path).is_file():
        return None

    import duckdb
    from agent.sql_utils import qi, ql

    path = Path(source_path)
    source = (
        f"read_parquet({ql(str(path))})" if path.suffix.casefold() == ".parquet"
        else f"read_csv_auto({ql(str(path))}, header=true, parallel=true, null_padding=false, sample_size=20480)"
    )
    a, fields = ctx.analysis, ctx.analysis.fields
    dashboard_frame = getattr(ctx, "dashboard_frame", None)
    df = dashboard_frame if dashboard_frame is not None else ctx.frame
    ts = a.timeseries if isinstance(a.timeseries, dict) else {}
    from ..domains.legacy_olist_adapter import geo_shares_from_registry
    country = geo_shares_from_registry(metrics_registry)
    period_rows = (metrics_registry.get("periods") or {}).get("values") or []
    country_dimension = country.get("dimension")
    dims = dashboard_dimensions(
        df,
        ([country_dimension] if country_dimension in df.columns else []) + list(fields.dims),
    )

    spill_base = path.parent / ".duckdb_tmp"
    stack = ExitStack()
    connection = stack.enter_context(
        open_duckdb_connection(
            temp_directory=spill_base,
            preserve_insertion_order=False,
        )
    )
    try:
        schema = connection.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()
        type_by_name = {str(row[0]): str(row[1]).upper() for row in schema}
        metric = str(fields.metric) if fields.metric and fields.metric in type_by_name else None
        date = str(fields.date) if fields.date and fields.date in type_by_name and (ts.get("available") or period_rows) else None
        metric_q = qi(metric) if metric else None
        date_q = qi(date) if date else None
        metric_type = type_by_name.get(metric, "") if metric else ""
        date_type = type_by_name.get(date, "") if date else ""
        metric_expr = (
            metric_q if any(token in metric_type for token in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "HUGEINT"))
            else f"TRY_CAST({metric_q} AS DOUBLE)" if metric_q else None
        )
        date_expr = (
            f"CAST({date_q} AS TIMESTAMP)" if any(token in date_type for token in ("DATE", "TIME", "TIMESTAMP"))
            else f"TRY_CAST({date_q} AS TIMESTAMP)" if date_q else None
        )
        grain = str(ts.get("grain") or "M")
        unit = {"D": "day", "W": "week", "M": "month", "Q": "quarter", "Y": "year", "A": "year"}.get(grain.upper(), "month")
        period_expr = f"DATE_TRUNC('{unit}', {date_expr})" if date_expr else "'All'"

        def _dim_value_sql(dimension: str) -> str:
            dtype_u = str(type_by_name.get(dimension, "") or "").upper()
            if any(tok in dtype_u for tok in ("DOUBLE", "FLOAT", "REAL", "DECIMAL")):
                return f"COALESCE(NULLIF(TRIM(CAST(ROUND(TRY_CAST({qi(dimension)} AS DOUBLE), 1) AS VARCHAR)), ''), '(missing)')"
            return f"COALESCE(NULLIF(TRIM(CAST({qi(dimension)} AS VARCHAR)), ''), '(missing)')"

        dim_specs: list[tuple[str, list[str]]] = []
        for dimension in dims:
            distinct, non_null = connection.execute(
                f"SELECT COUNT(DISTINCT {qi(dimension)}), COUNT({qi(dimension)}) FROM {source}"
            ).fetchone()
            if int(distinct or 0) > 500 and non_null and int(distinct) / int(non_null) > 0.5:
                continue
            dimension_expr = _dim_value_sql(dimension)
            if country.get("dimension") == dimension and country.get("values"):
                keep = [str(item.get("label")) for item in country["values"][:TOP_VALUES]]
            else:
                weight = f"SUM(ABS(CASE WHEN {metric_expr} IS NOT NULL AND isfinite(CAST({metric_expr} AS DOUBLE)) THEN CAST({metric_expr} AS DOUBLE) ELSE 0 END))" if metric_expr else "COUNT(*)"
                ranked_values = connection.execute(
                    f"SELECT {dimension_expr} AS dimension_value, {weight} AS weight "
                    f"FROM {source} GROUP BY 1 ORDER BY weight DESC, dimension_value LIMIT {TOP_VALUES}"
                ).fetchall()
                keep = [str(row[0]) for row in ranked_values]
            dim_specs.append((dimension, keep))

        def dimension_sql(spec: tuple[str, list[str]]) -> str:
            dimension, keep = spec
            value = _dim_value_sql(dimension)
            clauses = " ".join(f"WHEN {ql(item)} THEN {index}" for index, item in enumerate(keep))
            return f"CASE {value} {clauses} ELSE {len(keep)} END"

        def group_count(specs: list[tuple[str, list[str]]], dated: bool) -> int:
            expressions = ([period_expr] if date_expr and dated else []) + [dimension_sql(item) for item in specs]
            where = f"WHERE {date_expr} IS NOT NULL" if date_expr and dated else f"WHERE {date_expr} IS NULL" if date_expr else ""
            group_by = ", ".join(str(index) for index in range(1, len(expressions) + 1))
            if not expressions:
                return int(connection.execute(f"SELECT COUNT(*) FROM {source}").fetchone()[0] or 0)
            query = f"SELECT COUNT(*) FROM (SELECT {', '.join(expressions)} FROM {source} {where} GROUP BY {group_by}) grouped"
            return int(connection.execute(query).fetchone()[0] or 0)

        while len(dim_specs) > 0 and group_count(dim_specs, True) > MAX_CUBE_ROWS:
            dim_specs.pop()

        labels_full = [str(item.get("period") or item.get("label") or "") for item in period_rows]
        partial = [
            bool(item.get("excluded_from_growth", str(item.get("status") or "").casefold() in {
                "partial", "incomplete", "sparse", "no_observations",
            }))
            for item in period_rows
        ]
        if not date_expr:
            labels_full, partial = [], []
        elif not labels_full:
            raw_periods = connection.execute(
                f"SELECT DISTINCT {period_expr} AS period_start FROM {source} WHERE {date_expr} IS NOT NULL ORDER BY 1"
            ).fetchall()
            labels_full = [str(pd.Period(pd.Timestamp(row[0]), freq=grain)) for row in raw_periods]
            partial = [False] * len(labels_full)
        period_index = {period: index for index, period in enumerate(labels_full)}

        def aggregate_rows(specs: list[tuple[str, list[str]]], dated: bool) -> list[list[Any]]:
            expressions = ([period_expr] if date_expr and dated else []) + [dimension_sql(item) for item in specs]
            where = f"WHERE {date_expr} IS NOT NULL" if date_expr and dated else f"WHERE {date_expr} IS NULL" if date_expr else ""
            if metric_expr:
                finite_metric = f"{metric_expr} IS NOT NULL AND isfinite(CAST({metric_expr} AS DOUBLE))"
                value_expression = f"COALESCE(SUM(CASE WHEN {finite_metric} THEN CAST({metric_expr} AS DOUBLE) ELSE 0.0 END), 0.0)"
                non_null_expression = f"COUNT(*) FILTER (WHERE {finite_metric})"
            else:
                value_expression = "COUNT(*)"
                non_null_expression = "COUNT(*)"
            group_by = ", ".join(str(index) for index in range(1, len(expressions) + 1))
            select = ", ".join(expressions)
            query = (
                f"SELECT {select}{', ' if select else ''}{value_expression} AS val, COUNT(*) AS n, "
                f"{non_null_expression} AS nn FROM {source} {where} "
                + (f"GROUP BY {group_by} " if group_by else "")
                + (f"ORDER BY {group_by}" if group_by else "")
            )
            rows = connection.execute(query).fetchall()
            encoded: list[list[Any]] = []
            for row in rows:
                values = list(row)
                if date_expr and dated:
                    period = str(pd.Period(pd.Timestamp(values.pop(0)), freq=grain))
                    index = period_index.get(period)
                    if index is None:
                        index = len(labels_full)
                        labels_full.append(period)
                        partial.append(False)
                        period_index[period] = index
                    values.insert(0, index)
                encoded.append([int(value) for value in values[:-3]] + [_clean_num(values[-3]), int(values[-2]), int(values[-1])])
            return encoded

        rows = aggregate_rows(dim_specs, True) if date_expr else []
        undated_rows = aggregate_rows(dim_specs, False)
        dim_meta = [
            {"key": dimension, "label": label(dimension), "values": [*keep, "Other"] if len(keep) >= TOP_VALUES else keep}
            for dimension, keep in dim_specs
        ]
        # The SQL's ELSE bucket always has an index; expose it only when the source has values beyond the top set.
        for index, (dimension, keep) in enumerate(dim_specs):
            exclusion_values = ", ".join(ql(item) for item in keep) or "NULL"
            has_other = connection.execute(
                f"SELECT COUNT(*) FROM {source} WHERE COALESCE(NULLIF(TRIM(CAST({qi(dimension)} AS VARCHAR)), ''), '(missing)') NOT IN ({exclusion_values})"
            ).fetchone()[0]
            if not has_other:
                dim_meta[index]["values"] = keep
        is_mixed_unconverted = bool(metrics_registry.get("mixed_currency") and not metrics_registry.get("fx_converted"))
        metric_total = ((metrics_registry.get("canonical_revenue") or {}).get("value"))
        if metric_total is None and not is_mixed_unconverted:
            aggregation = str(getattr(fields, "metric_agg", "sum") or "sum").casefold()
            if metric_expr and aggregation == "mean":
                metric_total = connection.execute(f"SELECT AVG({metric_expr}) FILTER (WHERE {metric_expr} IS NOT NULL AND isfinite(CAST({metric_expr} AS DOUBLE))) FROM {source}").fetchone()[0]
            elif metric_expr:
                metric_total = connection.execute(f"SELECT SUM({metric_expr}) FILTER (WHERE {metric_expr} IS NOT NULL AND isfinite(CAST({metric_expr} AS DOUBLE))) FROM {source}").fetchone()[0]
            else:
                metric_total = connection.execute(f"SELECT COUNT(*) FROM {source}").fetchone()[0]
        source_rows = int(connection.execute(f"SELECT COUNT(*) FROM {source}").fetchone()[0] or 0)
        missing_date_rows = int(connection.execute(f"SELECT COUNT(*) FROM {source} WHERE {date_expr} IS NULL").fetchone()[0] or 0) if date_expr else 0
        order_unique = False
        if fields.order and fields.order in type_by_name:
            order_q = qi(fields.order)
            distinct_orders, order_rows = connection.execute(f"SELECT COUNT(DISTINCT {order_q}), COUNT(*) FROM {source}").fetchone()
            order_unique = bool(order_rows and distinct_orders >= 0.999 * order_rows)
        # A registry may describe periods from another uploaded table. The
        # dashboard cube must only expose labels for periods present in this
        # selected source, and all period metadata arrays must stay aligned.
        period_labels = [
            str(
                period_rows[index].get("label")
                or period_rows[index].get("period")
                or period
            )
            if index < len(period_rows) and isinstance(period_rows[index], dict)
            else period
            for index, period in enumerate(labels_full)
        ]
        partial = (partial[:len(labels_full)] + [False] * max(0, len(labels_full) - len(partial)))
        return {
            "periods": labels_full,
            "period_labels": period_labels,
            "fiscal_years": [
                str(period_rows[index].get("fiscal_year") or "")
                if index < len(period_rows) and isinstance(period_rows[index], dict)
                else ""
                for index in range(len(labels_full))
            ],
            "fiscal_calendar": (metrics_registry.get("periods") or {}).get("fiscal_calendar"),
            "fiscal_year_start_month": int((metrics_registry.get("periods") or {}).get("fiscal_year_start_month") or 1),
            "partial": partial,
            "dims": dim_meta,
            "rows": rows,
            "undated_rows": undated_rows,
            "missing_date_rows": missing_date_rows,
            "all_time_value": _clean_num(float(metric_total)) if metric_total is not None else None,
            "all_time_rows": source_rows,
            "order_unique": order_unique,
            "grain": ts.get("grain_name", "Period") if date_expr else "Period",
            "has_time": bool(date_expr),
        }
    finally:
        stack.close()


def _safe_json(obj: Any) -> str:
    def default(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        return str(o)
    return json.dumps(as_jsonable(obj), default=default, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _clean_num(x: float) -> float:
    return 0.0 if x is None or not np.isfinite(x) else round(float(x), 4)


def _build_cube_uncached(ctx: PackageContext) -> dict[str, Any]:
    from .metrics_registry import metrics_registry_for
    metrics_registry = metrics_registry_for(ctx)
    full_cube = _build_cube_duckdb(ctx, metrics_registry)
    if full_cube is not None:
        return full_cube
    registry_periods = (metrics_registry.get("periods") or {}).get("values") or []
    a = ctx.analysis
    f = a.fields
    dashboard_frame = getattr(ctx, "dashboard_frame", None)
    df = dashboard_frame if dashboard_frame is not None else ctx.frame
    ts = a.timeseries
    from ..domains.legacy_olist_adapter import geo_shares_from_registry
    country_dimension = geo_shares_from_registry(metrics_registry).get("dimension")
    dims = dashboard_dimensions(
        df,
        ([country_dimension] if country_dimension in df.columns else []) + list(f.dims),
    )

    # Keep rows without a usable timestamp in a separate aggregate. They belong in all-time
    # totals and all-time dimension charts, but must never be plotted as an invented period.
    if f.date and ts.get("available"):
        grain = ts["grain"]
        per = df[f.date].dt.to_period(grain)
        labels_full = [str(p) for p in ts["series"].index]
        if registry_periods and len(registry_periods) == len(labels_full):
            labels_full = [str(item.get("period") or labels_full[i]) for i, item in enumerate(registry_periods)]
            partial = [item.get("status") == "partial" for item in registry_periods]
        else:
            partial = [bool(x) for x in ts["series"]["excluded_from_growth"].tolist()]
        pidx = per.map({p: i for i, p in enumerate(ts["series"].index)})
        mask = pidx.notna()
    else:
        labels_full, partial = ["All"], [False]
        pidx = pd.Series(0, index=df.index)
        mask = pd.Series(True, index=df.index)

    # Dimension values: top N by metric (or rows) plus an "Other" bucket.
    dim_meta, dim_idx = [], []
    for d in dims:
        values_by_row = df[d].astype("string").fillna("(missing)")
        weight = df[f.metric].abs().fillna(0) if f.metric else pd.Series(1.0, index=df.index)
        order = weight.groupby(values_by_row).sum().sort_values(ascending=False)
        geo_shares = geo_shares_from_registry(metrics_registry)
        if geo_shares.get("dimension") == d and geo_shares.get("values"):
            registered_names = [str(item.get("label")) for item in geo_shares["values"]]
            keep = [name for name in registered_names if name in order.index][:TOP_VALUES]
        else:
            keep = list(order.index[:TOP_VALUES])
        values = keep + (["Other"] if len(order) > TOP_VALUES else [])
        lookup = {v: i for i, v in enumerate(keep)}
        other_i = len(keep)
        dim_idx.append(values_by_row.map(lambda v, lookup=lookup, o=other_i: lookup.get(v, o)).astype(int))
        dim_meta.append({"key": d, "label": label(d), "values": [str(v) for v in values]})

    metric = (pd.to_numeric(df[f.metric], errors="coerce").replace([np.inf, -np.inf], np.nan)
              if f.metric else pd.Series(1.0, index=df.index))
    base = pd.DataFrame(
        {"p": pidx, "val": metric.fillna(0.0), "n": 1, "nn": metric.notna().astype(int)},
        index=df.index,
    )
    for i, indices in enumerate(dim_idx):
        base[f"d{i}"] = indices
    dated_work = base.loc[mask].copy()
    undated_work = base.loc[~mask].copy()

    def aggregate(work: pd.DataFrame, group_keys: list[str]) -> pd.DataFrame:
        if work.empty:
            return pd.DataFrame(columns=[*group_keys, "val", "n", "nn"])
        if group_keys:
            return (
                work.groupby(group_keys, observed=True)
                .agg(val=("val", "sum"), n=("n", "sum"), nn=("nn", "sum"))
                .reset_index()
            )
        return pd.DataFrame({
            "val": [work["val"].sum()],
            "n": [work["n"].sum()],
            "nn": [work["nn"].sum()],
        })

    date_keys = ["p"] + [f"d{i}" for i in range(len(dims))]
    undated_keys = [f"d{i}" for i in range(len(dims))]
    cube = aggregate(dated_work, date_keys)
    undated_cube = aggregate(undated_work, undated_keys)
    while len(cube) > MAX_CUBE_ROWS and dims:  # Too granular: drop the least important dimension.
        dims.pop()
        dim_meta.pop()
        drop_column = f"d{len(dims)}"
        dated_work = dated_work.drop(columns=[drop_column])
        undated_work = undated_work.drop(columns=[drop_column])
        date_keys = ["p"] + [f"d{i}" for i in range(len(dims))]
        undated_keys = [f"d{i}" for i in range(len(dims))]
        cube = aggregate(dated_work, date_keys)
        undated_cube = aggregate(undated_work, undated_keys)

    def encode_rows(frame: pd.DataFrame, columns: list[str], index_count: int) -> list[list[Any]]:
        encoded = []
        for record in frame[columns].itertuples(index=False, name=None):
            encoded.append(
                [int(value) for value in record[:index_count]]
                + [_clean_num(record[-3]), int(record[-2]), int(record[-1])]
            )
        return encoded

    date_columns = ["p", *[f"d{i}" for i in range(len(dims))], "val", "n", "nn"]
    undated_columns = [*[f"d{i}" for i in range(len(dims))], "val", "n", "nn"]
    rows = encode_rows(cube, date_columns, 1 + len(dims))
    undated_rows = encode_rows(undated_cube, undated_columns, len(dims))

    period_labels = [
        str(registry_periods[i].get("label") or labels_full[i])
        if i < len(registry_periods) else labels_full[i]
        for i in range(len(labels_full))
    ]
    if f.metric:
        metric_values = pd.to_numeric(df[f.metric], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if f.metric_agg == "sum":
            all_time_value = metric_values.sum(min_count=1)
        else:
            all_time_value = metric_values.mean()
        all_time_value = _clean_num(float(all_time_value)) if pd.notna(all_time_value) else None
    else:
        all_time_value = len(df)
    canonical_value = ((metrics_registry.get("canonical_revenue") or {}).get("value"))
    if canonical_value is not None:
        all_time_value = _clean_num(float(canonical_value))

    order_unique = bool(f.order and df[f.order].nunique() >= 0.999 * len(df))
    return {
        "periods": labels_full,
        "period_labels": period_labels,
        "partial": partial,
        "dims": dim_meta,
        "rows": rows,
        "undated_rows": undated_rows,
        "missing_date_rows": int((~mask).sum()) if ts.get("available") else 0,
        "all_time_value": all_time_value,
        "all_time_rows": int(len(df)),
        "order_unique": order_unique,
        "grain": ts.get("grain_name", "Period") if ts.get("available") else "Period",
        "has_time": bool(ts.get("available")),
    }


def build_cube(ctx: PackageContext) -> dict[str, Any]:
    """Build the bounded dashboard rollup once per package context."""
    with ctx.dashboard_cube_lock:
        if ctx.dashboard_cube is None:
            ctx.dashboard_cube = _build_cube_uncached(ctx)
        return ctx.dashboard_cube

def _table(headers: list[str], rows: list[list[str]], cls: str = "") -> str:
    head = "".join(f"<th scope='col'>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<div class='tbl-wrap'><table class='{cls}'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _chip(text: str, kind: str) -> str:
    icon = {"good": "✔", "warn": "▲", "bad": "✖", "info": "●"}[kind]
    return f"<span class='chip {kind}'><span aria-hidden='true'>{icon}</span> {html.escape(text)}</span>"


def _static_sections(ctx: PackageContext) -> dict[str, str]:
    a = ctx.analysis
    f = a.fields
    out: dict[str, str] = {}
    # insights
    items = (ctx.insights + ctx.extra_insights)[:12]
    out["insights"] = "".join(
        f"<li><div class='ins-h'><span class='tag'>{html.escape(i['category'])}</span><strong>{html.escape(i['title'])}</strong></div>"
        f"<p>{html.escape(i['finding'])}</p><p class='sowhat'><span>So what:</span> {html.escape(i['so_what'])}</p></li>" for i in items)
    # recommendations
    kinds = {"High": "good", "Medium": "warn", "Low": "info"}
    efk = {"Low": "good", "Medium": "warn", "High": "bad"}
    out["recs"] = _table(
        ["#", "Recommendation", "Impact", "Effort", "Owner", "KPI to track"],
        [[str(r["priority"]), f"<strong>{html.escape(r['title'])}</strong><br><span class='muted'>{html.escape(r['action'])}</span>",
          _chip(r["impact"], kinds[r["impact"]]), _chip(r["effort"], efk[r["effort"]]), html.escape(r["owner"]), html.escape(r["kpi_to_track"])]
         for r in ctx.recommendations], "recs")
    # data quality
    sc = ctx.scorecard
    if not sc.empty:
        def dq(v: float) -> str:
            return _chip(f"{v:.1f}", "good" if v >= 95 else "warn" if v >= 85 else "bad")
        out["dq"] = _table(["Table", "Rows raw → clean", "Completeness", "Validity", "Uniqueness", "Consistency", "Score before", "Score after"],
                           [[html.escape(str(r.table)), f"{int(r.rows_raw):,} → {int(r.rows_clean):,}", f"{r.completeness_before:.1%} → {r.completeness_after_native:.1%}",
                             f"{r.validity_before:.1%} → {r.validity_after:.1%}", f"{r.uniqueness_before:.1%} → {r.uniqueness_after:.1%}", f"{r.consistency_before:.1%} → 100%*",
                             dq(r.dq_score_before), dq(r.dq_score_after)] for r in sc.itertuples()])
    iss = ctx.issues
    if not iss.empty:
        sev = {"High": "bad", "Medium": "warn", "Low": "info"}
        out["issues"] = _table(["ID", "Severity", "Category", "Where", "Issue", "Follow-up"],
                               [[html.escape(r.issue_id), _chip(r.severity, sev.get(r.severity, "info")), html.escape(r.category), html.escape(f"{r.table}.{r.column}"),
                                 html.escape(r.description), html.escape(r.recommended_follow_up)] for r in iss.head(12).itertuples()])
    # crosstab heat table
    c = a.cross
    if c is not None:
        t = c["table"]
        mx = float(np.nanmax(t.to_numpy(dtype=float))) or 1.0
        head = "<th></th>" + "".join(f"<th scope='col'>{html.escape(str(x))}</th>" for x in t.columns)
        body = ""
        for idx, row in t.iterrows():
            cells = ""
            for v in row:
                if pd.isna(v):
                    cells += "<td class='na'>–</td>"
                else:
                    cells += f"<td style='background:color-mix(in srgb,var(--series-1) {max(4, int(70 * v / mx))}%,var(--surface-1))'>{html.escape(fmt_num(v))}</td>"
            body += f"<tr><th scope='row'>{html.escape(str(idx))}</th>{cells}</tr>"
        out["cross"] = f"<div class='tbl-wrap'><table class='heat'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
        out["cross_title"] = f"{label(f.metric)}: {label(c['d1'])} × {label(c['d2'])}"
    # histogram
    d = a.dist
    if d:
        out["hist"] = {"counts": d["hist"]["counts"], "edges": d["hist"]["edges"], "note": d["hist"]["clipped_to"],
                       "median": d["median"], "mean": d["mean"]}
    # RFM
    cu = a.customers
    cohort_payload = ctx.cohort_rfm or {}
    cohort_rfm = cohort_payload.get("rfm") if isinstance(cohort_payload, dict) else None
    if isinstance(cohort_rfm, dict) and cohort_rfm.get("segments"):
        segments = cohort_rfm["segments"]
        out["rfm"] = _table(
            ["Segment", "Customers", "% customers", "% value", "Avg recency (days)", "Avg orders"],
            [[html.escape(str(row.get("segment", ""))), f"{int(row.get('customer_count', 0)):,}",
              f"{float(row.get('customer_share_pct') or 0):.1f}%", f"{float(row.get('revenue_share_pct') or 0):.1f}%",
              f"{float(row.get('average_recency_days') or 0):.0f}", f"{float(row.get('average_frequency_orders') or 0):.2f}"]
             for row in segments],
        )
    elif cu.get("available"):
        seg = cu["segments"]
        out["rfm"] = _table(["Segment", "Customers", "% customers", "% value", "Avg recency (days)", "Avg orders"],
                            [[html.escape(str(i)), f"{int(r.customers):,}", f"{r.customer_share:.1%}", f"{r.revenue_share:.1%}", f"{r.avg_recency_days:.0f}", f"{r.avg_orders:.2f}"] for i, r in seg.iterrows()])

    # Domain tables are written by the active domain plugin before this package runs.
    # Embed concise tables in the self-contained HTML so the dashboard and reports tell the
    # same commerce story without making these summaries depend on a separate CSV download.
    def domain_csv(name: str) -> pd.DataFrame:
        path = ctx.run_dir / name
        if not path.is_file():
            return pd.DataFrame()
        try:
            return pd.read_csv(path).replace({np.nan: None})
        except (OSError, pd.errors.ParserError, UnicodeError):
            return pd.DataFrame()

    category = domain_csv("category_performance.csv")
    if not category.empty and {"category", "gmv", "order_volume", "average_review_score"}.issubset(category.columns):
        ranked = []
        for measure, title, display in (("gmv", "GMV", lambda value: f"{float(value):,.2f}"),
                                        ("order_volume", "Order volume", lambda value: f"{int(value):,}"),
                                        ("average_review_score", "Average review score", lambda value: f"{float(value):.2f}")):
            valid = category.dropna(subset=[measure])
            for ranking, subset in (("Top 10", valid.nlargest(10, measure)), ("Bottom 10", valid.nsmallest(10, measure))):
                ranked.extend([[ranking, title, html.escape(str(row.category)), display(getattr(row, measure))]
                               for row in subset.itertuples(index=False)])
        out["domain_categories"] = _table(["Ranking", "Metric", "Translated category", "Value"], ranked)
        out["domain_categories_title"] = (ctx.chart_titles.get("dimensions") or {}).get("primary_category") or ctx.chart_titles.get("concentration") or ""
        if not out["domain_categories_title"]:
            category_data = category.dropna(subset=["gmv"]).copy()
            category_data["gmv"] = pd.to_numeric(category_data["gmv"], errors="coerce")
            category_data = category_data.dropna(subset=["gmv"])
            if not category_data.empty:
                leader = category_data.loc[category_data["gmv"].idxmax()]
                positive_gmv = float(category_data["gmv"].clip(lower=0).sum())
                share_pct = float(leader["gmv"]) / positive_gmv * 100 if positive_gmv > 0 else None
                share_text = f"{share_pct:.2f}% of translated GMV" if share_pct is not None else "the largest translated GMV"
                out["domain_categories_title"] = f"Protect category value: {leader['category']} contributes {share_text}."
            else:
                out["domain_categories_title"] = "Prioritize product categories using the available performance table."

    freight = domain_csv("freight_economics_by_state.csv")
    if not freight.empty and {"customer_state", "product_revenue", "shipping_revenue", "freight_to_price_ratio"}.issubset(freight.columns):
        product_total = float(pd.to_numeric(freight["product_revenue"], errors="coerce").fillna(0).sum())
        shipping_total = float(pd.to_numeric(freight["shipping_revenue"], errors="coerce").fillna(0).sum())
        total_ratio = shipping_total / product_total if product_total else 0.0
        out["domain_unit_economics"] = _table(
            ["Measure", "Value", "Definition"],
            [["Product revenue (price)", f"{product_total:,.2f}", "Item price, excluding freight"],
             ["Shipping revenue (freight)", f"{shipping_total:,.2f}", "Item freight value, shown separately"],
             ["Freight-to-price ratio", f"{total_ratio:.1%}", "Shipping revenue ÷ product revenue"]])
        freight = freight.sort_values("freight_to_price_ratio", ascending=False).head(10)
        out["domain_freight"] = _table(
            ["Customer state", "Orders", "Product revenue", "Shipping revenue", "Freight / price"],
            [[html.escape(str(row.customer_state)), f"{int(row.orders):,}", f"{float(row.product_revenue):,.2f}",
              f"{float(row.shipping_revenue):,.2f}", f"{float(row.freight_to_price_ratio):.1%}"]
             for row in freight.itertuples(index=False)])

    delivery = domain_csv("delivery_review_impact.csv")
    if not delivery.empty and {"delivery_status", "orders", "average_review_score"}.issubset(delivery.columns):
        out["domain_delivery"] = _table(
            ["Delivery SLA", "Orders", "Average review score", "Average delay (days)"],
            [[html.escape(str(row.delivery_status)), f"{int(row.orders):,}", f"{float(row.average_review_score):.2f}",
              f"{float(row.average_delivery_delay_days):.1f}" if hasattr(row, "average_delivery_delay_days") and pd.notna(row.average_delivery_delay_days) else "—"]
             for row in delivery.itertuples(index=False)])

    cohort = domain_csv("cohort_retention.csv")
    cohort_months = [column for column in cohort.columns if str(column).startswith("month_")]
    if not cohort.empty and "cohort_month" in cohort.columns and cohort_months:
        header = "<th scope='col'>Cohort</th>" + "".join(f"<th scope='col'>{html.escape(str(column).replace('month_', 'Month '))}</th>" for column in cohort_months)
        body_rows = []
        for row in cohort.itertuples(index=False):
            values = row._asdict()
            cells = []
            for column in cohort_months:
                value = values.get(column)
                if value is None or pd.isna(value):
                    cells.append("<td class='na'>–</td>")
                else:
                    pct = max(0, min(100, int(float(value) * 100)))
                    cells.append(f"<td style='background:color-mix(in srgb,var(--series-1) {pct}%,var(--surface-1))'>{float(value):.1%}</td>")
            body_rows.append(f"<tr><th scope='row'>{html.escape(str(values.get('cohort_month', '')))}</th>{''.join(cells)}</tr>")
        out["domain_cohort"] = f"<div class='tbl-wrap'><table class='heat'><thead><tr>{header}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>"
        out["domain_cohort_title"] = str(ctx.chart_titles.get("retention") or "")
        if not out["domain_cohort_title"]:
            retention_values = {}
            for month in (1, 3):
                column = f"month_{month}"
                if column in cohort.columns:
                    observed = pd.to_numeric(cohort[column], errors="coerce").dropna()
                    if not observed.empty:
                        retention_values[month] = float(observed.mean() * 100)
            if retention_values:
                metrics = " and ".join(f"M{month} averages {rate:.2f}%" for month, rate in retention_values.items())
                out["domain_cohort_title"] = f"Improve repeat purchasing: cohort retention {metrics}; prioritize first-month reactivation."
            else:
                out["domain_cohort_title"] = "Review repeat-purchase cohorts before scaling acquisition."

    retention_payload = (ctx.cohort_rfm.get("retention") or {}) if ctx.cohort_rfm else {}
    cohorts = retention_payload.get("cohorts") or []
    if cohorts:
        month_keys = retention_payload.get("month_columns") or [f"M{month}" for month in range(13)]
        month_keys = [str(month) for month in month_keys]
        head = "<th scope='col'>Cohort month</th><th scope='col'>Customers at M0</th>" + "".join(
            f"<th scope='col'>{html.escape(month)}</th>" for month in month_keys
        )
        body_rows = []
        for cohort_row in cohorts:
            active = cohort_row.get("active_customers") or {}
            retention_pct = cohort_row.get("retention_pct") or {}
            cells = []
            for month in month_keys:
                count = active.get(month)
                rate = retention_pct.get(month)
                if count is None and rate is None:
                    cells.append("<td class='na'>–</td>")
                    continue
                display = f"{int(count):,}" if count is not None else "—"
                if rate is not None:
                    display += f" · {float(rate):.2f}%"
                    shade = max(0, min(100, int(float(rate))))
                    cells.append(f"<td style='background:color-mix(in srgb,var(--series-1) {shade}%,var(--surface-1))'>{display}</td>")
                else:
                    cells.append(f"<td>{display}</td>")
            body_rows.append(
                f"<tr><th scope='row'>{html.escape(str(cohort_row.get('cohort_month', '')))}</th>"
                f"<td>{int(cohort_row.get('cohort_size') or 0):,}</td>{''.join(cells)}</tr>"
            )
        out["domain_cohort"] = (
            f"<div class='tbl-wrap'><table class='heat'><thead><tr>{head}</tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody></table></div>"
        )
        out["domain_cohort_title"] = str(ctx.chart_titles.get("retention") or out.get("domain_cohort_title") or "")

    # KPI definitions
    out["kpidefs"] = _table(["KPI", "Value", "Definition"], [[html.escape(k["name"]), f"<strong>{html.escape(k['display'])}</strong>", html.escape(k["definition"])] for k in a.kpis])
    return out


CSS = """
:root{
  color-scheme:dark;
  --font-sans:'Inter',system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
  --font-mono:'JetBrains Mono','SF Mono',Consolas,Menlo,Monaco,monospace;
  --page:#0f172a;
  --surface-1:#1e293b;
  --surface-2:#334155;
  --text:#f8fafc;
  --text-2:#cbd5e1;
  --muted:#94a3b8;
  --grid:#334155;
  --axis:#475569;
  --border:#475569;
  --border-focus:#38bdf8;
  --series-1:#0072b2;
  --series-2:#e69f00;
  --series-3:#56b4e9;
  --dim:#475569;
  --good:#4ade80;
  --good-bg:rgba(74,222,128,.15);
  --warn:#fbbf24;
  --warn-bg:rgba(251,191,36,.15);
  --bad:#fb7185;
  --bad-bg:rgba(251,113,133,.15);
  --info-bg:rgba(56,189,248,.15);
  --shadow:0 4px 14px rgba(0,0,0,.5);
  --shadow-lg:0 12px 24px -4px rgba(0,0,0,.6);
}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--page);color:var(--text);font:13.5px/1.5 var(--font-sans);-webkit-font-smoothing:antialiased;}
.wrap{max-width:1380px;margin:0 auto;padding:24px 20px 56px}
header.top{display:flex;flex-wrap:wrap;gap:16px;align-items:center;justify-content:space-between;margin-bottom:18px;padding-bottom:16px;border-bottom:1px solid var(--border)}
h1{font-size:20px;font-weight:700;letter-spacing:-0.02em;margin:0 0 4px;color:var(--text)}
h2{font-size:15px;font-weight:600;letter-spacing:-0.01em;margin:0 0 2px;color:var(--text)}
.sub,.muted{color:var(--text-2)}.muted{font-size:12px}
.actions{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
button,select{font:inherit;color:var(--text);background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:6px 11px;box-shadow:var(--shadow);transition:all .15s ease}
button{cursor:pointer;font-weight:500}button:hover{background:var(--info-bg);border-color:var(--border-focus)}
button:focus-visible,select:focus-visible,[tabindex]:focus-visible{outline:2px solid var(--border-focus);outline-offset:2px}
.filters{display:flex;flex-wrap:wrap;gap:14px;align-items:end;padding:12px 16px;background:var(--surface-1);border:1px solid var(--border);border-radius:10px;margin-bottom:18px;box-shadow:var(--shadow);position:sticky;top:0;z-index:10}
.filters .scope{display:flex;flex-direction:column;gap:2px;font-size:12px;color:var(--text-2);max-width:280px}
.filters .scope strong{color:var(--text);font-weight:600}
.filters label{display:flex;flex-direction:column;font-size:11px;font-weight:600;color:var(--muted);gap:4px;text-transform:uppercase;letter-spacing:0.03em}
.drill-controls{display:flex;gap:8px;align-items:center;justify-content:flex-end;flex-wrap:wrap;margin:8px 0}
.drill-controls button{padding:5px 9px}
.governance{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr));gap:8px 18px}
.governance li{overflow-wrap:anywhere}
.grid{display:grid;gap:14px}
.tiles{grid-template-columns:repeat(auto-fit,minmax(210px,1fr));margin-bottom:18px}
.tile,.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:16px 18px;box-shadow:var(--shadow);transition:box-shadow .2s ease,border-color .2s ease}
.tile:first-of-type{border-top:3px solid var(--series-1)}
.tile .k{font-size:11.5px;font-weight:600;color:var(--muted);text-transform:uppercase;letter-spacing:0.04em}
.tile .v{font-size:27px;font-weight:700;font-family:var(--font-mono);font-variant-numeric:tabular-nums;color:var(--text);margin-top:4px;letter-spacing:-0.02em}
.tile .d{font-size:12px;color:var(--muted);min-height:18px;margin-top:4px}
.cols-2{grid-template-columns:repeat(auto-fit,minmax(min(100%,560px),1fr))}
.cols-3{grid-template-columns:repeat(auto-fit,minmax(min(100%,380px),1fr))}
.card-h{display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:10px}
.card-h button{font-size:11.5px;padding:4px 9px}
svg{display:block;width:100%;height:auto;overflow:visible}
svg text{font-family:var(--font-mono);fill:var(--muted);font-size:11px}
.tt{position:fixed;pointer-events:none;z-index:30;background:var(--surface-1);border:1px solid var(--border);border-radius:8px;padding:9px 12px;font-size:12px;box-shadow:var(--shadow-lg);display:none;max-width:280px;color:var(--text)}
.tt b{display:block;font-size:14px;color:var(--text);font-family:var(--font-mono)}
.tt .l{color:var(--muted);font-size:11px}
.bar{cursor:pointer}.bar:hover rect.m,.bar:focus rect.m{filter:brightness(1.08)}
.tbl-wrap{overflow:auto;max-width:100%;border-radius:8px;border:1px solid var(--border)}
table{border-collapse:collapse;width:100%;font-size:12.5px;background:var(--surface-1)}
th,td{padding:8px 12px;border-bottom:1px solid var(--border);text-align:left;vertical-align:top}
th{background:var(--surface-2);color:var(--text-2);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:0.04em;white-space:nowrap}
td{color:var(--text)}
tr:hover td{background:var(--info-bg)}
td.n,th.n{text-align:right;font-family:var(--font-mono);font-variant-numeric:tabular-nums}
.heat td{text-align:right;font-family:var(--font-mono);font-variant-numeric:tabular-nums}
.heat td.na{color:var(--muted);text-align:center}
.chip{display:inline-flex;gap:5px;align-items:center;padding:2px 10px;border-radius:999px;font-size:11.5px;font-weight:600;white-space:nowrap;font-family:var(--font-mono)}
.chip.good{background:var(--good-bg);color:var(--good);border:1px solid rgba(22,163,74,.25)}
.chip.warn{background:var(--warn-bg);color:var(--warn);border:1px solid rgba(217,119,6,.25)}
.chip.bad{background:var(--bad-bg);color:var(--bad);border:1px solid rgba(220,38,38,.25)}
.chip.info{background:var(--info-bg);color:var(--text-2);border:1px solid var(--border)}
ul.ins{list-style:none;padding:0;margin:0;display:grid;gap:12px}
ul.ins li{border-left:3px solid var(--series-1);background:var(--surface-2);border-radius:0 8px 8px 0;padding:10px 14px}
.ins-h{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.tag{font-size:10.5px;font-weight:700;font-family:var(--font-mono);text-transform:uppercase;letter-spacing:.04em;background:var(--info-bg);color:var(--series-1);padding:2px 8px;border-radius:4px;border:1px solid var(--border)}
ul.ins p{margin:4px 0}
.sowhat span{font-weight:600;color:var(--text)}
section{margin-top:22px}
section>h2{font-size:16px;font-weight:700;letter-spacing:-0.01em;margin-bottom:6px;color:var(--text)}
.legend{display:flex;gap:14px;font-size:12px;color:var(--text-2);margin-top:6px;flex-wrap:wrap}
.legend i{display:inline-block;width:14px;height:0;border-top:2px solid;vertical-align:middle;margin-right:5px}
.hidden{display:none}
footer{margin-top:36px;padding-top:16px;border-top:1px solid var(--border);color:var(--muted);font-size:11.5px;font-family:var(--font-mono)}
.delta.up{color:var(--good);font-weight:600}
.delta.down{color:var(--bad);font-weight:600}
.delta.na{color:var(--muted)}
.bluf{background:var(--surface-1);border:1px solid var(--border);border-left:4px solid var(--series-1);border-radius:10px;padding:18px 20px;margin:0 0 18px;box-shadow:var(--shadow)}
.bluf-kicker{font-size:11px;font-weight:750;letter-spacing:.08em;color:var(--series-1);margin-bottom:8px;font-family:var(--font-mono)}
.bluf-item{padding:10px 0;border-top:1px solid var(--border)}.bluf-item:first-of-type{border-top:0;padding-top:0}
.bluf-item h3{font-size:15px;line-height:1.4;margin:0 0 8px;color:var(--text)}
.bluf-fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:8px 18px}
.bluf-field{font-size:12px;color:var(--text-2)}.bluf-field strong{color:var(--text)}

.exec-decisions{background:var(--surface-1);border:1px solid var(--border);border-left:4px solid var(--series-1);border-radius:10px;padding:18px 20px;margin:0 0 18px;box-shadow:var(--shadow)}
.section-kicker{font-size:11px;font-weight:750;letter-spacing:.08em;color:var(--series-1);margin-bottom:8px;font-family:var(--font-mono)}
.decision-card{background:var(--surface-2);border:1px solid var(--border);border-radius:8px;padding:16px 18px;margin:12px 0;box-shadow:var(--shadow)}
.decision-card h3{font-size:15px;line-height:1.4;margin:0 0 10px;color:var(--text)}
.decision-field{font-size:12px;color:var(--text-2);margin:6px 0}.decision-field strong{color:var(--text)}
.confidence-high{color:var(--good);font-weight:600}
.confidence-medium{color:var(--warn);font-weight:600}
.confidence-low{color:var(--bad);font-weight:600}

.causal-guardrails{background:var(--surface-1);border:1px solid var(--border);border-left:4px solid var(--series-2);border-radius:10px;padding:18px 20px;margin:0 0 18px;box-shadow:var(--shadow)}
.audit-callout{background:var(--surface-1);border:1px solid var(--border);border-left:4px solid var(--warn);border-radius:10px;padding:14px 18px;margin:14px 0;color:var(--text)}
.audit-callout h2,.audit-callout h3{color:var(--text);margin:0 0 8px}
.audit-callout ul{margin:0;padding-left:22px}
.audit-callout li{color:var(--text-2);font-size:12.5px;line-height:1.55}
.caveats-accordion{margin-top:8px;border:1px solid var(--border);border-radius:8px;background:var(--surface-2);padding:6px 12px}
.caveats-accordion summary{cursor:pointer;font-size:12px;font-weight:600;color:var(--border-focus);list-style:disclosure-closed;user-select:none}
.caveats-accordion[open] summary{list-style:disclosure-open;margin-bottom:6px}
.caveats-accordion ul{margin:6px 0 2px;padding-left:20px}
.guardrails-list{list-style:none;padding:0;margin:0;display:grid;gap:8px}
.guardrails-list li{font-size:12px;color:var(--text-2);padding-left:18px;position:relative}
.guardrails-list li::before{content:'▸';position:absolute;left:0;color:var(--series-2);font-weight:600}
@media print{.filters,.actions,.card-h button,.drill-controls{display:none}.tile,.card{break-inside:avoid}.wrap{max-width:none;padding:0}}
@media (forced-colors:active){.chip{border:1px solid CanvasText}}
"""

JS = r"""
(function(){
'use strict';
const D=JSON.parse(document.getElementById('dp-data').textContent);
const M=D.meta, C=D.cube, S=D.static;
const P=JSON.parse(document.getElementById('dashboard-payload').textContent);
const R=P.metrics_registry||D.metrics_registry||{};
const $=(s,r=document)=>r.querySelector(s);
const el=(t,a={},txt)=>{const e=document.createElement(t);for(const k in a)e.setAttribute(k,a[k]);if(txt!==undefined)e.textContent=txt;return e;};
function escapeHtml(value){return String(value??'').replace(/[&<>"']/g,char=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));}
const NS='http://www.w3.org/2000/svg';
const sv=(t,a={},txt)=>{const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(txt!==undefined)e.textContent=txt;return e;};
const fmt=v=>{if(v==null||!isFinite(v))return 'n/a';const a=Math.abs(v);if(a>=1e9)return (v/1e9).toFixed(2)+'B';if(a>=1e6)return (v/1e6).toFixed(2)+'M';if(a>=1e4)return (v/1e3).toFixed(1)+'K';if(a>=100)return Math.round(v).toLocaleString();if(a>=1)return v.toFixed(2);return Number(v.toPrecision(3)).toString();};
const pct=(v,s)=>v==null||!isFinite(v)?'n/a':((s&&v>0?'+':'')+(v*100).toFixed(1)+'%');
const ND=C.dims.length;
const st={from:0,to:C.periods.length-1,range:'all',sel:new Array(ND).fill(-1)};
const tt=$('#tt');
function showTT(e,title,rows){tt.replaceChildren();tt.appendChild(el('span',{class:'l'},title));rows.forEach(r=>{const d=el('div');const b=el('b',{},r[1]);d.appendChild(b);d.appendChild(el('span',{class:'l'},r[0]));tt.appendChild(d);});tt.style.display='block';const x=Math.min(window.innerWidth-270,e.clientX+14),y=Math.min(window.innerHeight-110,e.clientY+14);tt.style.left=x+'px';tt.style.top=y+'px';}
function hideTT(){tt.style.display='none';}
// ---------- data access ----------
function matchesDims(r,offset,ignore){for(let i=0;i<ND;i++){if(i===ignore)continue;if(st.sel[i]>=0&&r[offset+i]!==st.sel[i])return false;}return true;}
function slice(ignore){return C.rows.filter(r=>r[0]>=st.from&&r[0]<=st.to&&matchesDims(r,1,ignore));}
function undatedSlice(ignore){return st.range==='all'?C.undated_rows.filter(r=>matchesDims(r,0,ignore)):[];}
const V=r=>r[1+ND],N=r=>r[2+ND],NN=r=>r[3+ND];
const val=(sum,nn)=>M.agg==='sum'?sum:(nn?sum/nn:null);
function series(rows){const n=C.periods.length;const s=new Array(n).fill(0),c=new Array(n).fill(0),k=new Array(n).fill(0);for(const r of rows){s[r[0]]+=V(r);c[r[0]]+=N(r);k[r[0]]+=NN(r);}const registered=R.periods?.values||[],useRegistry=st.range==='all'&&st.sel.every(i=>i<0)&&registered.length===n;const out=[];for(let i=st.from;i<=st.to;i++){const value=useRegistry?registered[i].value:val(s[i],k[i]);const status=registered[i]?.status;out.push({i,label:C.period_labels?.[i]||C.periods[i],v:value,n:c[i],partial:useRegistry?status==='partial'||status==='incomplete':C.partial[i]});}return out;}
function byDim(d){const m=new Map();for(const r of slice(d)){const k=r[1+d],o=m.get(k)||[0,0,0];o[0]+=V(r);o[1]+=N(r);o[2]+=NN(r);m.set(k,o);}
for(const r of undatedSlice(d)){const k=r[d],o=m.get(k)||[0,0,0];o[0]+=r[ND];o[1]+=r[ND+1];o[2]+=r[ND+2];m.set(k,o);}
const GEO=R.geo_shares||R.country_shares;
const result=[...m.entries()].map(([k,o])=>({k,name:C.dims[d].values[k],v:val(o[0],o[2]),n:o[1]})).sort((a,b)=>b.v-a.v);if(st.range==='all'&&st.sel.every(i=>i<0)&&GEO?.dimension===C.dims[d].key){return (GEO.values||[]).map(item=>{const k=C.dims[d].values.indexOf(item.label),existing=result.find(row=>row.name===item.label);return {k,name:item.label,v:Number(item.value)||0,n:existing?.n||0,share_pct:item.share_pct};}).filter(item=>item.k>=0);}return result;}
// ---------- charts ----------
function niceMax(x){if(!(x>0))return 1;const e=Math.pow(10,Math.floor(Math.log10(x)));const f=x/e;return (f<=1?1:f<=2?2:f<=2.5?2.5:f<=5?5:10)*e;}
function lineChart(host,pts){host.replaceChildren();const W=host.clientWidth||600,H=270,m={l:56,r:16,t:22,b:34};
const svg=sv('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':escapeHtml(`${M.metric} by ${C.grain.toLowerCase()}`)});
svg.appendChild(sv('text',{x:m.l,y:14,style:'font-size:11px;font-weight:600;fill:var(--text-2)'},`${M.metric} (${M.agg.toUpperCase()})`));
svg.appendChild(sv('text',{x:(W+m.l-m.r)/2,y:H-4,'text-anchor':'middle',style:'font-size:11px;font-weight:600;fill:var(--text-2)'},`Reporting Period (${C.grain})`));
const vals=pts.map(p=>p.v).filter(v=>v!=null);if(!vals.length){host.appendChild(el('p',{class:'muted'},'No data available for selected filters'));return;}
const lo=Math.min(0,Math.min(...vals)),hi=niceMax(Math.max(...vals));const x=i=>m.l+(pts.length<2?(W-m.l-m.r)/2:i*(W-m.l-m.r)/(pts.length-1)),y=v=>H-m.b-(v-lo)/(hi-lo||1)*(H-m.t-m.b);
for(let g=0;g<=4;g++){const gv=lo+(hi-lo)*g/4,gy=y(gv);svg.appendChild(sv('line',{x1:m.l,x2:W-m.r,y1:gy,y2:gy,stroke:'var(--grid)','stroke-width':1}));svg.appendChild(sv('text',{x:m.l-6,y:gy+4,'text-anchor':'end'},fmt(gv)));}
svg.appendChild(sv('line',{x1:m.l,x2:W-m.r,y1:y(0),y2:y(0),stroke:'var(--axis)'}));
const step=Math.max(1,Math.ceil(pts.length/8));pts.forEach((p,i)=>{if(i%step===0||i===pts.length-1)svg.appendChild(sv('text',{x:x(i),y:H-8,'text-anchor':'middle'},p.label));});
let d='',dash='';const full=pts.filter(p=>!p.partial);
pts.forEach((p,i)=>{if(p.v==null)return;d+=(d?'L':'M')+x(i)+' '+y(p.v);});
const complete=pts.map((p,i)=>({p,i})).filter(o=>!o.p.partial&&o.p.v!=null);let dc='';complete.forEach((o,j)=>{dc+=(j?'L':'M')+x(o.i)+' '+y(o.p.v);});
svg.appendChild(sv('path',{d:dc,fill:'none',stroke:'var(--series-1)','stroke-width':2,'stroke-linejoin':'round'}));
pts.forEach((p,i)=>{if(p.partial&&p.v!=null&&complete.length){const neighbor=complete.reduce((best,o)=>!best||Math.abs(o.i-i)<Math.abs(best.i-i)?o:best,null);svg.appendChild(sv('path',{d:`M${x(neighbor.i)} ${y(neighbor.p.v)}L${x(i)} ${y(p.v)}`,stroke:'var(--series-1)','stroke-width':2,'stroke-dasharray':'4 4',fill:'none'}));svg.appendChild(sv('circle',{cx:x(i),cy:y(p.v),r:4,fill:'var(--surface-1)',stroke:'var(--series-1)','stroke-width':2}));}});
if(pts.length<=40)complete.forEach(o=>svg.appendChild(sv('circle',{cx:x(o.i),cy:y(o.p.v),r:2.5,fill:'var(--series-1)'})));
const cross=sv('line',{y1:m.t,y2:H-m.b,stroke:'var(--axis)','stroke-width':1,visibility:'hidden'});svg.appendChild(cross);const dot=sv('circle',{r:5,fill:'var(--series-1)',stroke:'var(--surface-1)','stroke-width':2,visibility:'hidden'});svg.appendChild(dot);
const hit=sv('rect',{x:m.l,y:m.t,width:W-m.l-m.r,height:H-m.t-m.b,fill:'transparent',tabindex:0});svg.appendChild(hit);
function at(i,e){const p=pts[i];if(!p||p.v==null)return;cross.setAttribute('x1',x(i));cross.setAttribute('x2',x(i));cross.setAttribute('visibility','visible');dot.setAttribute('cx',x(i));dot.setAttribute('cy',y(p.v));dot.setAttribute('visibility','visible');
const prev=pts.slice(0,i).reverse().find(q=>!q.partial&&q.v!=null);const ch=prev&&prev.v?(p.v/prev.v-1):null;const total=vals.reduce((a,b)=>a+b,0),average=vals.length?total/vals.length:0;const rows=[[M.metric+(p.partial?' (partial period)':''),fmt(p.v)],[M.rows_label,p.n.toLocaleString()],['Share of selected total',pct(total?p.v/total:null)],['vs selected average',pct(average?p.v/average-1:null)]];if(ch!=null&&!p.partial)rows.push(['vs prior complete '+C.grain.toLowerCase(),pct(ch,true)]);
const r=hit.getBoundingClientRect();showTT(e||{clientX:r.left+x(i),clientY:r.top+20},p.label,rows);}
hit.addEventListener('pointermove',e=>{const r=hit.getBoundingClientRect();const px=(e.clientX-r.left)/r.width*(W-m.l-m.r);const i=Math.max(0,Math.min(pts.length-1,Math.round(px/((W-m.l-m.r)/Math.max(1,pts.length-1)))));at(i,e);});
hit.addEventListener('pointerleave',()=>{cross.setAttribute('visibility','hidden');dot.setAttribute('visibility','hidden');hideTT();});
let ki=pts.length-1;hit.addEventListener('keydown',e=>{if(e.key==='ArrowLeft')ki=Math.max(0,ki-1);else if(e.key==='ArrowRight')ki=Math.min(pts.length-1,ki+1);else return;e.preventDefault();at(ki);});hit.addEventListener('blur',()=>{hideTT();});
host.appendChild(svg);}
function barChart(host,items,d){host.replaceChildren();const top=items.slice(0,10);if(!top.length){host.appendChild(el('p',{class:'muted'},'No data available for selected filters'));return;}const canonicalCountry=(R.geo_shares||GEO)?.dimension===C.dims[d].key&&st.range==='all'&&st.sel.every(i=>i<0);
const selectedTotal=items.reduce((sum,item)=>sum+(Number(item.v)||0),0),selectedAverage=items.length?selectedTotal/items.length:0;
const W=host.clientWidth||420,rowH=28,m={l:Math.min(170,Math.max(88,Math.max(...top.map(t=>t.name.length))*6.4)),r:82,t:18,b:18},H=top.length*rowH+m.t+m.b;
const hi=niceMax(Math.max(...top.map(t=>t.v),0)),svg=sv('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':`${M.metric} by ${C.dims[d].label}`});const x=v=>m.l+Math.max(0,v)/hi*(W-m.l-m.r);
svg.appendChild(sv('text',{x:m.l,y:12,style:'font-size:10px;font-weight:600;fill:var(--text-2)'},`${C.dims[d].label} (Segments)`));
svg.appendChild(sv('text',{x:W-m.r,y:H-4,'text-anchor':'end',style:'font-size:10px;font-weight:600;fill:var(--text-2)'},`${M.metric} →`));
top.forEach((t,i)=>{const y0=m.t+i*rowH;const sel=st.sel[d];const dimmed=sel>=0&&sel!==t.k;
const g=sv('g',{class:'bar',tabindex:0,role:'button','aria-label':`${t.name}: ${fmt(t.v)}. Press Enter to filter.`});
g.appendChild(sv('rect',{x:0,y:y0,width:W,height:rowH,fill:'transparent'}));
g.appendChild(sv('text',{x:m.l-8,y:y0+rowH/2+4,'text-anchor':'end',style:'fill:var(--text-2)'},t.name.length>22?t.name.slice(0,21)+'…':t.name));
g.appendChild(sv('rect',{class:'m',x:m.l,y:y0+4,width:Math.max(2,x(t.v)-m.l),height:rowH-8,rx:3,fill:dimmed?'var(--dim)':'var(--series-1)'}));
g.appendChild(sv('text',{x:x(t.v)+6,y:y0+rowH/2+4,style:'fill:var(--text)'},fmt(t.v)));
const tip=e=>showTT(e||{clientX:g.getBoundingClientRect().left+60,clientY:g.getBoundingClientRect().top},t.name,[[M.metric,fmt(t.v)],[M.rows_label,t.n.toLocaleString()],[canonicalCountry?'Share of canonical revenue':'Share of selected total',canonicalCountry&&t.share_pct!=null?Number(t.share_pct).toFixed(2)+'%':pct(selectedTotal?t.v/selectedTotal:null)],['vs selected average',pct(selectedAverage?t.v/selectedAverage-1:null)]]);
g.addEventListener('pointermove',tip);g.addEventListener('pointerleave',hideTT);g.addEventListener('focus',()=>tip());g.addEventListener('blur',hideTT);
const pick=()=>{st.sel[d]=(st.sel[d]===t.k)?-1:t.k;sync();render();};g.addEventListener('click',pick);g.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();pick();}});
svg.appendChild(g);});host.appendChild(svg);}
function histChart(host,h){host.replaceChildren();const W=host.clientWidth||520,H=200,m={l:44,r:8,t:8,b:26};const hi=niceMax(Math.max(...h.counts));const n=h.counts.length,bw=(W-m.l-m.r)/n,binTotal=h.counts.reduce((sum,value)=>sum+value,0),binAverage=n?binTotal/n:0;
const svg=sv('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':'Histogram of '+M.metric});
for(let g=0;g<=3;g++){const gv=hi*g/3,gy=H-m.b-gv/hi*(H-m.t-m.b);svg.appendChild(sv('line',{x1:m.l,x2:W-m.r,y1:gy,y2:gy,stroke:'var(--grid)'}));svg.appendChild(sv('text',{x:m.l-6,y:gy+4,'text-anchor':'end'},fmt(gv)));}
h.counts.forEach((c,i)=>{const bh=c/hi*(H-m.t-m.b),bx=m.l+i*bw;const r=sv('rect',{x:bx+1,y:H-m.b-bh,width:Math.max(1,bw-2),height:bh,rx:2,fill:'var(--series-1)',tabindex:0});
const tip=e=>showTT(e||{clientX:r.getBoundingClientRect().left,clientY:r.getBoundingClientRect().top},fmt(h.edges[i])+' – '+fmt(h.edges[i+1]),[['rows',c.toLocaleString()],['share of selected rows',pct(binTotal?c/binTotal:null)],['vs average bin',pct(binAverage?c/binAverage-1:null)]]);r.addEventListener('pointermove',tip);r.addEventListener('pointerleave',hideTT);r.addEventListener('focus',()=>tip());r.addEventListener('blur',hideTT);svg.appendChild(r);});
[h.median,h.mean].forEach((v,j)=>{if(v<h.edges[0]||v>h.edges[n])return;const px=m.l+(v-h.edges[0])/(h.edges[n]-h.edges[0])*(W-m.l-m.r);svg.appendChild(sv('line',{x1:px,x2:px,y1:m.t,y2:H-m.b,stroke:'var(--series-2)','stroke-width':1.5,'stroke-dasharray':j?'2 3':'0'}));svg.appendChild(sv('text',{x:px+4,y:m.t+10+j*14,style:'fill:var(--text-2)'},(j?'mean ':'median ')+fmt(v)));});
svg.appendChild(sv('text',{x:m.l,y:H-8},fmt(h.edges[0])));svg.appendChild(sv('text',{x:W-m.r,y:H-8,'text-anchor':'end'},fmt(h.edges[n])));host.appendChild(svg);}
// ---------- tiles / tables ----------
function dataTable(host,headers,rows){host.replaceChildren();if(!rows.length){host.appendChild(el('p',{class:'muted'},'No data available for selected filters'));return;}const t=el('table');const th=el('thead'),tr=el('tr');headers.forEach(h=>tr.appendChild(el('th',{scope:'col'},h)));th.appendChild(tr);t.appendChild(th);const tb=el('tbody');rows.forEach(r=>{const x=el('tr');r.forEach((c,i)=>x.appendChild(el('td',{class:i?'n':''},String(c))));tb.appendChild(x);});t.appendChild(tb);const w=el('div',{class:'tbl-wrap'});w.appendChild(t);host.appendChild(w);}
let tablePage=0;
function recordPeriod(value){if(!value)return null;const date=new Date(value);if(!isFinite(date.getTime()))return null;const year=date.getUTCFullYear(),month=date.getUTCMonth()+1;if(C.grain==='Quarter')return `${year}Q${Math.ceil(month/3)}`;if(C.grain==='Year')return String(year);if(C.grain==='Day')return date.toISOString().slice(0,10);return `${year}-${String(month).padStart(2,'0')}`;}
function filteredRecords(){const dateKey=P.filters.date_field;return P.records.filter(record=>{if(dateKey&&st.range!=='all'){const period=recordPeriod(record[dateKey]),index=C.periods.indexOf(period);if(index<st.from||index>st.to||index<0)return false;}
for(let i=0;i<ND;i++){if(st.sel[i]<0)continue;const dim=C.dims[i],selected=dim.values[st.sel[i]],recordDim=P.filters.dimensions.find(item=>item.key===dim.key);if(!recordDim)continue;const value=record[dim.key]==null?'(missing)':String(record[dim.key]);if(selected==='Other'){const direct=dim.values.filter(item=>item!=='Other');if(direct.includes(value))return false;}else if(value!==selected)return false;}
return true;});}
function renderRecordTable(rows){const host=$('#drill-table'),pager=$('#drill-pager');host.replaceChildren();pager.replaceChildren();if(!rows.length){host.appendChild(el('p',{class:'muted'},'No data available for selected filters'));$('#drill-count').textContent='0 rows';tablePage=0;return;}
const columns=Object.keys(rows[0]),pageCount=Math.max(1,Math.ceil(rows.length/25));tablePage=Math.min(tablePage,pageCount-1);const start=tablePage*25,pageRows=rows.slice(start,start+25);const table=el('table'),thead=el('thead'),header=el('tr');columns.forEach(column=>header.appendChild(el('th',{scope:'col'},column.replaceAll('_',' '))));thead.appendChild(header);table.appendChild(thead);const body=el('tbody');pageRows.forEach(row=>{const tr=el('tr');columns.forEach(column=>tr.appendChild(el('td',{},row[column]==null?'—':String(row[column]))));body.appendChild(tr);});table.appendChild(body);const wrap=el('div',{class:'tbl-wrap'});wrap.appendChild(table);host.appendChild(wrap);$('#drill-count').textContent=`${rows.length.toLocaleString()} rows · page ${tablePage+1} of ${pageCount}`;
[['First',0],['Previous',Math.max(0,tablePage-1)],['Next',Math.min(pageCount-1,tablePage+1)],['Last',pageCount-1]].forEach(([name,page])=>{const button=el('button',{type:'button'},name);button.disabled=page===tablePage;button.addEventListener('click',()=>{tablePage=Number(page);renderRecordTable(filteredRecords());});pager.appendChild(button);});}
function downloadCsv(){const rows=filteredRecords(),columns=Object.keys(P.records[0]||{});const quote=value=>{let text=String(value??'');if(/^[=+\-@\t\r]/.test(text))text="'"+text;return '"'+text.replaceAll('"','""')+'"';};const content='\uFEFF'+[columns.map(quote).join(','),...rows.map(row=>columns.map(column=>quote(row[column])).join(','))].join('\r\n');const link=el('a',{href:URL.createObjectURL(new Blob([content],{type:'text/csv;charset=utf-8'})),download:'filtered_dashboard.csv'});link.click();setTimeout(()=>URL.revokeObjectURL(link.href),1000);}
function exportPng(){const rows=filteredRecords(),canvas=document.createElement('canvas'),ctx=canvas.getContext('2d');if(!ctx)return;canvas.width=1600;canvas.height=900;ctx.scale(2,2);ctx.fillStyle='#fff';ctx.fillRect(0,0,800,450);ctx.fillStyle='#172033';ctx.font='bold 22px Arial';ctx.fillText(M.title,28,38);ctx.font='14px Arial';ctx.fillText(`${rows.length.toLocaleString()} rows · ${P.metadata.generated_at}`,28,64);const values=rows.map(row=>Number(row[P.kpis[0]?.metric_key])).filter(Number.isFinite),total=values.reduce((sum,value)=>sum+value,0),average=values.length?total/values.length:0;ctx.font='bold 17px Arial';ctx.fillText(`${M.metric}: ${fmt(M.agg==='sum'?total:average)}    Rows: ${rows.length.toLocaleString()}`,28,105);const chart= C.dims.length?byDim(0).slice(0,10):[];const max=Math.max(1,...chart.map(item=>item.v));ctx.font='12px Arial';chart.forEach((item,index)=>{const y=145+index*27;ctx.fillStyle='#0072b2';ctx.fillRect(205,y,Math.max(1,450*item.v/max),16);ctx.fillStyle='#172033';ctx.fillText(item.name.slice(0,28),28,y+13);ctx.fillText(fmt(item.v),670,y+13);});canvas.toBlob(blob=>{if(!blob)return;const url=URL.createObjectURL(blob),link=el('a',{href:url,download:'dashboard_snapshot.png'});link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);},'image/png');}
function tiles(rows,pts){const host=$('#tiles');host.replaceChildren();let sum=0,count=0,valid=0;rows.forEach(r=>{sum+=V(r);count+=N(r);valid+=NN(r);});if(st.range==='all'){undatedSlice(-1).forEach(r=>{sum+=r[ND];count+=r[ND+1];valid+=r[ND+2];});}if(st.range==='all'&&st.sel.every(i=>i<0)&&R.canonical_revenue?.value!=null)sum=Number(R.canonical_revenue.value);
const done=pts.filter(p=>!p.partial&&p.v!=null),current=done.length?done[done.length-1]:null,previous=done.length>1?done[done.length-2]:null;
const periodLabel=C.grain==='Month'?'MoM':C.grain==='Quarter'?'QoQ':C.grain+' vs prior';
function changeBadge(now,before){if(!C.has_time)return {text:'N/A — no date column',kind:'na'};if(now==null||before==null||!isFinite(now)||!isFinite(before)||before<=0)return {text:'N/A — no prior complete period',kind:'na'};const change=now/before-1;return {text:periodLabel+' '+pct(change,true),kind:change>=0?'up':'down'};}
function addTile(title,value,now,before,detail,compare=true){const tile=el('div',{class:'tile'});tile.appendChild(el('div',{class:'k'},title));tile.appendChild(el('div',{class:'v'},fmt(value)));const sub=el('div',{class:'d'}),badge=compare?changeBadge(now,before):{text:'Selected filter total',kind:'na'};sub.appendChild(el('span',{class:'delta '+badge.kind},badge.text));if(compare&&before!=null)sub.appendChild(document.createTextNode(' · baseline '+fmt(before)));if(detail)sub.appendChild(document.createTextNode(' · '+detail));tile.appendChild(sub);host.appendChild(tile);}
const totalTitle=(M.agg==='sum'?'All-Time Total ':'All-Time Average ')+M.metric+(M.sampled?' · analysis sample':'');
const totalScope=count.toLocaleString()+' rows in the current filter selection';
addTile(totalTitle,val(sum,valid),null,null,totalScope,false);
const periodCount=current?current.n:count,previousCount=previous?previous.n:null;
if(C.has_time){const latestTitle='Latest Complete Period '+M.metric+(current?' · '+current.label:'');addTile(latestTitle,current?current.v:null,current?current.v:null,previous?previous.v:null,current?'complete period within the selected date range and segments':'no complete period in the selected date range');}
addTile(M.rows_label+(current?' · '+current.label:''),periodCount,current?periodCount:null,previousCount,current?'complete period within the selection':'selected time-series range');
if(M.agg==='sum'){const average=current&&current.n?current.v/current.n:(count?sum/count:null),previousAverage=previous&&previous.n?previous.v/previous.n:null;addTile('Average per '+M.row_unit,average,average,previousAverage,'metric ÷ '+M.rows_label.toLowerCase());}}
// ---------- controls ----------
function buildControls(){const f=$('#filters');
if(C.has_time){const lab=el('label',{},'Period');const sel=el('select',{id:'preset','aria-label':'Date range'});[['all','All time'],['12','Last 12 '+C.grain.toLowerCase()+'s'],['6','Last 6 '+C.grain.toLowerCase()+'s'],['3','Last 3 '+C.grain.toLowerCase()+'s'],['custom','Custom range']].forEach(o=>sel.appendChild(el('option',{value:o[0]},o[1])));
sel.addEventListener('change',()=>{const n=C.periods.length;if(sel.value!=='custom'){st.range=sel.value;st.from=sel.value==='all'?0:Math.max(0,n-parseInt(sel.value));st.to=n-1;tablePage=0;sync();render();}});lab.appendChild(sel);f.appendChild(lab);
for(const [id,title,which] of [['period-from','From',0],['period-to','To',1]]){const rangeLabel=el('label',{},title);const rangeSelect=el('select',{id,'aria-label':title+' period'});C.periods.forEach((period,index)=>rangeSelect.appendChild(el('option',{value:index},C.period_labels?.[index]||period)));rangeSelect.value=String(which?st.to:st.from);rangeSelect.addEventListener('change',()=>{const index=parseInt(rangeSelect.value);if(which){st.to=Math.max(st.from,index);}else{st.from=Math.min(st.to,index);}st.range='custom';tablePage=0;sync();render();});rangeLabel.appendChild(rangeSelect);f.appendChild(rangeLabel);}}
C.dims.forEach((d,i)=>{const lab=el('label',{},d.label);const sel=el('select',{'data-dim':i,'aria-label':d.label});sel.appendChild(el('option',{value:-1},'All'));d.values.forEach((v,j)=>sel.appendChild(el('option',{value:j},v)));sel.addEventListener('change',()=>{st.sel[i]=parseInt(sel.value);tablePage=0;render();});lab.appendChild(sel);f.appendChild(lab);});
const rst=el('button',{type:'button'},'Reset All Filters');rst.addEventListener('click',()=>{st.range='all';st.from=0;st.to=C.periods.length-1;st.sel.fill(-1);tablePage=0;sync();render();});f.appendChild(rst);}
function sync(){const p=$('#preset');if(p)p.value=st.range;const from=$('#period-from'),to=$('#period-to');if(from)from.value=String(st.from);if(to)to.value=String(st.to);document.querySelectorAll('select[data-dim]').forEach(s=>{s.value=st.sel[+s.dataset.dim];});}
const tableToggles=new Map();
function card(id,title,sub,tableFn){const c=$('#'+id);if(!c)return;const b=c.querySelector('button.tg');if(b&&!b.dataset.b){b.dataset.b=1;b.addEventListener('click',()=>{const t=c.querySelector('.tview');t.classList.toggle('hidden');c.querySelector('.cv').classList.toggle('hidden');b.textContent=t.classList.contains('hidden')?'Table view':'Chart view';});}}
function render(){const rows=slice(-1);const pts=series(rows);tiles(rows,pts);renderRecordTable(filteredRecords());
if(C.has_time){lineChart($('#c-trend .cv'),pts);dataTable($('#c-trend .tview'),[C.grain,M.metric,M.rows_label],pts.map(p=>[p.label,fmt(p.v),p.n.toLocaleString()]));}
C.dims.forEach((d,i)=>{const items=byDim(i);barChart($(`#c-dim${i} .cv`),items,i);dataTable($(`#c-dim${i} .tview`),[d.label,M.metric,M.rows_label],items.map(t=>[t.name,fmt(t.v),t.n.toLocaleString()]));});drawStatic();}
// ---------- init ----------
document.title=M.title;
function drawStatic(){if(!S.hist)return;const metricKey=P.kpis[0]?.metric_key,values=filteredRecords().map(row=>Number(row[metricKey])).filter(Number.isFinite),counts=new Array(S.hist.counts.length).fill(0),edges=S.hist.edges;values.forEach(value=>{let index=edges.findIndex((edge,i)=>i<edges.length-1&&value>=edge&&value<edges[i+1]);if(value===edges[edges.length-1])index=counts.length-1;if(index>=0)counts[index]++;});histChart($('#c-hist .cv'),{...S.hist,counts});}
buildControls();document.querySelectorAll('.card button.tg').forEach(b=>{const c=b.closest('.card');b.addEventListener('click',()=>{const t=c.querySelector('.tview'),v=c.querySelector('.cv');t.classList.toggle('hidden');v.classList.toggle('hidden');b.textContent=t.classList.contains('hidden')?'Table view':'Chart view';});});
let rt;window.addEventListener('resize',()=>{clearTimeout(rt);rt=setTimeout(()=>{render();drawStatic();},120);});
$('#download-csv').addEventListener('click',downloadCsv);$('#export-png').addEventListener('click',exportPng);
render();drawStatic();
if(S.hist){const rows=S.hist.counts.map((c,i)=>[fmt(S.hist.edges[i])+' – '+fmt(S.hist.edges[i+1]),c.toLocaleString()]);dataTable($('#c-hist .tview'),['Range','Rows'],rows);}
})();
"""


def _card(cid: str, title: str, subtitle: str = "") -> str:
    return (f"<div class='card' id='{cid}'><div class='card-h'><div><h2>{html.escape(title)}</h2>"
            f"<div class='muted'>{html.escape(subtitle)}</div></div><button type='button' class='tg'>Table view</button></div>"
            f"<div class='cv'></div><div class='tview hidden'></div></div>")


def _bluf_html(ctx: PackageContext) -> str:
    if not ctx.strategic_insights:
        return ""
    cards = []
    for insight in ctx.strategic_insights:
        fields = "".join(
            f"<div class='bluf-field'><strong>{html.escape(name)}:</strong> {html.escape(value)}</div>"
            for name, value in strategic_memo_fields(insight)
        )
        cards.append(
            "<article class='bluf-item'>"
            f"<h3>{html.escape(str(insight.get('executive_headline') or 'Executive finding'))}</h3>"
            f"<div class='bluf-fields'>{fields}</div></article>"
        )
    return "<section class='bluf' aria-labelledby='bluf-title'><div class='bluf-kicker' id='bluf-title'>BLUF EXECUTIVE MEMO</div>" + "".join(cards) + "</section>"


def _executive_decisions_html(ctx: PackageContext) -> str:
    """Generate HTML for Top-3 Executive Decisions and Causal Guardrails."""
    from .decisions import build_executive_decisions
    decisions = build_executive_decisions(ctx, 3)
    if not decisions:
        return ""

    decision_cards = []
    for d in decisions:
        decision_cards.append(
            f"<div class='decision-card'>"
            f"<h3>Decision #{d['rank']}: {html.escape(d['decision'])}</h3>"
            f"<div class='decision-field'><strong>Rationale:</strong> {html.escape(d['rationale'])}</div>"
            f"<div class='decision-field'><strong>Confidence:</strong> <span class='confidence-{d['confidence'].lower()}'>{html.escape(d['confidence'])}</span></div>"
            f"<div class='decision-field'><strong>Next Step:</strong> {html.escape(d['next_step'])}</div>"
            f"</div>"
        )

    guardrails = [
        "All relationships reported are associative, not causal. Observational data cannot establish causality without controlled experimentation.",
        "Confounding variables (seasonality, marketing spend, pricing changes, customer segment shifts) may influence observed patterns.",
        "Recommended experiment design: A/B test with randomized holdout groups (minimum 10% holdout, 95% power, 4-week minimum run).",
        "Pre-register primary metric, segment definitions, and stopping rules before launch to avoid p-hacking.",
        "Monitor guardrail metrics (churn, support tickets, refund rate) alongside primary KPI to detect adverse effects early.",
    ]

    guardrail_items = "".join(f"<li>{html.escape(g)}</li>" for g in guardrails)

    return (
        "<section class='exec-decisions' aria-labelledby='exec-decisions-title'>"
        "<div class='section-kicker' id='exec-decisions-title'>TOP 3 EXECUTIVE DECISIONS</div>"
        + "".join(decision_cards) +
        "</section>"
        "<section class='causal-guardrails' aria-labelledby='guardrails-title'>"
        "<div class='section-kicker' id='guardrails-title'>CAUSAL GUARDRAILS & EXPERIMENT DESIGN</div>"
        f"<ul class='guardrails-list'>{guardrail_items}</ul>"
        "</section>"
    )


def _dimension_title(ctx: PackageContext, dimension: str, metric: str) -> str:
    from .metrics_registry import metrics_registry_for
    from ..domains.legacy_olist_adapter import geo_shares_from_registry
    geo_shares = geo_shares_from_registry(metrics_registry_for(ctx))
    if geo_shares.get("dimension") == dimension and geo_shares.get("values"):
        lead = geo_shares["values"][0]
        if lead.get("share_pct") is not None:
            return f"Protect {metric}: {lead['label']} contributes {float(lead['share_pct']):.2f}% of canonical revenue."
    title = (ctx.chart_titles.get("dimensions") or {}).get(dimension)
    if title:
        return str(title)
    frame = ctx.frame
    measure = ctx.analysis.fields.metric
    if dimension in frame.columns and measure and measure in frame.columns:
        values = pd.to_numeric(frame[measure], errors="coerce").fillna(0)
        groups = values.groupby(frame[dimension].astype("string").fillna("(missing)"), dropna=False).sum().sort_values(ascending=False)
        total = float(groups.clip(lower=0).sum())
        if not groups.empty and total > 0:
            return f"Protect {metric}: {groups.index[0]} contributes {groups.iloc[0] / total * 100:.2f}% across {label(dimension)}."
    return f"Review {metric} mix by {label(dimension)} and prioritize the leading group."


def _collapsible_list_html(items: list[str], summary_prefix: str, preview_limit: int = 5) -> str:
    """Render top summary bullets and collapse overflow caveats inside <details>."""
    if not items:
        return "<ul><li>None recorded.</li></ul>"
    head = "".join(f"<li>{html.escape(item)}</li>" for item in items[:preview_limit])
    tail = items[preview_limit:]
    if not tail:
        return f"<ul>{head}</ul>"
    tail_html = "".join(f"<li>{html.escape(item)}</li>" for item in tail)
    return (
        f"<ul>{head}</ul>"
        f"<details class='caveats-accordion'>"
        f"<summary>{html.escape(summary_prefix)} ({len(tail)} more of {len(items)} total)</summary>"
        f"<ul>{tail_html}</ul>"
        f"</details>"
    )


def build_dashboard_html(path: Path, ctx: PackageContext) -> Path:
    from .metrics_registry import metrics_registry_for
    metrics_registry = metrics_registry_for(ctx)
    a = ctx.analysis
    f = a.fields
    structured_payload = create_dashboard_payload(ctx)
    # create_dashboard_payload already computes the full-data cube; reuse it so
    # the HTML export does not repeat several source-table aggregation scans.
    cube = structured_payload["rollup"]
    static = _static_sections(ctx)
    titles = ctx.chart_titles or {}
    metric_label = str((metrics_registry.get("canonical_revenue") or {}).get("label") or (label(f.metric) if f.metric else "Records"))
    order_label = label(f.order).replace(" Id", "") if f.order else "records"
    values = pd.to_numeric(ctx.frame[f.metric], errors="coerce").replace([np.inf, -np.inf], np.nan) if f.metric else None
    is_mixed_unconverted = bool(metrics_registry.get("mixed_currency") and not metrics_registry.get("fx_converted"))
    all_time_value = (metrics_registry.get("canonical_revenue") or {}).get("value")
    if all_time_value is None and not is_mixed_unconverted:
        all_time_value = (values.sum(min_count=1) if f.metric and f.metric_agg == "sum" else values.mean() if f.metric else len(ctx.frame))
    meta = {
        "title": f"{metric_label} Dashboard - {ctx.run_id}", "metric": metric_label, "agg": f.metric_agg if f.metric else "sum",
        "mixed_currency": is_mixed_unconverted,
        "fiscal_calendar": (metrics_registry.get("periods") or {}).get("fiscal_calendar"),
        "fiscal_year_start_month": int((metrics_registry.get("periods") or {}).get("fiscal_year_start_month") or 1),
        "fiscal_summary": (metrics_registry.get("periods") or {}).get("fiscal_summary") or [],
        "all_time_value": (
            _clean_num(float(all_time_value))
            if all_time_value is not None and np.isfinite(all_time_value)
            else (None if is_mixed_unconverted else 0.0)
        ),
        "all_time_rows": int(len(ctx.frame)), "analysis_rows": int(len(ctx.frame)), "sampled": bool(a.sampled),
        "rows_label": "Orders" if (f.order and cube["order_unique"]) else "Rows", "row_unit": "order" if (f.order and cube["order_unique"]) else "row",
        "distinct_orders": int(ctx.frame[f.order].nunique()) if f.order else None, "order_label": order_label,
        "source_rows": int(ctx.source_row_count or len(ctx.frame)),
    }
    payload = {"meta": meta, "cube": cube, "static": {"hist": static.get("hist")}, "metrics_registry": metrics_registry}
    o = ctx.overall_dq
    date_exclusions = int(cube["missing_date_rows"])
    date_exclusion_text = (f"{date_exclusions:,} rows excluded from time-series due to missing/invalid dates; included in the all-time total"
                           if cube["has_time"] else "0 rows excluded from time-series; dataset contains no datetime column")
    date_exclusion_chip = _chip(date_exclusion_text, "warn" if date_exclusions else "info")
    dq_chip = ""
    if o.get("after") is not None:
        kind = "good" if o["after"] >= 95 else "warn" if o["after"] >= 85 else "bad"
        dq_chip = _chip(f"Data quality {o['after']:.1f}/100 ({o['rag']})", kind)
    period = ""
    ts = a.timeseries
    if ts.get("available"):
        period = f"{ts['first']:%d %b %Y} – {ts['last']:%d %b %Y}"
    scope = (f"repeatable sample of {a.n_rows:,} from {meta['source_rows']:,} source rows"
             if a.sampled else f"{a.n_rows:,} source rows analysed")
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>{html.escape(meta['title'])}</title><style>{CSS}</style></head><body><div class='wrap'>",
        "<header class='top'><div>",
        f"<h1>{html.escape(metric_label)} dashboard</h1>",
        f"<div class='sub'>Run {html.escape(ctx.run_id)} · {html.escape(period)} · {html.escape(scope)} · generated {html.escape(ctx.generated_at)}</div></div>",
        f"<div class='actions'>{dq_chip}{date_exclusion_chip}"
        "<button type='button' id='download-csv'>Download Filtered CSV</button>"
        "<button type='button' id='export-png'>Export Dashboard / Chart PNG</button>"
        "<button type='button' onclick='window.print()'>Print / Save PDF</button></div></header>",
        ("<section class='audit-callout' aria-labelledby='audit-title'>"
         "<h2 id='audit-title'>Assumptions &amp; Definitions Applied / Audit</h2><h3>Metric verification &amp; row eligibility · Business definitions</h3>"
         + (f"<p class='muted'><strong>Fiscal Calendar:</strong> {html.escape(str(meta.get('fiscal_calendar') or 'Jan-Dec Calendar Year'))}"
            + (" · " + ", ".join(f"{html.escape(str(x.get('fiscal_year')))}: {float(x.get('value') or 0):,.2f}" for x in (meta.get("fiscal_summary") or [])[:5]) if meta.get("fiscal_summary") else "")
            + "</p>")
         + _collapsible_list_html([*ctx.audit_lines(), *(ctx.assumptions[:6]), *(ctx.technical_lineage_lines() if hasattr(ctx, "technical_lineage_lines") else [])], "Show all assumptions, definitions & eligibility caveats") + "</section>"),
        _bluf_html(ctx),
        _executive_decisions_html(ctx),
        "<div class='filters' id='filters' role='group' aria-label='Global dashboard filters'><div class='scope'><strong>Filters · KPIs &amp; Core Trends</strong><span class='muted'>Global filters synchronize all interactive totals, charts and drill-down rows.</span></div></div>",
        "<section aria-labelledby='kpi-title'><h2 id='kpi-title'>Decision KPIs · selected value vs. prior complete period</h2><div class='grid tiles' id='tiles' aria-live='polite'></div></section>",
    ]
    if is_mixed_unconverted and (metrics_registry.get("currency_partitions") or []):
        part_rows = []
        for p in metrics_registry.get("currency_partitions") or []:
            if not isinstance(p, dict) or p.get("eligible_total") is None:
                continue
            code = html.escape(str(p.get("currency_code") or "UNSPECIFIED"))
            elig = f"{float(p['eligible_total']):,.2f}"
            raw = f"{float(p.get('raw_total') or 0.0):,.2f}"
            st = "Conserved" if p.get("conserves", True) else "Conservation FAIL"
            part_rows.append(f"<tr><td><strong>{code}</strong></td><td>{elig}</td><td>{raw}</td><td>{st}</td></tr>")
        if part_rows:
            parts.append(
                "<section class='currency-partitions' aria-labelledby='currency-part-title'>"
                "<h2 id='currency-part-title'>Mixed-Currency Partitions (No Cross-Currency Sum)</h2>"
                "<div class='card'><table><thead><tr><th>Currency</th><th>Eligible Total</th><th>Raw Total</th><th>Status</th></tr></thead>"
                f"<tbody>{''.join(part_rows)}</tbody></table></div></section>"
            )
    if cube["has_time"]:
        trend_title = str(titles.get("trend") or f"Review {metric_label} change by {cube['grain'].lower()}.")
        parts.append(f"<div class='grid'>{_card('c-trend', trend_title, 'Period-over-period badges use complete periods only. Hover or use arrow keys.')}</div>")
    if cube["dims"]:
        parts.append("<section><h2>Where the value comes from</h2><div class='muted' style='margin-bottom:6px'>Click a bar to filter the whole dashboard by that segment; click again to clear.</div><div class='grid cols-2'>")
        for i, d in enumerate(cube["dims"]):
            parts.append(_card(f"c-dim{i}", _dimension_title(ctx, d['key'], metric_label), f"Top 10 of {len(d['values'])}"))
        parts.append("</div></section>")
    columns = list(structured_payload["records"][0]) if structured_payload["records"] else []
    parts.append(
        "<section aria-labelledby='drill-title'><h2 id='drill-title'>Explore the filtered records</h2>"
        "<div class='muted'>The table is paginated at 25 rows; strings are rendered as text and exports use the current filters.</div>"
        "<div class='drill-controls'><span id='drill-count' class='muted' aria-live='polite'></span><div id='drill-pager'></div></div>"
        f"<div id='drill-table' data-columns='{html.escape(json.dumps(columns), quote=True)}'></div></section>"
    )
    parts.append("<section class='deep-dive' aria-labelledby='deep-dive-title'><h2 id='deep-dive-title'>Full-Dataset Deep Dives (Unfiltered)</h2><div class='muted'>These profiles, domain tables, insights, and recommendations use the full analyzed dataset and do not change with the filters above.</div>")
    two = []
    if static.get("hist"):
        two.append(_card("c-hist", str(titles.get("distribution") or f"Review {metric_label} dispersion."), f"Row level, {static['hist']['note']}; dashed = median / mean (all data)"))
    if static.get("cross"):
        cross_title = str(titles.get("driver") or static['cross_title'])
        two.append(f"<div class='card'><div class='card-h'><div><h2>{html.escape(cross_title)}</h2><div class='muted'>All data; darker = larger</div></div></div>{static['cross']}</div>")
    if two:
        parts.append(f"<section><h2>Shape of the data</h2><div class='grid cols-2'>{''.join(two)}</div></section>")
    if static.get("domain_categories"):
        category_title = str(static.get("domain_categories_title") or "Prioritize product categories using the available performance table.")
        parts.append(f"<section><h2>{html.escape(category_title)}</h2><div class='muted'>Full analyzed dataset; top and bottom 10 by GMV, order volume, and average review score.</div><div class='card'>{static['domain_categories']}</div></section>")
    if static.get("domain_unit_economics"):
        parts.append(f"<section><h2>Unit economics: price and freight</h2><div class='grid cols-2'><div class='card'>{static['domain_unit_economics']}</div><div class='card'><h2>Highest freight-to-price states</h2>{static['domain_freight']}</div></div></section>")
    if static.get("domain_delivery"):
        parts.append(f"<section><h2>Delivery delay and customer review impact</h2><div class='muted'>On-time versus late delivery averages; descriptive association, not a causal estimate.</div><div class='card'>{static['domain_delivery']}</div></section>")
    if static.get("domain_cohort"):
        cohort_title = str(static.get("domain_cohort_title") or "Review repeat-purchase cohorts before scaling acquisition.")
        parts.append(f"<section><h2>{html.escape(cohort_title)}</h2><div class='card'>{static['domain_cohort']}</div></section>")
    parts.append(f"<section><h2>Key insights</h2><div class='card'><ul class='ins'>{static['insights']}</ul></div></section>")
    parts.append(f"<section><h2>Recommended actions</h2><div class='card'>{static['recs']}</div></section>")
    if static.get("rfm"):
        parts.append(f"<section><h2>Customer segments (RFM)</h2><div class='card'>{static['rfm']}</div></section>")
    if static.get("dq"):
        parts.append(f"<section><h2>Data quality</h2><div class='card'>{static['dq']}<div class='muted' style='margin-top:6px'>Score = 35% completeness + 25% validity + 20% uniqueness + 20% consistency. Green ≥ 95, amber ≥ 85. *Consistency after cleaning is enforced by the standardisation rules, not re-measured.</div></div></section>")
    if static.get("issues"):
        parts.append(f"<section><h2>Top data issues</h2><div class='card'>{static['issues']}<div class='muted' style='margin-top:6px'>Full list: data_issues_register.csv</div></div></section>")
    parts.append(f"<section><h2>KPI definitions</h2><div class='card'>{static['kpidefs']}</div></section>")
    # Embed generated PNG charts directly as base64 data URIs so exported HTML works offline
    embedded_charts_html: list[str] = []
    if getattr(ctx, "run_dir", None) and Path(ctx.run_dir).is_dir():
        import base64
        seen_names: set[str] = set()
        png_candidates: list[Path] = []
        for fname in (getattr(ctx, "chart_files", None) or []):
            p = Path(ctx.run_dir) / Path(str(fname)).name
            if p.is_file() and p.suffix.casefold() in {".png", ".jpg", ".jpeg"} and p.name not in seen_names:
                seen_names.add(p.name)
                png_candidates.append(p)
        for p in sorted(Path(ctx.run_dir).glob("*.png")):
            if p.is_file() and p.name not in seen_names:
                seen_names.add(p.name)
                png_candidates.append(p)
        for chart_path in png_candidates[:28]:
            try:
                encoded = base64.b64encode(chart_path.read_bytes()).decode("ascii")
                mime = "image/png" if chart_path.suffix.casefold() == ".png" else "image/jpeg"
                title_txt = label(chart_path.stem)
                embedded_charts_html.append(
                    f"<div class='card'><div class='card-h'><div><h2>{html.escape(title_txt)}</h2></div></div>"
                    f"<img src='data:{mime};base64,{encoded}' alt='{html.escape(title_txt)}' "
                    f"style='width:100%;height:auto;max-height:360px;object-fit:contain;display:block;border-radius:6px;' /></div>"
                )
            except OSError:
                continue
    if embedded_charts_html:
        parts.append(f"<section aria-labelledby='offline-charts-title'><h2 id='offline-charts-title'>Generated Analytical Charts</h2><div class='grid cols-2'>{''.join(embedded_charts_html)}</div></section>")
    parts.append("</section>")
    definitions = "".join(f"<li><strong>{html.escape(item['label'])}:</strong> {html.escape(item['definition'])}</li>"
                          for item in structured_payload["metadata"]["kpi_definitions"])
    caveat_list = list(structured_payload["metadata"]["caveats"] or [])
    caveats_html = _collapsible_list_html(caveat_list, "Show all governance caveats")
    parts.append(
        "<footer class='governance-footer'><h2>Governance &amp; Reconciliation</h2><ul class='governance'>"
        f"<li><strong>Last refresh (UTC):</strong> {html.escape(structured_payload['metadata']['generated_at'])}</li>"
        f"<li><strong>Data source:</strong> {html.escape(structured_payload['metadata']['data_source'])}</li>"
        f"<li><strong>Sample size:</strong> n = {structured_payload['metadata']['row_count_clean']:,} cleaned rows"
        f" ({structured_payload['metadata']['row_count_raw']:,} raw rows)</li>"
        f"<li><strong>KPI definitions:</strong><ul>{definitions}</ul></li>"
        f"<li><strong>Known caveats:</strong>{caveats_html}</li>"
        "</ul><p>Figures are computed from cleaned data. Compare against analysis_workbook.xlsx (Reconciliation tab).</p></footer>"
    )
    parts.append("<div class='tt' id='tt' role='tooltip'></div></div>")
    parts.append(
        f"<script type='application/json' id='dp-data'>{_safe_json(payload)}</script>"
        f"<script type='application/json' id='dashboard-payload'>{_safe_json(structured_payload)}</script>"
        f"<script>{JS}</script></body></html>"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(parts), encoding="utf-8")
    return path
