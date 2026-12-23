"""Interactive Excel dashboard (`excel_interactive_dashboard.xlsx`).

A real Excel dashboard, not a data dump: the user picks a period range and up to four segment filters from
drop-downs and every KPI card, trend and segment chart recalculates with SUMIFS formulas over a compact
"Data" cube (period x segment, top values + Other). Built with XlsxWriter so the formulas carry cached
values for the default view (previewers that do not calculate still show numbers; Excel recalculates live).
Nothing here is dataset-specific: field names come from the analysis.
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..date_parsing import parse_dates
from .context import PackageContext
from .engine import entity_label, fmt_num, label
from .presentation import analytical_dimensions, is_high_cardinality, presentation_columns
from src.analytics_guardrails import classify_column_role

TOP_VALUES = 12
MAX_CUBE_ROWS = 30_000
MAX_EXCEL_DATA_ROWS = 6_250
MAX_LEN = 100
NAVY, SLATE, BLUE, LIGHT, INPUT = "#1B365D", "#4A5568", "#2A78D6", "#EFF6FF", "#FFF4C2"


def _excel_detail_preview(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Return the bounded detail rows and the full source row count."""
    return frame.head(MAX_EXCEL_DATA_ROWS), len(frame)


def title_case_metric(text: str) -> str:
    """Title-case metric names properly, keeping acronyms uppercase."""
    words = text.split()
    result = []
    for w in words:
        if w.isupper() and len(w) > 1:
            result.append(w)
        else:
            result.append(w.capitalize())
    return " ".join(result)


def _esc(ref: str) -> str:
    """Excel expression: exact-match SUMIFS criterion for the text in `ref` (wildcards and operators escaped)."""
    return f'"="&SUBSTITUTE(SUBSTITUTE(SUBSTITUTE({ref},"~","~~"),"*","~*"),"?","~?")'


def _clean_str(s: pd.Series) -> pd.Series:
    vals = s.astype("string").fillna("(missing)")
    if vals.empty or int(vals.str.len().max() or 0) <= MAX_LEN:
        return vals
    return vals.str.slice(0, MAX_LEN)


def _safe_aggregate(values: pd.Series, is_sum: bool) -> float:
    numeric = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if numeric.empty:
        return 0.0
    result = numeric.sum() if is_sum else numeric.mean()
    return float(result) if math.isfinite(float(result)) else 0.0


def _build_cube_duckdb(ctx: PackageContext) -> dict[str, Any] | None:
    """Aggregate the Excel SUMIFS cube over 100% of eligible rows in DuckDB."""
    source_path = getattr(ctx, "data_source_path", None)
    if not source_path or not Path(source_path).is_file():
        return None

    from agent.config import open_duckdb_connection
    from agent.sql_utils import qi, ql
    from .metrics_registry import _eligibility_filter

    a, f, df, ts = ctx.analysis, ctx.analysis.fields, ctx.frame, ctx.analysis.timeseries
    preferred = []
    for patterns in (("payment_methods", "payment_type", "payment_method"),
                     ("customer_state", "state", "region"), ("product_category", "category", "product_categories")):
        match = next((c for c in df.columns if any(p in str(c).casefold() for p in patterns)), None)
        if match:
            preferred.append(match)
    candidates = list(dict.fromkeys([*preferred, *f.dims]))
    dims = [c for c in analytical_dimensions(df, candidates) if df[c].nunique(dropna=True) > 1][:4]

    src_path = Path(source_path)
    source = (
        f"read_parquet({ql(str(src_path))})"
        if src_path.suffix.casefold() == ".parquet"
        else f"read_csv_auto({ql(str(src_path))}, header=true, parallel=true, null_padding=false, sample_size=20480)"
    )
    spill_base = (Path(ctx.run_dir) / ".duckdb_tmp") if getattr(ctx, "run_dir", None) else None
    domain = str(getattr(ctx, "domain", "") or ((getattr(ctx, "audit", {}) or {}).get("semantic_profile") or {}).get("domain") or "")
    eligibility = _eligibility_filter([str(c) for c in df.columns], domain=domain) or "TRUE"

    with open_duckdb_connection(temp_directory=spill_base, preserve_insertion_order=False) as con:
        schema = con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()
        type_by_name = {str(r[0]): str(r[1]).upper() for r in schema}
        metric = str(f.metric) if f.metric and f.metric in type_by_name else None
        date = str(f.date) if f.date and f.date in type_by_name and ts.get("available") else None
        if metric:
            m_q = qi(metric)
            m_expr = m_q if any(t in type_by_name[metric] for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "HUGEINT")) else f"TRY_CAST({m_q} AS DOUBLE)"
            val_expr = f"COALESCE(CASE WHEN {m_expr} IS NOT NULL AND isfinite(CAST({m_expr} AS DOUBLE)) THEN CAST({m_expr} AS DOUBLE) ELSE 0.0 END, 0.0)"
            nn_expr = f"CASE WHEN {m_expr} IS NOT NULL AND isfinite(CAST({m_expr} AS DOUBLE)) THEN 1 ELSE 0 END"
            weight_expr = f"SUM(ABS(CASE WHEN {m_expr} IS NOT NULL AND isfinite(CAST({m_expr} AS DOUBLE)) THEN CAST({m_expr} AS DOUBLE) ELSE 0.0 END))"
        else:
            val_expr = "1.0"
            nn_expr = "1"
            weight_expr = "COUNT(*)"

        if date and ts.get("available"):
            d_q = qi(date)
            d_expr = f"CAST({d_q} AS TIMESTAMP)" if any(t in type_by_name[date] for t in ("DATE", "TIME", "TIMESTAMP")) else f"TRY_CAST({d_q} AS TIMESTAMP)"
            grain = str(ts.get("grain") or "M")
            unit = {"D": "day", "W": "week", "M": "month", "Q": "quarter", "Y": "year", "A": "year"}.get(grain.upper(), "month")
            period_expr = f"DATE_TRUNC('{unit}', {d_expr})"
            series_periods = [str(p) for p in ts["series"].index]
            partial = [bool(x) for x in ts["series"]["excluded_from_growth"].tolist()]
            lookup = {p: i + 1 for i, p in enumerate(series_periods)}
            p_rows = con.execute(
                f"SELECT DISTINCT {period_expr} FROM {source} WHERE ({eligibility}) AND {d_expr} IS NOT NULL ORDER BY 1"
            ).fetchall()
            period_case_parts: list[str] = []
            for r_p in p_rows:
                p_str = str(pd.Period(pd.Timestamp(r_p[0]), freq=grain))
                if p_str not in lookup:
                    series_periods.append(p_str)
                    partial.append(False)
                    lookup[p_str] = len(series_periods)
                period_case_parts.append(f"WHEN {period_expr} = TIMESTAMP '{pd.Timestamp(r_p[0]).strftime('%Y-%m-%d %H:%M:%S')}' THEN {lookup[p_str]}")
            p_sql = f"CASE WHEN {d_expr} IS NULL THEN 0 " + " ".join(period_case_parts) + " ELSE 0 END" if period_case_parts else "0"
            skipped = int(con.execute(f"SELECT COUNT(*) FROM {source} WHERE ({eligibility}) AND ({d_expr} IS NULL)").fetchone()[0] or 0)
            periods = series_periods
            grain_name = ts.get("grain_name", "Period")
        else:
            p_sql = "1"
            skipped = 0
            periods, partial, grain_name = ["All"], [False], "Period"

        dim_specs: list[tuple[str, list[str], bool]] = []
        for d in dims[:4]:
            if d not in type_by_name:
                continue
            raw_d = f"COALESCE(NULLIF(TRIM(CAST({qi(d)} AS VARCHAR)), ''), '(missing)')"
            s_expr = f"CASE WHEN LENGTH({raw_d}) > {MAX_LEN} THEN SUBSTR({raw_d}, 1, {MAX_LEN}) ELSE {raw_d} END"
            top_rows = con.execute(
                f"SELECT {s_expr} AS v, {weight_expr} AS w FROM {source} WHERE ({eligibility}) GROUP BY 1 ORDER BY w DESC, v LIMIT {TOP_VALUES + 1}"
            ).fetchall()
            keep = [str(r[0]) for r in top_rows[:TOP_VALUES]]
            has_other = len(top_rows) > TOP_VALUES
            dim_specs.append((d, keep, has_other))

        def _dim_sql(idx: int) -> str:
            if idx >= len(dim_specs):
                return "'All'"
            d_col, keep_vals, _ = dim_specs[idx]
            raw_d = f"COALESCE(NULLIF(TRIM(CAST({qi(d_col)} AS VARCHAR)), ''), '(missing)')"
            s_expr = f"CASE WHEN LENGTH({raw_d}) > {MAX_LEN} THEN SUBSTR({raw_d}, 1, {MAX_LEN}) ELSE {raw_d} END"
            clauses = " ".join(f"WHEN {ql(v)} THEN {ql(v)}" for v in keep_vals)
            return f"CASE {s_expr} {clauses} ELSE 'Other' END" if clauses else "'Other'"

        while True:
            d_exprs = [_dim_sql(i) for i in range(4)]
            cnt = int(con.execute(
                f"SELECT COUNT(*) FROM (SELECT {p_sql} AS p, {', '.join(f'{e} AS d{i+1}' for i, e in enumerate(d_exprs))} "
                f"FROM {source} WHERE ({eligibility}) GROUP BY 1, 2, 3, 4, 5) g"
            ).fetchone()[0] or 0)
            if cnt <= MAX_CUBE_ROWS or not dim_specs:
                break
            dim_specs.pop()

        d_exprs = [_dim_sql(i) for i in range(4)]
        agg_rows = con.execute(
            f"SELECT {p_sql} AS p, {', '.join(f'{e} AS d{i+1}' for i, e in enumerate(d_exprs))}, "
            f"SUM({val_expr}) AS val, COUNT(*) AS n, SUM({nn_expr}) AS nn "
            f"FROM {source} WHERE ({eligibility}) GROUP BY 1, 2, 3, 4, 5 ORDER BY 1, 2, 3, 4, 5"
        ).fetchall()

    cube = pd.DataFrame(agg_rows, columns=["p", "d1", "d2", "d3", "d4", "val", "n", "nn"])
    if cube.empty:
        cube = pd.DataFrame(columns=["p", "d1", "d2", "d3", "d4", "val", "n", "nn"])
    dim_meta = []
    for i in range(4):
        if i < len(dim_specs):
            d_col, keep_vals, has_other = dim_specs[i]
            vals = keep_vals + (["Other"] if has_other else [])
            dim_meta.append({"label": label(d_col), "values": vals})
        else:
            dim_meta.append(None)
    return {
        "periods": periods,
        "partial": partial,
        "grain": grain_name,
        "dims": dim_meta,
        "rows": cube,
        "skipped_no_date": skipped,
        "full_population": True,
    }


def build_cube(ctx: PackageContext) -> dict[str, Any]:
    """Return a period-by-four-dimension cube for dashboard formulas and chart summaries."""
    try:
        duckdb_cube = _build_cube_duckdb(ctx)
        if duckdb_cube is not None:
            return duckdb_cube
    except Exception:
        pass
    a, f, df, ts = ctx.analysis, ctx.analysis.fields, ctx.frame, ctx.analysis.timeseries
    preferred = []
    for patterns in (("payment_methods", "payment_type", "payment_method"),
                     ("customer_state", "state", "region"), ("product_category", "category", "product_categories")):
        match = next((c for c in df.columns if any(p in str(c).casefold() for p in patterns)), None)
        if match:
            preferred.append(match)
    candidates = list(dict.fromkeys([*preferred, *f.dims]))
    dims = [c for c in analytical_dimensions(df, candidates) if df[c].nunique(dropna=True) > 1][:4]
    skipped = 0
    if f.date and ts.get("available"):
        per = df[f.date].dt.to_period(ts["grain"])
        lookup = {p: i + 1 for i, p in enumerate(ts["series"].index)}
        pno = per.map(lookup)
        mask = pno.notna()
        skipped = int((~mask).sum())
        periods = [str(p) for p in ts["series"].index]
        partial = [bool(x) for x in ts["series"]["excluded_from_growth"].tolist()]
        grain = ts.get("grain_name", "Period")
    else:
        pno, mask = pd.Series(1, index=df.index), pd.Series(True, index=df.index)
        periods, partial, grain = ["All"], [False], "Period"
    metric = df[f.metric].astype(float) if f.metric else pd.Series(1.0, index=df.index)
    work = pd.DataFrame({"p": pno.fillna(0).astype(int), "val": metric.fillna(0.0), "n": 1, "nn": metric.notna().astype(int)})
    dim_meta = []
    for i in range(4):
        if i < len(dims):
            s = _clean_str(df[dims[i]])
            weight = metric.abs().fillna(0) if f.metric else pd.Series(1.0, index=df.index)
            order = weight.groupby(s).sum().sort_values(ascending=False)
            keep = [str(v) for v in order.index[:TOP_VALUES]]
            work[f"d{i + 1}"] = s.where(s.isin(keep), "Other").astype(str)
            vals = keep + (["Other"] if len(order) > TOP_VALUES else [])
            dim_meta.append({"label": label(dims[i]), "values": vals})
        else:
            work[f"d{i + 1}"] = "All"
            dim_meta.append(None)
    dim_count = len(dims)
    group_cols = ["p", *[f"d{i + 1}" for i in range(4)]]
    cube = work.groupby(group_cols, observed=True).agg(val=("val", "sum"), n=("n", "sum"), nn=("nn", "sum")).reset_index()
    while len(cube) > MAX_CUBE_ROWS and dim_count:
        dim_count -= 1
        dim_meta[dim_count] = None
        work[f"d{dim_count + 1}"] = "All"
        cube = work.groupby(group_cols, observed=True).agg(val=("val", "sum"), n=("n", "sum"), nn=("nn", "sum")).reset_index()
    cube = cube.sort_values(group_cols).reset_index(drop=True)
    return {"periods": periods, "partial": partial, "grain": grain, "dims": dim_meta, "rows": cube, "skipped_no_date": skipped}


def build_excel_dashboard(path: Path, ctx: PackageContext) -> Path:
    import xlsxwriter

    a, f = ctx.analysis, ctx.analysis.fields
    cube = build_cube(ctx)
    rows: pd.DataFrame = cube["rows"]
    periods, partial, dims = cube["periods"], cube["partial"], cube["dims"]
    n_p, n_rows = len(periods), len(rows)
    is_sum = f.metric_agg == "sum" or not f.metric
    ml = label(f.metric) if f.metric else "Records"
    ent = entity_label(f.order, True) if f.order and f.order in ctx.frame.columns and ctx.frame[f.order].nunique() >= 0.999 * len(ctx.frame) else "Rows"
    has_time = cube["periods"] != ["All"]

    path.parent.mkdir(parents=True, exist_ok=True)
    wb = xlsxwriter.Workbook(str(path), {"strings_to_numbers": False, "strings_to_formulas": False, "strings_to_urls": False})
    wb.set_calc_mode("auto")
    wb.set_properties({"title": f"DataPilot AI interactive dashboard - {ctx.run_id}", "author": "DataPilot AI"})
    ws = wb.add_worksheet("Dashboard")
    wd = wb.add_worksheet("Data")
    wl = wb.add_worksheet("Lists")
    wl.hide()

    num = "#,##0.00"
    F = lambda **k: wb.add_format({"font_name": "Calibri", "font_size": 10, **k})  # noqa: E731
    f_title = F(bold=True, font_size=20, font_color=NAVY)
    f_sub = F(font_color=SLATE, italic=True)
    f_sec = F(bold=True, font_size=12, font_color="#FFFFFF", bg_color=NAVY)
    f_lbl = F(bold=True, font_color=NAVY, align="right", valign="vcenter")
    f_inp = F(bold=True, bg_color=INPUT, border=1, border_color="#D69E2E", align="center", valign="vcenter")
    f_kl = F(font_size=9, font_color=SLATE, bg_color=LIGHT, align="center", valign="vcenter", top=1, left=1, right=1, border_color="#BFD4EE", text_wrap=True)
    f_kv = F(bold=True, font_size=20, font_color=NAVY, bg_color=LIGHT, align="center", valign="vcenter", left=1, right=1, num_format=num, border_color="#BFD4EE")
    f_kvp = F(bold=True, font_size=20, font_color=NAVY, bg_color=LIGHT, align="center", valign="vcenter", left=1, right=1, num_format="+0.0%;-0.0%;0.0%", border_color="#BFD4EE")
    f_kvg = F(bold=True, font_size=20, font_color=NAVY, bg_color=LIGHT, align="center", valign="vcenter", left=1, right=1, num_format="0.0%", border_color="#BFD4EE")
    f_kvi = F(bold=True, font_size=20, font_color=NAVY, bg_color=LIGHT, align="center", valign="vcenter", left=1, right=1, num_format="#,##0", border_color="#BFD4EE")
    f_ks = F(font_size=8, font_color=SLATE, bg_color=LIGHT, align="center", valign="vcenter", bottom=1, left=1, right=1, border_color="#BFD4EE", text_wrap=True)
    f_th = F(bold=True, font_color="#FFFFFF", bg_color=BLUE, border=1, border_color="#BFD4EE", align="center", text_wrap=True)
    f_td = F(border=1, border_color="#E2E8F0")
    f_tn = F(border=1, border_color="#E2E8F0", num_format=num)
    f_tp = F(border=1, border_color="#E2E8F0", num_format="0.0%")
    f_warn = F(bold=True, font_color="#C53030")
    f_find = F(text_wrap=True, valign="top", font_color="#1A202C")
    f_note = F(italic=True, font_color=SLATE, font_size=9, text_wrap=True, valign="top")

    # ---------------------------------------------------------------- Data (cube) -----------------------------------
    heads = ["PeriodNo", "Period", "Dim1", "Dim2", ml, ent, "NonNull", "Dim3", "Dim4"]
    for c, h in enumerate(heads):
        wd.write_string(0, c, h, f_th)
    if n_rows:
        p_vals = [int(x) for x in rows["p"].tolist()]
        wd.write_column(1, 0, p_vals)
        wd.write_column(1, 1, [periods[pv - 1] if 1 <= pv <= n_p else "(no date)" for pv in p_vals])
        wd.write_column(1, 2, [str(x) for x in rows["d1"].tolist()])
        wd.write_column(1, 3, [str(x) for x in rows["d2"].tolist()])
        wd.write_column(1, 4, [float(x) for x in rows["val"].tolist()])
        wd.write_column(1, 5, [int(x) for x in rows["n"].tolist()])
        wd.write_column(1, 6, [int(x) for x in rows["nn"].tolist()])
        wd.write_column(1, 7, [str(x) for x in rows["d3"].tolist()])
        wd.write_column(1, 8, [str(x) for x in rows["d4"].tolist()])
    last = max(n_rows, 1) + 1
    wd.set_column(0, 0, 10)
    wd.set_column(1, 3, 22)
    wd.set_column(4, 6, 14)
    wd.set_column(7, 8, 22)
    wd.freeze_panes(1, 0)
    if n_rows:
        wd.add_table(0, 0, last - 1, 8, {"name": "DashboardData", "style": "Table Style Medium 2", "columns": [{"header": h} for h in heads]})
    for nm, col in (("d_p", "A"), ("d_d1", "C"), ("d_d2", "D"), ("d_val", "E"), ("d_n", "F"), ("d_nn", "G"), ("d_d3", "H"), ("d_d4", "I")):
        wb.define_name(nm, f"=Data!${col}$2:${col}${last}")

    # ---------------------------------------------------------------- Lists (drop-down sources + helpers) ------------
    wl.write_string(0, 0, "Periods")
    for i, p in enumerate(periods, start=1):
        wl.write_string(i, 0, p)
    for k in range(4):
        wl.write_string(0, 1 + k, f"Dim{k + 1} values")
        if dims[k]:
            wl.write_string(1, 1 + k, "All")
            for i, v in enumerate(dims[k]["values"], start=2):
                wl.write_string(i, 1 + k, v)
    wb.define_name("periods_list", f"=Lists!$A$2:$A${n_p + 1}")
    for k in range(4):
        if dims[k]:
            wb.define_name(f"dim{k + 1}_list", f"=Lists!${'BCDE'[k]}$2:${'BCDE'[k]}${len(dims[k]['values']) + 2}")
    # selection cells on the Dashboard
    c_from, c_to = "Dashboard!$C$5", "Dashboard!$F$5"
    c_dims = [f"Dashboard!${col}$6" for col in ("C", "F", "I", "L")]
    wl.write_string(0, 6, "Helper")

    # Helper cell addresses (H2..H10 on the Lists sheet).
    # We use DIRECT absolute references everywhere in formulas instead of named
    # ranges so that standard Excel (all versions) never raises #NAME?.
    # Row index (1-based in Excel): H2=startNo, H3=endNo, H4=crit1 .. H7=crit4,
    #                                H8=winLen,  H9=priorStart, H10=priorEnd
    H = lambda row: f"Lists!$H${row}"   # noqa: E731  — absolute ref helper
    REF = {
        "startNo":    H(2),
        "endNo":      H(3),
        "crit1":      H(4),
        "crit2":      H(5),
        "crit3":      H(6),
        "crit4":      H(7),
        "winLen":     H(8),
        "priorStart": H(9),
        "priorEnd":   H(10),
    }

    # Write helper formulas using only direct-cell refs (no cross-name deps).
    helpers_ordered = [
        ("startNo",    f"=IFERROR(MATCH({c_from},Lists!$A$2:Lists!$A${n_p + 1},0),1)" if has_time else "=1"),
        ("endNo",      f"=IFERROR(MATCH({c_to},Lists!$A$2:Lists!$A${n_p + 1},0),{n_p})" if has_time else "=1"),
        ("crit1",      f'=IF(OR({c_dims[0]}="All",{c_dims[0]}=""),"*",{_esc(c_dims[0])})' if dims[0] else '="*"'),
        ("crit2",      f'=IF(OR({c_dims[1]}="All",{c_dims[1]}=""),"*",{_esc(c_dims[1])})' if dims[1] else '="*"'),
        ("crit3",      f'=IF(OR({c_dims[2]}="All",{c_dims[2]}=""),"*",{_esc(c_dims[2])})' if dims[2] else '="*"'),
        ("crit4",      f'=IF(OR({c_dims[3]}="All",{c_dims[3]}=""),"*",{_esc(c_dims[3])})' if dims[3] else '="*"'),
        # winLen / priorStart / priorEnd use direct cell refs — no circular name deps
        ("winLen",     f"=MAX(0,{H(3)}-{H(2)}+1)"),
        ("priorStart", f"={H(2)}-{H(8)}"),
        ("priorEnd",   f"={H(2)}-1"),
    ]
    cached = {
        "startNo": 1, "endNo": n_p if has_time else 1,
        **{f"crit{k}": "*" for k in range(1, 5)},
        "winLen": n_p if has_time else 1,
        "priorStart": 1 - (n_p if has_time else 1), "priorEnd": 0,
    }
    for i, (nm, formula) in enumerate(helpers_ordered, start=1):
        wl.write_string(i, 6, nm)
        wl.write_formula(i, 7, formula, None, cached[nm])
        # still register names so external tools / VBA can reference them
        wb.define_name(nm, f"=Lists!$H${i + 1}")

    # ---------------------------------------------------------------- formulas ------------------------------------------
    # All formula helpers use DIRECT absolute cell references for the data ranges
    # and helper values, avoiding every named-range lookup that can cause #NAME?.
    # Data column refs — direct absolute ranges (no named ranges in formula text)
    # `last` is already computed above (max(n_rows, 1) + 1)
    COL = {
        "d_p":   f"Data!$A$2:$A${last}",
        "d_d1":  f"Data!$C$2:$C${last}",
        "d_d2":  f"Data!$D$2:$D${last}",
        "d_val": f"Data!$E$2:$E${last}",
        "d_n":   f"Data!$F$2:$F${last}",
        "d_nn":  f"Data!$G$2:$G${last}",
        "d_d3":  f"Data!$H$2:$H${last}",
        "d_d4":  f"Data!$I$2:$I${last}",
    }

    def S(col: str, start: str = "startNo", end: str = "endNo", filters: dict[int, str] | None = None) -> str:
        """Build a SUMIFS formula using direct cell references throughout."""
        filters = filters or {}
        # resolve start/end: if it's a known name, swap to direct ref; else keep literal
        s_ref = REF.get(start, start)
        e_ref = REF.get(end, end)
        col_ref = COL.get(col, col)
        dp_ref = COL["d_p"]
        criteria = "".join(
            f",{COL.get(f'd_d{k + 1}', f'd_d{k+1}')},{filters.get(k, REF[f'crit{k + 1}'])}"
            for k in range(4)
        )
        return f'SUMIFS({col_ref},{dp_ref},">="&{s_ref},{dp_ref},"<="&{e_ref}{criteria})'

    def head(start: str = "startNo", end: str = "endNo", filters: dict[int, str] | None = None) -> str:
        if is_sum:
            expression = S("d_val", start, end, filters)
            if has_time and cube["skipped_no_date"] and start == "startNo" and end == "endNo":
                expression = f"({expression}+IF(AND({REF['startNo']}=1,{REF['endNo']}={n_p}),{S('d_val', '0', '0', filters)},0))"
            return expression
        numerator, denominator = S("d_val", start, end, filters), S("d_nn", start, end, filters)
        if has_time and cube["skipped_no_date"] and start == "startNo" and end == "endNo":
            include_undated = f"AND({REF['startNo']}=1,{REF['endNo']}={n_p})"
            numerator = f"({numerator}+IF({include_undated},{S('d_val', '0', '0', filters)},0))"
            denominator = f"({denominator}+IF({include_undated},{S('d_nn', '0', '0', filters)},0))"
        return f"IFERROR({numerator}/{denominator},0)"

    tot_val, tot_n, tot_nn = float(rows["val"].sum()), int(rows["n"].sum()), int(rows["nn"].sum())
    headline_all = tot_val if is_sum else (tot_val / tot_nn if tot_nn else 0.0)

    # ---------------------------------------------------------------- Dashboard layout ----------------------------------
    ws.hide_gridlines(2)
    ws.set_column(0, 0, 2)
    ws.set_column(1, 12, 14.5)
    ws.set_zoom(90)
    ws.merge_range(0, 1, 0, 12, f"{ml} dashboard - {ctx.run_id}", f_title)
    ws.set_row(0, 30)
    source_rows = int(ctx.source_row_count or len(ctx.frame))
    if cube.get("full_population"):
        sub = f"Interactive: change the yellow cells; every figure and chart recalculates. DuckDB aggregated all {source_rows:,} eligible source rows"
    elif a.sampled:
        sub = (f"Interactive: change the yellow cells; every figure and chart recalculates. "
               f"DuckDB profiled {source_rows:,} source rows; this dashboard uses a repeatable {len(ctx.frame):,}-row analysis sample.")
    else:
        sub = f"Interactive: change the yellow cells; every figure and chart recalculates. Source: {source_rows:,} analysed rows"
    if cube["skipped_no_date"]:
        sub += f" ({cube['skipped_no_date']:,} rows without a valid date are excluded from this view)"
    ws.merge_range(1, 1, 1, 12, sub + ".", f_sub)
    audit_lines = ctx.audit_lines()
    if audit_lines:
        ws.merge_range(2, 1, 2, 12, "\n".join(audit_lines), f_note)
        ws.set_row(2, min(120, max(42, 14 * len(audit_lines))))
    ws.merge_range(3, 1, 3, 12, "FILTERS", f_sec)
    if has_time:
        ws.write_string(4, 1, "From period", f_lbl)
        ws.write_string(4, 2, periods[0], f_inp)
        ws.data_validation(4, 2, 4, 2, {"validate": "list", "source": "=periods_list"})
        ws.write_string(4, 4, "To period", f_lbl)
        ws.write_string(4, 5, periods[-1], f_inp)
        ws.data_validation(4, 5, 4, 5, {"validate": "list", "source": "=periods_list"})
        # Direct cell refs — avoids #NAME? in older Excel
        ws.write_formula(4, 7, f'=IF({REF["endNo"]}<{REF["startNo"]},"\'To\' is before \'From\' - totals show 0","")', f_warn, "")
    for k, (rowi, coli) in enumerate(((5, 2), (5, 5), (5, 8), (5, 11))):
        if dims[k]:
            ws.write_string(rowi, coli - 1, dims[k]["label"], f_lbl)
            ws.write_string(rowi, coli, "All", f_inp)
            ws.data_validation(rowi, coli, rowi, coli, {"validate": "list", "source": f"=dim{k + 1}_list"})
    if ctx.overall_dq.get("after") is not None:
        ws.merge_range(4, 9, 4, 12,
                       f"Data health {float(ctx.overall_dq['after']):.1f}/100 ({ctx.overall_dq.get('rag', 'n/a')})",
                       f_kv)

    # KPI cards (6 cards x 2 columns)
    ws.merge_range(7, 1, 7, 12, "KEY NUMBERS FOR THE SELECTION", f_sec)
    ws.set_row(8, 30)
    ws.set_row(9, 34)
    ws.set_row(10, 26)
    cur = head()
    prior = head("priorStart", "priorEnd")
    # Use direct cell refs in change_f to avoid #NAME?
    _wl, _ps = REF["winLen"], REF["priorStart"]
    change_f = f'=IF(OR({_wl}<1,{_ps}<1),"n/a",IFERROR({cur}/{prior}-1,"n/a"))' if is_sum else f'=IF(OR({_wl}<1,{_ps}<1),"n/a",IFERROR({cur}-{prior},"n/a"))'
    cards = [
        (f"{ml} ({'total' if is_sum else 'average'})", f"={cur}", headline_all, f_kv, "for the selected period and segments"),
        (ent, f"={S('d_n')}", tot_n, f_kvi, "records in the selection"),
        (f"Average {ml.lower()} per {ent[:-1].lower() if ent.endswith('s') else 'record'}" if is_sum else "Rows with a value",
         f"=IFERROR({S('d_val')}/{S('d_n')},0)" if is_sum else f"={S('d_nn')}", (tot_val / tot_n if tot_n else 0.0) if is_sum else tot_nn, f_kv if is_sum else f_kvi, "selection"),
        ("Periods selected", f"={REF['winLen']}" if has_time else "=1", n_p if has_time else 1, f_kvi, cube["grain"].lower() + "s" if has_time else "no date column"),
        ("Change vs previous window" if is_sum else "Difference vs previous window", change_f, "n/a", f_kvp if is_sum else f_kv, "same-length window just before 'From'"),
        ("Share of full dataset" if is_sum else "vs overall average", f"=IFERROR({cur}/{headline_all if headline_all else 1},0)" if is_sum else f"=IFERROR({cur}/{headline_all if headline_all else 1}-1,0)",
         1.0 if is_sum else 0.0, f_kvg if is_sum else f_kvp, "selection / all data" if is_sum else "selection vs all data"),
    ]
    # the "share" formula must use the dataset total as a constant-free formula so it stays right if the cube changes
    total_filters = {k: '"*"' for k in range(4)}
    total_expr = head("1", str(n_p), total_filters) if has_time else head("1", "1", total_filters)
    cards[5] = (cards[5][0], (f"=IFERROR({cur}/{total_expr},0)" if is_sum else f"=IFERROR({cur}/{total_expr}-1,0)"), cards[5][2], cards[5][3], cards[5][4])
    for i, (lbl, formula, cache, fmt, subl) in enumerate(cards):
        c0 = 1 + 2 * i
        ws.merge_range(8, c0, 8, c0 + 1, lbl, f_kl)
        ws.merge_range(9, c0, 9, c0 + 1, "", fmt)
        ws.write_formula(9, c0, formula, fmt, cache)
        ws.merge_range(10, c0, 10, c0 + 1, subl, f_ks)
    ws.conditional_format(9, 9, 9, 10, {"type": "cell", "criteria": ">", "value": 0, "format": wb.add_format({"font_color": "#1A7F4B"})})
    ws.conditional_format(9, 9, 9, 10, {"type": "cell", "criteria": "<", "value": 0, "format": wb.add_format({"font_color": "#C53030"})})

    # static key findings
    ws.merge_range(12, 1, 12, 12, "KEY FINDINGS (full dataset - these do not change with the filters)", f_sec)
    finds = (ctx.insights + ctx.extra_insights)[:3]
    for i in range(3):
        ws.set_row(13 + i, 30)
        if i < len(finds):
            ws.merge_range(13 + i, 1, 13 + i, 12, f"{i + 1}. {finds[i]['title']} - {finds[i]['finding']}", f_find)

    # tables first (charts reference them) - placed below the charts
    t0 = 57                                         # first table row (0-based)
    ws.merge_range(t0 - 2, 1, t0 - 2, 12, "SUPPORTING CALCULATIONS (formulas - they feed the charts above)", f_sec)
    series = ctx.analysis.timeseries["series"] if has_time else None
    # --- trend table (cols B:D)
    if has_time:
        ws.write_string(t0 - 1, 1, "Period", f_th)
        ws.write_string(t0 - 1, 2, ml if is_sum else f"{ml} (avg)", f_th)
        ws.write_string(t0 - 1, 3, "Status", f_th)
        per_tot = rows.groupby("p").agg(val=("val", "sum"), nn=("nn", "sum"))
        for i, p in enumerate(periods):
            r = t0 + i
            no = i + 1
            ws.write_string(r, 1, p, f_td)
            inner = (S("d_val", str(no), str(no)) if is_sum
                     else f'IFERROR({S("d_val", str(no), str(no))}/{S("d_nn", str(no), str(no))},0)')
            val = float(per_tot["val"].get(no, 0.0)) if is_sum else (float(per_tot["val"].get(no, 0.0)) / per_tot["nn"].get(no, 1) if per_tot["nn"].get(no, 0) else 0.0)
            ws.write_formula(r, 2, f'=IF(AND({no}>={REF["startNo"]},{no}<={REF["endNo"]}),IFERROR({inner},0),"")', f_tn, val)
            status_series = a.timeseries["series"]["period_status"] if has_time else None
            status_text = str(status_series.iloc[i]) if status_series is not None else ("Incomplete / Cutoff Period" if partial[i] else "Complete")
            ws.write_string(r, 3, status_text, f_td)
        ws.conditional_format(t0, 2, t0 + n_p - 1, 2, {"type": "errors", "format": wb.add_format({"font_color": "#C0C7D0"})})
        t_end = t0 + n_p - 1
    # --- segment tables (cols F:H and J:L)
    seg_ranges: list[tuple[int, int, int, int]] = []
    for k in (0, 1):
        if not dims[k]:
            continue
        c0 = 5 if k == 0 else 9
        vals = dims[k]["values"]
        ws.write_string(t0 - 1, c0, dims[k]["label"], f_th)
        ws.write_string(t0 - 1, c0 + 1, ml if is_sum else f"{ml} (avg)", f_th)
        ws.write_string(t0 - 1, c0 + 2, "Share" if is_sum else "vs overall", f_th)
        sub_rows = rows.groupby(f"d{k + 1}").agg(val=("val", "sum"), nn=("nn", "sum"))
        for i, v in enumerate(vals):
            r = t0 + i
            ref = f"{'FJ'[k]}{r + 1}"
            crit = _esc(ref)
            ws.write_string(r, c0, v, f_td)
            val = float(sub_rows["val"].get(v, 0.0)) if is_sum else (float(sub_rows["val"].get(v, 0.0)) / sub_rows["nn"].get(v, 1) if sub_rows["nn"].get(v, 0) else 0.0)
            ws.write_formula(r, c0 + 1, "=" + head("startNo", "endNo", {k: crit}), f_tn, val)
            vcell = f"{'G' if k == 0 else 'K'}{r + 1}"
            rng = f"${'G' if k == 0 else 'K'}${t0 + 1}:${'G' if k == 0 else 'K'}${t0 + len(vals)}"
            if is_sum:
                share = val / tot_val if tot_val else 0.0
                ws.write_formula(r, c0 + 2, f"=IFERROR({vcell}/SUM({rng}),0)", f_tp, share)
            else:
                ws.write_formula(r, c0 + 2, f"=IFERROR({vcell}/{head()}-1,0)", f_tp, (val / headline_all - 1) if headline_all else 0.0)
        ws.conditional_format(t0, c0 + 1, t0 + len(vals) - 1, c0 + 1, {"type": "data_bar", "bar_color": "#7FB2F0", "bar_solid": True})
        seg_ranges.append((k, t0, t0 + len(vals) - 1, c0))

    # ---------------------------------------------------------------- charts ---------------------------------------------
    if has_time:
        ch = wb.add_chart({"type": "line"})
        ch.add_series({"name": ml, "categories": ["Dashboard", t0, 1, t_end, 1], "values": ["Dashboard", t0, 2, t_end, 2],
                       "line": {"color": BLUE, "width": 2.5}, "marker": {"type": "circle", "size": 5, "fill": {"color": BLUE}, "border": {"color": "#FFFFFF"}}})
        ch.set_title({"name": f"{title_case_metric(ml)} by {title_case_metric(cube['grain'].lower())} (selected range)", "name_font": {"size": 12, "color": NAVY}})
        ch.set_y_axis({"num_format": "#,##0.00", "major_gridlines": {"visible": True, "line": {"color": "#E2E8F0"}}})
        ch.set_x_axis({"num_font": {"rotation": -45}})
        ch.set_legend({"none": True})
        if hasattr(ch, "show_na_as_empty_cell"):
            ch.show_na_as_empty_cell()
        ch.set_size({"width": 1230, "height": 330})
        ws.insert_chart(17, 1, ch)
        ws.merge_range(16, 1, 16, 12, "TREND", f_sec)
    seg_start_row = 36 if has_time else 17
    ws.merge_range(seg_start_row - 1, 1, seg_start_row - 1, 12, "SEGMENTS (respect the period range and the other segment filter)", f_sec)
    for idx, (k, r0, r1, c0) in enumerate(seg_ranges):
        ch = wb.add_chart({"type": "bar"})
        ch.add_series({"name": ml, "categories": ["Dashboard", r0, c0, r1, c0], "values": ["Dashboard", r0, c0 + 1, r1, c0 + 1],
                       "fill": {"color": BLUE}, "gap": 40})
        ch.set_title({"name": f"{title_case_metric(ml)} by {dims[k]['label']}", "name_font": {"size": 12, "color": NAVY}})
        ch.set_y_axis({"reverse": True})
        ch.set_x_axis({"num_format": "#,##0.00", "major_gridlines": {"visible": True, "line": {"color": "#E2E8F0"}}})
        ch.set_legend({"none": True})
        ch.set_size({"width": 600 if len(seg_ranges) > 1 else 1230, "height": 330})
        ws.insert_chart(seg_start_row, 1 + 6 * idx, ch)
    note_row = t0 + max(n_p if has_time else 0, 14) + 1
    ws.merge_range(note_row, 1, note_row + 1, 12,
                   "Notes: segment lists show the top 12 values by the measure plus 'Other'. Partial periods remain visible in totals and are clearly labeled. "
                   "The Data sheet holds the formula-driven cube behind the four dropdown filters. Figures reconcile to analysis_workbook.xlsx for the same rows.", f_note)

    # Domain tabs are generated from audited CSV outputs and use bounded Excel previews.
    domain_tables = [
        ("category_performance.csv", "Categories", "Category performance"),
        ("freight_economics_by_state.csv", "Freight", "Freight economics by state"),
        ("delivery_review_impact.csv", "Delivery SLA", "Delivery SLA and review impact"),
        ("cohort_retention.csv", "Cohort retention", "Monthly cohort retention"),
    ]
    domain_frames: dict[str, pd.DataFrame] = {}
    for filename, sheet_name, title in domain_tables:
        csv_path = ctx.run_dir / filename
        if not csv_path.is_file():
            continue
        try:
            domain_frame = pd.read_csv(csv_path)
        except (OSError, pd.errors.ParserError, UnicodeError):
            continue
        if domain_frame.empty:
            continue
        domain_frames[sheet_name] = domain_frame
        domain_preview, domain_row_count = _excel_detail_preview(domain_frame)
        tab = wb.add_worksheet(sheet_name)
        tab.hide_gridlines(2)
        tab.freeze_panes(3, 0)
        tab.merge_range(0, 0, 0, min(max(len(domain_frame.columns) - 1, 0), 12), title, f_title)
        domain_note = f"Generated for run {ctx.run_id}; values use the same audited domain metrics as the reports."
        if domain_row_count > len(domain_preview):
            domain_note += f" This Excel sheet displays the first {len(domain_preview):,} of {domain_row_count:,} rows; full detail remains in {filename}."
        tab.merge_range(1, 0, 1, min(max(len(domain_frame.columns) - 1, 0), 12), domain_note, f_note)
        tab.set_row(1, 36)
        headers = [str(column)[:250] or f"Column {index + 1}" for index, column in enumerate(domain_frame.columns)]
        for column, header in enumerate(headers):
            tab.write_string(2, column, header, f_th)
        for row_index, values in enumerate(domain_preview.itertuples(index=False, name=None), start=3):
            for column, value in enumerate(values):
                if pd.isna(value):
                    tab.write_blank(row_index, column, None, f_td)
                elif isinstance(value, (bool,)):
                    tab.write_boolean(row_index, column, value)
                elif isinstance(value, (int, float)) and math.isfinite(float(value)):
                    tab.write_number(row_index, column, float(value), f_tn if headers[column] not in {"freight_to_price_ratio", "average_review_score"} else f_tp)
                else:
                    tab.write_string(row_index, column, str(value)[:32767], f_td)
        tab.autofilter(2, 0, 2 + len(domain_preview), len(headers) - 1)
        tab.set_column(0, max(len(headers) - 1, 0), 22)
        tab.set_column(0, 0, 32)
        if "cohort_month" in domain_frame.columns:
            first_value_col = 1
            last_value_col = len(headers) - 1
            if last_value_col >= first_value_col:
                tab.conditional_format(3, first_value_col, 2 + len(domain_preview), last_value_col,
                                       {"type": "3_color_scale", "min_color": "#FEE2E2", "mid_color": "#FEF3C7", "max_color": "#BBF7D0"})

    # Keep business charts in the same workbook below the formula-driven overview.
    chart_row = note_row + 4
    ws.merge_range(chart_row, 1, chart_row, 12, "ECOMMERCE DOMAIN ANALYSIS", f_sec)
    chart_row += 2
    category_frame = domain_frames.get("Categories")
    if category_frame is not None and not category_frame.empty:
        cat_col = next((c for c in ("category", "product_category", "Description", "StockCode") if c in category_frame.columns), category_frame.columns[0])
        val_col = next((c for c in ("gmv", "Total Revenue", "revenue", "Total", "price") if c in category_frame.columns), None)
        if not val_col:
            val_col = next((c for c in category_frame.columns if pd.api.types.is_numeric_dtype(category_frame[c])), None)
        if val_col:
            top_count = min(len(category_frame), 10)
            if top_count:
                cat_idx = category_frame.columns.get_loc(cat_col)
                val_idx = category_frame.columns.get_loc(val_col)
                ch = wb.add_chart({"type": "bar"})
                ch.add_series({"name": str(val_col), "categories": ["Categories", 3, cat_idx, 2 + top_count, cat_idx],
                               "values": ["Categories", 3, val_idx, 2 + top_count, val_idx],
                               "fill": {"color": BLUE}, "data_labels": {"value": True, "num_format": "#,##0.00"}})
                title_dim = "product categories" if "category" in str(cat_col).lower() else ("products" if any(k in str(cat_col).lower() for k in ("desc", "stock", "item")) else str(cat_col).title())
                ch.set_title({"name": f"Top {title_dim} by {val_col}"})
                ch.set_y_axis({"reverse": True})
                ch.set_legend({"none": True})
                ch.set_size({"width": 720, "height": 330})
                ws.insert_chart(chart_row, 1, ch)
                chart_row += 19
    delivery_frame = domain_frames.get("Delivery SLA")
    if delivery_frame is not None and {"delivery_status", "average_review_score"}.issubset(delivery_frame.columns):
        delivery_rows = min(len(delivery_frame), MAX_EXCEL_DATA_ROWS)
        if delivery_rows:
            ch = wb.add_chart({"type": "column"})
            ch.add_series({"name": "Average review score", "categories": ["Delivery SLA", 3, delivery_frame.columns.get_loc("delivery_status"), 2 + delivery_rows, delivery_frame.columns.get_loc("delivery_status")],
                           "values": ["Delivery SLA", 3, delivery_frame.columns.get_loc("average_review_score"), 2 + delivery_rows, delivery_frame.columns.get_loc("average_review_score")],
                           "fill": {"color": NAVY}, "data_labels": {"value": True, "num_format": "0.00"}})
            ch.set_title({"name": "On-time versus late delivery review score"})
            ch.set_y_axis({"min": 0, "max": 5, "major_gridlines": {"visible": False}})
            ch.set_legend({"none": True})
            ch.set_size({"width": 720, "height": 300})
            ws.insert_chart(chart_row, 1, ch)
            chart_row += 18
    freight_frame = domain_frames.get("Freight")
    if freight_frame is not None and {"customer_state", "freight_to_price_ratio"}.issubset(freight_frame.columns):
        top_count = min(len(freight_frame), 10)
        ch = wb.add_chart({"type": "bar"})
        if top_count:
            ch.add_series({"name": "Freight to price ratio", "categories": ["Freight", 3, freight_frame.columns.get_loc("customer_state"), 2 + top_count, freight_frame.columns.get_loc("customer_state")],
                       "values": ["Freight", 3, freight_frame.columns.get_loc("freight_to_price_ratio"), 2 + top_count, freight_frame.columns.get_loc("freight_to_price_ratio")],
                       "fill": {"color": BLUE}, "data_labels": {"value": True, "num_format": "0.0%"}})
            ch.set_title({"name": "Highest freight-to-price states"})
            ch.set_y_axis({"reverse": True})
            ch.set_legend({"none": True})
            ch.set_size({"width": 720, "height": 330})
            ws.insert_chart(chart_row, 1, ch)

    # Enterprise three-tier tabs; the legacy Dashboard/Data/Lists views above stay
    # intact for existing consumers while these sheets provide the governed model.
    safe_columns = presentation_columns(
        ctx.frame, ctx.safe_columns, ctx.analysis.fields, limit=14, wide_threshold=16
    )
    clean_headers: list[str] = []
    source_for_header: dict[str, str] = {}
    for source_column in safe_columns:
        header = str(source_column)[:240] or "Field"
        suffix = 2
        base = header
        while header in source_for_header:
            header = f"{base[:230]}_{suffix}"
            suffix += 1
        clean_headers.append(header)
        source_for_header[header] = source_column
    if not clean_headers:
        clean_headers = []
    count_header = "dashboard_record_count"
    while count_header in clean_headers:
        count_header += "_value"
    clean_headers.append(count_header)
    source_for_header[count_header] = "__dashboard_record_count__"

    clean_ws = wb.add_worksheet("Clean_Data")
    engine_ws = wb.add_worksheet("KPI_Engine")
    executive_ws = wb.add_worksheet("Executive_Dashboard")
    audit_ws = wb.add_worksheet("Data_Dictionary_Audit")
    for tab, color in ((executive_ws, "#1B365D"), (engine_ws, "#2A78D6"),
                       (clean_ws, "#2E7D5B"), (audit_ws, "#D69E2E")):
        tab.set_tab_color(color)
        tab.hide_gridlines(2)

    export_frame, total_clean_rows = _excel_detail_preview(ctx.frame[safe_columns])
    export_rows = len(export_frame)
    is_truncated = export_rows < total_clean_rows
    clean_note = (
        f"Excel detail preview contains the first {export_rows:,} of {total_clean_rows:,} cleaned rows. "
        "Unfiltered KPI and chart values use full-dataset aggregates. When rows are truncated, "
        "selections on Executive_Dashboard recalculate against this exported preview. "
        "The complete cleaned table remains in master_analytics.csv and master_analytics.parquet."
    )

    clean_ws.freeze_panes(1, 0)
    clean_ws.set_column(len(clean_headers) - 1, len(clean_headers) - 1, None, None, {"hidden": True})
    clean_ws.write_row(0, 0, clean_headers, f_th)
    clean_ws.write_comment(0, 0, clean_note)
    metadata_col = len(clean_headers) + 1
    clean_ws.set_column(metadata_col, metadata_col, 72)
    clean_ws.write_string(0, metadata_col, "Export metadata", f_th)
    clean_ws.write_string(1, metadata_col, clean_note, f_note)
    clean_ws.set_row(1, 54)
    numeric_format = wb.add_format({"num_format": "#,##0.00"})
    date_format = wb.add_format({"num_format": "yyyy-mm-dd"})
    text_format = wb.add_format({"num_format": "@"})
    if safe_columns and export_rows > 0:
        for col_index, col_name in enumerate(safe_columns):
            series = export_frame[col_name]
            if pd.api.types.is_datetime64_any_dtype(series):
                clean_ws.set_column(col_index, col_index, 20, date_format)
                stamps = series.dt.tz_localize(None) if getattr(series.dt, "tz", None) is not None else series
                clean_ws.write_column(1, col_index, [None if v is pd.NaT else v for v in stamps.dt.to_pydatetime().tolist()])
            elif pd.api.types.is_bool_dtype(series):
                clean_ws.set_column(col_index, col_index, 14)
                clean_ws.write_column(1, col_index, [None if v is None or v is pd.NA else bool(v) for v in series.tolist()])
            elif pd.api.types.is_numeric_dtype(series):
                clean_ws.set_column(col_index, col_index, 18, numeric_format)
                vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64", na_value=float("nan"))
                clean_ws.write_column(1, col_index, [v if (v == v and math.isfinite(v)) else None for v in vals.tolist()])
            else:
                clean_ws.set_column(col_index, col_index, 20, text_format)
                clean_ws.write_column(1, col_index, [
                    v[:32767] if isinstance(v, str) and v else (None if (v is None or v == "" or v != v) else str(v)[:32767])
                    for v in series.tolist()
                ])
        clean_ws.write_column(1, len(safe_columns), [1] * export_rows)
    else:
        count_col_idx = len(safe_columns)
        for row_index in range(1, export_rows + 1):
            clean_ws.write_number(row_index, count_col_idx, 1)
    clean_last_row = max(1, export_rows)
    clean_ws.add_table(0, 0, clean_last_row, len(clean_headers) - 1, {
        "name": "tbl_CleanData",
        "style": "Table Style Medium 4",
        "columns": [{"header": header} for header in clean_headers],
    })

    source_to_clean = {source: header for header, source in source_for_header.items() if source}
    metric_header = source_to_clean.get(f.metric) if f.metric else None
    date_header = source_to_clean.get(f.date) if f.date else None
    dim_sources: list[str] = []
    for source in f.dims:
        if source not in source_to_clean:
            continue
        role = classify_column_role(source, ctx.frame[source].dropna().head(100).tolist(), str(ctx.frame[source].dtype))
        if role not in {"free_text", "lifecycle_status"} and ctx.frame[source].nunique(dropna=True) > 1 and not is_high_cardinality(ctx.frame[source], str(source)):
            dim_sources.append(source)
        if len(dim_sources) >= 4:
            break
    clean_ref = lambda header: f"tbl_CleanData[{header.replace(']', ']]')}]"  # noqa: E731
    row_count_ref = clean_ref(count_header)
    input_fmt = wb.add_format({"bold": True, "bg_color": INPUT, "border": 1, "align": "center", "locked": False})
    section_fmt = wb.add_format({"bold": True, "font_color": "#FFFFFF", "bg_color": NAVY})
    card_label_fmt = wb.add_format({"bold": True, "font_color": NAVY, "bg_color": LIGHT, "align": "center", "text_wrap": True, "border": 1})
    card_value_fmt = wb.add_format({"bold": True, "font_size": 18, "font_color": NAVY, "bg_color": LIGHT, "align": "center", "num_format": "#,##0.00", "border": 1})
    card_pct_fmt = wb.add_format({"bold": True, "font_size": 15, "font_color": NAVY, "bg_color": LIGHT, "align": "center", "num_format": "+0.0%;-0.0%;0.0%", "border": 1})
    note_fmt = wb.add_format({"font_color": SLATE, "italic": True, "text_wrap": True, "valign": "top"})

    executive_ws.set_column("A:A", 3)
    executive_ws.set_column("B:M", 16)
    executive_ws.set_zoom(90)
    executive_ws.merge_range("B1:M1", f"{ml} executive dashboard · {ctx.run_id}", f_title)
    executive_ws.merge_range("B2:M2", clean_note, f_note)
    executive_ws.set_row(1, 42)
    executive_ws.merge_range("B3:M3", "GLOBAL FILTERS · " + ("All figures in " + ctx.currency["code"] if ctx.currency else "All figures are currency-neutral units"), section_fmt)
    executive_ws.write("B4", "Date range" if date_header else "Date range (not available)", f_lbl)
    executive_ws.write("C4", "All", input_fmt)
    executive_ws.write("K4", "Filter mode", f_lbl)
    executive_ws.write("L4", "Apply filters", input_fmt)
    engine_ws.write("G1", "filter_mode", f_th)
    engine_ws.write("G2", "Apply filters", text_format)
    engine_ws.write("G3", "Reset All Filters", text_format)
    executive_ws.data_validation("L4", {"validate": "list", "source": "=KPI_Engine!$G$2:$G$3"})
    if date_header:
        parsed_dates_full = parse_dates(ctx.frame[f.date])
        raw_dates = parsed_dates_full.dropna()
        period_frequency = ctx.analysis.timeseries.get("grain", "M")
        period_series_all = (
            parsed_dates_full.dt.to_period(period_frequency).astype(str)
            if not raw_dates.empty
            else pd.Series("", index=ctx.frame.index, dtype="object")
        )
        period_data: list[tuple[str, Any, Any]] = []
        if not raw_dates.empty:
            period_groups = pd.DataFrame({"date": raw_dates, "period": period_series_all.loc[raw_dates.index]}).groupby("period")["date"]
            period_data = [(str(name), values.min().to_pydatetime(), values.max().to_pydatetime()) for name, values in period_groups]
        period_values = ["All", *[row[0] for row in period_data]]
        engine_ws.write_row("H1", ["date_period", "date_start", "date_end"], f_th)
        engine_ws.write("H2", "All", text_format)
        engine_ws.write_datetime("I2", datetime(1900, 1, 1), date_format)
        engine_ws.write_datetime("J2", datetime(9999, 12, 31), date_format)
        for index, (period, start_date, end_date) in enumerate(period_data, start=2):
            engine_ws.write_string(index, 7, period)
            engine_ws.write_datetime(index, 8, start_date, date_format)
            engine_ws.write_datetime(index, 9, end_date, date_format)
        engine_ws.set_column("H:J", 16)
        executive_ws.data_validation("C4", {"validate": "list", "source": f"=KPI_Engine!$H$2:$H${len(period_values)+1}"})
    filter_cells: dict[str, str] = {}
    filter_selection_refs: dict[str, str] = {}
    dim_str_cache: dict[str, pd.Series] = {}
    for dim_index, source in enumerate(dim_sources):
        row = 5 + dim_index
        cell = f"C{row}"
        executive_ws.write(f"B{row}", label(source), f_lbl)
        executive_ws.write(cell, "All", input_fmt)
        filter_selection_refs[source] = f"Executive_Dashboard!${cell[0]}${cell[1:]}"
        dim_series = ctx.frame[source].astype("string").fillna("(missing)")
        dim_str_cache[source] = dim_series
        vals = dim_series.value_counts().index[:100].astype(str).tolist()
        list_col = 11 + dim_index
        list_letter = xlsxwriter.utility.xl_col_to_name(list_col)
        engine_ws.write(0, list_col, f"{source}_values", f_th)
        engine_ws.write(1, list_col, "All", text_format)
        for list_index, value in enumerate(vals, start=2):
            engine_ws.write_string(list_index - 1, list_col, value[:MAX_LEN], text_format)
        executive_ws.data_validation(cell, {"validate": "list", "source": f"=KPI_Engine!${list_letter}$2:${list_letter}${len(vals)+2}"})
        filter_cells[source] = (
            f'IF(OR(Executive_Dashboard!$L$4="Reset All Filters",Executive_Dashboard!${cell[0]}${cell[1:]}="All"),'
            f'"*",Executive_Dashboard!${cell[0]}${cell[1:]})'
        )

    unfiltered_full_dataset_condition = "OR(Executive_Dashboard!$L$4=\"Reset All Filters\",AND("
    unfiltered_full_dataset_condition += ",".join([
        'Executive_Dashboard!$C$4="All"',
        *(f'{ref}="All"' for ref in filter_selection_refs.values()),
    ]) + "))"

    engine_ws.write_row("A1", ["calculation", "value", "baseline", "variance_pct", "rows", "valid_values"], f_th)
    date_criteria: list[str] = []
    dimension_criteria: list[str] = []
    if date_header:
        lookup_end = max(2, len(period_data) + 2)
        start_ref = f'IF(OR(Executive_Dashboard!$C$4="All",Executive_Dashboard!$L$4="Reset All Filters"),DATE(1900,1,1),INDEX($I$2:$I${lookup_end},MATCH(Executive_Dashboard!$C$4,$H$2:$H${lookup_end},0)))'
        end_ref = f'IF(OR(Executive_Dashboard!$C$4="All",Executive_Dashboard!$L$4="Reset All Filters"),DATE(9999,12,31),INDEX($J$2:$J${lookup_end},MATCH(Executive_Dashboard!$C$4,$H$2:$H${lookup_end},0)))'
        date_criteria.extend([f'{clean_ref(date_header)},">="&{start_ref}', f'{clean_ref(date_header)},"<="&{end_ref}'])
    for source in dim_sources:
        dimension_criteria.extend([
            clean_ref(source_to_clean[source]),
            filter_cells[source],
        ])
    criteria = [*date_criteria, *dimension_criteria]
    criteria_text = "," + ",".join(criteria) if criteria else ""
    dimension_text = "," + ",".join(dimension_criteria) if dimension_criteria else ""
    if metric_header:
        metric_ref = clean_ref(metric_header)
        aggregate_name = "SUMIFS" if is_sum else "AVERAGEIFS"
        selected_value = f'{aggregate_name}({metric_ref}{criteria_text})'
        all_value = f'{aggregate_name}({metric_ref}{dimension_text})'
        value_formula = (f'=IFERROR(IF(OR(Executive_Dashboard!$C$4="All",Executive_Dashboard!$L$4="Reset All Filters"),{all_value},{selected_value}),0)'
                         if date_header else f"=IFERROR({selected_value},0)")
        selected_nonnull = f'COUNTIFS({metric_ref},"<>"{criteria_text})'
        all_nonnull = f'COUNTIFS({metric_ref},"<>"{dimension_text})'
        nonnull_formula = (f'=IFERROR(IF(OR(Executive_Dashboard!$C$4="All",Executive_Dashboard!$L$4="Reset All Filters"),{all_nonnull},{selected_nonnull}),0)'
                           if date_header else f"=IFERROR({selected_nonnull},0)")
    else:
        selected_value = f'COUNTIFS({row_count_ref},">0"{criteria_text})'
        all_value = f'COUNTIFS({row_count_ref},">0"{dimension_text})'
        value_formula = (f'=IFERROR(IF(OR(Executive_Dashboard!$C$4="All",Executive_Dashboard!$L$4="Reset All Filters"),{all_value},{selected_value}),0)'
                         if date_header else f"=IFERROR({selected_value},0)")
        nonnull_formula = value_formula
        metric_ref = ""
    if is_truncated:
        value_formula = f'=IF({unfiltered_full_dataset_condition},{headline_all:.15g},{value_formula[1:]})'
        nonnull_formula = f'=IF({unfiltered_full_dataset_condition},{tot_nn},{nonnull_formula[1:]})'
    engine_ws.write_formula("B2", value_formula, numeric_format, headline_all)
    selected_count = f'COUNTIFS({row_count_ref},">0"{criteria_text})'
    all_count = f'COUNTIFS({row_count_ref},">0"{dimension_text})'
    rows_formula = (f'=IFERROR(IF(OR(Executive_Dashboard!$C$4="All",Executive_Dashboard!$L$4="Reset All Filters"),{all_count},{selected_count}),0)'
                    if date_header else f"=IFERROR({selected_count},0)")
    if is_truncated:
        rows_formula = f'=IF({unfiltered_full_dataset_condition},{len(ctx.frame)},{rows_formula[1:]})'
    engine_ws.write_formula("E2", rows_formula, f_kvi, len(ctx.frame))
    engine_ws.write_formula("F2", nonnull_formula, f_kvi, tot_nn)
    if date_header and metric_header:
        dimension_criteria = dimension_criteria.copy()
        baseline_formula = (
            f'=IF(OR(Executive_Dashboard!$C$4="All",Executive_Dashboard!$L$4="Reset All Filters"),0,IFERROR('
            f'{"SUMIFS" if is_sum else "AVERAGEIFS"}({metric_ref},'
            f'{clean_ref(date_header)},">="&({start_ref}-MAX(1,{end_ref}-{start_ref}+1)),'
            f'{clean_ref(date_header)},"<"&{start_ref}'
            f'{"," if dimension_criteria else ""}{",".join(dimension_criteria)}),0))'
        )
    else:
        baseline_formula = "=0"
    engine_ws.write_formula("C2", baseline_formula, numeric_format, 0)
    engine_ws.write_formula("D2", "=IFERROR(B2/C2-1,0)", f_kvp, 0)
    kpi_header_row = 5 + len(dim_sources)
    label_row = kpi_header_row + 1
    value_row = kpi_header_row + 2
    value_end_row = value_row + 1
    executive_ws.merge_range(f"B{kpi_header_row}:M{kpi_header_row}", "FILTERED KPI SUMMARY", section_fmt)
    executive_ws.merge_range(f"B{label_row}:D{label_row}", f"{ml} · current", card_label_fmt)
    executive_ws.merge_range(f"B{value_row}:D{value_end_row}", "", card_value_fmt)
    executive_ws.write_formula(f"B{value_row}", "=KPI_Engine!B2", card_value_fmt, headline_all)
    executive_ws.merge_range(f"E{label_row}:G{label_row}", "Baseline · prior window", card_label_fmt)
    executive_ws.merge_range(f"E{value_row}:G{value_end_row}", "", card_value_fmt)
    executive_ws.write_formula(f"E{value_row}", "=KPI_Engine!C2", card_value_fmt, 0)
    executive_ws.merge_range(f"H{label_row}:J{label_row}", "Variance vs. baseline", card_label_fmt)
    executive_ws.merge_range(f"H{value_row}:J{value_end_row}", "", card_pct_fmt)
    executive_ws.write_formula(f"H{value_row}", "=KPI_Engine!D2", card_pct_fmt, 0)
    executive_ws.merge_range(f"K{label_row}:M{label_row}", "Rows in selection", card_label_fmt)
    executive_ws.merge_range(f"K{value_row}:M{value_end_row}", "", card_value_fmt)
    executive_ws.write_formula(f"K{value_row}", "=KPI_Engine!E2", card_value_fmt, len(ctx.frame))

    chart_row = 11 + len(dim_sources)
    if date_header and period_data and metric_header:
        engine_ws.write_row("A4", ["period", "period_start", "period_end", "metric_value"], f_th)
        metric_num = pd.to_numeric(ctx.frame[f.metric], errors="coerce").replace([np.inf, -np.inf], np.nan)
        period_cache = (
            metric_num.groupby(period_series_all, observed=True).sum()
            if is_sum
            else metric_num.groupby(period_series_all, observed=True).mean()
        ).to_dict()
        for row_index, (period, start_date, end_date) in enumerate(period_data, start=5):
            engine_ws.write_string(row_index - 1, 0, period)
            engine_ws.write_datetime(row_index - 1, 1, start_date, date_format)
            engine_ws.write_datetime(row_index - 1, 2, end_date, date_format)
            trend_criteria = criteria.copy()
            trend_criteria.extend([f"{clean_ref(date_header)},\">=\"&B{row_index}", f"{clean_ref(date_header)},\"<=\"&C{row_index}"])
            trend_formula = f'=IF(OR(B{row_index}>{end_ref},C{row_index}<{start_ref}),"",IFERROR({"SUMIFS" if is_sum else "AVERAGEIFS"}({metric_ref},{",".join(trend_criteria)}),0))'
            raw_pv = period_cache.get(period)
            cache_val = float(raw_pv) if raw_pv is not None and pd.notna(raw_pv) and math.isfinite(float(raw_pv)) else 0.0
            if is_truncated:
                trend_formula = f'=IF({unfiltered_full_dataset_condition},{cache_val:.15g},{trend_formula[1:]})'
            engine_ws.write_formula(row_index - 1, 3, trend_formula, numeric_format, cache_val)
        trend_chart = wb.add_chart({"type": "line"})
        trend_chart.add_series({"name": ml, "categories": ["KPI_Engine", 4, 0, 3 + len(period_data), 0],
                                "values": ["KPI_Engine", 4, 3, 3 + len(period_data), 3],
                                "line": {"color": BLUE, "width": 2.5}, "marker": {"type": "circle", "size": 4},
                                "data_labels": {"value": True, "num_format": "#,##0.00"}})
        trend_chart.set_title({"name": f"Track {ml} across the selected period"})
        trend_chart.set_y_axis({"num_format": "#,##0.00"})
        trend_chart.set_legend({"none": True})
        trend_chart.set_size({"width": 900, "height": 300})
        executive_ws.insert_chart(chart_row, 1, trend_chart)
        chart_row += 17

    dim_metric_num = (
        pd.to_numeric(ctx.frame[f.metric], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if metric_header
        else None
    )
    for dim_index, source in enumerate(dim_sources[:2]):
        dimension_key = source_to_clean[source]
        dim_series = dim_str_cache.get(source)
        if dim_series is None:
            dim_series = ctx.frame[source].astype("string").fillna("(missing)")
        values = dim_series.value_counts().index[:12].astype(str).tolist()
        if metric_header and dim_metric_num is not None:
            grouped_dim = (
                dim_metric_num.groupby(dim_series, observed=True).sum()
                if is_sum
                else dim_metric_num.groupby(dim_series, observed=True).mean()
            )
            dim_val_map = {str(k): v for k, v in grouped_dim.items()}
        else:
            dim_val_map = {str(k): float(v) for k, v in dim_series.value_counts().items()}
        list_col = 14 + dim_index * 3
        label_letter = xlsxwriter.utility.xl_col_to_name(list_col)
        value_letter = xlsxwriter.utility.xl_col_to_name(list_col + 1)
        engine_ws.write_row(0, list_col, [f"{source}_chart_label", f"{source}_chart_value"], f_th)
        for item_index, value in enumerate(values, start=1):
            engine_ws.write_string(item_index, list_col, value[:MAX_LEN], text_format)
            chart_dimension_criteria: list[str] = []
            for other_source in dim_sources:
                if other_source == source:
                    continue
                chart_dimension_criteria.extend([
                    clean_ref(source_to_clean[other_source]),
                    filter_cells[other_source],
                ])
            chart_dimension_criteria.extend([clean_ref(dimension_key), f"{label_letter}{item_index+1}"])
            chart_criteria = chart_dimension_criteria.copy()
            if date_header:
                selected_chart_criteria = [
                    clean_ref(date_header), f'">="&{start_ref}',
                    clean_ref(date_header), f'"<="&{end_ref}',
                    *chart_dimension_criteria,
                ]
                if metric_header:
                    aggregate_name = "SUMIFS" if is_sum else "AVERAGEIFS"
                    selected_chart_value = f'{aggregate_name}({metric_ref},{",".join(selected_chart_criteria)})'
                    all_chart_value = f'{aggregate_name}({metric_ref},{",".join(chart_criteria)})'
                    formula = f'=IFERROR(IF(OR(Executive_Dashboard!$C$4="All",Executive_Dashboard!$L$4="Reset All Filters"),{all_chart_value},{selected_chart_value}),0)'
                else:
                    selected_chart_count = f'COUNTIFS({row_count_ref},">0",{",".join(selected_chart_criteria)})'
                    all_chart_count = f'COUNTIFS({row_count_ref},">0",{",".join(chart_criteria)})'
                    formula = f'=IFERROR(IF(OR(Executive_Dashboard!$C$4="All",Executive_Dashboard!$L$4="Reset All Filters"),{all_chart_count},{selected_chart_count}),0)'
            elif metric_header:
                aggregate_name = "SUMIFS" if is_sum else "AVERAGEIFS"
                formula = f'=IFERROR({aggregate_name}({metric_ref},{",".join(chart_criteria)}),0)'
            else:
                formula = f'=IFERROR(COUNTIFS({row_count_ref},">0",{",".join(chart_criteria)}),0)'
            raw_dv = dim_val_map.get(str(value))
            cache_val = float(raw_dv) if raw_dv is not None and pd.notna(raw_dv) and math.isfinite(float(raw_dv)) else 0.0
            if is_truncated:
                formula = f'=IF({unfiltered_full_dataset_condition},{cache_val:.15g},{formula[1:]})'
            engine_ws.write_formula(item_index, list_col + 1, formula, numeric_format, cache_val)
        if values:
            dim_chart = wb.add_chart({"type": "bar"})
            dim_chart.add_series({"name": ml, "categories": ["KPI_Engine", 1, list_col, len(values), list_col],
                                  "values": ["KPI_Engine", 1, list_col + 1, len(values), list_col + 1],
                                  "fill": {"color": BLUE}, "data_labels": {"value": True, "num_format": "#,##0.00"}})
            leader = values[0]
            dim_chart.set_title({"name": f"Prioritize {leader} in {label(source)}"})
            dim_chart.set_y_axis({"reverse": True})
            dim_chart.set_legend({"none": True})
            dim_chart.set_size({"width": 580, "height": 300})
            executive_ws.insert_chart(chart_row, 1 + (dim_index % 2) * 6, dim_chart)
        chart_row += 16 if dim_index % 2 else 0

    executive_ws.merge_range(chart_row, 1, chart_row, 12, "FILTERED RECORDS · detailed rows are on Clean_Data", section_fmt)
    executive_ws.merge_range(chart_row + 1, 1, chart_row + 2, 12,
                             f"Use Clean_Data to inspect {export_rows:,} exported rows out of {total_clean_rows:,}. "
                             "Executive_Dashboard filters and formulas use the exported table preview.", note_fmt)
    executive_ws.merge_range(chart_row + 4, 1, chart_row + 4, 12, "Assumptions & Definitions Applied · Governance & Reconciliation", section_fmt)
    from .metrics_registry import metrics_registry_for

    reg_periods_xl = (metrics_registry_for(ctx).get("periods") or {})
    fy_parts_xl = [
        f"{x.get('fiscal_year')}: {float(x.get('value') or 0):,.2f}"
        for x in (reg_periods_xl.get("fiscal_summary") or [])[:4]
        if isinstance(x, dict)
    ]
    fy_line_xl = (
        f"Fiscal Calendar: {reg_periods_xl.get('fiscal_calendar') or 'Jan-Dec Calendar Year'}"
        + (f" | Fiscal Summary: {', '.join(fy_parts_xl)}" if fy_parts_xl else "")
    )
    footer = [
        fy_line_xl,
        f"Last refresh (UTC): {ctx.generated_at}",
        f"Data source: {', '.join(Path(name).name for name in ctx.input_files) or 'Uploaded dataset'}",
        f"Sample size: n = {len(ctx.frame):,} cleaned rows; {int(ctx.source_row_count or len(ctx.frame)):,} raw rows.",
        *ctx.audit_lines(),
        *ctx.assumptions,
    ]
    for footer_index, line in enumerate(dict.fromkeys(footer), start=chart_row + 5):
        executive_ws.merge_range(footer_index, 1, footer_index, 12, line, note_fmt)
    executive_ws.set_landscape()
    executive_ws.fit_to_pages(1, 1)
    executive_ws.set_paper(9)
    executive_ws.print_area(0, 1, chart_row + len(footer) + 6, 12)
    executive_ws.protect("dashboard", {"select_locked_cells": True, "select_unlocked_cells": True})

    audit_ws.set_column("A:A", 28)
    audit_ws.set_column("B:B", 48)
    audit_ws.set_column("C:C", 24)
    audit_ws.write_row("A1", ["item", "definition_or_value", "status"], f_th)
    audit_ws.write_row("A2", ["Dataset", str(ctx.input_files), "Source metadata"], f_td)
    audit_ws.write_row("A3", ["Rows", f"raw={int(ctx.source_row_count or len(ctx.frame))}; clean={len(ctx.frame)}", "Reconciliation"], f_td)
    audit_ws.write_row("A4", ["Primary KPI", f"{ml}: {'sum' if is_sum else 'average'} of {f.metric or 'records'}", "Formula"], f_td)
    audit_ws.write_row("A5", ["Fiscal Calendar", str((metrics_registry_for(ctx).get("periods") or {}).get("fiscal_calendar") or "Jan-Dec Calendar Year"), "Business Definitions"], f_td)
    for index, (header, source) in enumerate(source_for_header.items(), start=6):
        audit_ws.write_row(index - 1, 0, [header, f"Source column: {source or 'count-only dataset'}", "Included" if source else "Safe fallback"], f_td)
    audit_row = 6 + len(source_for_header)
    for index, line in enumerate([*ctx.audit_lines(), *ctx.assumptions], start=audit_row):
        audit_ws.write_row(index - 1, 0, ["Governance", line, "Review"], f_td)
    audit_ws.write_row(audit_row + len(ctx.audit_lines()) + len(ctx.assumptions) - 1, 0,
                       ["Governance sign-off", "Reconciliation and caveats are documented; stakeholder review is pending.", "Pending review"], f_td)
    power_query = ctx.run_dir / "power_query_parameters.m"
    audit_ws.write("A1", "item", f_th)
    audit_ws.write("B1", "definition_or_value", f_th)
    audit_ws.write("C1", "status", f_th)
    query_row = audit_row + len(ctx.audit_lines()) + len(ctx.assumptions) + 1
    audit_ws.write("A" + str(query_row), "Power Query M reference", f_td)
    audit_ws.write("B" + str(query_row),
                   power_query.read_text(encoding="utf-8")[:30000] if power_query.is_file() else "Refresh reference was not provided for this run.", note_fmt)

    ws.set_landscape()
    ws.fit_to_pages(1, 0)
    ws.set_paper(9)
    ws.activate()
    wb.close()
    return path
