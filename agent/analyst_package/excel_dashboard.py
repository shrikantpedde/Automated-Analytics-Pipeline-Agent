"""Interactive Excel dashboard (`excel_interactive_dashboard.xlsx`).

A real Excel dashboard, not a data dump: the user picks a period range and up to four segment filters from
drop-downs and every KPI card, trend and segment chart recalculates with SUMIFS formulas over a compact
"Data" cube (period x segment, top values + Other). Built with XlsxWriter so the formulas carry cached
values for the default view (previewers that do not calculate still show numbers; Excel recalculates live).
Nothing here is dataset-specific: field names come from the analysis.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pandas as pd

from .context import PackageContext
from .engine import entity_label, fmt_num, label
from src.analytics_guardrails import classify_column_role

TOP_VALUES = 12
MAX_CUBE_ROWS = 30_000
MAX_LEN = 100
NAVY, SLATE, BLUE, LIGHT, INPUT = "#1B365D", "#4A5568", "#2A78D6", "#EFF6FF", "#FFF4C2"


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
    return s.astype("string").fillna("(missing)").str.slice(0, MAX_LEN)


def build_cube(ctx: PackageContext) -> dict[str, Any]:
    """Return a period-by-four-dimension cube for dashboard formulas and chart summaries."""
    a, f, df, ts = ctx.analysis, ctx.analysis.fields, ctx.frame, ctx.analysis.timeseries
    preferred = []
    for patterns in (("payment_methods", "payment_type", "payment_method"),
                     ("customer_state", "state", "region"), ("product_category", "category", "product_categories")):
        match = next((c for c in df.columns if any(p in str(c).casefold() for p in patterns)), None)
        if match:
            preferred.append(match)
    candidates = list(dict.fromkeys([*preferred, *f.dims]))
    dims = [c for c in candidates if c in df.columns and df[c].nunique(dropna=True) > 1
            and classify_column_role(c, df[c].dropna().head(100).tolist(), str(df[c].dtype)) not in {"free_text", "lifecycle_status"}][:4]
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
    work = work[mask.to_numpy()]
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
    for i, r in enumerate(rows.itertuples(index=False), start=1):
        wd.write_number(i, 0, int(r.p))
        wd.write_string(i, 1, periods[int(r.p) - 1] if 1 <= int(r.p) <= n_p else "(no date)")
        wd.write_string(i, 2, str(r.d1))
        wd.write_string(i, 3, str(r.d2))
        wd.write_number(i, 4, float(r.val))
        wd.write_number(i, 5, int(r.n))
        wd.write_number(i, 6, int(r.nn))
        wd.write_string(i, 7, str(r.d3))
        wd.write_string(i, 8, str(r.d4))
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
            return S("d_val", start, end, filters)
        return f"IFERROR({S('d_val', start, end, filters)}/{S('d_nn', start, end, filters)},0)"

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
    if a.sampled:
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
                     else f'IFERROR({S("d_val", str(no), str(no))}/{S("d_nn", str(no), str(no))},NA())')
            val = float(per_tot["val"].get(no, 0.0)) if is_sum else (float(per_tot["val"].get(no, 0.0)) / per_tot["nn"].get(no, 1) if per_tot["nn"].get(no, 0) else 0.0)
            ws.write_formula(r, 2, f"=IF(AND({no}>={REF['startNo']},{no}<={REF['endNo']}),{inner},NA())", f_tn, val)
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

    # Domain tabs are generated from the same run's audited Olist outputs. These tables
    # are intentionally separate from the clean analysis workbook and contain no native Excel charts there.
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
        tab = wb.add_worksheet(sheet_name)
        tab.hide_gridlines(2)
        tab.freeze_panes(3, 0)
        tab.merge_range(0, 0, 0, min(max(len(domain_frame.columns) - 1, 0), 12), title, f_title)
        tab.write_string(1, 0, f"Generated for run {ctx.run_id}; values use the same audited domain metrics as the reports.", f_sub)
        headers = [str(column)[:250] or f"Column {index + 1}" for index, column in enumerate(domain_frame.columns)]
        for column, header in enumerate(headers):
            tab.write_string(2, column, header, f_th)
        for row_index, values in enumerate(domain_frame.itertuples(index=False, name=None), start=3):
            for column, value in enumerate(values):
                if pd.isna(value):
                    tab.write_blank(row_index, column, None, f_td)
                elif isinstance(value, (bool,)):
                    tab.write_boolean(row_index, column, value)
                elif isinstance(value, (int, float)) and math.isfinite(float(value)):
                    tab.write_number(row_index, column, float(value), f_tn if headers[column] not in {"freight_to_price_ratio", "average_review_score"} else f_tp)
                else:
                    tab.write_string(row_index, column, str(value)[:32767], f_td)
        tab.autofilter(2, 0, 2 + len(domain_frame), len(headers) - 1)
        tab.set_column(0, max(len(headers) - 1, 0), 22)
        tab.set_column(0, 0, 32)
        if "cohort_month" in domain_frame.columns:
            first_value_col = 1
            last_value_col = len(headers) - 1
            if last_value_col >= first_value_col:
                tab.conditional_format(3, first_value_col, 2 + len(domain_frame), last_value_col,
                                       {"type": "3_color_scale", "min_color": "#FEE2E2", "mid_color": "#FEF3C7", "max_color": "#BBF7D0"})

    # Keep the business charts within the same interactive dashboard workbook and below
    # the formula-driven overview. Each domain tab still exposes the full filterable table.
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
        ch = wb.add_chart({"type": "column"})
        ch.add_series({"name": "Average review score", "categories": ["Delivery SLA", 3, delivery_frame.columns.get_loc("delivery_status"), 2 + len(delivery_frame), delivery_frame.columns.get_loc("delivery_status")],
                       "values": ["Delivery SLA", 3, delivery_frame.columns.get_loc("average_review_score"), 2 + len(delivery_frame), delivery_frame.columns.get_loc("average_review_score")],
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
    ws.set_landscape()
    ws.fit_to_pages(1, 0)
    ws.set_paper(9)
    ws.activate()
    wb.close()
    return path
