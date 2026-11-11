"""Interactive Excel dashboard (`excel_interactive_dashboard.xlsx`).

A real Excel dashboard, not a data dump: the user picks a period range and up to two segment filters from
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

TOP_VALUES = 12
MAX_CUBE_ROWS = 60_000
MAX_LEN = 100
NAVY, SLATE, BLUE, LIGHT, INPUT = "#1B365D", "#4A5568", "#2A78D6", "#EFF6FF", "#FFF4C2"


def _esc(ref: str) -> str:
    """Excel expression: exact-match SUMIFS criterion for the text in `ref` (wildcards and operators escaped)."""
    return f'"="&SUBSTITUTE(SUBSTITUTE(SUBSTITUTE({ref},"~","~~"),"*","~*"),"?","~?")'


def _clean_str(s: pd.Series) -> pd.Series:
    return s.astype("string").fillna("(missing)").str.slice(0, MAX_LEN)


def build_cube(ctx: PackageContext) -> dict[str, Any]:
    """Return {periods, partial, dims:[{label, values}], rows: DataFrame[p, d1, d2, val, n, nn], skipped_no_date}."""
    a, f, df, ts = ctx.analysis, ctx.analysis.fields, ctx.frame, ctx.analysis.timeseries
    dims = list(f.dims[:2])
    skipped = 0
    if f.date and ts.get("available"):
        per = df[f.date].dt.to_period(ts["grain"])
        lookup = {p: i + 1 for i, p in enumerate(ts["series"].index)}
        pno = per.map(lookup)
        mask = pno.notna()
        skipped = int((~mask).sum())
        periods = [str(p) for p in ts["series"].index]
        partial = [bool(x) for x in ts["series"]["partial"].tolist()]
        grain = ts.get("grain_name", "Period")
    else:
        pno, mask = pd.Series(1, index=df.index), pd.Series(True, index=df.index)
        periods, partial, grain = ["All"], [False], "Period"
    metric = df[f.metric].astype(float) if f.metric else pd.Series(1.0, index=df.index)
    work = pd.DataFrame({"p": pno.fillna(0).astype(int), "val": metric.fillna(0.0), "n": 1, "nn": metric.notna().astype(int)})
    dim_meta = []
    for i in range(2):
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
    cube = work.groupby(["p", "d1", "d2"], observed=True).agg(val=("val", "sum"), n=("n", "sum"), nn=("nn", "sum")).reset_index()
    if len(cube) > MAX_CUBE_ROWS and dim_meta[1]:          # too granular: drop the second dimension
        dim_meta[1] = None
        cube = work.assign(d2="All").groupby(["p", "d1", "d2"], observed=True).agg(val=("val", "sum"), n=("n", "sum"), nn=("nn", "sum")).reset_index()
    cube = cube.sort_values(["p", "d1", "d2"]).reset_index(drop=True)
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
    wb.set_properties({"title": f"DataPilot AI interactive dashboard - {ctx.run_id}", "author": "DataPilot AI"})
    ws = wb.add_worksheet("Dashboard")
    wd = wb.add_worksheet("Data")
    wl = wb.add_worksheet("Lists")
    wl.hide()

    num = "#,##0" if (rows["val"].abs().max() if n_rows else 0) >= 1000 else "#,##0.00"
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
    heads = ["PeriodNo", "Period", "Dim1", "Dim2", ml, ent, "NonNull"]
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
    last = max(n_rows, 1) + 1
    wd.set_column(0, 0, 10)
    wd.set_column(1, 3, 22)
    wd.set_column(4, 6, 14)
    wd.freeze_panes(1, 0)
    wd.autofilter(0, 0, last - 1, 6)
    for nm, col in (("d_p", "A"), ("d_d1", "C"), ("d_d2", "D"), ("d_val", "E"), ("d_n", "F"), ("d_nn", "G")):
        wb.define_name(nm, f"=Data!${col}$2:${col}${last}")

    # ---------------------------------------------------------------- Lists (drop-down sources + helpers) ------------
    wl.write_string(0, 0, "Periods")
    for i, p in enumerate(periods, start=1):
        wl.write_string(i, 0, p)
    for k in (0, 1):
        wl.write_string(0, 1 + k, f"Dim{k + 1} values")
        if dims[k]:
            wl.write_string(1, 1 + k, "All")
            for i, v in enumerate(dims[k]["values"], start=2):
                wl.write_string(i, 1 + k, v)
    wb.define_name("periods_list", f"=Lists!$A$2:$A${n_p + 1}")
    for k in (0, 1):
        if dims[k]:
            wb.define_name(f"dim{k + 1}_list", f"=Lists!${'BC'[k]}$2:${'BC'[k]}${len(dims[k]['values']) + 2}")
    # selection cells on the Dashboard
    c_from, c_to, c_d1, c_d2 = "Dashboard!$C$5", "Dashboard!$F$5", "Dashboard!$C$6", "Dashboard!$F$6"
    wl.write_string(0, 4, "Helper")
    helpers = {
        "startNo": f"=IFERROR(MATCH({c_from},periods_list,0),1)" if has_time else "=1",
        "endNo": f"=IFERROR(MATCH({c_to},periods_list,0),{n_p})" if has_time else "=1",
        "crit1": f'=IF(OR({c_d1}="All",{c_d1}=""),"*",{_esc(c_d1)})' if dims[0] else '="*"',
        "crit2": f'=IF(OR({c_d2}="All",{c_d2}=""),"*",{_esc(c_d2)})' if dims[1] else '="*"',
        "winLen": "=MAX(0,endNo-startNo+1)",
        "priorStart": "=startNo-winLen",
        "priorEnd": "=startNo-1",
    }
    cached = {"startNo": 1, "endNo": n_p if has_time else 1, "crit1": "*", "crit2": "*", "winLen": n_p if has_time else 1, "priorStart": 1 - (n_p if has_time else 1), "priorEnd": 0}
    for i, (nm, formula) in enumerate(helpers.items(), start=1):
        wl.write_string(i, 4, nm)
        wl.write_formula(i, 5, formula, None, cached[nm])
        wb.define_name(nm, f"=Lists!$F${i + 1}")

    # ---------------------------------------------------------------- formulas ------------------------------------------
    def S(col: str, start: str = "startNo", end: str = "endNo", c1: str = "crit1", c2: str = "crit2") -> str:
        return f'SUMIFS({col},d_p,">="&{start},d_p,"<="&{end},d_d1,{c1},d_d2,{c2})'

    def head(start: str = "startNo", end: str = "endNo", c1: str = "crit1", c2: str = "crit2") -> str:
        if is_sum:
            return S("d_val", start, end, c1, c2)
        return f"IFERROR({S('d_val', start, end, c1, c2)}/{S('d_nn', start, end, c1, c2)},0)"

    tot_val, tot_n, tot_nn = float(rows["val"].sum()), int(rows["n"].sum()), int(rows["nn"].sum())
    headline_all = tot_val if is_sum else (tot_val / tot_nn if tot_nn else 0.0)

    # ---------------------------------------------------------------- Dashboard layout ----------------------------------
    ws.hide_gridlines(2)
    ws.set_column(0, 0, 2)
    ws.set_column(1, 12, 14.5)
    ws.set_zoom(90)
    ws.merge_range(0, 1, 0, 12, f"{ml} dashboard - {ctx.run_id}", f_title)
    ws.set_row(0, 30)
    sub = f"Interactive: change the yellow cells; every figure and chart recalculates. Source: {len(ctx.frame):,} analysed rows"
    if cube["skipped_no_date"]:
        sub += f" ({cube['skipped_no_date']:,} rows without a valid date are excluded from this view)"
    ws.merge_range(1, 1, 1, 12, sub + ".", f_sub)
    ws.merge_range(3, 1, 3, 12, "FILTERS", f_sec)
    if has_time:
        ws.write_string(4, 1, "From period", f_lbl)
        ws.write_string(4, 2, periods[0], f_inp)
        ws.data_validation(4, 2, 4, 2, {"validate": "list", "source": "=periods_list"})
        ws.write_string(4, 4, "To period", f_lbl)
        ws.write_string(4, 5, periods[-1], f_inp)
        ws.data_validation(4, 5, 4, 5, {"validate": "list", "source": "=periods_list"})
        ws.write_formula(4, 7, '=IF(endNo<startNo,"\'To\' is before \'From\' - totals show 0","")', f_warn, "")
    for k, (rowi, coli) in enumerate(((5, 2), (5, 5))):
        if dims[k]:
            ws.write_string(rowi, coli - 1, dims[k]["label"], f_lbl)
            ws.write_string(rowi, coli, "All", f_inp)
            ws.data_validation(rowi, coli, rowi, coli, {"validate": "list", "source": f"=dim{k + 1}_list"})

    # KPI cards (6 cards x 2 columns)
    ws.merge_range(7, 1, 7, 12, "KEY NUMBERS FOR THE SELECTION", f_sec)
    ws.set_row(8, 30)
    ws.set_row(9, 34)
    ws.set_row(10, 26)
    cur = head()
    prior = head("priorStart", "priorEnd")
    change_f = f'=IF(OR(winLen<1,priorStart<1),"n/a",IFERROR({cur}/{prior}-1,"n/a"))' if is_sum else f'=IF(OR(winLen<1,priorStart<1),"n/a",IFERROR({cur}-{prior},"n/a"))'
    cards = [
        (f"{ml} ({'total' if is_sum else 'average'})", f"={cur}", headline_all, f_kv, "for the selected period and segments"),
        (ent, f"={S('d_n')}", tot_n, f_kvi, "records in the selection"),
        (f"Average {ml.lower()} per {ent[:-1].lower() if ent.endswith('s') else 'record'}" if is_sum else "Rows with a value",
         f"=IFERROR({S('d_val')}/{S('d_n')},0)" if is_sum else f"={S('d_nn')}", (tot_val / tot_n if tot_n else 0.0) if is_sum else tot_nn, f_kv if is_sum else f_kvi, "selection"),
        ("Periods selected", "=winLen" if has_time else "=1", n_p if has_time else 1, f_kvi, cube["grain"].lower() + "s" if has_time else "no date column"),
        ("Change vs previous window" if is_sum else "Difference vs previous window", change_f, "n/a", f_kvp if is_sum else f_kv, "same-length window just before 'From'"),
        ("Share of full dataset" if is_sum else "vs overall average", f"=IFERROR({cur}/{headline_all if headline_all else 1},0)" if is_sum else f"=IFERROR({cur}/{headline_all if headline_all else 1}-1,0)",
         1.0 if is_sum else 0.0, f_kvg if is_sum else f_kvp, "selection / all data" if is_sum else "selection vs all data"),
    ]
    # the "share" formula must use the dataset total as a constant-free formula so it stays right if the cube changes
    total_expr = head("1", str(n_p), '"*"', '"*"') if has_time else head("1", "1", '"*"', '"*"')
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
            inner = (f'SUMIFS(d_val,d_p,{no},d_d1,crit1,d_d2,crit2)' if is_sum
                     else f'IFERROR(SUMIFS(d_val,d_p,{no},d_d1,crit1,d_d2,crit2)/SUMIFS(d_nn,d_p,{no},d_d1,crit1,d_d2,crit2),NA())')
            val = float(per_tot["val"].get(no, 0.0)) if is_sum else (float(per_tot["val"].get(no, 0.0)) / per_tot["nn"].get(no, 1) if per_tot["nn"].get(no, 0) else 0.0)
            ws.write_formula(r, 2, f"=IF(AND({no}>=startNo,{no}<=endNo),{inner},NA())", f_tn, val)
            ws.write_string(r, 3, "Partial period" if partial[i] else "", f_td)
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
            c1 = crit if k == 0 else "crit1"
            c2 = crit if k == 1 else "crit2"
            ws.write_string(r, c0, v, f_td)
            val = float(sub_rows["val"].get(v, 0.0)) if is_sum else (float(sub_rows["val"].get(v, 0.0)) / sub_rows["nn"].get(v, 1) if sub_rows["nn"].get(v, 0) else 0.0)
            ws.write_formula(r, c0 + 1, "=" + head("startNo", "endNo", c1, c2), f_tn, val)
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
        ch.set_title({"name": f"{ml} by {cube['grain'].lower()} (selected range)", "name_font": {"size": 12, "color": NAVY}})
        ch.set_y_axis({"num_format": "#,##0" if num == "#,##0" else "#,##0.00", "major_gridlines": {"visible": True, "line": {"color": "#E2E8F0"}}})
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
        ch.set_title({"name": f"{ml} by {dims[k]['label']}", "name_font": {"size": 12, "color": NAVY}})
        ch.set_y_axis({"reverse": True})
        ch.set_x_axis({"num_format": "#,##0" if num == "#,##0" else "#,##0.00", "major_gridlines": {"visible": True, "line": {"color": "#E2E8F0"}}})
        ch.set_legend({"none": True})
        ch.set_size({"width": 600 if len(seg_ranges) > 1 else 1230, "height": 330})
        ws.insert_chart(seg_start_row, 1 + 6 * idx, ch)
    ws.merge_range(t0 + max(n_p if has_time else 0, 14) + 1, 1, t0 + max(n_p if has_time else 0, 14) + 2, 12,
                   "Notes: segment lists show the top 12 values by the measure plus 'Other'. Partial periods are shown but not removed from totals. "
                   "The Data sheet holds the cube behind every formula (filter it freely). Figures reconcile to analysis_workbook.xlsx for the same rows.", f_note)
    ws.set_landscape()
    ws.fit_to_pages(1, 0)
    ws.set_paper(9)
    ws.activate()
    wb.close()
    return path
