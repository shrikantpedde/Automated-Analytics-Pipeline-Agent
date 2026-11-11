"""Analysis engine: turns a cleaned, analysis-ready table into analyst-grade findings.

Everything here is deterministic pandas/scipy code (no LLM, no DuckDB) so every number that
appears in the workbook, dashboard, deck and reports can be reproduced and reconciled.

The engine answers the questions a senior analyst asks of an unfamiliar dataset:
  * What is the grain, the primary measure, the time axis and the business dimensions?
  * How big is it, how is it trending, is it seasonal, are any periods anomalous?
  * Where does the value come from (segments, concentration, Pareto) and do segments differ
    in a statistically (and practically) meaningful way?
  * How is the measure distributed, what do outliers do to the totals?
  * Which measures move together?
  * Who are the customers (RFM, repeat rate, cohorts) when an entity key exists?
  * So what?  -> ranked insights and an impact/effort prioritised action list.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

try:  # scipy is a declared dependency, but never let a stats failure kill the package
    from scipy import stats as sps
except Exception:  # pragma: no cover
    sps = None

# --------------------------------------------------------------------------------------
# Naming helpers
# --------------------------------------------------------------------------------------
SENSITIVE_TOKENS = (
    "email", "phone", "mobile", "address", "password", "passwd", "token", "ssn", "passport",
    "creditcard", "cardnumber", "iban", "birth", "dob", "firstname", "lastname", "fullname",
    "customername", "contactname", "taxid", "nationalid",
)


def snake(name: str) -> str:
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name))
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def compact(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def is_sensitive(name: str) -> bool:
    c = compact(name)
    return any(token in c for token in SENSITIVE_TOKENS)


def label(name: str) -> str:
    text = str(name)
    if "__" in text:  # dimension__column from the master join
        text = text.split("__", 1)[1]
    return re.sub(r"\s+", " ", text.replace("_", " ")).strip().title()


def entity_label(name: str | None, plural: bool = True) -> str:
    """'order_id' -> 'Orders', 'customer_unique_id' -> 'Customers'."""
    text = label(name or "Record")
    text = re.sub(r"\s+(Id|Key|No|Number|Code|Uuid|Unique)$", "", text, flags=re.I)
    text = re.sub(r"\s+Unique$", "", text, flags=re.I)
    return text + ("s" if plural and not text.endswith("s") else "")


def fmt_p(p: float | None) -> str:
    if p is None:
        return "n/a"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def fmt_num(value: Any, decimals: int | None = None) -> str:
    """Compact human number: 1,234 / 12.3K / 4.56M / 7.8B."""
    if value is None:
        return "n/a"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(v):
        return "n/a"
    a = abs(v)
    if decimals is not None:
        return f"{v:,.{decimals}f}"
    if a >= 1e9:
        return f"{v / 1e9:.2f}B"
    if a >= 1e6:
        return f"{v / 1e6:.2f}M"
    if a >= 1e4:
        return f"{v / 1e3:.1f}K"
    if a >= 100:
        return f"{v:,.0f}"
    if a >= 1:
        return f"{v:,.2f}"
    return f"{v:.3g}"


def fmt_pct(value: Any, decimals: int = 1, signed: bool = False) -> str:
    if value is None or not isinstance(value, (int, float, np.floating)) or not math.isfinite(float(value)):
        return "n/a"
    return f"{float(value) * 100:{'+' if signed else ''}.{decimals}f}%"


def _finite(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# --------------------------------------------------------------------------------------
# Field detection
# --------------------------------------------------------------------------------------
_ID_RE = re.compile(r"(^|_)(id|key|uuid|guid|zip|zipcode|postal|postcode|code|sku|index|idx|no|num|number|hash|prefix|lat|lng|lon|latitude|longitude)$")
_REVENUE_TOKENS = (
    "revenue", "gmv", "netsales", "grosssales", "sales", "turnover", "paymentvalue", "payment",
    "amount", "totalprice", "total", "spend", "income", "value", "price",
)
_MEAN_NAME = re.compile(r"(rate|ratio|pct|percent|percentage|score|rating|age|avg|average|mean|median|margin|discount|temperature|days|delay|duration|lag|satisfaction|weight|height|length|unit_?price)")
_PRIMARY_DATE_GOOD = ("order", "purchase", "transaction", "sale", "invoice", "booking", "created", "event", "posted", "date", "time")
_PRIMARY_DATE_BAD = ("ship", "deliver", "estimat", "birth", "updat", "modif", "due", "approv", "carrier", "limit", "return", "expir", "end", "dob", "refund")
_DIM_GOOD = ("region", "state", "country", "category", "segment", "channel", "status", "type", "department", "brand", "city", "payment", "gender", "tier", "class", "product", "store", "market", "territory", "source", "group", "plan")
_ENTITY_RE = re.compile(r"(customer|client|user|account|member|buyer|shopper)(_?unique)?_?(id|key|no|number|code)$")
_ORDER_RE = re.compile(r"(order|invoice|transaction|txn|ticket|booking|receipt|basket)_?(id|key|no|number|code)$")


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _parse_dates(s: pd.Series) -> pd.Series:
    """Parse to naive datetime64, tolerant of mixed formats; implausible years -> NaT."""
    if pd.api.types.is_datetime64_any_dtype(s):
        out = s
    else:
        txt = s.astype("string")
        try:
            out = pd.to_datetime(txt, errors="coerce", format="ISO8601")
        except Exception:
            out = pd.Series(pd.NaT, index=s.index)
        base = int(txt.notna().sum())
        if base and out.notna().sum() < 0.9 * base:
            try:
                alt = pd.to_datetime(txt, errors="coerce", format="mixed")
                if alt.notna().sum() > out.notna().sum():
                    out = alt
            except Exception:
                pass
    try:
        if getattr(out.dt, "tz", None) is not None:
            out = out.dt.tz_convert(None)
    except Exception:
        pass
    year = out.dt.year
    return out.where((year >= 1900) & (year <= 2100))


@dataclass
class Fields:
    metric: str | None = None
    metric_agg: str = "sum"            # "sum" for additive measures, "mean" for rate-like
    date: str | None = None
    dims: list[str] = field(default_factory=list)
    secondary: list[str] = field(default_factory=list)
    entity: str | None = None
    order: str | None = None
    cost: str | None = None
    profit: str | None = None
    id_cols: list[str] = field(default_factory=list)
    date_cols: list[str] = field(default_factory=list)
    measures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _measure_agg(name: str) -> str:
    n = snake(name)
    if re.search(r"(unit|avg|average|mean|median)_?price", n):
        return "mean"
    if any(tok in compact(n) for tok in _REVENUE_TOKENS) and not _MEAN_NAME.search(n.replace("price", "")):
        return "sum"
    return "mean" if _MEAN_NAME.search(n) else "sum"


def detect_fields(df: pd.DataFrame, hints: dict[str, Any] | None = None) -> tuple[Fields, pd.DataFrame]:
    """Infer roles for every column. Returns Fields and df with the chosen date column parsed."""
    hints = hints or {}
    f = Fields()
    n = len(df)
    if n == 0:
        return f, df
    df = df.copy()

    # ---- date columns -------------------------------------------------------------
    date_cols: list[str] = []
    for col in df.columns:
        s = df[col]
        if _is_numeric(s) or pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_datetime64_any_dtype(s):
            date_cols.append(col)
            continue
        nm = snake(col)
        name_hit = bool(re.search(r"(date|time|timestamp|_at$|^dt_|_dt$|day$|period|month$)", nm))
        sample = s.dropna().astype("string").head(400)
        if sample.empty:
            continue
        # cheap structural filter so ordinary text is never run through the date parser
        looks_like = sample.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{4}-\d{2}", regex=True).mean()
        if looks_like < 0.8 and not (name_hit and looks_like >= 0.5):
            continue
        parsed = _parse_dates(sample)
        if parsed.notna().mean() >= 0.9:
            date_cols.append(col)
    f.date_cols = date_cols

    def date_rank(col: str) -> tuple[int, int, float]:
        c = compact(col)
        good = -sum(tok in c for tok in _PRIMARY_DATE_GOOD)
        bad = sum(tok in c for tok in _PRIMARY_DATE_BAD)
        return (bad, good, -float(df[col].notna().mean()))

    hinted_date = hints.get("order_date")
    if hinted_date in date_cols:
        f.date = hinted_date
    elif date_cols:
        f.date = sorted(date_cols, key=date_rank)[0]
    if f.date:
        df[f.date] = _parse_dates(df[f.date])
        if df[f.date].notna().sum() < 3:
            f.date = None

    # ---- identifiers ----------------------------------------------------------------
    for col in df.columns:
        if col in date_cols:
            continue
        nm = snake(col)
        s = df[col]
        nn = int(s.notna().sum())
        if not nn:
            continue
        if _ID_RE.search(nm):
            f.id_cols.append(col)
        elif _is_numeric(s) and pd.api.types.is_integer_dtype(s) and s.nunique(dropna=True) >= 0.98 * nn and nn > 50:
            f.id_cols.append(col)
        elif not _is_numeric(s) and s.nunique(dropna=True) >= 0.98 * nn and nn > 50 and snake(col).endswith(("id", "key")):
            f.id_cols.append(col)

    f.entity = next((c for c in df.columns if _ENTITY_RE.search(snake(c))), None)
    if f.entity:  # prefer the de-duplicated customer key when both exist
        unique_pref = next((c for c in df.columns if "unique" in snake(c) and _ENTITY_RE.search(snake(c))), None)
        f.entity = unique_pref or f.entity
    f.order = next((c for c in df.columns if _ORDER_RE.search(snake(c))), None)

    # ---- measures -------------------------------------------------------------------
    measures: list[str] = []
    for col in df.columns:
        s = df[col]
        if col in f.id_cols or col in date_cols or not _is_numeric(s):
            continue
        nn = int(s.notna().sum())
        if nn < max(5, 0.2 * n) or s.nunique(dropna=True) < 3:
            continue
        if re.search(r"(^|_)(year|month|day|week|quarter|hour)$", snake(col)):
            continue
        measures.append(col)
    f.measures = measures

    def metric_rank(col: str) -> tuple[int, float]:
        c = compact(col)
        for i, tok in enumerate(_REVENUE_TOKENS):
            if tok in c and not any(b in c for b in ("profit", "cost", "tax", "discount", "freight", "shipping")):
                return (i, -float(df[col].notna().mean()))
        return (len(_REVENUE_TOKENS) + 1, -float(df[col].notna().mean()))

    hinted_metric = hints.get("metric")
    if hinted_metric in measures:
        f.metric = hinted_metric
    elif measures:
        ranked = sorted(measures, key=metric_rank)
        f.metric = ranked[0]
        if metric_rank(f.metric)[0] > len(_REVENUE_TOKENS):  # nothing revenue-like: take widest-coverage, most variable
            f.notes.append("No revenue-like measure found; the measure with the best coverage and variability was used.")
            f.metric = max(measures, key=lambda c: (float(df[c].notna().mean()), float(df[c].std() or 0)))
    if f.metric:
        f.metric_agg = _measure_agg(f.metric)

    cost_hint, profit_hint = hints.get("cost"), hints.get("profit")
    f.cost = cost_hint if cost_hint in measures else next((c for c in measures if re.search(r"(^|_)(cogs|cost|expense)", snake(c))), None)
    f.profit = profit_hint if profit_hint in measures else next((c for c in measures if "profit" in snake(c)), None)
    f.secondary = [c for c in sorted(measures, key=lambda c: (-float(df[c].notna().mean()), c)) if c != f.metric][:6]

    # ---- dimensions -----------------------------------------------------------------
    max_card = int(min(60, max(15, 0.05 * n)))
    scored: list[tuple[float, str]] = []
    for col in df.columns:
        if col in f.id_cols or col in date_cols or col == f.metric or is_sensitive(col):
            continue
        s = df[col]
        nn = int(s.notna().sum())
        if nn < 0.5 * n:
            continue
        nu = int(s.nunique(dropna=True))
        textual = not _is_numeric(s)
        small_int = _is_numeric(s) and nu <= 12 and bool(re.search(r"(rating|score|class|tier|grade|level|type|status|flag|rank|stars?)", snake(col)))
        boolean = pd.api.types.is_bool_dtype(s)
        if not (textual or small_int or boolean) or nu < 2 or nu > max_card:
            continue
        c = compact(col)
        score = 0.0
        score += 3.0 if any(tok in c for tok in _DIM_GOOD) else 0.0
        score += 1.5 if 3 <= nu <= 25 else 0.0
        score += 1.0 * float(s.notna().mean())
        score -= 0.5 if "__" in col else 0.0   # dims joined from other tables rank a little lower than own columns
        score -= 0.02 * nu
        scored.append((score, col))
    f.dims = [col for _, col in sorted(scored, key=lambda t: (-t[0], t[1]))][:6]
    return f, df


# --------------------------------------------------------------------------------------
# Time series
# --------------------------------------------------------------------------------------
def _agg(s: pd.Series, how: str) -> float:
    return float(s.sum()) if how == "sum" else float(s.mean())


def build_timeseries(df: pd.DataFrame, f: Fields) -> dict[str, Any]:
    out: dict[str, Any] = {"available": False}
    if not (f.date and f.metric):
        return out
    d = df[[f.date, f.metric] + ([f.order] if f.order else [])].dropna(subset=[f.date])
    if len(d) < 5:
        return out
    lo, hi = d[f.date].min(), d[f.date].max()
    span_days = max(1, (hi - lo).days)
    grain = "M" if span_days >= 75 else ("W" if span_days >= 21 else "D")
    gname = {"M": "Month", "W": "Week", "D": "Day"}[grain]
    d = d.assign(_p=d[f.date].dt.to_period(grain))
    g = d.groupby("_p")
    ts = pd.DataFrame({"value": g[f.metric].agg("sum" if f.metric_agg == "sum" else "mean")})
    ts["records"] = (g[f.order].nunique() if f.order else g[f.metric].size())
    ts["avg_per_record"] = ts["value"] / ts["records"] if f.metric_agg == "sum" else ts["value"]
    full = pd.period_range(ts.index.min(), ts.index.max(), freq=grain)
    ts = ts.reindex(full)
    if f.metric_agg == "sum":
        ts[["value", "records"]] = ts[["value", "records"]].fillna(0)
    ts.index.name = "period"
    # partial first / last period: compare observed day coverage with the calendar period
    ts["partial"] = False
    if grain == "M":
        last = ts.index[-1]
        if hi.day < last.days_in_month - 2:
            ts.loc[last, "partial"] = True
        if lo.day > 3 and len(ts) > 1:
            ts.loc[ts.index[0], "partial"] = True
    elif grain == "W":
        if (hi - ts.index[-1].start_time).days < 5:
            ts.loc[ts.index[-1], "partial"] = True
    complete = ts[~ts["partial"]]
    ts["mom_pct"] = complete["value"].pct_change().reindex(ts.index)
    ts["ma3"] = complete["value"].rolling(3, min_periods=3).mean().reindex(ts.index)
    shift = 12 if grain == "M" else (52 if grain == "W" else 365)
    ts["yoy_pct"] = ts["value"].pct_change(periods=shift).where(~ts["partial"])
    out.update(available=True, grain=grain, grain_name=gname, series=ts, first=lo, last=hi,
               n_periods=len(ts), n_complete=len(complete))

    # growth on the last two COMPLETE periods
    if len(complete) >= 2 and complete["value"].iloc[-2] not in (0, np.nan):
        out["latest_period"] = str(complete.index[-1])
        out["latest_value"] = float(complete["value"].iloc[-1])
        prev = float(complete["value"].iloc[-2])
        out["mom"] = (out["latest_value"] / prev - 1) if prev else None
    if grain == "M" and len(complete) > 12:
        cur = complete["value"].iloc[-1]
        yo = complete["value"].iloc[-13]
        out["yoy"] = (cur / yo - 1) if yo else None
    if grain == "M" and len(complete) >= 24 and f.metric_agg == "sum":
        t12 = complete["value"].iloc[-12:].sum()
        p12 = complete["value"].iloc[-24:-12].sum()
        out["t12m"] = float(t12)
        out["t12m_growth"] = float(t12 / p12 - 1) if p12 else None

    # linear trend over complete periods
    vals = complete["value"].astype(float).to_numpy()
    if sps is not None and len(vals) >= 8 and np.nanstd(vals) > 0:
        x = np.arange(len(vals))
        lr = sps.linregress(x, vals)
        mean = float(np.nanmean(vals))
        out["trend"] = {
            "slope_per_period": float(lr.slope), "p_value": float(lr.pvalue), "r2": float(lr.rvalue ** 2),
            "pct_per_period": float(lr.slope / mean) if mean else None,
            "direction": "up" if lr.slope > 0 else "down",
            "significant": bool(lr.pvalue < 0.05),
        }
    # Seasonality: classical decomposition. Each month is divided by a centred 2x12 moving average (which
    # removes level and trend), the ratios are averaged per calendar month and normalised to mean 1.
    # Needs >= 24 complete months; dividing by the calendar-year mean instead would let within-year growth
    # masquerade as seasonality.
    out["seasonality"] = None
    if grain == "M" and len(complete) >= 24 and complete["value"].gt(0).all():
        v = complete["value"].astype(float)
        cma = v.rolling(12).mean().rolling(2).mean().shift(-6)
        ratio = (v / cma).dropna()
        if len(ratio) >= 12:
            by_month = ratio.groupby([p.month for p in ratio.index]).mean()
            if len(by_month) == 12 and by_month.notna().all():
                si = by_month / by_month.mean()
                norm = float(by_month.median())      # a 'typical' month; the mean would be pulled up by the peak months
                rel = {str(per): float(r_ / norm) for per, r_ in ratio.items()}     # month / trend, relative to a typical month
                out["seasonality"] = {
                    "relative_ratios": rel,
                    "index": {int(k): float(x) for k, x in si.items()},
                    "peak_month": int(si.idxmax()), "peak_index": float(si.max()),
                    "trough_month": int(si.idxmin()), "trough_index": float(si.min()),
                }
    # Anomalies: robust z-score (MAD) of the residual from a centred rolling median, |z| > 3.5.
    # A month that is high (or low) in EVERY observed year is seasonal, not anomalous, so it is excluded;
    # a one-off spike in a single year is kept even if its calendar month is usually busy.
    out["anomalies"] = []
    if len(vals) >= 8:
        v = pd.Series(vals, index=complete.index)
        roll = v.rolling(5, center=True, min_periods=3).median()
        resid = v - roll
        mad = float(np.nanmedian(np.abs(resid - np.nanmedian(resid))))
        rel = (out.get("seasonality") or {}).get("relative_ratios", {}) if grain == "M" else {}

        def recurring(per: pd.Period, up: bool) -> bool:
            """Leave-one-out: is this calendar month also unusually high/low in the OTHER years?"""
            others = [r_ for k, r_ in rel.items() if pd.Period(k, freq="M").month == per.month and k != str(per)]
            return bool(others) and (all(r_ > 1.4 for r_ in others) if up else all(r_ < 0.7 for r_ in others))
        if mad > 0:
            z = 0.6745 * (resid - np.nanmedian(resid)) / mad
            for per, zz in z.items():
                if abs(zz) <= 3.5 or not roll[per] or abs(v[per] / roll[per] - 1) < 0.50:   # statistical AND practical significance
                    continue
                if rel and recurring(per, zz > 0):
                    continue
                out["anomalies"].append({"period": str(per), "value": float(complete.loc[per, "value"]), "robust_z": float(zz),
                                         "direction": "spike" if zz > 0 else "dip"})
    return out


# --------------------------------------------------------------------------------------
# Segments
# --------------------------------------------------------------------------------------
def segment_table(df: pd.DataFrame, f: Fields, dim: str, top_n: int = 10) -> dict[str, Any]:
    d = df[[dim, f.metric] + ([f.order] if f.order else [])].copy()
    d[dim] = d[dim].astype("string").fillna("(missing)")
    g = d.groupby(dim, observed=True)
    t = pd.DataFrame({"value": g[f.metric].agg("sum" if f.metric_agg == "sum" else "mean"),
                      "rows": g[f.metric].size()})
    t["records"] = g[f.order].nunique() if f.order else t["rows"]
    t = t.sort_values("value", ascending=False)
    total_value = float(t["value"].sum()) if f.metric_agg == "sum" else float(df[f.metric].mean())
    total_records = float(t["records"].sum())
    overall_avg = float(df[f.metric].sum() / max(1, t["records"].sum())) if f.metric_agg == "sum" else float(df[f.metric].mean())
    if f.metric_agg == "sum":
        t["share"] = t["value"] / total_value if total_value else np.nan
        t["avg_per_record"] = t["value"] / t["records"].replace(0, np.nan)
    else:
        t["share"] = t["records"] / total_records if total_records else np.nan
        t["avg_per_record"] = t["value"]
    t["record_share"] = t["records"] / total_records if total_records else np.nan
    t["index_vs_avg"] = t["avg_per_record"] / overall_avg if overall_avg else np.nan
    t["cum_share"] = t["share"].cumsum()
    top = t.head(top_n).copy()
    rest = t.iloc[top_n:]
    if len(rest):
        other = pd.DataFrame({
            "value": [rest["value"].sum() if f.metric_agg == "sum" else np.average(rest["value"], weights=rest["rows"])],
            "rows": [rest["rows"].sum()], "records": [rest["records"].sum()],
            "share": [rest["share"].sum()], "record_share": [rest["record_share"].sum()],
        }, index=[f"Other ({len(rest)} more)"])
        other["avg_per_record"] = (other["value"] / other["records"]) if f.metric_agg == "sum" else other["value"]
        other["index_vs_avg"] = other["avg_per_record"] / overall_avg if overall_avg else np.nan
        other["cum_share"] = 1.0 if f.metric_agg == "sum" else np.nan
        top = pd.concat([top, other])
    top.index.name = dim

    res: dict[str, Any] = {"dim": dim, "table": top, "n_segments": int(len(t)), "full": t,
                           "overall_avg": overall_avg}
    shares = t["share"].dropna()
    if f.metric_agg == "sum" and len(shares) and shares.sum() > 0:
        s = shares / shares.sum()
        res["top1_share"] = float(s.iloc[0])
        res["top3_share"] = float(s.head(3).sum())
        res["hhi"] = float((s ** 2).sum())
        res["n_for_80pct"] = int((s.cumsum() < 0.8).sum() + 1)
    # do segments differ? Kruskal-Wallis + epsilon-squared effect size on row-level values
    res["test"] = None
    if sps is not None and len(t) >= 2:
        sub = d[[dim, f.metric]].dropna()
        keep = t.index[t["rows"] >= 5][:12]
        sub = sub[sub[dim].isin(keep)]
        if sub[dim].nunique() >= 2 and len(sub) >= 30:
            if len(sub) > 200_000:
                sub = sub.sample(200_000, random_state=7)
            groups = [grp[f.metric].to_numpy(dtype=float) for _, grp in sub.groupby(dim, observed=True) if len(grp) >= 5]
            if len(groups) >= 2 and not all(np.ptp(g_) == 0 for g_ in groups):
                try:
                    h, p = sps.kruskal(*groups)
                    n_tot, k = sum(len(g_) for g_ in groups), len(groups)
                    eps2 = max(0.0, (h - k + 1) / (n_tot - k)) if n_tot > k else 0.0
                    size = "negligible" if eps2 < 0.01 else "small" if eps2 < 0.06 else "moderate" if eps2 < 0.14 else "large"
                    res["test"] = {"name": "Kruskal-Wallis H", "statistic": float(h), "p_value": float(p),
                                   "effect_size_epsilon2": float(eps2), "effect": size, "groups": k, "n": int(n_tot)}
                except Exception:
                    pass
    return res


def crosstab(df: pd.DataFrame, f: Fields, d1: str, d2: str, top: int = 8) -> pd.DataFrame | None:
    if not f.metric:
        return None
    try:
        a = df[d1].astype("string").fillna("(missing)")
        b = df[d2].astype("string").fillna("(missing)")
        keep_a = a.value_counts().head(top).index
        keep_b = b.value_counts().head(top).index
        m = df[f.metric].where(a.isin(keep_a) & b.isin(keep_b))
        piv = pd.pivot_table(pd.DataFrame({"a": a, "b": b, "m": m}).dropna(subset=["m"]), index="a", columns="b",
                             values="m", aggfunc="sum" if f.metric_agg == "sum" else "mean", observed=True)
        piv.index.name, piv.columns.name = d1, d2
        return piv.reindex(index=[x for x in keep_a if x in piv.index], columns=[x for x in keep_b if x in piv.columns])
    except Exception:
        return None


# --------------------------------------------------------------------------------------
# Distribution, correlation
# --------------------------------------------------------------------------------------
def distribution(df: pd.DataFrame, f: Fields) -> dict[str, Any]:
    if not f.metric:
        return {}
    s = df[f.metric].dropna().astype(float)
    if len(s) < 5:
        return {}
    q = s.quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99])
    q1, q3 = q[0.25], q[0.75]
    iqr = q3 - q1
    lo_b, hi_b = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out_hi = int((s > hi_b).sum()) if iqr > 0 else 0
    out_lo = int((s < lo_b).sum()) if iqr > 0 else 0
    clip = s.clip(q[0.01], q[0.99])
    counts, edges = np.histogram(clip, bins=20)
    top1 = s.sort_values(ascending=False).head(max(1, int(round(len(s) * 0.01))))
    tot = s.sum()
    return {
        "count": int(len(s)), "mean": float(s.mean()), "median": float(s.median()), "std": float(s.std()),
        "min": float(s.min()), "max": float(s.max()), "skew": _finite(s.skew()), "kurtosis": _finite(s.kurt()),
        "pct": {str(k): float(v) for k, v in q.items()},
        "iqr_bounds": [float(lo_b), float(hi_b)], "iqr_outliers_high": out_hi, "iqr_outliers_low": out_lo,
        "iqr_outlier_share": float((out_hi + out_lo) / len(s)),
        "top1pct_share_of_total": float(top1.sum() / tot) if tot and f.metric_agg == "sum" and tot > 0 else None,
        "negative_share": float((s < 0).mean()), "zero_share": float((s == 0).mean()),
        "hist": {"counts": counts.tolist(), "edges": [float(e) for e in edges], "clipped_to": "1st-99th percentile"},
    }


def correlations(df: pd.DataFrame, f: Fields, max_cols: int = 10) -> dict[str, Any]:
    cols = [c for c in f.measures if not is_sensitive(c)]
    cols = sorted(cols, key=lambda c: (-float(df[c].notna().mean()), -float(df[c].std() or 0)))[:max_cols]
    if f.metric and f.metric not in cols and f.metric in f.measures:
        cols = [f.metric] + cols[: max_cols - 1]
    if len(cols) < 2:
        return {"available": False}
    sub = df[cols].astype(float)
    if len(sub) > 200_000:
        sub = sub.sample(200_000, random_state=7)
    sub = sub.loc[:, sub.std(skipna=True) > 0]
    cols = list(sub.columns)
    if len(cols) < 2:
        return {"available": False}
    pear = sub.corr(method="pearson", min_periods=30)
    spear = sub.corr(method="spearman", min_periods=30)
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r, rs = pear.loc[a, b], spear.loc[a, b]
            n = int(sub[[a, b]].dropna().shape[0])
            if not np.isfinite(r) or n < 30:
                continue
            p = None
            if sps is not None:
                try:
                    p = float(sps.pearsonr(*sub[[a, b]].dropna().to_numpy().T).pvalue)
                except Exception:
                    p = None
            strength = "very strong" if abs(r) >= 0.9 else "strong" if abs(r) >= 0.7 else "moderate" if abs(r) >= 0.4 else "weak"
            pairs.append({"x": a, "y": b, "pearson": float(r), "spearman": _finite(rs), "n": n, "p_value": p,
                          "strength": strength, "possibly_derived": bool(abs(r) >= 0.98)})
    pairs.sort(key=lambda p: -abs(p["pearson"]))
    return {"available": True, "columns": cols, "pearson": pear, "spearman": spear, "pairs": pairs}


# --------------------------------------------------------------------------------------
# Customers: RFM, repeat rate, cohorts
# --------------------------------------------------------------------------------------
def customer_analysis(df: pd.DataFrame, f: Fields) -> dict[str, Any]:
    out: dict[str, Any] = {"available": False}
    if not (f.entity and f.date and f.metric and f.metric_agg == "sum"):
        return out
    cols = [f.entity, f.date, f.metric] + ([f.order] if f.order else [])
    d = df[cols].dropna(subset=[f.entity, f.date])
    if d[f.entity].nunique() < 30:
        return out
    freq_src = (d.groupby(f.entity)[f.order].nunique() if f.order else d.groupby(f.entity).size())
    snap = d[f.date].max() + pd.Timedelta(days=1)
    c = pd.DataFrame({
        "recency_days": (snap - d.groupby(f.entity)[f.date].max()).dt.days,
        "frequency": freq_src,
        "monetary": d.groupby(f.entity)[f.metric].sum(),
    }).dropna()
    n = len(c)
    out.update(available=True, customers=int(n), snapshot=str(snap.date()))
    out["repeat_rate"] = float((c["frequency"] >= 2).mean())
    ms = c["monetary"].sort_values(ascending=False)
    pos_total = float(ms[ms > 0].sum())
    out["top10pct_revenue_share"] = float(ms.head(max(1, int(n * 0.1))).sum() / pos_total) if pos_total > 0 else None
    out["avg_orders_per_customer"] = float(c["frequency"].mean())
    out["avg_value_per_customer"] = float(c["monetary"].mean())

    def qscore(s: pd.Series, higher_better: bool) -> pd.Series:
        r = s.rank(method="first", ascending=higher_better)
        return pd.qcut(r, 5, labels=[1, 2, 3, 4, 5]).astype(int)

    c["R"] = qscore(c["recency_days"], higher_better=False)          # smaller recency -> higher score
    if (c["frequency"] == 1).mean() > 0.6:                            # most customers bought once: quantiles would invent ranks
        c["F"] = np.select([c["frequency"] >= 4, c["frequency"] == 3, c["frequency"] == 2], [5, 4, 3], 1)
        out["frequency_scoring"] = "fixed bins (1, 2, 3, 4+ orders) because >60% of customers purchased once"
    else:
        c["F"] = qscore(c["frequency"], higher_better=True)
        out["frequency_scoring"] = "quintiles"
    c["M"] = qscore(c["monetary"], higher_better=True)
    R, F = c["R"], c["F"]
    c["segment"] = np.select(
        [(R >= 4) & (F >= 4), (R >= 3) & (F >= 3), (R >= 4) & (F <= 2), (R <= 2) & (F >= 3), (R <= 2) & (F <= 2)],
        ["Champions", "Loyal", "New / Promising", "At Risk", "Hibernating / Lost"],
        default="Needs Attention",
    )
    seg = c.groupby("segment").agg(customers=("monetary", "size"), revenue=("monetary", "sum"),
                                   avg_recency_days=("recency_days", "mean"), avg_orders=("frequency", "mean"),
                                   avg_value=("monetary", "mean"))
    seg["customer_share"] = seg["customers"] / n
    seg["revenue_share"] = seg["revenue"] / seg["revenue"].sum() if seg["revenue"].sum() else np.nan
    order = ["Champions", "Loyal", "New / Promising", "Needs Attention", "At Risk", "Hibernating / Lost"]
    out["segments"] = seg.reindex([s for s in order if s in seg.index])
    out["scores"] = c

    # cohort retention (first purchase month -> activity N months later), capped at 12x12
    try:
        dd = d.assign(_m=d[f.date].dt.to_period("M"))
        first = dd.groupby(f.entity)["_m"].min().rename("cohort")
        dd = dd.join(first, on=f.entity)
        dd["age"] = (dd["_m"] - dd["cohort"]).apply(lambda x: x.n)
        cohorts = sorted(dd["cohort"].unique())[-12:]
        dd = dd[dd["cohort"].isin(cohorts) & (dd["age"] <= 11)]
        sizes = dd[dd["age"] == 0].groupby("cohort")[f.entity].nunique()
        act = dd.groupby(["cohort", "age"])[f.entity].nunique().unstack(fill_value=0)
        ret = act.div(sizes, axis=0)
        # a cell is only meaningful if that calendar month is complete in the data
        last_complete = d[f.date].max().to_period("M")
        if d[f.date].max().day < d[f.date].max().days_in_month - 2:
            last_complete = last_complete - 1
        for coh in ret.index:
            for age in ret.columns:
                if coh + int(age) > last_complete:
                    ret.loc[coh, age] = np.nan
        if len(ret) >= 3 and sizes.sum() >= 100:
            ret.index = [str(i) for i in ret.index]
            out["cohort_retention"] = ret
            out["cohort_sizes"] = sizes.rename(index=str)
    except Exception:
        pass
    return out


# --------------------------------------------------------------------------------------
# Orchestrated analysis + insights
# --------------------------------------------------------------------------------------
@dataclass
class Analysis:
    fields: Fields
    n_rows: int
    n_cols: int
    sampled: bool
    kpis: list[dict[str, Any]]
    timeseries: dict[str, Any]
    segments: list[dict[str, Any]]
    cross: dict[str, Any] | None
    dist: dict[str, Any]
    corr: dict[str, Any]
    customers: dict[str, Any]
    missing: pd.DataFrame
    insights: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    notes: list[str]
    totals: dict[str, Any]


def _kpi(key: str, name: str, value: Any, display: str, definition: str, formula: str, source: str, unit: str = "", grain: str = "") -> dict[str, Any]:
    return {"key": key, "name": name, "value": value, "display": display, "unit": unit,
            "definition": definition, "formula": formula, "source_columns": source, "grain": grain}


def analyze(df: pd.DataFrame, hints: dict[str, Any] | None = None, *, sampled: bool = False) -> Analysis:
    f, df = detect_fields(df, hints)
    n = len(df)
    notes = list(f.notes)
    if sampled:
        notes.append("The analysis table exceeded the in-memory analysis limit; the first rows were analysed. Totals are a lower bound.")
    ml = label(f.metric) if f.metric else "Records"
    grain_txt = f"one row per {entity_label(f.order, False).lower() if f.order else 'record'}"

    # ---- missingness ---------------------------------------------------------------
    miss = pd.DataFrame({"column": df.columns, "missing": df.isna().sum().to_numpy()})
    miss["missing_pct"] = miss["missing"] / max(1, n)
    miss = miss.sort_values("missing_pct", ascending=False).reset_index(drop=True)

    ts = build_timeseries(df, f)
    segs = []
    for dim in f.dims[:3]:
        if f.metric:
            try:
                segs.append(segment_table(df, f, dim))
            except Exception as exc:  # one bad dimension must not stop the package
                notes.append(f"Segment analysis for {dim} was skipped ({type(exc).__name__}).")
    cross = None
    if f.metric and len(f.dims) >= 2:
        ct = crosstab(df, f, f.dims[0], f.dims[1])
        if ct is not None and ct.size:
            cross = {"d1": f.dims[0], "d2": f.dims[1], "table": ct}
    dist = distribution(df, f)
    corr = correlations(df, f)
    cust = customer_analysis(df, f)

    # ---- KPIs ----------------------------------------------------------------------
    kpis: list[dict[str, Any]] = []
    records = int(df[f.order].nunique()) if f.order else n
    rec_label = entity_label(f.order) if f.order else "Records"
    kpis.append(_kpi("records", f"Total {rec_label}", records, f"{records:,}",
                     f"Number of {'distinct ' + f.order if f.order else 'rows'} in the analysis table.",
                     f"COUNT(DISTINCT {f.order})" if f.order else "COUNT(*)", f.order or "(all rows)", "count", grain_txt))
    total = None
    if f.metric:
        s = df[f.metric].dropna()
        total = float(s.sum()) if f.metric_agg == "sum" else float(s.mean())
        name = f"Total {ml}" if f.metric_agg == "sum" else f"Average {ml}"
        kpis.append(_kpi("metric_total", name, total, fmt_num(total),
                         f"{'Sum' if f.metric_agg == 'sum' else 'Mean'} of {f.metric} over all non-missing rows.",
                         f"{'SUM' if f.metric_agg == 'sum' else 'AVG'}({f.metric})", f.metric, "amount", grain_txt))
        if f.metric_agg == "sum":
            avg = total / records if records else None
            kpis.append(_kpi("avg_per_record", f"Average {ml} per {entity_label(f.order, False) if f.order else 'Record'}", avg,
                             fmt_num(avg), "Total measure divided by the number of records.", f"SUM({f.metric}) / {records:,}",
                             f.metric, "amount"))
        kpis.append(_kpi("median", f"Median {ml}", float(s.median()), fmt_num(s.median()),
                         "Middle row-level value; robust to outliers.", f"MEDIAN({f.metric})", f.metric, "amount"))
        kpis.append(_kpi("p90", f"90th Percentile {ml}", float(s.quantile(0.9)), fmt_num(s.quantile(0.9)),
                         "90% of rows are at or below this value.", f"PERCENTILE_CONT(0.9) OF {f.metric}", f.metric, "amount"))
        if f.profit or f.cost:
            if f.profit and f.metric_agg == "sum":
                prof = float(df[f.profit].sum())
                src, formula = f.profit, f"SUM({f.profit}) / SUM({f.metric})"
            elif f.cost and f.metric_agg == "sum":
                prof = float(df[f.metric].sum() - df[f.cost].sum())
                src, formula = f"{f.metric}, {f.cost}", f"(SUM({f.metric}) - SUM({f.cost})) / SUM({f.metric})"
            else:
                prof = None
            if prof is not None and total:
                kpis.append(_kpi("margin", "Profit Margin", prof / total, fmt_pct(prof / total),
                                 "Profit (or measure less cost) as a share of the primary measure.", formula, src, "ratio"))
    if f.entity:
        cu = int(df[f.entity].nunique())
        kpis.append(_kpi("customers", f"Distinct {entity_label(f.entity)}", cu, f"{cu:,}", "Unique entities in the analysis table.",
                         f"COUNT(DISTINCT {f.entity})", f.entity, "count"))
        if cust.get("available"):
            kpis.append(_kpi("repeat_rate", "Repeat Customer Rate", cust["repeat_rate"], fmt_pct(cust["repeat_rate"]),
                             "Share of customers with two or more orders.", "customers with frequency >= 2 / all customers",
                             f"{f.entity}, {f.order or 'rows'}", "ratio"))
    if ts.get("available"):
        kpis.append(_kpi("period", "Data Coverage", f"{ts['first'].date()} to {ts['last'].date()}",
                         f"{ts['first']:%b %Y} - {ts['last']:%b %Y}",
                         f"First and last {f.date} observed.", f"MIN/MAX({f.date})", f.date or "", "date"))
        if ts.get("mom") is not None:
            kpis.append(_kpi("mom", f"{ts['grain_name']}-over-{ts['grain_name']} Change", ts["mom"], fmt_pct(ts["mom"], signed=True),
                             f"Latest complete {ts['grain_name'].lower()} ({ts['latest_period']}) versus the one before.",
                             "(latest / previous) - 1", f"{f.date}, {f.metric}", "ratio"))
        if ts.get("yoy") is not None:
            kpis.append(_kpi("yoy", "Year-over-Year Change", ts["yoy"], fmt_pct(ts["yoy"], signed=True),
                             "Latest complete month versus the same month one year earlier.", "(latest / same month last year) - 1",
                             f"{f.date}, {f.metric}", "ratio"))
        if ts.get("t12m_growth") is not None:
            kpis.append(_kpi("t12m", "Trailing-12-Month Growth", ts["t12m_growth"], fmt_pct(ts["t12m_growth"], signed=True),
                             "Last 12 complete months versus the 12 before them.", "SUM(last 12M) / SUM(prior 12M) - 1",
                             f"{f.date}, {f.metric}", "ratio"))
    if segs:
        s0 = segs[0]
        t0 = s0["table"]
        if len(t0):
            top_name = str(t0.index[0])
            kpis.append(_kpi("top_segment", f"Top {label(s0['dim'])}", top_name, top_name,
                             f"Segment of {s0['dim']} with the highest {ml.lower()}.", f"argmax by {s0['dim']}", s0["dim"], "text"))
            if s0.get("top1_share") is not None:
                kpis.append(_kpi("top_share", f"Top {label(s0['dim'])} Share", s0["top1_share"], fmt_pct(s0["top1_share"]),
                                 "Share of the measure contributed by the largest segment.", "segment total / grand total", s0["dim"], "ratio"))
                kpis.append(_kpi("hhi", f"Concentration (HHI) - {label(s0['dim'])}", s0["hhi"], f"{s0['hhi']:.3f}",
                                 "Herfindahl index: 1/N = perfectly even, 1 = a single segment.", "SUM(share^2)", s0["dim"], "index"))
    miss_pct = float(df[f.metric].isna().mean()) if f.metric else None
    if miss_pct is not None:
        kpis.append(_kpi("metric_missing", f"{ml} Missing", miss_pct, fmt_pct(miss_pct, 2),
                         "Share of rows with no value for the primary measure.", f"COUNT(*) FILTER (WHERE {f.metric} IS NULL) / COUNT(*)", f.metric, "ratio"))

    analysis = Analysis(
        fields=f, n_rows=n, n_cols=df.shape[1], sampled=sampled, kpis=kpis, timeseries=ts, segments=segs, cross=cross,
        dist=dist, corr=corr, customers=cust, missing=miss, insights=[], recommendations=[], notes=notes,
        totals={"metric_total": total, "records": records},
    )
    analysis.insights = build_insights(analysis)
    analysis.recommendations = build_recommendations(analysis)
    return analysis


# --------------------------------------------------------------------------------------
# Insights & recommendations (every sentence carries the number that supports it)
# --------------------------------------------------------------------------------------
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def build_insights(a: Analysis) -> list[dict[str, Any]]:
    f, ts = a.fields, a.timeseries
    ml = label(f.metric) if f.metric else "records"
    out: list[dict[str, Any]] = []

    def add(category: str, title: str, finding: str, so_what: str, evidence: str, priority: float, confidence: str = "High") -> None:
        out.append({"category": category, "title": title, "finding": finding, "so_what": so_what,
                    "evidence": evidence, "priority": priority, "confidence": confidence})

    total = a.totals.get("metric_total")
    if total is not None and f.metric:
        word = "totals" if f.metric_agg == "sum" else "averages"
        span = f" between {ts['first']:%d %b %Y} and {ts['last']:%d %b %Y}" if ts.get("available") else ""
        add("Overview", f"{ml} {word} {fmt_num(total)}",
            f"{ml} {word} {fmt_num(total)} across {a.totals['records']:,} records{span}.",
            "Establishes the baseline every other number in this pack is measured against.",
            "KPI_Summary", 100)

    if ts.get("available"):
        tr = ts.get("trend")
        gname = ts["grain_name"].lower()
        if tr and tr["significant"] and tr["pct_per_period"] is not None:
            add("Trend", f"{ml} is trending {tr['direction']} (~{abs(tr['pct_per_period']) * 100:.1f}% per {gname})",
                f"A linear fit over {ts['n_complete']} complete {gname}s shows {ml.lower()} {'rising' if tr['direction'] == 'up' else 'falling'} by about "
                f"{fmt_num(abs(tr['slope_per_period']))} per {gname} ({abs(tr['pct_per_period']) * 100:.1f}% of the average), R²={tr['r2']:.2f}, p={tr['p_value']:.3g}.",
                "A statistically reliable direction, not just month-to-month noise." if tr["r2"] >= 0.3 else
                "The direction is statistically detectable but explains little of the variation; treat it as weak evidence.",
                "Trend", 90 + 10 * min(1, tr["r2"]), "High" if tr["r2"] >= 0.3 else "Medium")
        elif tr:
            add("Trend", f"No reliable linear trend in {ml.lower()}",
                f"A linear fit over {ts['n_complete']} complete {gname}s is not statistically significant (p={tr['p_value']:.2g}, R²={tr['r2']:.2f}).",
                "Treat period-to-period moves as volatility unless a specific cause is identified.", "Trend", 60, "Medium")
        if ts.get("mom") is not None:
            add("Trend", f"Latest complete {gname} ({ts['latest_period']}): {fmt_pct(ts['mom'], signed=True)} vs prior",
                f"{ml} in {ts['latest_period']} was {fmt_num(ts['latest_value'])}, {fmt_pct(ts['mom'], signed=True)} versus the previous {gname}"
                + (f" and {fmt_pct(ts['yoy'], signed=True)} versus the same month last year." if ts.get("yoy") is not None else "."),
                "Most recent momentum; check whether the move is seasonal before acting.", "Trend", 85)
        if ts.get("t12m_growth") is not None:
            add("Trend", f"Trailing-12-month {ml.lower()} {fmt_pct(ts['t12m_growth'], signed=True)}",
                f"The last 12 complete months total {fmt_num(ts['t12m'])}, {fmt_pct(ts['t12m_growth'], signed=True)} against the 12 months before.",
                "The cleanest like-for-like growth figure because it removes seasonality.", "Trend", 88)
        series = ts["series"]
        if series["partial"].any():
            parts = [str(p) for p in series.index[series["partial"]]]
            add("Data caveat", "Partial periods excluded from growth rates",
                f"The period(s) {', '.join(parts)} do not cover the full calendar {gname}, so they were excluded from growth, trend and seasonality maths.",
                "Including them would show a false drop (or spike) in the latest/first period.", "Trend", 70)
        if ts.get("seasonality"):
            se = ts["seasonality"]
            if se["peak_index"] / max(se["trough_index"], 1e-9) >= 1.2:
                add("Seasonality", f"{MONTHS[se['peak_month'] - 1]} is the seasonal peak, {MONTHS[se['trough_month'] - 1]} the trough",
                    f"Averaged over complete years, {MONTHS[se['peak_month'] - 1]} runs at {se['peak_index']:.2f}x a typical month and {MONTHS[se['trough_month'] - 1]} at {se['trough_index']:.2f}x.",
                    "Plan inventory, staffing and campaign timing around the seasonal shape.", "Seasonality", 65)
        for an in ts.get("anomalies", [])[:3]:
            add("Anomaly", f"Unusual {an['direction']} in {an['period']}",
                f"{ml} in {an['period']} was {fmt_num(an['value'])}, a robust z-score of {an['robust_z']:+.1f} versus its neighbouring periods.",
                "Confirm whether this is a genuine event (promotion, outage, holiday) or a data problem before it drives a decision.",
                "Trend", 62, "Medium")

    for s in a.segments:
        t = s["table"]
        dim = label(s["dim"])
        if len(t) < 2:
            continue
        top = t.iloc[0]
        if s.get("top1_share") is not None:
            few = s["n_segments"] <= 3
            conc = s["top1_share"] >= 0.5 or (not few and s["top3_share"] >= 0.7)
            body = (f"{t.index[0]} contributes {fmt_pct(s['top1_share'], 0)} of {ml.lower()} across {s['n_segments']} {dim} values (HHI={s['hhi']:.3f})."
                    if few else
                    f"The top 3 of {s['n_segments']} {dim} values account for {fmt_pct(s['top3_share'], 0)} of {ml.lower()}; "
                    f"{s['n_for_80pct']} segment(s) are needed to reach 80% (HHI={s['hhi']:.3f}).")
            add("Segments", f"{t.index[0]} leads {dim} with {fmt_pct(s['top1_share'], 0)} of {ml.lower()}", body,
                "High concentration means performance depends on a few segments." if conc else
                "Value is reasonably spread across segments.", "Segments", 80 if conc else 55)
        full = s["full"]
        big = full[full["record_share"] >= 0.02]
        under = big[big["index_vs_avg"] < 0.8].sort_values("index_vs_avg").head(2)
        over = big[big["index_vs_avg"] > 1.2].sort_values("index_vs_avg", ascending=False).head(2)
        if f.metric_agg == "sum" and (len(under) or len(over)):
            bits = []
            if len(over):
                bits.append("above average: " + ", ".join(f"{i} ({r.index_vs_avg:.2f}x)" for i, r in over.iterrows()))
            if len(under):
                bits.append("below average: " + ", ".join(f"{i} ({r.index_vs_avg:.2f}x)" for i, r in under.iterrows()))
            add("Segments", f"{dim}: value per record differs by segment",
                f"Average {ml.lower()} per record versus the overall {fmt_num(s['overall_avg'])} - " + "; ".join(bits) + ".",
                "Segments with large volume but low value per record are the most direct improvement targets.", "Segments", 70)
        te = s.get("test")
        if te:
            sig = te["p_value"] < 0.05
            add("Segments", f"{dim} differences are {'statistically significant' if sig else 'not significant'} ({te['effect']} effect)",
                f"{te['name']} across {te['groups']} {dim} groups: H={te['statistic']:.1f}, p={fmt_p(te['p_value'])}, ε²={te['effect_size_epsilon2']:.3f} ({te['effect']} effect).",
                ("Segment membership meaningfully explains differences in row-level value." if te["effect"] in ("moderate", "large") else
                 "With large samples tiny differences become 'significant'; the effect size says this one is practically small." if sig else
                 "Observed differences between segments are consistent with chance."), "Segments", 58, "High")

    d = a.dist
    if d:
        if d.get("top1pct_share_of_total") is not None and d["top1pct_share_of_total"] >= 0.1:
            add("Distribution", f"Top 1% of rows hold {fmt_pct(d['top1pct_share_of_total'], 0)} of {ml.lower()}",
                f"The largest 1% of records contribute {fmt_pct(d['top1pct_share_of_total'], 0)} of the total; the median row is {fmt_num(d['median'])} versus a mean of {fmt_num(d['mean'])}.",
                "A heavy tail: averages overstate the typical record, so use medians for 'typical' and manage the tail separately.", "Distribution", 66)
        if d.get("skew") is not None and abs(d["skew"]) >= 2:
            add("Distribution", f"{ml} is highly skewed (skewness {d['skew']:.1f})",
                f"Skewness {d['skew']:.1f}, {d['iqr_outliers_high']:,} high and {d['iqr_outliers_low']:,} low IQR outliers ({fmt_pct(d['iqr_outlier_share'], 1)} of rows). Outliers were flagged, never deleted.",
                "Report median and percentiles alongside the mean; test any model on log-transformed values.", "Distribution", 50)
        if d.get("negative_share", 0) > 0:
            add("Data caveat", f"{fmt_pct(d['negative_share'], 1)} of {ml.lower()} values are negative",
                "Negative values are present in the primary measure (refunds, credits, or sign errors).",
                "Confirm business meaning before summing; totals are net of these values.", "Distribution", 55, "Medium")

    c = a.corr
    if c.get("available"):
        strong = [p for p in c["pairs"] if abs(p["pearson"]) >= 0.5][:3]
        for p in strong:
            tag = " (near-duplicate measure; probably derived)" if p["possibly_derived"] else ""
            add("Correlation", f"{label(p['x'])} and {label(p['y'])} move together (r={p['pearson']:+.2f})",
                f"Pearson r={p['pearson']:+.2f}, Spearman ρ={p['spearman']:+.2f} over {p['n']:,} paired rows ({p['strength']}){tag}.",
                "Correlation is not causation - use this to pick hypotheses to test, not to claim a driver.", "Correlation", 45 + 10 * abs(p["pearson"]), "Medium")

    cu = a.customers
    if cu.get("available"):
        add("Customers", f"Repeat customer rate is {fmt_pct(cu['repeat_rate'])}",
            f"{cu['customers']:,} customers placed {cu['avg_orders_per_customer']:.2f} orders on average; the top 10% of customers account for "
            f"{fmt_pct(cu['top10pct_revenue_share'], 0) if cu.get('top10pct_revenue_share') is not None else 'n/a'} of value.",
            "Low repeat rates make acquisition cost the main growth lever; high rates make retention the main lever.", "Customers",
            82 if cu["repeat_rate"] < 0.2 else 60)
        seg = cu["segments"]
        if "At Risk" in seg.index and seg.loc["At Risk", "revenue_share"] >= 0.05:
            add("Customers", f"At-risk customers hold {fmt_pct(seg.loc['At Risk', 'revenue_share'], 0)} of customer value",
                f"{int(seg.loc['At Risk', 'customers']):,} previously frequent customers have not purchased recently (avg {seg.loc['At Risk', 'avg_recency_days']:.0f} days).",
                "Cheapest revenue to protect: they already know the product.", "Customers", 75)
        ret = cu.get("cohort_retention")
        if ret is not None and 1 in ret.columns and ret[1].notna().sum():
            m1 = float(ret[1].mean())
            add("Customers", f"Month-1 cohort retention averages {fmt_pct(m1)}",
                f"Across {int(ret[1].notna().sum())} cohorts, {fmt_pct(m1)} of customers return in the month after their first purchase.",
                "Benchmark retention actions against this baseline.", "Customers", 58)

    miss = a.missing
    bad = miss[(miss["missing_pct"] >= 0.2) & (miss["missing"] > 0)].head(5)
    if len(bad):
        add("Data caveat", f"{len(bad)} column(s) are more than 20% empty",
            "; ".join(f"{r.column} ({fmt_pct(r.missing_pct, 0)})" for r in bad.itertuples()) + ".",
            "Analyses depending on these columns cover only part of the data; improve capture at source.", "Quality", 63, "High")

    out.sort(key=lambda i: -i["priority"])
    for i, item in enumerate(out, 1):
        item["id"] = f"INS-{i:02d}"
    return out


def _bucket(share: float | None) -> str:
    if share is None:
        return "Medium"
    return "High" if share >= 0.20 else "Medium" if share >= 0.05 else "Low"


def build_recommendations(a: Analysis) -> list[dict[str, Any]]:
    f, ts = a.fields, a.timeseries
    ml = label(f.metric) if f.metric else "performance"
    recs: list[dict[str, Any]] = []

    def add(title: str, action: str, why: str, impact: str, effort: str, owner: str, kpi: str, ref: str) -> None:
        recs.append({"title": title, "action": action, "rationale": why, "impact": impact, "effort": effort,
                     "owner": owner, "kpi_to_track": kpi, "evidence": ref})

    if ts.get("available"):
        tr, mom, yoy, t12 = ts.get("trend"), ts.get("mom"), ts.get("yoy"), ts.get("t12m_growth")
        declining = (t12 is not None and t12 < -0.05) or (yoy is not None and yoy < -0.05) or (tr and tr["significant"] and tr["direction"] == "down")
        growing = (t12 is not None and t12 > 0.10) or (tr and tr["significant"] and tr["direction"] == "up" and (tr.get("pct_per_period") or 0) > 0.01)
        if declining:
            ev = f"T12M {fmt_pct(t12, signed=True)}" if t12 is not None else f"YoY {fmt_pct(yoy, signed=True)}" if yoy is not None else "significant downward trend"
            add(f"Diagnose the decline in {ml.lower()}",
                f"Break the decline down by segment, product mix and channel to isolate where {ml.lower()} is being lost; compare the same mix year over year before setting targets.",
                f"{ml} is falling ({ev}).", "High", "Medium", "Commercial analytics", f"{ml} (T12M)", "Trend")
        elif growing:
            add(f"Reinforce what is driving growth in {ml.lower()}",
                "Identify which segments and periods contribute most of the growth and direct incremental budget and inventory to them.",
                f"{ml} is rising ({fmt_pct(t12, signed=True) if t12 is not None else 'significant upward trend'}).", "Medium", "Low", "Commercial analytics", f"{ml} growth by segment", "Trend")
        if ts.get("anomalies"):
            per = ", ".join(x["period"] for x in ts["anomalies"][:3])
            add("Validate anomalous periods", f"Confirm with the business what happened in {per}; if the cause is a data issue, correct it at source.",
                f"{len(ts['anomalies'])} period(s) deviate strongly from their neighbours.", "Medium", "Low", "Data owner", "Anomaly count", "Trend")
        se = ts.get("seasonality")
        if se and se["peak_index"] / max(se["trough_index"], 1e-9) >= 1.3:
            add(f"Plan around the {MONTHS[se['peak_month'] - 1]} peak", f"Align stock, staffing and campaigns to the seasonal shape (peak {MONTHS[se['peak_month'] - 1]} {se['peak_index']:.2f}x, trough {MONTHS[se['trough_month'] - 1]} {se['trough_index']:.2f}x).",
                "Seasonality is material.", "Medium", "Low", "Operations / Planning", "Forecast accuracy (MAPE)", "Trend")

    for s in a.segments[:2]:
        dim = label(s["dim"])
        if s.get("top1_share") is None:
            continue
        if (s["n_segments"] >= 4 and s["top3_share"] >= 0.7) or s["top1_share"] >= 0.5:
            add(f"Protect and de-risk the top {dim} segments",
                f"Put account/coverage plans around {', '.join(map(str, s['table'].index[:3]))}, and set a target to grow the smaller segments so dependency falls.",
                f"{s['table'].index[0]} alone is {fmt_pct(s['top1_share'], 0)} of {ml.lower()} (top 3 = {fmt_pct(s['top3_share'], 0)}).", "High", "High", "Commercial leadership", f"Top-3 {dim} share", "Segments")
        full = s["full"]
        big = full[(full["record_share"] >= 0.02) & (full["index_vs_avg"] < 0.8)].sort_values("record_share", ascending=False).head(2)
        if len(big) and f.metric_agg == "sum":
            names = ", ".join(map(str, big.index))
            gap = float(((s["overall_avg"] - big["avg_per_record"]) * big["records"]).sum())
            add(f"Lift value per record in {names}", f"Review pricing, mix and fulfilment in {names}; these segments have volume but earn well below the average {ml.lower()} per record.",
                f"Closing the gap to average would add about {fmt_num(gap)} of {ml.lower()}.", _bucket(gap / a.totals["metric_total"] if a.totals.get("metric_total") else None), "Low", "Segment owners", f"{ml} per record by {dim}", "Segments")
        tail = full[full["share"] < 0.01]
        if len(tail) >= 10 and tail["share"].sum() < 0.10 and f.metric_agg == "sum":
            add(f"Rationalise the long tail of {dim}", f"{len(tail)} {dim} values each contribute under 1% (together {fmt_pct(tail['share'].sum(), 1)}). Review whether to consolidate, automate or exit the lowest performers.",
                "Long-tail complexity costs more than it earns.", "Medium", "Medium", "Category / portfolio management", "Number of active segments", "Segments")

    d = a.dist
    if d and d.get("top1pct_share_of_total") is not None and d["top1pct_share_of_total"] >= 0.2:
        add("Manage the high-value tail separately", f"The top 1% of rows hold {fmt_pct(d['top1pct_share_of_total'], 0)} of {ml.lower()}. Verify these records and give them dedicated handling (key-account treatment, fraud/error checks).",
            "A few records move the totals.", "High", "Medium", "Finance / Risk", "Top-1% share", "Distribution")

    cu = a.customers
    if cu.get("available"):
        if cu["repeat_rate"] < 0.2:
            add("Build a repeat-purchase programme", f"Only {fmt_pct(cu['repeat_rate'])} of customers buy twice. Test post-purchase journeys, loyalty incentives and replenishment reminders aimed at the second order.",
                "Low repeat rate.", "High", "Medium", "CRM / Marketing", "Repeat customer rate; month-1 retention", "Customers")
        seg = cu["segments"]
        if "At Risk" in seg.index and seg.loc["At Risk", "revenue_share"] >= 0.05:
            add("Run a win-back campaign for at-risk customers", f"Target the {int(seg.loc['At Risk', 'customers']):,} at-risk customers ({fmt_pct(seg.loc['At Risk', 'revenue_share'], 0)} of customer value) with an offer; hold out a control group to measure uplift.",
                "High-value customers are drifting away.", "High", "Low", "CRM / Marketing", "Reactivation rate", "Customers")

    c = a.corr
    if c.get("available"):
        p = next((p for p in c["pairs"] if abs(p["pearson"]) >= 0.5 and not p["possibly_derived"]), None)
        if p:
            add(f"Test the link between {label(p['x'])} and {label(p['y'])}", "Design a controlled experiment or a regression with confounders before acting on this relationship.",
                f"They correlate at r={p['pearson']:+.2f}; causality is unproven.", "Low", "Medium", "Analytics", "Experiment uplift", "Correlation")

    bad = a.missing[(a.missing["missing_pct"] >= 0.2) & (a.missing["missing"] > 0)].head(3)
    if len(bad):
        add("Fix data capture for sparsely populated fields", "Make these fields mandatory or default-validated at the source system: " + ", ".join(bad["column"]) + ".",
            "Large missing shares limit what can be analysed.", "Medium", "Medium", "Data engineering / System owners", "Completeness %", "Quality")

    add("Operationalise the KPI dashboard", "Schedule a monthly refresh of this analysis and review the KPI definitions with finance so everyone quotes the same numbers.",
        "A repeatable, agreed set of metrics prevents conflicting reports.", "Low", "Low", "Analytics lead", "Dashboard adoption", "KPI_Summary")

    rank = {"High": 3, "Medium": 2, "Low": 1}
    recs.sort(key=lambda r: (-(rank[r["impact"]] * 2 - rank[r["effort"]]), r["title"]))
    for i, r in enumerate(recs, 1):
        r["id"] = f"REC-{i:02d}"
        r["priority"] = i
        r["quadrant"] = f"{r['impact']} Impact / {r['effort']} Effort"
    return recs


def impact_effort_lines(recs: list[dict[str, Any]]) -> list[str]:
    """Report-ready lines in the directive format the existing PDF/DOCX writers understand."""
    if not recs:
        return ["No data-driven priorities could be derived from the available fields."]
    lines: list[str] = []
    for imp in ("High", "Medium", "Low"):
        for eff in ("Low", "Medium", "High"):
            items = [r for r in recs if r["impact"] == imp and r["effort"] == eff]
            if not items:
                continue
            lines.append(f"### {imp} Impact / {eff} Effort")
            lines.extend(f"- {r['title']}: {r['action']}" for r in items)
    return lines


def as_jsonable(obj: Any) -> Any:
    """Convert numpy/pandas containers to plain JSON types (used for analysis_summary.json)."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, pd.Period):
        return str(obj)
    if isinstance(obj, pd.DataFrame):
        return json_frame(obj)
    if isinstance(obj, pd.Series):
        return {str(k): as_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, dict):
        return {str(k): as_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [as_jsonable(v) for v in obj]
    return obj


def json_frame(df: pd.DataFrame) -> list[dict[str, Any]]:
    d = df.reset_index()
    return [{str(k): as_jsonable(v) for k, v in row.items()} for row in d.to_dict("records")]
