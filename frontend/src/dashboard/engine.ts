import type {
  Agg, BreakdownRow, Cell, CurrencyInfo, DashboardModel, Filters, KpiCard, PeriodPoint, StatusBadge,
} from "./types";

export const OTHER_LABEL = "Other";
export const MISSING_LABEL = "(missing)";

/* ------------------------------------------------------------------ formatting */

const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

export function fmtCompact(v: number | null | undefined, currency?: string | null, currencySymbol?: string | null): string {
  if (!finite(v)) return "\u2014";
  try {
    const formatter = new Intl.NumberFormat("en", {
      notation: Math.abs(v) >= 10_000 ? "compact" : "standard",
      maximumFractionDigits: Math.abs(v) >= 10_000 ? 2 : 2,
      ...(currency ? { style: "currency", currency } : {}),
    });
    return currency && currencySymbol
      ? formatter.formatToParts(v).map((part) => part.type === "currency" ? currencySymbol : part.value).join("")
      : formatter.format(v);
  } catch {
    return `${currency ? currency + " " : ""}${v.toLocaleString("en", { maximumFractionDigits: 2 })}`;
  }
}

export function fmtExact(v: number | null | undefined, currency?: string | null, currencySymbol?: string | null): string {
  if (!finite(v)) return "\u2014";
  try {
    const formatter = new Intl.NumberFormat("en", {
      maximumFractionDigits: 2,
      ...(currency ? { style: "currency", currency } : {}),
    });
    if (currency && currencySymbol) {
      return formatter.formatToParts(v).map((part) => part.type === "currency" ? currencySymbol : part.value).join("");
    }
    return formatter.format(v);
  } catch {
    return `${currency ? currencySymbol || currency : ""}${v.toLocaleString("en", { maximumFractionDigits: 2 })}`;
  }
}

export function fmtInt(v: number | null | undefined): string {
  return finite(v) ? Math.round(v).toLocaleString("en") : "\u2014";
}

export function fmtPct(v: number | null | undefined, digits = 1, signed = false): string {
  if (!finite(v)) return "\u2014";
  const s = v.toFixed(digits);
  return `${signed && v > 0 ? "+" : ""}${s}%`;
}

export function currencyCode(currency: CurrencyInfo | null | undefined, override: string): string | null {
  if (override === "none") return null;
  if (override && override !== "auto") return override;
  const code = currency?.code?.trim().toUpperCase();
  return code && /^[A-Z]{3}$/.test(code) ? code : null;
}

/* ------------------------------------------------------------------ filters */

export function defaultFilters(m: DashboardModel): Filters {
  return { from: 0, to: Math.max(0, m.cube.periods.length - 1), dims: {} };
}

export function eligibleBaselineRows(m: DashboardModel): number {
  const canonicalOrders = m.metrics_registry?.canonical_orders?.value;
  const cleanRows = m.governance.row_count_clean;
  const rawRows = m.governance.row_count_raw;
  if (
    canonicalOrders !== null && canonicalOrders !== undefined && canonicalOrders > 0
    && rawRows !== null && canonicalOrders < rawRows
  ) {
    return canonicalOrders;
  }
  if (cleanRows !== null && cleanRows > 0 && rawRows !== null && cleanRows < rawRows) {
    return cleanRows;
  }
  return m.cube.all_time_rows;
}

export function isDateFiltered(m: DashboardModel, f: Filters): boolean {
  return m.cube.has_time && (f.from !== 0 || f.to !== Math.max(0, m.cube.periods.length - 1));
}

export function activeFilterCount(m: DashboardModel, f: Filters): number {
  return (isDateFiltered(m, f) ? 1 : 0) + Object.values(f.dims).filter((v) => v.length > 0).length;
}

export function toggleDimValue(f: Filters, dim: number, valueIdx: number): Filters {
  const current = f.dims[dim] ?? [];
  const next = current.includes(valueIdx) ? current.filter((x) => x !== valueIdx) : [...current, valueIdx];
  const dims = { ...f.dims };
  if (next.length) dims[dim] = next;
  else delete dims[dim];
  return { ...f, dims };
}

export function setDimValues(f: Filters, dim: number, values: number[]): Filters {
  const dims = { ...f.dims };
  if (values.length) dims[dim] = values;
  else delete dims[dim];
  return { ...f, dims };
}

/* ------------------------------------------------------------------ cube maths */

interface A3 { val: number; n: number; nn: number }
const zero = (): A3 => ({ val: 0, n: 0, nn: 0 });

function dimsPass(row: number[], offset: number, f: Filters, skipDim: number): boolean {
  for (const key of Object.keys(f.dims)) {
    const d = Number(key);
    if (d === skipDim) continue;
    const sel = f.dims[d];
    if (sel && sel.length && !sel.includes(row[offset + d])) return false;
  }
  return true;
}

export interface AggOptions {
  skipDim?: number;
  lo?: number;
  hi?: number;
  completeOnly?: boolean;
  includeUndated?: boolean;
}

export function aggregateCube(m: DashboardModel, f: Filters, opt: AggOptions = {}): A3 {
  const { cube } = m;
  const nd = cube.dims.length;
  const skip = opt.skipDim ?? -1;
  const lo = opt.lo ?? f.from;
  const hi = opt.hi ?? f.to;
  const acc = zero();
  if (cube.has_time) {
    for (const row of cube.rows) {
      const p = row[0];
      if (p < lo || p > hi) continue;
      if (opt.completeOnly && cube.partial[p]) continue;
      if (!dimsPass(row, 1, f, skip)) continue;
      acc.val += row[1 + nd]; acc.n += row[2 + nd]; acc.nn += row[3 + nd];
    }
  }
  const undatedAllowed = opt.includeUndated ?? (!cube.has_time || !isDateFiltered(m, f));
  if (undatedAllowed && !opt.completeOnly) {
    for (const row of cube.undated_rows) {
      if (!dimsPass(row, 0, f, skip)) continue;
      acc.val += row[nd]; acc.n += row[nd + 1]; acc.nn += row[nd + 2];
    }
  }
  const hasSelectedDimension = Object.values(f.dims).some((values) => values.length > 0);
  const fullRange = cube.has_time
    ? lo === 0 && hi === cube.periods.length - 1 && !isDateFiltered(m, f)
    : true;
  const canonicalRevenue = m.metrics_registry?.canonical_revenue.value;
  const canonicalOrders = m.metrics_registry?.canonical_orders?.value;
  if (m.meta.agg === "sum" && canonicalRevenue !== null && canonicalRevenue !== undefined
    && !hasSelectedDimension && fullRange && skip === -1 && !opt.completeOnly && opt.includeUndated !== false) {
    acc.val = canonicalRevenue;
  }
  if (canonicalOrders !== null && canonicalOrders !== undefined && canonicalOrders > 0
    && cube.all_time_rows > canonicalOrders
    && !hasSelectedDimension && fullRange && skip === -1 && !opt.completeOnly && opt.includeUndated !== false) {
    acc.n = canonicalOrders;
  }
  return acc;
}

export function metricOf(agg: Agg, a: A3): number | null {
  if (a.n === 0) return null;
  if (agg === "mean") return a.nn > 0 ? a.val / a.nn : null;
  if (a.nn === 0) return null;
  return a.val; // sum (and count, where val is the row count)
}

export function periodSeries(m: DashboardModel, f: Filters): PeriodPoint[] {
  const { cube } = m;
  if (!cube.has_time) return [];
  const nd = cube.dims.length;
  const acc: A3[] = cube.periods.map(zero);
  for (const row of cube.rows) {
    if (!dimsPass(row, 1, f, -1)) continue;
    const a = acc[row[0]];
    if (!a) continue;
    a.val += row[1 + nd]; a.n += row[2 + nd]; a.nn += row[3 + nd];
  }
  const registryPeriods = m.metrics_registry?.periods.values ?? [];
  const useRegistry = !Object.values(f.dims).some((values) => values.length > 0)
    && registryPeriods.length === cube.periods.length;
  const pts: PeriodPoint[] = cube.periods.map((label, idx) => ({
    idx,
    label: useRegistry ? registryPeriods[idx].label : (cube.period_labels[idx] ?? label),
    value: useRegistry ? registryPeriods[idx].value : metricOf(m.meta.agg, acc[idx]),
    n: acc[idx].n,
    partial: useRegistry ? registryPeriods[idx].status === "partial" : !!cube.partial[idx],
    inRange: idx >= f.from && idx <= f.to, changePct: null,
  }));
  let prev: PeriodPoint | null = null;
  for (const p of pts) {
    if (p.partial || p.value === null) continue;
    if (prev && prev.value !== null && prev.value !== 0) p.changePct = (p.value / prev.value - 1) * 100;
    prev = p;
  }
  return pts;
}

export function breakdown(m: DashboardModel, f: Filters, dim: number): BreakdownRow[] {
  const { cube } = m;
  const def = cube.dims[dim];
  if (!def) return [];
  const nd = cube.dims.length;
  const acc: A3[] = def.values.map(zero);
  const add = (row: number[], offset: number, valPos: number) => {
    const a = acc[row[offset + dim]];
    if (!a) return;
    a.val += row[valPos]; a.n += row[valPos + 1]; a.nn += row[valPos + 2];
  };
  const dateOk = (p: number) => !cube.has_time || (p >= f.from && p <= f.to);
  for (const row of cube.rows) {
    if (!dateOk(row[0]) || !dimsPass(row, 1, f, dim)) continue;
    add(row, 1, 1 + nd);
  }
  if (!cube.has_time || !isDateFiltered(m, f)) {
    for (const row of cube.undated_rows) {
      if (!dimsPass(row, 0, f, dim)) continue;
      add(row, 0, nd);
    }
  }
  const selected = f.dims[dim] ?? [];
  const allRows = def.values.map((label, idx) => ({
    idx, label, value: metricOf(m.meta.agg, acc[idx]) ?? 0, n: acc[idx].n, selected: selected.includes(idx),
  })).filter((r) => r.n > 0);
  // When the dimension itself is filtered, keep only selected members and
  // calculate their shares against the same active slice used by the KPIs.
  const rows = selected.length ? allRows.filter((row) => selected.includes(row.idx)) : allRows;
  const countryShares = m.metrics_registry?.country_shares;
  const noOtherFilters = !isDateFiltered(m, f)
    && !Object.entries(f.dims).some(([key, values]) => Number(key) !== dim && values.length > 0);
  if (!selected.length && noOtherFilters && countryShares?.dimension === def.key) {
    return countryShares.values
      .map((item): BreakdownRow | null => {
        const idx = def.values.indexOf(item.label);
        if (idx < 0) return null;
        return {
          idx, label: item.label, value: item.value ?? 0,
          n: allRows.find((row) => row.idx === idx)?.n ?? 0,
          share: item.share_pct, selected: false,
        };
      })
      .filter((row): row is BreakdownRow => row !== null);
  }
  const positive = rows.reduce((s, r) => s + Math.max(0, r.value), 0);
  const additive = m.meta.agg !== "mean";
  return rows
    .map((r): BreakdownRow => ({ ...r, share: additive && positive > 0 ? (Math.max(0, r.value) / positive) * 100 : null }))
    .sort((a, b) => (a.label === OTHER_LABEL ? 1 : b.label === OTHER_LABEL ? -1 : b.value - a.value));
}

/* ------------------------------------------------------------------ KPI cards */

export function statusFor(variance: number | null, value: number | null, target: number | null): StatusBadge {
  if (value === null) return { tone: "neutral", label: "No data", icon: "none" };
  if (target !== null && finite(target) && target !== 0) {
    const attain = (value / target) * 100;
    if (attain >= 100) return { tone: "good", label: `On target (${attain.toFixed(0)}%)`, icon: "up" };
    if (attain >= 90) return { tone: "warn", label: `Near target (${attain.toFixed(0)}%)`, icon: "flat" };
    return { tone: "bad", label: `Below target (${attain.toFixed(0)}%)`, icon: "down" };
  }
  if (variance === null) return { tone: "neutral", label: "No baseline", icon: "none" };
  if (variance >= 0) return { tone: "good", label: "Ahead of baseline", icon: "up" };
  if (variance > -5) return { tone: "warn", label: "Slightly below baseline", icon: "flat" };
  return { tone: "bad", label: "Declining vs baseline", icon: "down" };
}

const SEASONAL_LAG: Record<string, number> = { month: 12, quarter: 4, week: 52, year: 0, day: 7 };

function pctChange(cur: number | null, base: number | null): number | null {
  if (cur === null || base === null || base === 0) return null;
  const v = (cur / base - 1) * 100;
  return Number.isFinite(v) ? v : null;
}

export function buildKpis(m: DashboardModel, f: Filters, targets: Record<string, number | null>, cur: string | null, currencySymbol?: string | null): KpiCard[] {
  const { cube, meta } = m;
  const agg = meta.agg;
  const money = agg === "count" ? null : cur;
  const rowsLabel = meta.rows_label ?? "Rows";
  const cards: KpiCard[] = [];
  const noData = aggregateCube(m, f).n === 0;
  const defs = new Map(m.kpi_definitions.map((d) => [d.key, d.definition] as const));

  const mk = (c: Omit<KpiCard, "status" | "display" | "exact"> & { fmt?: "money" | "int" | "pct" }): KpiCard => {
    const target = targets[c.key] ?? null;
    const fmtC = c.fmt === "int" ? fmtInt(c.value) : c.fmt === "pct" ? fmtPct(c.value) : fmtCompact(c.value, money, currencySymbol);
    const fmtE = c.fmt === "int" ? fmtInt(c.value) : c.fmt === "pct" ? fmtPct(c.value, 2) : fmtExact(c.value, money, currencySymbol);
    const status = c.variancePct === null && c.baselineDisplay !== null
      ? { tone: "neutral" as const, label: "Baseline available; comparison unavailable", icon: "none" as const }
      : statusFor(c.variancePct, c.value, target);
    return { ...c, display: fmtC, exact: fmtE, status };
  };

  // 1) Primary metric for the current selection, versus the immediately preceding window of equal length.
  const cur1 = metricOf(agg, aggregateCube(m, f));
  let base1: number | null = null;
  let baseLabel1 = "Full history \u2014 narrow the date range to compare with the prior window";
  let note1 = "";
  if (cube.has_time && cube.periods.length > 0) {
    const len = f.to - f.from + 1;
    const lo = f.from - len;
    const windowHasPartial = cube.partial.slice(f.from, f.to + 1).some(Boolean);
    if (lo >= 0) {
      const completeOnly = windowHasPartial;
      const a = metricOf(agg, aggregateCube(m, f, { completeOnly }));
      base1 = metricOf(agg, aggregateCube(m, f, { lo, hi: f.from - 1, completeOnly, includeUndated: false }));
      baseLabel1 = `Prior ${len} ${cube.grain.toLowerCase()}${len === 1 ? "" : "s"} (${cube.periods[lo]} \u2013 ${cube.periods[f.from - 1]})`;
      if (completeOnly) note1 = "Variance uses complete periods only (selection includes a partial period).";
      cards.push(mk({
        key: "primary_metric", label: meta.metric, value: cur1, baselineLabel: baseLabel1,
        baselineDisplay: base1 === null ? null : fmtCompact(base1, money, currencySymbol), variancePct: pctChange(a, base1), note: note1,
        definition: defs.get("primary_metric") ?? `${agg} of ${meta.metric}`, targetable: true,
      }));
    }
  }
  if (!cards.length) {
    cards.push(mk({
      key: "primary_metric", label: meta.metric, value: cur1, baselineLabel: baseLabel1, baselineDisplay: null,
      variancePct: null, note: cube.has_time ? "" : "No usable date column \u2014 period comparison unavailable.",
      definition: defs.get("primary_metric") ?? `${agg} of ${meta.metric}`, targetable: true,
    }));
  }

  // 2) Latest complete period vs prior period and vs same period last year.
  if (cube.has_time) {
    const series = periodSeries(m, f).filter((p) => p.inRange && !p.partial && p.value !== null);
    const last = series[series.length - 1];
    if (last) {
      const all = periodSeries(m, f);
      const prior = all.slice(0, last.idx).reverse().find((p) => !p.partial && p.value !== null) ?? null;
      const lag = SEASONAL_LAG[cube.grain.toLowerCase()] ?? 0;
      const yoy = lag > 0 && last.idx - lag >= 0 ? all[last.idx - lag] : null;
      const yoyPct = yoy && !yoy.partial ? pctChange(last.value, yoy.value) : null;
      cards.push(mk({
        key: "latest_period", label: `${agg === "sum" ? "Sum of" : agg === "mean" ? "Average of" : "Count of"} ${meta.metric} in ${last.label}`, value: last.value,
        baselineLabel: prior ? `Prior ${cube.grain.toLowerCase()} (${prior.label})` : "No prior period",
        baselineDisplay: prior ? fmtCompact(prior.value, money, currencySymbol) : null, variancePct: prior ? pctChange(last.value, prior.value) : null,
        note: yoyPct !== null ? `${fmtPct(yoyPct, 1, true)} vs same ${cube.grain.toLowerCase()} last year` : "", targetable: true,
        definition: defs.get("latest_period") ?? "Latest complete period, compared with the immediately preceding period.",
      }));
    } else {
      cards.push(mk({ key: "latest_period", label: `Latest complete ${cube.grain.toLowerCase()}`, value: null, baselineLabel: "No complete period in selection",
        baselineDisplay: null, variancePct: null,
        note: m.metrics_registry?.periods.latest_period?.status === "partial"
          ? "Latest observed period " + m.metrics_registry.periods.latest_period.label + " is partial."
          : "",
        targetable: false, definition: "Latest complete period in the selected range." }));
    }
  }

  // 3) Volume. 4) Average per row.
  const all = aggregateCube(m, f);
  const baselineRows = eligibleBaselineRows(m);
  const baselineScopeLabel = baselineRows < cube.all_time_rows ? "eligible rows" : "rows";
  cards.push(mk({
    key: "volume", label: rowsLabel, value: all.n || null, fmt: "int", baselineLabel: `Share of all ${rowsLabel.toLowerCase()} in the dataset`,
    baselineDisplay: baselineRows ? fmtInt(baselineRows) : null,
    variancePct: null, note: baselineRows && all.n ? `${fmtPct((all.n / baselineRows) * 100)} of all ${baselineScopeLabel}` : "",
    definition: "Count of cleaned rows in the current selection (orders when the order key is unique per row).", targetable: false,
  }));
  if (agg === "sum" && all.n > 0) {
    const avg = all.val / all.n;
    const baselineValue = m.metrics_registry?.canonical_revenue.value ?? cube.all_time_value;
    const overall = baselineValue !== null && baselineRows ? baselineValue / baselineRows : null;
    cards.push(mk({
      key: "avg_per_row", label: `Avg per ${meta.row_unit ?? "row"}`, value: avg, baselineLabel: "Dataset average per row",
      baselineDisplay: overall === null ? null : fmtCompact(overall, money, currencySymbol), variancePct: pctChange(avg, overall),
      note: "", definition: `Sum of ${meta.metric} divided by the number of ${rowsLabel.toLowerCase()} in the selection.`, targetable: true,
    }));
  }

  // 5) Concentration of the first dimension.
  if (cube.dims.length > 0 && agg !== "mean") {
    const rows = breakdown(m, f, 0).filter((r) => r.label !== OTHER_LABEL);
    const top = rows[0];
    if (top && top.share !== null) {
      const shareDigits = m.metrics_registry?.country_shares.dimension === cube.dims[0].key ? 2 : 1;
      cards.push(mk({
        key: "top_segment", label: `Top ${cube.dims[0].label}: ${top.label}`, value: top.share, fmt: "pct",
        baselineLabel: "Share of selected total", baselineDisplay: null, variancePct: null,
        note: `Top 3 = ${fmtPct(rows.slice(0, 3).reduce((s, r) => s + (r.share ?? 0), 0), shareDigits)} of the total`,
        definition: `Share of ${meta.metric} from the leading ${cube.dims[0].label} within the selection.`, targetable: false,
      }));
    }
  }
  return noData ? cards.map((c) => ({ ...c, display: "\u2014", exact: "\u2014", note: "No data available for selected filters" })) : cards;
}

/* ------------------------------------------------------------------ declarative copy */

export function bottomLine(m: DashboardModel, f: Filters, cur: string | null, currencySymbol?: string | null): string {
  const a = aggregateCube(m, f);
  if (a.n === 0) return "No data available for selected filters.";
  const { cube, meta } = m;
  const money = meta.agg === "count" ? null : cur;
  const v = metricOf(meta.agg, a);
  const verb = meta.agg === "mean" ? "averages" : "totals";
  const scope = activeFilterCount(m, f) > 0 ? "For the selected filters, " : "";
  let s = `${scope}${meta.metric} ${verb} ${fmtCompact(v, money, currencySymbol)} across ${fmtInt(a.n)} ${(meta.rows_label ?? "rows").toLowerCase()}`;
  if (cube.has_time && cube.periods.length) s += ` (${cube.periods[f.from]} \u2013 ${cube.periods[f.to]})`;
  s += ".";
  const pts = periodSeries(m, f).filter((p) => p.inRange && !p.partial && p.value !== null);
  const last = pts[pts.length - 1];
  if (last && last.changePct !== null) s += ` Latest complete ${cube.grain.toLowerCase()} (${last.label}) is ${fmtPct(last.changePct, 1, true)} versus the prior ${cube.grain.toLowerCase()}.`;
  if (cube.dims.length && meta.agg !== "mean") {
    const top = breakdown(m, f, 0).find((r) => r.label !== OTHER_LABEL);
    const shareDigits = m.metrics_registry?.country_shares.dimension === cube.dims[0].key ? 2 : 1;
    if (top && top.share !== null) s += ` ${top.label} contributes ${fmtPct(top.share, shareDigits)} of ${meta.metric}.`;
  }
  return s;
}

export function trendTitle(m: DashboardModel, pts: PeriodPoint[], cur: string | null, currencySymbol?: string | null): string {
  const done = pts.filter((p) => p.inRange && !p.partial && p.value !== null);
  if (!done.length) return "No data available for selected filters";
  const money = m.meta.agg === "count" ? null : cur;
  const peak = done.reduce((a, b) => ((b.value as number) > (a.value as number) ? b : a));
  const last = done[done.length - 1];
  const chg = last.changePct !== null ? `, ${fmtPct(last.changePct, 1, true)} vs prior` : "";
  return `${m.meta.metric} peaked in ${peak.label} at ${fmtCompact(peak.value, money, currencySymbol)}; latest complete ${m.cube.grain.toLowerCase()} ${last.label} is ${fmtCompact(last.value, money, currencySymbol)}${chg}`;
}

export function breakdownTitle(m: DashboardModel, dim: number, rows: BreakdownRow[], cur: string | null, currencySymbol?: string | null): string {
  const label = m.cube.dims[dim]?.label ?? "segment";
  if (!rows.length) return "No data available for selected filters";
  const named = rows.filter((r) => r.label !== OTHER_LABEL);
  const top = named[0] ?? rows[0];
  if (m.meta.agg === "mean") return `${top.label} has the highest average ${m.meta.metric} by ${label} (${fmtCompact(top.value, cur, currencySymbol)})`;
  const top3 = named.slice(0, 3).reduce((s, r) => s + (r.share ?? 0), 0);
  const shareDigits = m.metrics_registry?.country_shares.dimension === m.cube.dims[dim]?.key ? 2 : 1;
  return `${top.label} contributes ${fmtPct(top.share, shareDigits)} of ${m.meta.metric} by ${label}; top ${Math.min(3, named.length)} = ${fmtPct(top3, shareDigits)}`;
}

/* ------------------------------------------------------------------ records (drill-down) */

export interface RecordFilterResult {
  rows: Cell[][];
  unfilterableDims: string[];
  dateUnfilterable: boolean;
}

export function filterRecords(m: DashboardModel, f: Filters): RecordFilterResult {
  const { columns, rows } = m.records;
  const colIdx = new Map(columns.map((c, i) => [c, i] as const));
  const unfilterable: string[] = [];
  const dimTests: { col: number; allowed: Set<string>; other: boolean; known: Set<string> }[] = [];
  m.cube.dims.forEach((d, i) => {
    const sel = f.dims[i];
    if (!sel || !sel.length) return;
    const key = m.dim_keys[d.key];
    const col = key ? colIdx.get(key) : undefined;
    if (col === undefined) { unfilterable.push(d.label); return; }
    const known = new Set(d.values.filter((v) => v !== OTHER_LABEL));
    dimTests.push({
      col, known, allowed: new Set(sel.map((s) => d.values[s]).filter((v) => v !== OTHER_LABEL)),
      other: sel.some((s) => d.values[s] === OTHER_LABEL),
    });
  });
  const dateCol = m.date_key ? colIdx.get(m.date_key) : undefined;
  const dated = isDateFiltered(m, f);
  const lo = dated ? m.period_bounds[f.from]?.[0] : undefined;
  const hi = dated ? m.period_bounds[f.to]?.[1] : undefined;
  const dateUnfilterable = dated && (dateCol === undefined || !lo || !hi);
  const out = rows.filter((r) => {
    if (dated && !dateUnfilterable && dateCol !== undefined && lo && hi) {
      const d = r[dateCol];
      const s = typeof d === "string" ? d.slice(0, 10) : "";
      if (!s || s < lo || s > hi) return false;
    }
    for (const t of dimTests) {
      const raw = r[t.col];
      const v = raw === null || raw === undefined || raw === "" ? MISSING_LABEL : String(raw);
      if (t.known.has(v)) { if (!t.allowed.has(v)) return false; } else if (!t.other) return false;
    }
    return true;
  });
  return { rows: out, unfilterableDims: unfilterable, dateUnfilterable };
}

/* ------------------------------------------------------------------ CSV export */

/** Neutralise spreadsheet formula injection (=, +, -, @, tab, CR) and quote per RFC 4180. */
export function csvCell(cell: Cell): string {
  if (cell === null || cell === undefined) return "";
  let s = typeof cell === "number" ? (Number.isFinite(cell) ? String(cell) : "") : String(cell);
  if (typeof cell === "string" && /^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function toCsv(columns: string[], rows: Cell[][]): string {
  const lines = [columns.map((c) => csvCell(c)).join(",")];
  for (const r of rows) lines.push(r.map(csvCell).join(","));
  return "\uFEFF" + lines.join("\r\n") + "\r\n";
}
