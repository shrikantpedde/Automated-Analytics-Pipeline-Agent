import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import {
  Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { api, apiUrl } from "../services/api";
import {
  OTHER_LABEL, activeFilterCount, breakdown, breakdownTitle, bottomLine, buildKpis, currencyCode, defaultFilters,
  eligibleBaselineRows, filterRecords, fmtCompact, fmtExact, fmtInt, fmtPct, isDateFiltered, periodSeries, setDimValues, toCsv,
  toggleDimValue, trendTitle,
} from "./engine";
import { normalizeDashboardModel, type BreakdownRow, type Cell as RecordCell, type DashboardModel, type Filters, type KpiCard, type PeriodPoint } from "./types";
import "./dashboard.css";

/** Okabe-Ito palette: distinguishable under the common forms of colour-vision deficiency. */
const PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#999999"];
const EMPTY_TEXT = "No data available for selected filters";
const PAGE_SIZES = [10, 25, 50, 100] as const;
const CURRENCIES = ["auto", "none", "GBP", "USD", "EUR", "INR", "BRL", "JPY", "CAD", "AUD"] as const;

interface Props {
  /** Run to load via GET /api/runs/{runId}/dashboard-model. */
  runId?: string | null;
  /** Provide a model directly (tests, storybook, offline export). Takes precedence over runId. */
  model?: DashboardModel | null;
}

type SortState = { col: number; dir: "asc" | "desc" } | null;

const dashboardModelRequests = new Map<string, Promise<DashboardModel>>();

function loadDashboardModel(runId: string): Promise<DashboardModel> {
  const inFlight = dashboardModelRequests.get(runId);
  if (inFlight) return inFlight;

  const request = api<unknown>(`/api/runs/${encodeURIComponent(runId)}/dashboard-model`)
    .then(normalizeDashboardModel);
  dashboardModelRequests.set(runId, request);
  const clearRequest = () => {
    if (dashboardModelRequests.get(runId) === request) dashboardModelRequests.delete(runId);
  };
  void request.then(clearRequest, clearRequest);
  return request;
}

/* ------------------------------------------------------------------ small pieces */

function StatusIcon({ icon }: { icon: KpiCard["status"]["icon"] }) {
  const glyph = icon === "up" ? "▲" : icon === "down" ? "▼" : icon === "flat" ? "◆" : icon === "alert" ? "■" : "○";
  return <span aria-hidden="true" className="xd-status-icon">{glyph}</span>;
}

function MultiSelect({ label, values, selected, onChange }: {
  label: string; values: string[]; selected: number[]; onChange: (next: number[]) => void;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const onDoc = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", onDoc);
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("mousedown", onDoc); document.removeEventListener("keydown", onKey); };
  }, [open]);
  const summary = selected.length === 0 ? "All" : selected.length === 1 ? values[selected[0]] : `${selected.length} selected`;
  return (
    <div className="xd-field" ref={ref}>
      <span className="xd-field-label">{label}</span>
      <button type="button" className="xd-select-btn" aria-haspopup="listbox" aria-expanded={open} aria-label={`${label} filter: ${summary}`} onClick={() => setOpen((o) => !o)}>
        <span className="xd-select-value">{summary}</span><span aria-hidden="true">{open ? "▴" : "▾"}</span>
      </button>
      {open && (
        <div className="xd-popover" role="listbox" aria-label={`${label} values`} aria-multiselectable="true">
          <div className="xd-popover-actions">
            <button type="button" className="xd-link" onClick={() => onChange(values.map((_, i) => i))}>Select all</button>
            <button type="button" className="xd-link" onClick={() => onChange([])}>Clear</button>
          </div>
          <ul>
            {values.map((v, i) => (
              <li key={`${v}-${i}`}>
                <label className="xd-check">
                  <input type="checkbox" checked={selected.includes(i)} onChange={() => onChange(selected.includes(i) ? selected.filter((x) => x !== i) : [...selected, i])} />
                  <span>{v}</span>
                </label>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

function Panel({ title, subtitle, children, id }: { title: string; subtitle?: string; children: ReactNode; id: string }) {
  return (
    <section className="xd-panel" aria-labelledby={`${id}-title`}>
      <h3 id={`${id}-title`} className="xd-panel-title">{title}</h3>
      {subtitle && <p className="xd-panel-sub">{subtitle}</p>}
      {children}
    </section>
  );
}

function EmptyState({ message = EMPTY_TEXT }: { message?: string }) {
  return <div className="xd-empty" role="status"><strong>{message}</strong><span>Adjust or reset the filters to see data.</span></div>;
}

/* ------------------------------------------------------------------ KPI strip */

function KpiStrip({ cards, targets, onTarget }: {
  cards: KpiCard[]; targets: Record<string, number | null>; onTarget: (key: string, v: number | null) => void;
}) {
  return (
    <div className="xd-kpis" role="list" aria-label="Key performance indicators">
      {cards.map((c, i) => (
        <article key={c.key} role="listitem" className={`xd-kpi tone-${c.status.tone}${i === 0 ? " xd-kpi-lead" : ""}`} title={c.definition}>
          <h4 className="xd-kpi-label">{c.label}</h4>
          <div className="xd-kpi-value" aria-label={`${c.label}: ${c.exact}`} title={c.exact}>{c.display}</div>
          <div className={`xd-badge tone-${c.status.tone}`}>
            <StatusIcon icon={c.status.icon} />
            <span>{c.variancePct !== null ? `${fmtPct(c.variancePct, 1, true)} · ` : ""}{c.status.label}</span>
          </div>
          <div className="xd-kpi-base">
            {c.baselineDisplay !== null ? <><span>Baseline {c.baselineDisplay}</span><small>{c.baselineLabel}</small></> : <small>{c.baselineLabel}</small>}
          </div>
          {c.note && <div className="xd-kpi-note">{c.note}</div>}
          {c.targetable && (
            <label className="xd-target">
              <span>Target</span>
              <input
                inputMode="decimal" placeholder="optional" aria-label={`Target for ${c.label}`}
                defaultValue={targets[c.key] ?? ""}
                onBlur={(e) => {
                  const raw = e.currentTarget.value.replace(/,/g, "").trim();
                  const n = raw === "" ? null : Number(raw);
                  onTarget(c.key, n !== null && Number.isFinite(n) ? n : null);
                }}
              />
            </label>
          )}
        </article>
      ))}
    </div>
  );
}

/* ------------------------------------------------------------------ charts */

function TrendChart({ model, filters, points, money, currencySymbol, onPick }: {
  model: DashboardModel; filters: Filters; points: PeriodPoint[]; money: string | null; currencySymbol: string | null; onPick: (idx: number) => void;
}) {
  const data = points.map((p) => ({ ...p, v: p.value ?? 0 }));
  const total = points.reduce((s, p) => s + (p.value ?? 0), 0);
  const ariaLabel = trendTitle(model, points, money, currencySymbol);
  return (
    <div className="xd-chart" role="img" aria-label={ariaLabel}>
      <ResponsiveContainer width="100%" height={280}>
        <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
          <defs>
            <pattern id="xd-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <rect width="6" height="6" fill="#0072B2" opacity="0.25" /><rect width="3" height="6" fill="#0072B2" />
            </pattern>
          </defs>
          <CartesianGrid vertical={false} stroke="var(--xd-grid)" />
          <XAxis dataKey="label" tick={{ fontSize: 11, fill: "var(--xd-muted)" }} interval="preserveStartEnd" minTickGap={18} />
          <YAxis tick={{ fontSize: 11, fill: "var(--xd-muted)" }} tickFormatter={(v: number) => fmtCompact(v, money, currencySymbol)} width={64} />
          <Tooltip
            cursor={{ fill: "var(--xd-hover)" }}
            content={({ active, payload }) => {
              const p = payload?.[0]?.payload as (PeriodPoint & { v: number }) | undefined;
              if (!active || !p) return null;
              return (
                <div className="xd-tooltip">
                  <strong>{p.label}{p.partial ? " (partial period)" : ""}</strong>
                  <div>{model.meta.metric}: {p.value === null ? "—" : fmtExact(p.value, money, currencySymbol)}</div>
                  {model.meta.agg !== "mean" && total > 0 && p.value !== null && <div>{fmtPct((p.value / total) * 100)} of the period total shown</div>}
                  {p.changePct !== null && <div>{fmtPct(p.changePct, 1, true)} vs prior period</div>}
                  <div>{fmtInt(p.n)} {(model.meta.rows_label ?? "rows").toLowerCase()}</div>
                  <small>Click to filter to this period</small>
                </div>
              );
            }}
          />
          <Bar dataKey="v" radius={[3, 3, 0, 0]} cursor="pointer" onClick={(_: unknown, index: number) => onPick(data[index]?.idx ?? index)} isAnimationActive={false}>
            {data.map((p) => (
              <Cell key={p.idx} fill={p.partial ? "url(#xd-hatch)" : p.inRange ? "#0072B2" : "var(--xd-dim-bar)"} stroke={p.inRange && filters.from === filters.to ? "#D55E00" : "none"} strokeWidth={2} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <p className="xd-legend"><span className="xd-swatch solid" /> In selected range <span className="xd-swatch dim" /> Outside range <span className="xd-swatch hatch" /> Partial period (excluded from growth)</p>
    </div>
  );
}

function BreakdownBars({ model, rows, money, currencySymbol, colorIdx, onToggle }: {
  model: DashboardModel; rows: BreakdownRow[]; money: string | null; currencySymbol: string | null; colorIdx: number; onToggle: (idx: number) => void;
}) {
  const max = Math.max(...rows.map((r) => Math.abs(r.value)), 0);
  const anySelected = rows.some((r) => r.selected);
  const color = PALETTE[colorIdx % PALETTE.length];
  return (
    <ul className="xd-bars">
      {rows.map((r) => {
        const width = max > 0 ? Math.max(1, (Math.abs(r.value) / max) * 100) : 0;
        return (
          <li key={r.idx}>
            <button
              type="button" className={`xd-bar-row${r.selected ? " is-selected" : ""}${anySelected && !r.selected ? " is-dim" : ""}`}
              aria-pressed={r.selected} onClick={() => onToggle(r.idx)}
              aria-label={`${r.label}: ${fmtExact(r.value, money, currencySymbol)}${r.share !== null ? `, ${fmtPct(r.share, 2)} share` : ""}. ${r.selected ? "Selected; activate to remove filter." : "Activate to filter."}`}
            >
              <span className="xd-bar-label">{r.selected ? "✓ " : ""}{r.label === OTHER_LABEL ? "Other (grouped)" : r.label}</span>
              <span className="xd-bar-track"><span className="xd-bar-fill" style={{ width: `${width}%`, background: r.label === OTHER_LABEL ? "#999999" : color }} /></span>
              <span className="xd-bar-value">{fmtCompact(r.value, money, currencySymbol)}{r.share !== null && <em>{fmtPct(r.share, 2)}</em>}</span>
              <span className="xd-tip" role="tooltip">
                <strong>{r.label}</strong>
                <span>{model.meta.metric}: {fmtExact(r.value, money, currencySymbol)}</span>
                {r.share !== null && <span>{fmtPct(r.share, 2)} share of shown total</span>}
                <span>{fmtInt(r.n)} {(model.meta.rows_label ?? "rows").toLowerCase()}</span>
              </span>
            </button>
          </li>
        );
      })}
    </ul>
  );
}

/* ------------------------------------------------------------------ drill-down table */

function cellText(c: RecordCell): string {
  if (c === null || c === undefined || c === "") return "";
  if (typeof c === "number") return Number.isInteger(c) ? String(c) : String(Math.round(c * 100) / 100);
  if (typeof c === "boolean") return c ? "true" : "false";
  return /^\d{4}-\d{2}-\d{2}T00:00:00(?:\.0+)?Z$/.test(c) ? c.slice(0, 10) : c;
}

function DrillTable({ model, rows, sort, onSort, page, pageSize, onPage, onPageSize, notes, onExport, exportLabel, totalRows = null, serverPaginated = false }: {
  model: DashboardModel; rows: RecordCell[][]; sort: SortState; onSort: (col: number) => void; page: number; pageSize: number;
  onPage: (p: number) => void; onPageSize: (n: number) => void; notes: string[]; onExport: () => void; exportLabel: string;
  totalRows?: number | null; serverPaginated?: boolean;
}) {
  const cols = model.records.columns;
  const sorted = useMemo(() => {
    if (serverPaginated || !sort) return rows;
    const { col, dir } = sort;
    const mult = dir === "asc" ? 1 : -1;
    return [...rows].sort((a, b) => {
      const x = a[col], y = b[col];
      if (x === null || x === undefined || x === "") return 1;
      if (y === null || y === undefined || y === "") return -1;
      if (typeof x === "number" && typeof y === "number") return (x - y) * mult;
      return String(x).localeCompare(String(y), "en", { numeric: true }) * mult;
    });
  }, [rows, sort, serverPaginated]);
  const totalCount = serverPaginated && typeof totalRows === "number" ? totalRows : sorted.length;
  const pages = Math.max(1, Math.ceil(totalCount / pageSize));
  const safePage = Math.min(page, pages - 1);
  const slice = serverPaginated ? rows : sorted.slice(safePage * pageSize, safePage * pageSize + pageSize);
  if (model.records.unavailable_reason) return <EmptyState message={model.records.unavailable_reason} />;
  if (!totalCount && !rows.length) return <EmptyState />;
  return (
    <>
      {notes.map((n) => <p key={n} className="xd-note" role="note">{n}</p>)}
      <div className="xd-table-wrap" tabIndex={0} role="region" aria-label="Filtered records, scrollable">
        <table className="xd-table">
          <thead>
            <tr>
              {cols.map((c, i) => (
                <th key={c} scope="col" aria-sort={sort?.col === i ? (sort.dir === "asc" ? "ascending" : "descending") : "none"}>
                  <button type="button" onClick={() => onSort(i)}>{c.replace(/_/g, " ")}<span aria-hidden="true">{sort?.col === i ? (sort.dir === "asc" ? " ▲" : " ▼") : ""}</span></button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {slice.map((r, ri) => (
              <tr key={`${safePage}-${ri}`}>
                {r.map((c, ci) => { const t = cellText(c); return <td key={ci} title={t.length > 40 ? t : undefined} className={typeof c === "number" ? "num" : undefined}>{t.length > 60 ? `${t.slice(0, 57)}…` : t}</td>; })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="xd-pager">
        <span>Rows {fmtInt(totalCount ? safePage * pageSize + 1 : 0)}–{fmtInt(Math.min(totalCount, (safePage + 1) * pageSize))} of {fmtInt(totalCount)}</span>
        <label>Rows per page{" "}
          <select value={pageSize} onChange={(e) => onPageSize(Number(e.target.value))}>{PAGE_SIZES.map((s) => <option key={s} value={s}>{s}</option>)}</select>
        </label>
        <div className="xd-pager-btns">
          <button type="button" onClick={() => onPage(0)} disabled={safePage === 0} aria-label="First page">«</button>
          <button type="button" onClick={() => onPage(safePage - 1)} disabled={safePage === 0}>Previous</button>
          <span aria-live="polite">Page {safePage + 1} of {pages}</span>
          <button type="button" onClick={() => onPage(safePage + 1)} disabled={safePage >= pages - 1}>Next</button>
          <button type="button" onClick={() => onPage(pages - 1)} disabled={safePage >= pages - 1} aria-label="Last page">»</button>
        </div>
        <button type="button" className="xd-primary" onClick={onExport}>{exportLabel}</button>
      </div>
    </>
  );
}

/* ------------------------------------------------------------------ main component */

export default function ExecutiveDashboard({ runId = null, model: injected = null }: Props) {
  const [model, setModel] = useState<DashboardModel | null>(injected);
  const [loading, setLoading] = useState<boolean>(!injected && !!runId);
  const [error, setError] = useState<string | null>(null);
  const [filters, setFilters] = useState<Filters | null>(injected ? defaultFilters(injected) : null);
  const [targets, setTargets] = useState<Record<string, number | null>>({});
  const [currency, setCurrency] = useState<string>("auto");
  const [sort, setSort] = useState<SortState>(null);
  const [page, setPage] = useState(0);
  const [pageSize, setPageSize] = useState<number>(25);
  const [reload, setReload] = useState(0);
  const [liveDrilldown, setLiveDrilldown] = useState<{ rows: RecordCell[][]; total: number; loading: boolean } | null>(null);

  useEffect(() => {
    if (injected) { setModel(injected); setFilters(defaultFilters(injected)); setLoading(false); return; }
    if (!runId) { setModel(null); setFilters(null); setLoading(false); return; }
    let cancelled = false;
    setLoading(true); setError(null);
    loadDashboardModel(runId)
      .then((m) => {
        if (!cancelled) { setModel(m); setFilters(m.available ? defaultFilters(m) : null); }
      })
      .catch((e: unknown) => { if (!cancelled) setError(e instanceof Error ? e.message : "The dashboard could not be loaded."); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [runId, injected, reload]);

  useEffect(() => {
    if (!model?.run_id) return;
    try { const raw = window.localStorage.getItem(`datapilot.targets.${model.run_id}`); setTargets(raw ? (JSON.parse(raw) as Record<string, number | null>) : {}); } catch { setTargets({}); }
  }, [model?.run_id]);

  const setTarget = useCallback((key: string, v: number | null) => {
    setTargets((prev) => {
      const next = { ...prev, [key]: v };
      try { if (model?.run_id) window.localStorage.setItem(`datapilot.targets.${model.run_id}`, JSON.stringify(next)); } catch { /* storage unavailable */ }
      return next;
    });
  }, [model?.run_id]);

  const update = useCallback((next: Filters) => { setFilters(next); setPage(0); }, []);
  const resetAll = useCallback(() => { if (model) { setFilters(defaultFilters(model)); setSort(null); setPage(0); } }, [model]);

  const money = model ? currencyCode(model.currency, currency) : null;
  const currencySymbol = money ? model?.currency?.symbol ?? null : null;
  const derived = useMemo(() => {
    if (!model || !filters || !model.available) return null;
    const records = filterRecords(model, filters);
    return {
      cards: buildKpis(model, filters, targets, money, currencySymbol),
      bluf: bottomLine(model, filters, money, currencySymbol),
      points: periodSeries(model, filters),
      bars: model.cube.dims.map((_, i) => breakdown(model, filters, i)),
      records,
    };
  }, [model, filters, targets, money, currencySymbol]);

  const active = model && filters ? activeFilterCount(model, filters) : 0;
  const dateFiltered = model && filters ? isDateFiltered(model, filters) : false;

  const drilldownParams = useMemo(() => {
    if (!model || !filters || !model.available) return null;
    const params = new URLSearchParams();
    if (dateFiltered) {
      const lo = model.period_bounds[filters.from]?.[0];
      const hi = model.period_bounds[filters.to]?.[1];
      if (lo) params.set("date_from", lo);
      if (hi) params.set("date_to", hi);
    }
    const filterMap: Record<string, string[]> = {};
    model.cube.dims.forEach((d, i) => {
      const sel = filters.dims[i];
      if (sel && sel.length) filterMap[d.key] = sel.map((idx) => d.values[idx]).filter((v): v is string => v !== undefined);
    });
    if (Object.keys(filterMap).length) params.set("filters", JSON.stringify(filterMap));
    if (sort) {
      const colName = model.records.columns[sort.col];
      if (colName) {
        params.set("sort_col", colName);
        params.set("sort_dir", sort.dir);
      }
    }
    params.set("page", String(page + 1));
    params.set("page_size", String(pageSize));
    return params;
  }, [model, filters, dateFiltered, sort, page, pageSize]);

  useEffect(() => {
    const activeRunId = runId || (model?.records.truncated ? model.run_id : null);
    const shouldQueryLive = Boolean(
      activeRunId && model?.available && drilldownParams
      && (active > 0 || sort !== null || page > 0 || model.records.truncated)
    );
    if (!shouldQueryLive || !activeRunId || !drilldownParams) {
      setLiveDrilldown(null);
      return;
    }
    const controller = new AbortController();
    setLiveDrilldown((prev) => prev ? { ...prev, loading: true } : { rows: [], total: 0, loading: true });
    api<{ total_rows?: number; rows?: RecordCell[][] }>(
      `/api/runs/${encodeURIComponent(activeRunId)}/drilldown?${drilldownParams.toString()}`,
      { signal: controller.signal },
    )
      .then((res) => {
        if (controller.signal.aborted || !res || !Array.isArray(res.rows)) {
          setLiveDrilldown(null);
          return;
        }
        setLiveDrilldown({
          rows: res.rows,
          total: typeof res.total_rows === "number" ? res.total_rows : res.rows.length,
          loading: false,
        });
      })
      .catch(() => {
        if (!controller.signal.aborted) setLiveDrilldown(null);
      });
    return () => { controller.abort(); };
  }, [runId, model, drilldownParams, active, sort, page]);

  if (loading) return <div className="xd-root"><div className="xd-skeleton" role="status" aria-busy="true">Loading dashboard…</div></div>;
  if (error) return <div className="xd-root"><div className="xd-empty" role="alert"><strong>Dashboard unavailable</strong><span>{error}</span><button type="button" className="xd-primary" onClick={() => setReload((n) => n + 1)}>Retry</button></div></div>;
  if (!model) return <div className="xd-root"><EmptyState message="Select or run an analysis to see the executive dashboard." /></div>;
  if (!model.available || !filters || !derived) return <div className="xd-root"><EmptyState message={model.reason ?? "This run has no interactive dashboard data."} /></div>;

  const { cube, meta, governance: gov } = model;
  const usingServerDrill = liveDrilldown !== null && !liveDrilldown.loading;
  const drillRows = usingServerDrill ? liveDrilldown.rows : derived.records.rows;
  const total = usingServerDrill ? liveDrilldown.total : derived.records.rows.length;
  const heldAll = model.records.held;
  const sampleNote = !usingServerDrill && (model.records.truncated || (gov.row_count_clean ?? 0) > heldAll);
  const notes: string[] = [];
  if (!usingServerDrill && derived.records.unfilterableDims.length) notes.push(`The table is not filtered by ${derived.records.unfilterableDims.join(", ")} (column not present in the drill-down data); KPIs and charts are.`);
  if (!usingServerDrill && derived.records.dateUnfilterable) notes.push("The table cannot be filtered by date for this run; KPIs and charts are.");
  if (sampleNote) notes.push(`Drill-down shows ${fmtInt(heldAll)} of ${fmtInt(gov.row_count_clean)} cleaned rows (evenly spaced sample). KPIs and charts use all cleaned rows.`);

  const exportCsv = () => {
    const activeRunId = runId || (model.records.truncated ? model.run_id : null);
    if (activeRunId && (usingServerDrill || model.records.truncated) && drilldownParams) {
      const exportParams = new URLSearchParams(drilldownParams);
      exportParams.set("format", "csv");
      window.open(apiUrl(`/api/runs/${encodeURIComponent(activeRunId)}/drilldown?${exportParams.toString()}`), "_blank", "noopener");
      return;
    }
    const csv = toCsv(model.records.columns, derived.records.rows);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = `datapilot_${model.run_id}_filtered_${new Date().toISOString().replace(/[:.]/g, "-")}.csv`;
    document.body.appendChild(a); a.click(); a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const trend = derived.points;
  const visibleTrend = dateFiltered ? trend.filter((p) => p.inRange) : trend;
  const topPeriods = (n: number) => { const hi = cube.periods.length - 1; update({ ...filters, from: Math.max(0, hi - n + 1), to: hi }); };
  const rec = gov.reconciliation;
  const recStatus = (rec?.reconciliation_status ?? "NOT_VERIFIED").toUpperCase();
  const chipTone = recStatus === "PASS" ? "good" : recStatus === "FAIL" ? "bad" : "warn";

  return (
    <div className="xd-root" data-testid="executive-dashboard">
      <header className="xd-header">
        <p className="xd-eyebrow">Executive dashboard · {meta.title ?? model.run_id}</p>
        <h2 className="xd-bluf" aria-live="polite">{derived.bluf}</h2>
        <p className="xd-meta">
          <span>n = {fmtInt(derived.cards.find((c) => c.key === "volume")?.value ?? 0)} of {fmtInt(eligibleBaselineRows(model))} {(meta.rows_label ?? "rows").toLowerCase()}</span>
          <span>Refreshed {gov.generated_at ? gov.generated_at.replace("T", " ").replace("Z", " UTC") : "time unknown"}</span>
          <span>Source: {gov.data_source ?? "not recorded"}</span>
          <span className={`xd-chip tone-${chipTone}`}>Reconciliation: {recStatus.replace(/_/g, " ")}</span>
        </p>
      </header>

      <div className="xd-filterbar" role="search" aria-label="Global filters">
        {cube.has_time ? (
          <>
            <div className="xd-field"><span className="xd-field-label">From</span>
              <select value={filters.from} aria-label="Date range start" onChange={(e) => { const v = Number(e.target.value); update({ ...filters, from: v, to: Math.max(v, filters.to) }); }}>
                {cube.periods.map((p, i) => <option key={p} value={i}>{p}</option>)}
              </select></div>
            <div className="xd-field"><span className="xd-field-label">To</span>
              <select value={filters.to} aria-label="Date range end" onChange={(e) => { const v = Number(e.target.value); update({ ...filters, to: v, from: Math.min(v, filters.from) }); }}>
                {cube.periods.map((p, i) => <option key={p} value={i}>{p}</option>)}
              </select></div>
            <div className="xd-presets" aria-label="Date presets">
              <button type="button" onClick={() => update({ ...filters, from: 0, to: cube.periods.length - 1 })}>All</button>
              {[12, 6, 3].filter((n) => n < cube.periods.length).map((n) => <button key={n} type="button" onClick={() => topPeriods(n)}>Last {n}</button>)}
            </div>
          </>
        ) : <span className="xd-chip tone-warn">No usable date column — date filter unavailable</span>}
        {cube.dims.map((d, i) => (
          <MultiSelect key={d.key} label={d.label} values={d.values} selected={filters.dims[i] ?? []} onChange={(vals) => update(setDimValues(filters, i, vals))} />
        ))}
        <button type="button" className="xd-reset" onClick={resetAll} disabled={active === 0 && !sort}>Reset all filters{active > 0 ? ` (${active})` : ""}</button>
      </div>
      {active > 0 && (
        <div className="xd-chips" role="group" aria-label="Active filters">
          {dateFiltered && <button type="button" className="xd-chip" onClick={() => update({ ...filters, from: 0, to: cube.periods.length - 1 })}>{cube.periods[filters.from]} – {cube.periods[filters.to]} ×</button>}
          {cube.dims.flatMap((d, i) => (filters.dims[i] ?? []).map((v) => (
            <button key={`${d.key}-${v}`} type="button" className="xd-chip" onClick={() => update(toggleDimValue(filters, i, v))}>{d.label}: {d.values[v]} ×</button>
          )))}
        </div>
      )}

      <KpiStrip cards={derived.cards} targets={targets} onTarget={setTarget} />

      <div className="xd-grid">
        {cube.has_time && (
          <Panel id="xd-trend" title={trendTitle(model, visibleTrend, money, currencySymbol)} subtitle={`${meta.metric} by ${cube.grain.toLowerCase()}. Dimension filters apply; click a bar to filter to that period.`}>
            {visibleTrend.some((p) => p.value !== null) ? (
              <TrendChart model={model} filters={filters} points={visibleTrend} money={money} currencySymbol={currencySymbol}
                onPick={(idx) => update(filters.from === idx && filters.to === idx ? { ...filters, from: 0, to: cube.periods.length - 1 } : { ...filters, from: idx, to: idx })} />
            ) : <EmptyState />}
          </Panel>
        )}
        {cube.dims.map((d, i) => (
          <Panel key={d.key} id={`xd-dim-${i}`} title={breakdownTitle(model, i, derived.bars[i], money, currencySymbol)} subtitle={`${meta.metric} by ${d.label}. Click a bar to filter every KPI, chart and the table.`}>
            {derived.bars[i].length ? <BreakdownBars model={model} rows={derived.bars[i]} money={money} currencySymbol={currencySymbol} colorIdx={i + 1} onToggle={(v) => update(toggleDimValue(filters, i, v))} /> : <EmptyState />}
          </Panel>
        ))}
      </div>

      <Panel id="xd-drill" title={`Drill-down: n = ${fmtInt(total)} of ${fmtInt(gov.row_count_clean)} cleaned rows`} subtitle={usingServerDrill ? "Live DuckDB query over the full cleaned dataset matching your active filters." : "Granular rows behind the filtered numbers. This is a bounded drill-down sample when n is lower than the full cleaned row count; KPIs and charts use the full dataset. Cells are rendered as plain text."}>
        <DrillTable
          model={model} rows={drillRows} sort={sort} page={page} pageSize={pageSize} notes={notes}
          totalRows={total} serverPaginated={usingServerDrill}
          onSort={(col) => { setSort((s) => (s?.col === col ? (s.dir === "asc" ? { col, dir: "desc" } : null) : { col, dir: "asc" })); setPage(0); }}
          onPage={setPage} onPageSize={(n) => { setPageSize(n); setPage(0); }} onExport={exportCsv}
          exportLabel={`Download filtered CSV (n = ${fmtInt(total)} of ${fmtInt(gov.row_count_clean)} cleaned rows${sampleNote ? ", bounded sample" : ""})`}
        />
      </Panel>

      <footer className="xd-footer" aria-label="Governance context">
        <h3>Governance context</h3>
        <dl>
          <div><dt>Last refresh (UTC)</dt><dd>{gov.generated_at ?? "not recorded"}</dd></div>
          <div><dt>Source</dt><dd>{gov.data_source ?? "not recorded"}</dd></div>
          <div><dt>Sample size</dt><dd>n = {fmtInt(derived.cards.find((c) => c.key === "volume")?.value ?? 0)} selected of {fmtInt(gov.row_count_clean)} cleaned rows ({fmtInt(gov.row_count_raw)} raw rows ingested)</dd></div>
          <div><dt>Units</dt>
            <dd>{money ? `Amounts shown in ${money}.` : "Currency is not specified in the source file; amounts are unlabelled source units."}{" "}
              <label className="xd-inline">Label as{" "}
                <select value={currency} onChange={(e) => setCurrency(e.target.value)} aria-label="Currency label">
                  {CURRENCIES.map((c) => <option key={c} value={c}>{c === "auto" ? `auto${model.currency?.code ? ` (${model.currency.code})` : ""}` : c}</option>)}
                </select></label></dd></div>
          {rec && (
            <div><dt>Row reconciliation</dt>
              <dd>{recStatus.replace(/_/g, " ")}: raw {rec.raw_rows ?? "?"} − duplicates {rec.duplicate_rows ?? "?"} − blank/sparse {rec.blank_or_sparse_rows ?? "?"} − quarantined {rec.quarantined_rows ?? "?"} = eligible {rec.eligible_rows ?? "?"}.
                {rec.status_reason ? ` ${rec.status_reason}` : ""}</dd></div>
          )}
        </dl>
        <details open>
          <summary>KPI definitions</summary>
          <ul>
            {derived.cards.map((c) => <li key={c.key}><strong>{c.label}:</strong> {c.definition}</li>)}
            {model.kpi_definitions.filter((d) => !derived.cards.some((c) => c.key === d.key)).map((d) => <li key={d.key}><strong>{d.label}:</strong> {d.definition}</li>)}
          </ul>
        </details>
        <details>
          <summary>Governance Rules &amp; Caveats ({gov.caveats.length}) — Click to expand</summary>
          <ul>{gov.caveats.length ? gov.caveats.map((c, i) => <li key={i}>{c}</li>) : <li>None recorded.</li>}</ul>
        </details>
      </footer>
    </div>
  );
}
