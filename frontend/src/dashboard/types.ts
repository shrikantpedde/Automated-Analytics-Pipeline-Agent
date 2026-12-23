export type Agg = "sum" | "mean" | "count";

export interface CubeDim {
  key: string;
  label: string;
  /** Top-N values by metric, optionally followed by an "Other" bucket. */
  values: string[];
}

/**
 * Pre-aggregated cube produced by the pipeline (agent/analyst_package/dashboard_html.py::build_cube).
 * Dated row  = [periodIndex, dim0Index, dim1Index, ..., val, n, nn]
 * Undated row = [dim0Index, dim1Index, ..., val, n, nn]
 * val = SUM(metric), n = row count, nn = non-null metric count.
 */
export interface Cube {
  periods: string[];
  period_labels: string[];
  partial: boolean[];
  dims: CubeDim[];
  rows: number[][];
  undated_rows: number[][];
  missing_date_rows: number;
  all_time_value: number | null;
  all_time_rows: number;
  order_unique: boolean;
  grain: string;
  has_time: boolean;
}

export interface ModelMeta {
  title?: string;
  metric: string;
  agg: Agg;
  all_time_value?: number | null;
  all_time_rows?: number;
  analysis_rows?: number;
  sampled?: boolean;
  rows_label?: string;
  row_unit?: string;
  source_rows?: number;
  distinct_orders?: number | null;
  order_label?: string;
}

export type Cell = string | number | boolean | null;

export interface RecordsBlock {
  columns: string[];
  rows: Cell[][];
  held: number;
  truncated: boolean;
  total_clean_rows?: number | null;
  unavailable_reason?: string | null;
}

export interface KpiDefinition {
  key: string;
  label: string;
  definition: string;
}

export interface Reconciliation {
  run_id?: string;
  raw_rows?: string;
  duplicate_rows?: string;
  blank_or_sparse_rows?: string;
  quarantined_rows?: string;
  eligible_rows?: string;
  reconciliation_status?: string;
  status_reason?: string;
  returns_netted?: string;
  metric_eligible_total?: string;
  metric_after_dedup?: string;
  [extra: string]: string | undefined;
}

export interface Governance {
  generated_at: string | null;
  dataset_version: string | null;
  data_source: string | null;
  row_count_raw: number | null;
  row_count_clean: number | null;
  caveats: string[];
  reconciliation: Reconciliation | null;
}

export interface CurrencyInfo {
  code?: string;
  locale?: string;
  source?: string;
  symbol?: string;
  confidence?: "high" | "low";
}

export interface MetricsRegistry {
  version: number;
  canonical_revenue: {
    label: string;
    value: number | null;
    source_column?: string | null;
    aggregation?: Agg;
    currency_code?: string | null;
    currency_symbol?: string | null;
  };
  geo_shares: {
    dimension: string | null;
    denominator: number | null;
    grouped_total?: number | null;
    reconciles?: boolean | null;
    values: Array<{ label: string; value: number | null; share_pct: number | null }>;
  };
  canonical_orders?: {
    label?: string;
    value: number | null;
  };
  periods: {
    grain: string;
    values: Array<{ period: string; value: number | null; status: "complete" | "partial"; label: string }>;
    latest_period?: { period: string; value: number | null; status: "complete" | "partial"; label: string } | null;
    latest_period_label?: string | null;
  };
  revenue_bridge: {
    steps: Array<{ key: string; label: string; amount: number | null; running_total: number | null; kind?: string; note?: string }>;
    foots: boolean;
    difference: number | null;
  };
}

export interface DashboardModel {
  available: boolean;
  run_id: string;
  reason?: string | null;
  meta: ModelMeta;
  cube: Cube;
  period_bounds: (string[] | null)[];
  dim_keys: Record<string, string | null>;
  date_key: string | null;
  currency: CurrencyInfo | null;
  currency_code: string;
  currency_symbol: string;
  kpi_definitions: KpiDefinition[];
  records: RecordsBlock;
  governance: Governance;
  metrics_registry: MetricsRegistry | null;
}

export interface Filters {
  /** Inclusive period index range. Ignored when the cube has no time axis. */
  from: number;
  to: number;
  /** dimension index -> selected value indices (empty/absent = all values). */
  dims: Record<number, number[]>;
}

export type Tone = "good" | "warn" | "bad" | "neutral";

export interface StatusBadge {
  tone: Tone;
  label: string;
  icon: "up" | "down" | "flat" | "alert" | "none";
}

export interface KpiCard {
  key: string;
  label: string;
  value: number | null;
  display: string;
  exact: string;
  baselineLabel: string;
  baselineDisplay: string | null;
  variancePct: number | null;
  status: StatusBadge;
  note: string;
  definition: string;
  targetable: boolean;
}

export interface BreakdownRow {
  idx: number;
  label: string;
  value: number;
  n: number;
  share: number | null;
  selected: boolean;
}

export interface PeriodPoint {
  idx: number;
  label: string;
  value: number | null;
  n: number;
  partial: boolean;
  inRange: boolean;
  changePct: number | null;
}

type JsonRecord = Record<string, unknown>;

function asRecord(value: unknown): JsonRecord | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? value as JsonRecord
    : null;
}

function stringValue(value: unknown, fallback?: string): string {
  if (typeof value === "string") return value;
  if (fallback !== undefined) return fallback;
  throw new Error("Dashboard model contains an invalid string field.");
}

function finiteNumber(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function normalizeTextArray(value: unknown, field: string): string[] {
  if (value === undefined) return [];
  if (!Array.isArray(value) || value.some((item) => typeof item !== "string")) {
    throw new Error(`Dashboard model contains an invalid ${field} array.`);
  }
  return value;
}

function normalizeCubeRows(value: unknown, width: number, field: string): number[][] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) throw new Error(`Dashboard model contains invalid ${field}.`);
  return value.map((row) => {
    if (!Array.isArray(row) || row.length !== width
      || row.some((cell) => typeof cell !== "number" || !Number.isFinite(cell))) {
      throw new Error(`Dashboard model contains an invalid ${field} row.`);
    }
    return row;
  });
}

function normalizeCellRows(value: unknown, width: number): Cell[][] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) throw new Error("Dashboard model contains invalid drill-down rows.");
  return value.map((row) => {
    if (!Array.isArray(row) || row.length !== width || row.some((cell) =>
      cell !== null && typeof cell !== "string" && typeof cell !== "boolean"
      && !(typeof cell === "number" && Number.isFinite(cell)))) {
      throw new Error("Dashboard model contains an invalid drill-down row.");
    }
    return row as Cell[];
  });
}

function normalizeMetricsRegistry(value: unknown): MetricsRegistry | null {
  if (value === undefined || value === null) return null;
  const registry = asRecord(value);
  const canonical = asRecord(registry?.canonical_revenue);
  const canonicalOrders = asRecord(registry?.canonical_orders);
  const country = asRecord(registry?.geo_shares ?? registry?.country_shares);
  const periods = asRecord(registry?.periods);
  const bridge = asRecord(registry?.revenue_bridge);
  const numberOrNull = (item: unknown) => item === null || finiteNumber(item) !== null;
  if (!registry || typeof registry.version !== "number" || !canonical || !country || !periods || !bridge
    || typeof canonical.label !== "string" || !numberOrNull(canonical.value)
    || !numberOrNull(country.denominator) || !Array.isArray(country.values)
    || typeof periods.grain !== "string" || !Array.isArray(periods.values)
    || !Array.isArray(bridge.steps) || typeof bridge.foots !== "boolean" || !numberOrNull(bridge.difference)) {
    throw new Error("Dashboard model contains an invalid metrics registry.");
  }
  const countryValues = country.values.map((item) => {
    const row = asRecord(item);
    if (!row || typeof row.label !== "string" || !numberOrNull(row.value) || !numberOrNull(row.share_pct)) {
      throw new Error("Dashboard model contains an invalid canonical country share.");
    }
    return { label: row.label, value: row.value as number | null, share_pct: row.share_pct as number | null };
  });
  const periodValues = periods.values.map((item) => {
    const row = asRecord(item);
    const status: "complete" | "partial" | null = row?.status === "complete"
      ? "complete"
      : row?.status === "partial" || row?.status === "incomplete"
        || row?.status === "sparse" || row?.status === "no_observations"
        ? "partial"
        : null;
    if (!row || typeof row.period !== "string" || !row.period.trim() || typeof row.label !== "string"
      || status === null || !numberOrNull(row.value)) {
      throw new Error("Dashboard model contains an invalid canonical period.");
    }
    return {
      period: row.period,
      value: row.value as number | null,
      status,
      label: row.label,
    };
  });
  const steps = bridge.steps.map((item) => {
    const row = asRecord(item);
    if (!row || typeof row.key !== "string" || typeof row.label !== "string"
      || !numberOrNull(row.amount) || !numberOrNull(row.running_total)) {
      throw new Error("Dashboard model contains an invalid revenue bridge step.");
    }
    return {
      key: row.key, label: row.label, amount: row.amount as number | null,
      running_total: row.running_total as number | null,
      ...(typeof row.kind === "string" ? { kind: row.kind } : {}),
      ...(typeof row.note === "string" ? { note: row.note } : {}),
    };
  });
  const latest = periodValues.length ? periodValues[periodValues.length - 1] : null;
  return {
    version: registry.version,
    canonical_revenue: {
      label: canonical.label,
      value: canonical.value as number | null,
      ...(typeof canonical.source_column === "string" || canonical.source_column === null ? { source_column: canonical.source_column as string | null } : {}),
      ...(canonical.aggregation === "sum" || canonical.aggregation === "mean" || canonical.aggregation === "count" ? { aggregation: canonical.aggregation } : {}),
      ...(typeof canonical.currency_code === "string" || canonical.currency_code === null ? { currency_code: canonical.currency_code as string | null } : {}),
      ...(typeof canonical.currency_symbol === "string" || canonical.currency_symbol === null ? { currency_symbol: canonical.currency_symbol as string | null } : {}),
    },
    geo_shares: {
      dimension: typeof country.dimension === "string" ? country.dimension : null,
      denominator: country.denominator as number | null,
      ...(numberOrNull(country.grouped_total) ? { grouped_total: country.grouped_total as number | null } : {}),
      ...(typeof country.reconciles === "boolean" || country.reconciles === null ? { reconciles: country.reconciles as boolean | null } : {}),
      values: countryValues,
    },
    periods: {
      grain: periods.grain,
      values: periodValues,
      latest_period: latest,
      latest_period_label: typeof periods.latest_period_label === "string" ? periods.latest_period_label : latest?.label ?? null,
    },
    ...(canonicalOrders && typeof canonicalOrders.label === "string" && numberOrNull(canonicalOrders.value) ? {
      canonical_orders: { label: canonicalOrders.label, value: canonicalOrders.value as number | null },
    } : {}),
    revenue_bridge: { steps, foots: bridge.foots, difference: bridge.difference as number | null },
  };
}

/**
 * Validate and normalize current and earlier API response shapes before rendering.
 * The old unavailable-only response is upgraded to the current empty-model shape.
 */
export function normalizeDashboardModel(value: unknown): DashboardModel {
  const source = asRecord(value);
  if (!source) throw new Error("The executive dashboard response is not an object.");
  const cubeSource = asRecord(source.cube) ?? {};
  const metaSource = asRecord(source.meta) ?? {};
  const available = source.available === true;
  const runId = stringValue(source.run_id, stringValue(source.runId, "unknown"));
  const aggValue = metaSource.agg;
  const agg: Agg = aggValue === "sum" || aggValue === "mean" || aggValue === "count"
    ? aggValue
    : available ? (() => { throw new Error("Dashboard model contains an invalid aggregation."); })() : "count";

  const periods = normalizeTextArray(cubeSource.periods, "periods");
  const periodLabelsSource = normalizeTextArray(cubeSource.period_labels, "period labels");
  const periodLabels = periodLabelsSource.length === 0 && periods.length > 0 ? periods : periodLabelsSource;
  if (periodLabels.length !== periods.length) throw new Error("Dashboard model contains invalid period labels.");
  const dimsSource = cubeSource.dims;
  if (dimsSource !== undefined && !Array.isArray(dimsSource)) {
    throw new Error("Dashboard model contains invalid dimensions.");
  }
  const dims: CubeDim[] = (dimsSource as unknown[] | undefined ?? []).map((item) => {
    const dim = asRecord(item);
    if (!dim || !Array.isArray(dim.values) || dim.values.some((entry) => typeof entry !== "string")) {
      throw new Error("Dashboard model contains an invalid dimension.");
    }
    return {
      key: stringValue(dim.key),
      label: stringValue(dim.label),
      values: dim.values,
    };
  });
  const datedWidth = dims.length + 4;
  const undatedWidth = dims.length + 3;
  const rows = normalizeCubeRows(cubeSource.rows, datedWidth, "dated cube");
  const undatedRows = normalizeCubeRows(cubeSource.undated_rows, undatedWidth, "undated cube");
  const partialSource = cubeSource.partial;
  const partial = partialSource === undefined
    ? periods.map(() => false)
    : Array.isArray(partialSource) && partialSource.length === periods.length && partialSource.every((item) => typeof item === "boolean")
      ? partialSource
      : (() => { throw new Error("Dashboard model contains invalid partial-period flags."); })();
  const hasDateKey = source.date_key === undefined
    || (typeof source.date_key === "string" && source.date_key.trim().length > 0);
  const hasTime = periods.length > 0 && periods[0] !== "All" && hasDateKey
    && (typeof cubeSource.has_time === "boolean" ? cubeSource.has_time : true);

  const recordsSource = asRecord(source.records) ?? {};
  const columns = normalizeTextArray(recordsSource.columns, "record columns");
  const recordRows = normalizeCellRows(recordsSource.rows, columns.length);
  const kpiSource = source.kpi_definitions;
  if (kpiSource !== undefined && !Array.isArray(kpiSource)) {
    throw new Error("Dashboard model contains invalid KPI definitions.");
  }
  const kpiDefinitions: KpiDefinition[] = (kpiSource as unknown[] | undefined ?? []).map((item) => {
    const kpi = asRecord(item);
    if (!kpi) throw new Error("Dashboard model contains an invalid KPI definition.");
    return {
      key: stringValue(kpi.key),
      label: stringValue(kpi.label),
      definition: stringValue(kpi.definition),
    };
  });
  const dimKeysSource = asRecord(source.dim_keys) ?? {};
  const dimKeys = Object.fromEntries(Object.entries(dimKeysSource).map(([key, item]) =>
    [key, typeof item === "string" ? item : null]));

  const governanceSource = asRecord(source.governance) ?? {};
  const reconciliationSource = asRecord(governanceSource.reconciliation);
  const reconciliation: Reconciliation | null = reconciliationSource
    ? Object.fromEntries(Object.entries(reconciliationSource).map(([key, item]) =>
      [key, item === null ? undefined : String(item)]))
    : null;
  const currencySource = asRecord(source.currency) ?? {};
  const currencyCodeValue = typeof source.currency_code === "string" ? source.currency_code
    : typeof currencySource?.code === "string" ? currencySource.code : "";
  const localeCurrencySymbol = () => {
    if (!currencyCodeValue) return "";
    try {
      return new Intl.NumberFormat("en", { style: "currency", currency: currencyCodeValue })
        .formatToParts(0).find((part) => part.type === "currency")?.value || currencyCodeValue;
    } catch {
      return currencyCodeValue;
    }
  };
  const currencySymbolValue = typeof source.currency_symbol === "string" ? source.currency_symbol
    : typeof currencySource?.symbol === "string" ? currencySource.symbol : localeCurrencySymbol();
  const currency: CurrencyInfo = {
    code: currencyCodeValue,
    ...(typeof currencySource.locale === "string" ? { locale: currencySource.locale } : {}),
    ...(typeof currencySource.source === "string" ? { source: currencySource.source } : {}),
    symbol: currencySymbolValue,
    ...(currencySource.confidence === "high" || currencySource.confidence === "low" ? { confidence: currencySource.confidence } : {}),
  };

  const meta: ModelMeta = {
    metric: stringValue(metaSource.metric, available ? undefined : "Records"),
    agg,
    ...(typeof metaSource.title === "string" ? { title: metaSource.title } : {}),
    ...(finiteNumber(metaSource.all_time_value) !== null || metaSource.all_time_value === null ? { all_time_value: finiteNumber(metaSource.all_time_value) } : {}),
    ...(typeof metaSource.all_time_rows === "number" ? { all_time_rows: metaSource.all_time_rows } : {}),
    ...(typeof metaSource.analysis_rows === "number" ? { analysis_rows: metaSource.analysis_rows } : {}),
    ...(typeof metaSource.sampled === "boolean" ? { sampled: metaSource.sampled } : {}),
    ...(typeof metaSource.rows_label === "string" ? { rows_label: metaSource.rows_label } : {}),
    ...(typeof metaSource.row_unit === "string" ? { row_unit: metaSource.row_unit } : {}),
    ...(typeof metaSource.source_rows === "number" ? { source_rows: metaSource.source_rows } : {}),
    ...(typeof metaSource.distinct_orders === "number" || metaSource.distinct_orders === null ? { distinct_orders: metaSource.distinct_orders } : {}),
    ...(typeof metaSource.order_label === "string" ? { order_label: metaSource.order_label } : {}),
  };
  const governance: Governance = {
    generated_at: typeof governanceSource.generated_at === "string" ? governanceSource.generated_at : null,
    dataset_version: typeof governanceSource.dataset_version === "string" ? governanceSource.dataset_version : null,
    data_source: typeof governanceSource.data_source === "string" ? governanceSource.data_source : null,
    row_count_raw: finiteNumber(governanceSource.row_count_raw),
    row_count_clean: finiteNumber(governanceSource.row_count_clean),
    caveats: normalizeTextArray(governanceSource.caveats, "caveats"),
    reconciliation,
  };
  const periodBounds = source.period_bounds === undefined
    ? periods.map(() => null)
    : Array.isArray(source.period_bounds) && source.period_bounds.length === periods.length
      ? source.period_bounds.map((item) => {
        if (item === null) return null;
        if (Array.isArray(item) && item.length === 2 && item.every((part) => typeof part === "string")) return item;
        throw new Error("Dashboard model contains invalid period bounds.");
      })
      : (() => { throw new Error("Dashboard model contains invalid period bounds."); })();
  const held = typeof recordsSource.held === "number" && Number.isInteger(recordsSource.held)
    ? recordsSource.held
    : recordRows.length;

  const normalized: DashboardModel = {
    available,
    run_id: runId,
    reason: typeof source.reason === "string" ? source.reason : null,
    meta,
    cube: {
      periods, period_labels: periodLabels, partial, dims, rows, undated_rows: undatedRows,
      missing_date_rows: typeof cubeSource.missing_date_rows === "number" ? cubeSource.missing_date_rows : 0,
      all_time_value: finiteNumber(cubeSource.all_time_value),
      all_time_rows: typeof cubeSource.all_time_rows === "number" ? cubeSource.all_time_rows : 0,
      order_unique: typeof cubeSource.order_unique === "boolean" ? cubeSource.order_unique : false,
      grain: stringValue(cubeSource.grain, "Period"),
      has_time: hasTime,
    },
    period_bounds: periodBounds,
    dim_keys: dimKeys,
    date_key: typeof source.date_key === "string" ? source.date_key : null,
    currency,
    currency_code: currencyCodeValue,
    currency_symbol: currencySymbolValue,
    kpi_definitions: kpiDefinitions,
    records: {
      columns, rows: recordRows, held,
      truncated: recordsSource.truncated === true,
      total_clean_rows: finiteNumber(recordsSource.total_clean_rows),
      unavailable_reason: typeof recordsSource.unavailable_reason === "string" ? recordsSource.unavailable_reason : null,
    },
    governance,
    metrics_registry: normalizeMetricsRegistry(source.metrics_registry),
  };
  if (available && (!normalized.meta.metric || !["sum", "mean", "count"].includes(normalized.meta.agg))) {
    throw new Error("The executive dashboard response is missing its metric definition.");
  }
  return normalized;
}
