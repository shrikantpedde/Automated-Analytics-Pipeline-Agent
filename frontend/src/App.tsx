import {
  AlertCircle, ArrowDownToLine, ArrowLeft, ArrowLeftRight, ArrowRight, ArrowUpRight, BarChart3, Check,
  CheckCircle2, ChevronRight, Database, Eye, FileSpreadsheet, FileText,
  FolderOpen, GitFork, Key, Layers, Layers3, LoaderCircle, Mail,
  Moon, Network, Plus, RotateCcw, Search, Send, ShieldCheck, Sparkles, Square, Sun, Table2, Upload, X,
  LayoutGrid
} from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer,
  Tooltip, XAxis, YAxis, Line, LineChart
} from "recharts";
import ReactMarkdown, { type Components } from "react-markdown";
import ExecutiveDashboard from "./dashboard/ExecutiveDashboard";
import type { MetricsRegistry } from "./dashboard/types";
import remarkGfm from "remark-gfm";
import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type DragEvent, type FormEvent, type ReactNode } from "react";
import { Badge, Button, Card, ProgressBar } from "./components/ui";
import { api, apiUrl, streamChat } from "./services/api";
import { fmtExact } from "./dashboard/engine";

export function uploadTimeoutMs(totalBytes: number): number {
  return Math.max(120_000, Math.min(600_000, Math.ceil(totalBytes / (512 * 1024)) * 1000));
}

type View = "overview" | "preview" | "model" | "dashboard" | "deliverables";
type LocalFile = File & { webkitRelativePath?: string; relativePath?: string };
type DirectoryEntry =
  | { kind: "directory"; name: string; entries: () => AsyncIterable<[string, DirectoryEntry]> }
  | { kind: "file"; name: string; getFile: () => Promise<File> };
type DirectoryPickerWindow = Window & { showDirectoryPicker?: () => Promise<unknown> };

const localPath = (file: LocalFile) => file.relativePath || file.webkitRelativePath || file.name;

async function readDirectory(handle: DirectoryEntry, prefix = ""): Promise<LocalFile[]> {
  if (handle.kind !== "directory") return [];
  const files: LocalFile[] = [];
  for await (const [name, entry] of handle.entries()) {
    const path = prefix ? `${prefix}/${name}` : name;
    if (entry.kind === "directory") {
      files.push(...await readDirectory(entry, path));
    } else if (supported.split(",").some((suffix) => path.toLowerCase().endsWith(suffix))) {
      const file = await entry.getFile() as LocalFile;
      file.relativePath = path;
      files.push(file);
    }
  }
  return files;
}

type OutputFile = { name: string; size: number; extension: string; url: string };
type QualityTable = {
  raw_rows?: number;
  cleaned_rows?: number;
  retention?: number;
  duplicate_rows_removed?: number;
  empty_rows_removed?: number;
  sparse_rows_removed?: number;
  business_rule_quarantined?: number;
  business_rule_quarantine_rules?: Array<{ rule?: string; rows?: number }>;
  value_standardizations?: Array<{ column: string; from: string; to: string; rows: number; rule: string }>;
  retention_gate_exempt?: boolean;
  retention_gate_reason?: string;
  columns?: Array<{ name: string; type?: string }>;
};
type JoinedKpi = { key: string; label: string; display: string; note?: string };
type JoinedDataset = { file: string; row_count: number; grain: string; kpi_cards: JoinedKpi[] };

type Run = {
  run_id: string;
  created_at?: string;
  gate_status: string;
  quality_badge?: { status: "PASS" | "REVIEW" | "FAIL"; label: string; reasons: string[] };
  quality_check_status?: string;
  quality_warnings?: string[];
  minimum_retention?: number;
  table_count: number;
  tables?: number;
  total_rows?: number;
  business_columns?: number;
  rows_in: number;
  rows_kept: number;
  retention: number;
  quarantined_rows?: number;
  ingestion_retention?: number;
  analytical_retention?: number;
  population_funnel?: {
    raw_orders?: number;
    eligible_orders?: number;
    quarantined_orders?: number;
    positive_metric_orders?: number;
    delivered_timestamped_orders?: number;
    note?: string;
  };
  kpis: Record<string, unknown>;
  key_insights: string[];
  currency?: { code: string; symbol?: string; locale?: string; source?: string } | null;
  joined_dataset?: JoinedDataset;
  quality: {
    tables?: Record<string, QualityTable>;
    applied_relationships?: Array<Record<string, unknown>>;
    schema_drift_warnings?: unknown[];
    quality_warnings?: string[];
    [key: string]: unknown;
  };
  files: OutputFile[];
  exports_status?: "pending" | "running" | "completed" | "failed" | "building" | "ready" | "partial";
  llm_calls?: number | null;
  domain_analysis?: { detected?: boolean; warnings?: string[] };
  business_definitions?: {
    fiscal_calendar?: string;
    assumptions_and_definitions_applied?: string[];
    detected_traps?: string[];
  } | null;
  enterprise_traps?: Record<string, unknown> | null;
};

function exportsArePending(status?: string | null): boolean {
  return status === "pending" || status === "running" || status === "building";
}

function exportsAreReady(status?: string | null): boolean {
  return status === "completed" || status === "ready" || status === "partial";
}

function ExportProgressBanner() {
  return (
    <div className="export-progress-banner" role="status" aria-live="polite">
      <LoaderCircle className="spin" size={16} aria-hidden="true" />
      <span>Generating interactive dashboard, visual charts, and office deliverables in background...</span>
    </div>
  );
}

type SchemaTable = {
  name: string;
  role?: string;
  rows?: number;
  columns?: Array<{
    name: string;
    type?: string;
    isPrimaryKey?: boolean;
    null_percent?: number;
    distinct_count?: number;
    min?: string | number | null;
    max?: string | number | null;
    sample?: unknown;
    business_meaning?: string;
    semantic_role?: string;
  }>;
};

type Schema = {
  modelName?: string;
  factTable?: string;
  cleanedColumnCount?: number;
  suggested_questions?: string[];
  tables?: SchemaTable[];
  relationships?: Array<{ from?: string; to?: string; left?: string; right?: string; [key: string]: unknown }>;
  [key: string]: unknown;
};

type Preview = {
  filename: string;
  columns: string[];
  rows: Record<string, string>[];
  page: number;
  page_size: number;
  page_count: number;
  total_rows: number;
  has_previous: boolean;
  has_next: boolean;
};

function isInternalFieldName(name: string): boolean {
  return name.startsWith("_") || /^agent_/i.test(name);
}

function isIdentifierFieldName(name: string): boolean {
  const normalized = name.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
  return /(^| )(id|key|uuid|guid|hash|index|idx|code|reference|ref|number)( |$)/.test(normalized);
}

function containsInternalFieldReference(text: string, run?: Run): boolean {
  if (/\b_{1,2}[a-z0-9][a-z0-9_]*/i.test(text)) return true;
  const internalNames = Object.values(run?.quality.tables || {})
    .flatMap((table) => table.columns || [])
    .map((column) => column.name)
    .filter((name) => name && isInternalFieldName(name));
  return internalNames.some((name) => text.toLowerCase().includes(name.toLowerCase()));
}

type OutputPreviewData = {
  preview_type?: string;
  filename: string;
  columns?: string[];
  rows?: Record<string, string>[];
  page?: number;
  page_count?: number;
  total_rows?: number;
  sheet_name?: string;
  text?: string;
  files?: Array<{ name: string; size: number }>;
};

type DashboardMetric = {
  analysis_type?: unknown;
  metric?: unknown;
  period?: unknown;
  dimension?: unknown;
  segment?: unknown;
  statistic?: unknown;
  value?: unknown;
  unit?: unknown;
  n?: unknown;
  [key: string]: unknown;
};

type DashboardData = {
  available: boolean;
  run_id: string | null;
  summary: Record<string, unknown> | null;
  currency?: { code: string; locale: string; source: string } | null;
  metric_availability?: Record<string, { available: boolean; reason?: string }>;
  charts?: Array<Record<string, unknown>>;
  insights?: string[];
  missing_values_handled: number;
  metrics: { columns: string[]; rows: DashboardMetric[]; total_rows: number; truncated: boolean };
  relational_analysis?: {
    executed: boolean;
    engine: string;
    source: string;
    query_count: number;
    kpis: Record<string, unknown>;
    insights: string[];
    queries: Array<{ id: string; title: string; sql: string; columns: string[]; rows: Array<Record<string, unknown>> }>;
  } | null;
};

type DashboardPayloadRecord = Record<string, string | number | boolean | null>;
type DashboardRollup = {
  periods: string[];
  period_labels: string[];
  partial: boolean[];
  dims: Array<{ key: string; label: string; values: string[] }>;
  rows: number[][];
  undated_rows: number[][];
  missing_date_rows: number;
  all_time_value: number | null;
  all_time_rows: number;
  order_unique: boolean;
  grain: string;
  has_time: boolean;
};
type DashboardPayload = {
  metadata: {
    generated_at: string;
    dataset_version: string;
    row_count_raw: number;
    row_count_clean: number;
    cleaned_column_count: number;
    data_source: string;
    currency_code: string;
    currency_symbol: string;
    primary_revenue_label: string;
    primary_revenue_value: number | null;
    kpi_definitions: Array<{ key: string; label: string; definition: string }>;
    caveats: string[];
  };
  filters: {
    date_field: string | null;
    dimensions: Array<{ key: string; label: string; values: string[] }>;
    years?: string[];
  };
  kpis: Array<{
    key: string;
    label: string;
    metric_key: string | null;
    aggregation: "sum" | "mean" | "count";
    value: number | null;
    baseline: number | null;
    variance_pct: number | null;
  }>;
  charts: Array<{
    key: string;
    title: string;
    dimension: string | null;
    labels: string[];
    values: Array<number | null>;
    total_value: number;
    kind?: "trend" | "breakdown" | "performers" | "distribution" | "correlation";
    metric_key?: string | null;
    period_grain?: "D" | "W" | "M" | "Q" | "Y";
    series?: Array<{ key: string; label: string; values: Array<number | null> }>;
    stats?: { min?: number | null; p25?: number | null; median?: number | null; p75?: number | null; max?: number | null; count?: number };
    matrix_columns?: string[];
    matrix_pairs?: Array<{ x: string; y: string; value: number }>;
  }>;
  records: DashboardPayloadRecord[];
  metrics_registry: MetricsRegistry;
  rollup?: DashboardRollup;
};

function isDashboardPayload(value: unknown): value is DashboardPayload {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const payload = value as Record<string, unknown>;
  const keys = Object.keys(payload).sort();
  if (!["charts,filters,kpis,metadata,metrics_registry,records", "charts,filters,kpis,metadata,metrics_registry,records,rollup"].includes(keys.join(","))) return false;
  const metadata = payload.metadata as Record<string, unknown> | null;
  const filters = payload.filters as Record<string, unknown> | null;
  const keyPattern = /^[a-z][a-z0-9_]*$/;
  const stringArray = (item: unknown): item is string[] => Array.isArray(item) && item.every((entry) => typeof entry === "string");
  const numberArray = (item: unknown): item is number[] => Array.isArray(item) && item.every((entry) => typeof entry === "number" && Number.isFinite(entry));
  const numberOrNull = (item: unknown) => item === null || (typeof item === "number" && Number.isFinite(item));
  const numberOrNullArray = (item: unknown): item is Array<number | null> => Array.isArray(item) && item.every(numberOrNull);
  const exactKeys = (item: Record<string, unknown>, expected: string[]) =>
    Object.keys(item).sort().join(",") === expected.slice().sort().join(",");
  if (!metadata || typeof metadata !== "object" || Array.isArray(metadata)
    || !filters || typeof filters !== "object" || Array.isArray(filters)) return false;
  if (!exactKeys(metadata, ["generated_at", "dataset_version", "row_count_raw", "row_count_clean", "cleaned_column_count", "data_source", "currency_code", "currency_symbol", "primary_revenue_label", "primary_revenue_value", "kpi_definitions", "caveats"])
    || typeof metadata.generated_at !== "string" || !Number.isFinite(Date.parse(metadata.generated_at))
    || typeof metadata.dataset_version !== "string"
    || !Number.isInteger(metadata.row_count_raw) || Number(metadata.row_count_raw) < 0
    || !Number.isInteger(metadata.row_count_clean) || Number(metadata.row_count_clean) < 0
    || !Number.isInteger(metadata.cleaned_column_count) || Number(metadata.cleaned_column_count) < 0
    || typeof metadata.data_source !== "string"
    || typeof metadata.currency_code !== "string" || !/^(?:[A-Z]{3})?$/.test(metadata.currency_code)
    || typeof metadata.currency_symbol !== "string"
    || typeof metadata.primary_revenue_label !== "string"
    || !(metadata.primary_revenue_value === null || (typeof metadata.primary_revenue_value === "number" && Number.isFinite(metadata.primary_revenue_value)))
    || !Array.isArray(metadata.kpi_definitions) || !stringArray(metadata.caveats)) return false;
  if (!metadata.kpi_definitions.every((item) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) return false;
    const definition = item as Record<string, unknown>;
    return exactKeys(definition, ["key", "label", "definition"])
      && typeof definition.key === "string" && keyPattern.test(definition.key)
      && typeof definition.label === "string" && typeof definition.definition === "string";
  })) return false;
  if (!exactKeys(filters, ["date_field", "dimensions"])
    || (filters.date_field !== null && (typeof filters.date_field !== "string" || !keyPattern.test(filters.date_field)))
    || !Array.isArray(filters.dimensions)) return false;
  if (!filters.dimensions.every((item) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) return false;
    const dimension = item as Record<string, unknown>;
    return exactKeys(dimension, ["key", "label", "values"])
      && typeof dimension.key === "string" && keyPattern.test(dimension.key)
      && typeof dimension.label === "string" && stringArray(dimension.values);
  })) return false;
  if (!Array.isArray(payload.kpis) || !payload.kpis.every((item) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) return false;
    const kpi = item as Record<string, unknown>;
    return exactKeys(kpi, ["key", "label", "metric_key", "aggregation", "value", "baseline", "variance_pct"])
      && typeof kpi.key === "string" && keyPattern.test(kpi.key)
      && typeof kpi.label === "string"
      && (kpi.metric_key === null || (typeof kpi.metric_key === "string" && keyPattern.test(kpi.metric_key)))
      && ["sum", "mean", "count"].includes(String(kpi.aggregation))
      && numberOrNull(kpi.value) && numberOrNull(kpi.baseline) && numberOrNull(kpi.variance_pct);
  })) return false;
  if (!Array.isArray(payload.charts) || !payload.charts.every((item) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) return false;
    const chart = item as Record<string, unknown>;
    const required = ["key", "title", "dimension", "labels", "values", "total_value"];
    const allowed = new Set([...required, "kind", "metric_key", "period_grain", "series", "stats", "matrix_columns", "matrix_pairs"]);
    return required.every((key) => key in chart) && Object.keys(chart).every((key) => allowed.has(key))
      && typeof chart.key === "string" && keyPattern.test(chart.key)
      && typeof chart.title === "string"
      && (chart.dimension === null || (typeof chart.dimension === "string" && keyPattern.test(chart.dimension)))
      && stringArray(chart.labels) && numberOrNullArray(chart.values)
      && chart.labels.length === chart.values.length
      && typeof chart.total_value === "number" && Number.isFinite(chart.total_value);
  })) return false;
  if (payload.rollup !== undefined) {
    if (!payload.rollup || typeof payload.rollup !== "object" || Array.isArray(payload.rollup)) return false;
    const rollup = payload.rollup as Record<string, unknown>;
    const rollupKeys = ["periods", "period_labels", "partial", "dims", "rows", "undated_rows", "missing_date_rows", "all_time_value", "all_time_rows", "order_unique", "grain", "has_time"];
    if (!exactKeys(rollup, rollupKeys) || !stringArray(rollup.periods) || !stringArray(rollup.period_labels)
      || rollup.period_labels.length !== rollup.periods.length
      || !Array.isArray(rollup.partial) || !rollup.partial.every((item) => typeof item === "boolean")
      || !Array.isArray(rollup.dims) || !Array.isArray(rollup.rows) || !Array.isArray(rollup.undated_rows)
      || !rollup.rows.every(numberArray) || !rollup.undated_rows.every(numberArray)
      || !Number.isInteger(rollup.missing_date_rows) || !Number.isInteger(rollup.all_time_rows)
      || !numberOrNull(rollup.all_time_value) || typeof rollup.order_unique !== "boolean"
      || typeof rollup.grain !== "string" || typeof rollup.has_time !== "boolean") return false;
    if (!rollup.dims.every((item) => {
      if (!item || typeof item !== "object" || Array.isArray(item)) return false;
      const dim = item as Record<string, unknown>;
      return exactKeys(dim, ["key", "label", "values"])
        && typeof dim.key === "string" && typeof dim.label === "string" && stringArray(dim.values);
    })) return false;
  }
  const registry = payload.metrics_registry as Record<string, unknown> | null;
  const canonical = registry && typeof registry === "object" && !Array.isArray(registry)
    ? registry.canonical_revenue as Record<string, unknown> | null
    : null;
  if (!registry || typeof registry !== "object" || Array.isArray(registry)
    || !canonical || typeof canonical !== "object" || Array.isArray(canonical)
    || typeof canonical.label !== "string" || !numberOrNull(canonical.value)) return false;
  if (metadata.primary_revenue_label !== canonical.label
    || !numberOrNull(metadata.primary_revenue_value)
    || (metadata.primary_revenue_value !== null && canonical.value !== null
      && Math.round(Number(metadata.primary_revenue_value) * 100) !== Math.round(Number(canonical.value) * 100))) return false;
  if (!Array.isArray(payload.records)) return false;
  return payload.records.every((item) => {
    if (!item || typeof item !== "object" || Array.isArray(item)) return false;
    return Object.entries(item).every(([key, cell]) => keyPattern.test(key)
      && (cell === null || typeof cell === "string" || typeof cell === "boolean"
        || (typeof cell === "number" && Number.isFinite(cell))));
  });
}

type EmailState = {
  state: "idle" | "sending" | "sent" | "error";
  message: string;
  progress?: number;
  driveUrl?: string;
};

type AskResponse = {
  answer: string;
  provider: string;
  model?: string | null;
  active_provider_model?: string;
  failover_reason?: string | null;
  intent?: string;
  suggested_questions?: string[];
  citations: string[];
  run_id: string;
  evidence: Array<{ id: string; label: string; facts: Record<string, unknown> }>;
  charts?: Array<Record<string, unknown>>;
  insights?: string[];
  error?: { message?: string } | string | null;
};

function normalizeDashboardData(value: unknown): DashboardData {
  const source = value && typeof value === "object" ? value as Record<string, unknown> : {};
  const sourceMetrics = source.metrics && typeof source.metrics === "object" ? source.metrics as Record<string, unknown> : {};
  const sourceRelational = source.relational_analysis && typeof source.relational_analysis === "object"
    ? source.relational_analysis as Record<string, unknown>
    : null;
  const sourceQueries = Array.isArray(sourceRelational?.queries) ? sourceRelational.queries : [];
  const queries = sourceQueries.filter((query): query is Record<string, unknown> => Boolean(query) && typeof query === "object").map((query, index) => ({
    id: String(query.id || `query-${index + 1}`),
    title: String(query.title || "Relational query"),
    sql: String(query.sql || ""),
    columns: Array.isArray(query.columns) ? query.columns.filter((column): column is string => typeof column === "string") : [],
    rows: Array.isArray(query.rows) ? query.rows.filter((row): row is Record<string, unknown> => Boolean(row) && typeof row === "object") : [],
  }));
  const sourceInsights = Array.isArray(source.insights) ? source.insights : [];
  const rawMetricRows = Array.isArray(sourceMetrics.rows) ? sourceMetrics.rows : [];
  return {
    available: source.available === true,
    run_id: typeof source.run_id === "string" ? source.run_id : null,
    summary: source.summary && typeof source.summary === "object" ? source.summary as Record<string, unknown> : null,
    currency: source.currency && typeof source.currency === "object" ? source.currency as DashboardData["currency"] : null,
    metric_availability: source.metric_availability && typeof source.metric_availability === "object" ? source.metric_availability as DashboardData["metric_availability"] : {},
    charts: Array.isArray(source.charts) ? source.charts.filter((chart): chart is Record<string, unknown> => Boolean(chart) && typeof chart === "object") : [],
    insights: sourceInsights.filter((insight): insight is string => typeof insight === "string" && Boolean(insight.trim())),
    missing_values_handled: Number.isFinite(Number(source.missing_values_handled)) ? Number(source.missing_values_handled) : 0,
    metrics: {
      columns: Array.isArray(sourceMetrics.columns) ? sourceMetrics.columns.filter((column): column is string => typeof column === "string") : [],
      rows: rawMetricRows.filter((row): row is DashboardMetric => Boolean(row) && typeof row === "object"),
      total_rows: Number.isFinite(Number(sourceMetrics.total_rows)) ? Number(sourceMetrics.total_rows) : rawMetricRows.length,
      truncated: sourceMetrics.truncated === true,
    },
    relational_analysis: sourceRelational ? {
      executed: sourceRelational.executed === true,
      engine: typeof sourceRelational.engine === "string" ? sourceRelational.engine : "DuckDB",
      source: typeof sourceRelational.source === "string" ? sourceRelational.source : "",
      query_count: Number.isFinite(Number(sourceRelational.query_count)) ? Number(sourceRelational.query_count) : queries.length,
      kpis: sourceRelational.kpis && typeof sourceRelational.kpis === "object" ? sourceRelational.kpis as Record<string, unknown> : {},
      insights: Array.isArray(sourceRelational.insights) ? sourceRelational.insights.filter((insight): insight is string => typeof insight === "string" && Boolean(insight.trim())) : [],
      queries,
    } : null,
  };
}

const supported = ".csv,.xlsx,.xls,.xlsm,.tsv,.json,.jsonl,.parquet,.sqlite,.db,.sql,.feather,.orc,.h5,.hdf5,.sav,.sas7bdat,.dta,.pkl,.pickle,.txt,.xml,.zip";
const ext = (name: string) => "." + (name.split(".").pop() || "").toLowerCase();
const n = (value: unknown) => Number.isFinite(Number(value)) ? new Intl.NumberFormat("en-US").format(Number(value)) : "Not available";
const pct = (value: number | undefined | null) => Number.isFinite(Number(value)) ? (Number(value) * 100).toFixed(1) + "%" : "Not available";
const size = (value: number) => value < 1024 ? Math.max(0, Math.round(value)) + " B" : value < 1048576 ? Math.round(value / 1024) + " KB" : (value / 1048576).toFixed(1) + " MB";
const ACRONYM_TOKENS = new Set(["id", "gmv", "sku", "zip", "sql", "url", "api", "dax", "csv", "pdf", "kpi", "rfm", "sla", "pii", "iqr", "aov", "roas", "ctr", "cvr", "ltv", "cac", "uk", "usa", "eu", "gbp", "usd", "eur", "ytd", "mtd", "yoy", "mom"]);
const ROMAN_TOKENS = /^(?:ii|iii|iv|vi|vii|viii|ix|xi|xii)$/i;     // "online_retail_ii" -> "Online Retail II", never "Ii"
const SCHEMA_WORD_TYPOS: Record<string, string> = { lenght: "length", widht: "width", heigth: "height", qtde: "qty" };
const titleToken = (token: string) => {
  const mapped = SCHEMA_WORD_TYPOS[token.toLowerCase()] || token;
  const lower = mapped.toLowerCase();
  if (ACRONYM_TOKENS.has(lower) || ROMAN_TOKENS.test(lower)) return lower.toUpperCase();
  return lower.charAt(0).toUpperCase() + lower.slice(1);
};
const prettify = (value: string) => value.replaceAll("_", " ").split(/(\s+)/).map((part) => (/^\s+$/.test(part) || !part ? part : (/^[A-Z0-9]{2,}$/.test(part) ? part : titleToken(part)))).join("");
const formatColumnHeader = (value: string) => value.split(/[\s_-]+/).filter(Boolean).map(titleToken).join(" ");
// Whole-number identifiers must never show a float tail ("18102.0").
const formatIdentifierValue = (value: unknown, columnName = ""): string => {
  const text = value == null ? "" : String(value).trim();
  if (/^-?\d+\.0+$/.test(text) && /(?:^|[^a-z0-9])(?:id|identifier|uuid|guid|key|sku|code|reference|ref|number|no)(?:$|[^a-z0-9])/i.test(columnName)) return text.replace(/\.0+$/, "");
  return text;
};
const CURRENCY_SYMBOLS: Record<string, string> = { GBP: "£", EUR: "€", USD: "$", INR: "₹", JPY: "¥", BRL: "R$", CAD: "C$", AUD: "A$", CHF: "CHF ", CNY: "¥", MXN: "MX$", SEK: "kr ", NZD: "NZ$", ZAR: "R", SGD: "S$", AED: "AED " };

const isGenericColumnHeader = (header: string): boolean => {
  if (!header) return false;
  return /^column_\d+$/i.test(header) || /^Column\s*\d+$/i.test(header);
};

export function renderInsightHighlights(value: string, currencyCode?: string | null): ReactNode {
  const hasCurrency = /^[A-Z]{3}$/i.test(String(currencyCode || "").trim());
  const displayValue = hasCurrency ? value : value
    .replace(/(?:R\$|C\$|A\$|MX\$|S\$|[$€£₹¥])\s*(?=-?\d)/g, "")
    .replace(/\b(?:USD|BRL|EUR|GBP|INR|JPY|CAD|AUD|CHF|CNY|MXN|SEK|NZD|ZAR)\s+(?=-?\d)/gi, "");
  return displayValue.split(/(-?\d[\d,]*(?:\.\d+)?%?)/g).map((part, index) =>
    /\d/.test(part) ? <strong key={index}>{part}</strong> : part,
  );
}

const fileUrl = (runId: string, fileName: string) => apiUrl("/api/runs/" + encodeURIComponent(runId) + "/files/" + encodeURIComponent(fileName));
const imageUrl = (runId: string, name: string) => apiUrl("/api/runs/" + encodeURIComponent(runId) + "/images/" + encodeURIComponent(name));

export function rewriteMarkdownImageSrc(src: string | undefined, runId?: string | null): string | undefined {
  const raw = (src || "").trim();
  if (!raw || !runId) return src;
  if (/^(?:https?:|data:|blob:|\/\/|\/api\/)/i.test(raw)) return src;
  const pathPart = raw.split(/[?#]/)[0];
  const fileName = (pathPart.replace(/^\.?\//, "").split(/[\\/]/).pop() || "").trim();
  if (!/\.(?:png|jpe?g)$/i.test(fileName)) return src;
  return imageUrl(runId, fileName);
}

export function safeMarkdownUrl(url: string): string {
  const trimmed = String(url || "").trim();
  if (!trimmed) return "";
  if (trimmed.startsWith("/") || trimmed.startsWith("#") || trimmed.startsWith("./")) return trimmed;
  try {
    const parsed = new URL(trimmed, "https://datapilot.local");
    if (["http:", "https:", "mailto:", "blob:"].includes(parsed.protocol)) return trimmed;
  } catch {
    return "";
  }
  return "";
}

export function markdownComponents(runId?: string | null): Components {
  return {
    img: ({ src, alt, node: _node, ...rest }) => (
      <img
        src={rewriteMarkdownImageSrc(typeof src === "string" ? src : undefined, runId)}
        alt={alt ?? ""}
        {...rest}
      />
    ),
    a: ({ href, children, node: _node, ...rest }) => {
      const safeHref = safeMarkdownUrl(typeof href === "string" ? href : "");
      return safeHref ? (
        <a href={safeHref} target="_blank" rel="noopener noreferrer" {...rest}>{children}</a>
      ) : (
        <span>{children}</span>
      );
    },
  };
}
async function authorizedDownload(url: string, filename: string, openInline = false): Promise<void> {
  const response = await fetch(url);
  if (!response.ok) return;
  const blob = await response.blob();
  const blobUrl = URL.createObjectURL(blob);
  if (openInline) {
    window.open(blobUrl, "_blank", "noopener,noreferrer");
  } else {
    const anchor = document.createElement("a");
    anchor.href = blobUrl;
    anchor.download = filename;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  }
  window.setTimeout(() => URL.revokeObjectURL(blobUrl), 60_000);
}

const runImageRequests = new Map<string, Promise<string>>();
const RUN_IMAGE_RETRY_DELAYS_MS = [250, 500, 1_000, 2_000, 3_000, 5_000, 5_000, 5_000, 5_000, 5_000, 5_000, 5_000];

export function loadRunImage(src: string, ready = true): Promise<string | null> {
  if (!ready) return Promise.resolve(null);
  const existing = runImageRequests.get(src);
  if (existing) return existing;
  const request = (async () => {
    const fetchOptions: RequestInit = { cache: "no-store" };
    for (let attempt = 0; ; attempt += 1) {
      const response = await fetch(src, fetchOptions);
      if (response.status === 202 && attempt < RUN_IMAGE_RETRY_DELAYS_MS.length) {
        await new Promise((resolve) => window.setTimeout(resolve, RUN_IMAGE_RETRY_DELAYS_MS[attempt]));
        continue;
      }
      if (!response.ok) throw new Error(`Image request failed (${response.status}).`);
      return URL.createObjectURL(await response.blob());
    }
  })();
  runImageRequests.set(src, request);
  request.catch(() => runImageRequests.delete(src));
  return request;
}

function RunImage({ src, alt, className, ready = true }: { src: string; alt: string; className?: string; ready?: boolean }) {
  const [cachedSrc, setCachedSrc] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);
  const [directFallback, setDirectFallback] = useState(false);
  useEffect(() => {
    let active = true;
    setCachedSrc(null);
    setFailed(false);
    setDirectFallback(false);
    if (!ready) return () => { active = false; };
    void loadRunImage(src, ready).then(
      (value) => { if (active && value) setCachedSrc(value); },
      () => { if (active) setDirectFallback(true); },
    );
    return () => { active = false; };
  }, [src, ready]);
  if (!ready) return <div className="run-image-placeholder" role="img" aria-label={alt}>Waiting for completed artifacts</div>;
  const imgClass = className ? `${className} object-contain` : "object-contain";
  if (cachedSrc && !failed) {
    return (
      <img
        src={cachedSrc}
        alt={alt}
        className={imgClass}
        style={{ objectFit: "contain" }}
        decoding="async"
        onError={() => {
          setCachedSrc(null);
          setDirectFallback(true);
        }}
      />
    );
  }
  if (directFallback && !failed) {
    return (
      <img
        src={src}
        alt={alt}
        className={imgClass}
        style={{ objectFit: "contain" }}
        decoding="async"
        onError={() => setFailed(true)}
      />
    );
  }
  if (failed) return <div className="run-image-placeholder" role="img" aria-label={alt}>Chart image unavailable</div>;
  return <div className="run-image-placeholder" role="img" aria-label={alt}>Loading chart…</div>;
}

const sidebarNavItems: Array<{ id: View; icon: typeof LayoutGrid; label: string }> = [
  { id: "overview",     icon: LayoutGrid, label: "Overview" },
  { id: "preview",      icon: Table2,     label: "Data Preview" },
  { id: "model",        icon: GitFork,    label: "Data Model" },
  { id: "dashboard",    icon: BarChart3,  label: "Insights & SQL" },
  { id: "deliverables", icon: FileText,   label: "Deliverables & Audit" },
];

const regionColors = ["#7964ef", "#38bdf8", "#34d399", "#f59e0b", "#ec4899", "#818cf8"];
export type ChartGroup =
  | "Executive Overview"
  | "Revenue & Growth"
  | "Customers & Retention"
  | "Operations & Logistics"
  | "Data Quality & Governance";
export const chartGroups: ChartGroup[] = [
  "Executive Overview",
  "Revenue & Growth",
  "Customers & Retention",
  "Operations & Logistics",
  "Data Quality & Governance",
];
const primaryChartOrder = [
  "chart_trend.png", "monthly_revenue.png", "category_revenue.png",
  "product_pareto.png", "category_pareto.png", "cohort_retention.png",
  "delivery_review_impact.png", "chart_distribution.png", "chart_correlation.png", "chart_data_quality.png",
];
const executiveOverviewCharts = new Set([
  "chart_trend.png",
  "monthly_revenue.png",
  "category_revenue.png",
  "product_pareto.png",
  "category_pareto.png",
  "cohort_retention.png",
  "delivery_review_impact.png",
  "freight_to_price_by_state.png",
  "chart_data_quality.png",
  "chart_distribution.png",
  "chart_correlation.png",
]);

export function chartGroupForFile(name: string): Exclude<ChartGroup, "Executive Overview"> {
  const normalized = name.toLowerCase();
  if (/quality|dq|missing|outlier|anomal|schema|correlation|audit|governance/.test(normalized)) {
    return "Data Quality & Governance";
  }
  if (/delivery|sla|delay|freight|shipping|geospatial|distance|logistics|feature_importance|review/.test(normalized)) {
    return "Operations & Logistics";
  }
  if (/cohort|retention|rfm|repeat/.test(normalized) || (/customer/.test(normalized) && !/customer_state/.test(normalized))) {
    return "Customers & Retention";
  }
  return "Revenue & Growth";
}

export function dedupeChartFiles<T extends { name: string }>(files: T[]): T[] {
  const names = new Set(files.map((f) => f.name.toLowerCase()));
  const hasDeliverySla = [...names].some((n) => /delivery_sla|delivery_delay/.test(n));
  const hasDeliveryReviewImpact = names.has("delivery_review_impact.png");
  const hasFreightToPrice = [...names].some((n) => /freight_to_price/.test(n));
  const hasChartCorrelation = names.has("chart_correlation.png");
  return files.filter((file) => {
    const low = file.name.toLowerCase();
    if (hasDeliverySla && /delivery_sla/.test(low) && names.has("delivery_delay_analysis.png")) return false;
    if (hasDeliveryReviewImpact && low === "review_score_vs_delivery_delay.png") return false;
    if (hasFreightToPrice && /freight_economics/.test(low)) return false;
    if (hasChartCorrelation && low === "correlation_heatmap.png") return false;
    return true;
  });
}

export function sanitizePromptChip(prompt: string): string {
  return String(prompt || "")
    .replace(/\[E\d+\]/g, "")
    .replace(/(\d+(?:\.\d+)?%)\d+\b/g, "$1")
    .replace(/\s+/g, " ")
    .trim();
}

export default function App() {
  const [view, setView] = useState<View>("overview");
  const [health, setHealth] = useState<{
    llm_provider: string;
    llm_model?: string | null;
    ask_ai_provider?: string;
    ask_ai_model?: string | null;
    llm_configured: boolean;
  } | null>(null);
  const [offline, setOffline] = useState(false);
  const [files, setFiles] = useState<LocalFile[]>([]);
  const [uploading, setUploading] = useState(false);
  const [showDefinitions, setShowDefinitions] = useState(false);
  const [fyStartMonth, setFyStartMonth] = useState<number>(1);
  const [accountingBasis, setAccountingBasis] = useState<"auto" | "accrual" | "cash">("auto");
  const [dateOrder, setDateOrder] = useState<"fail_closed" | "DMY" | "MDY">("fail_closed");
  const [currencyOverride, setCurrencyOverride] = useState("");
  const [scd2Mode, setScd2Mode] = useState<"current_only" | "disabled">("current_only");
  const [dictJsonText, setDictJsonText] = useState("");
  const [readingFolder, setReadingFolder] = useState(false);
  const [activeFileIndex, setActiveFileIndex] = useState(0);
  const [drag, setDrag] = useState(false);
  const [showUpload, setShowUpload] = useState(true);
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [runMessage, setRunMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [run, setRun] = useState<Run | null>(null);
  const [recipient, setRecipient] = useState("");
  const [email, setEmail] = useState<EmailState>({ state: "idle", message: "" });
  const [preview, setPreview] = useState<Preview | null>(null);
  const [previewFile, setPreviewFile] = useState("");
  const [previewPage, setPreviewPage] = useState(1);
  const [previewPageSize, setPreviewPageSize] = useState(100);
  const [previewBusy, setPreviewBusy] = useState(false);
  const [schema, setSchema] = useState<Schema | null>(null);
  const [schemaBusy, setSchemaBusy] = useState(false);
  const [dashboardData, setDashboardData] = useState<DashboardData | null>(null);
  const [dashboardBusy, setDashboardBusy] = useState(false);
  const [dashboardError, setDashboardError] = useState("");
  const [dashboardPayload, setDashboardPayload] = useState<DashboardPayload | null>(null);
  const [dashboardPayloadError, setDashboardPayloadError] = useState("");
  const [askOpen, setAskOpen] = useState(false);
  const [chartGroup, setChartGroup] = useState<ChartGroup>("Executive Overview");
  const [showAllCharts, setShowAllCharts] = useState(false);
  const [showAllInsights, setShowAllInsights] = useState(false);
  const [lightboxChart, setLightboxChart] = useState<OutputFile | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [showSearchModal, setShowSearchModal] = useState(false);
  const [themeMode, setThemeMode] = useState<"dark" | "light">(() =>
    window.localStorage.getItem("datapilot-theme") === "light" ? "light" : "dark",
  );
  const fileRef = useRef<HTMLInputElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const jobPollTimerRef = useRef<number | null>(null);
  const jobPollDelayRef = useRef(1500);
  const jobPollControllersRef = useRef<Set<AbortController>>(new Set());
  const analysisXhrRef = useRef<XMLHttpRequest | null>(null);
  const scheduleJobPoll = useCallback((callback: () => void) => {
    if (jobPollTimerRef.current !== null) window.clearTimeout(jobPollTimerRef.current);
    const delay = jobPollDelayRef.current;
    jobPollDelayRef.current = 3000;
    const timer = window.setTimeout(() => {
      jobPollTimerRef.current = null;
      callback();
    }, delay);
    jobPollTimerRef.current = timer;
  }, []);
  const clearJobPolls = useCallback(() => {
    if (jobPollTimerRef.current !== null) window.clearTimeout(jobPollTimerRef.current);
    jobPollTimerRef.current = null;
    jobPollDelayRef.current = 1500;
    jobPollControllersRef.current.forEach((controller) => controller.abort());
    jobPollControllersRef.current.clear();
    analysisXhrRef.current?.abort();
    analysisXhrRef.current = null;
  }, []);

  useEffect(() => () => clearJobPolls(), [clearJobPolls]);

  // Start with an empty workspace; only load a run after an explicit upload.
  useEffect(() => {
    api<{
      llm_provider: string;
      llm_model?: string | null;
      ask_ai_provider?: string;
      ask_ai_model?: string | null;
      llm_configured: boolean;
    }>("/api/health")
      .then(setHealth)
      .catch(() => setOffline(true));
  }, []);

  useEffect(() => {
    document.documentElement.dataset.theme = themeMode;
    document.documentElement.style.colorScheme = themeMode;
    window.localStorage.setItem("datapilot-theme", themeMode);
  }, [themeMode]);

  useEffect(() => {
    if (!run) {
      setDashboardData(null);
      setDashboardPayload(null);
      setDashboardError("");
      setDashboardPayloadError("");
      return;
    }
    if (view !== "dashboard" && view !== "overview") {
      setDashboardData(null);
      setDashboardPayload(null);
      setDashboardError("");
      setDashboardPayloadError("");
      setDashboardBusy(false);
      return;
    }
    if (exportsArePending(run.exports_status)) {
      setDashboardData(null);
      setDashboardPayload(null);
      setDashboardError("");
      setDashboardPayloadError("");
      setDashboardBusy(false);
      return;
    }
    let cancelled = false;
    setDashboardBusy(true);
    setDashboardError("");
    api<unknown>("/api/dashboard-data?run_id=" + encodeURIComponent(run.run_id))
      .then((value) => { if (!cancelled) setDashboardData(normalizeDashboardData(value)); })
      .catch((failure) => {
        if (!cancelled) setDashboardError(failure instanceof Error ? failure.message : "Dashboard metrics could not be loaded.");
      })
      .finally(() => { if (!cancelled) setDashboardBusy(false); });
    if (run.files.some((file) => file.name === "dashboard_payload.json")) {
      api<unknown>(`/api/runs/${encodeURIComponent(run.run_id)}/files/dashboard_payload.json`)
        .then((value) => {
          if (cancelled) return;
          if (!isDashboardPayload(value)) throw new Error("The dashboard payload did not match the supported schema.");
          setDashboardPayload(value);
          setDashboardPayloadError("");
        })
        .catch((failure) => {
          if (!cancelled) {
            setDashboardPayload(null);
            setDashboardPayloadError(failure instanceof Error ? failure.message : "The structured dashboard payload could not be loaded.");
          }
        });
    } else {
      setDashboardPayload(null);
      setDashboardPayloadError("");
    }
    return () => { cancelled = true; };
  }, [run?.run_id, run?.files?.length, run?.exports_status, view]);

  useEffect(() => {
    setChartGroup("Executive Overview");
    setShowAllCharts(false);
    setShowAllInsights(false);
    setLightboxChart(null);
  }, [run?.run_id]);

  // Keyboard shortcut: Ctrl+K for search
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setShowSearchModal((prev) => !prev);
      } else if (e.key === "Escape") {
        if (showSearchModal) setShowSearchModal(false);
        else if (lightboxChart) setLightboxChart(null);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [showSearchModal, lightboxChart]);

  useEffect(() => {
    if (showSearchModal) {
      setTimeout(() => searchInputRef.current?.focus(), 50);
    }
  }, [showSearchModal]);

  const addFiles = useCallback((incoming: File[]) => {
    if (busy || uploading) {
      setError("An upload or analysis is already running. Wait for it to finish before adding more files.");
      return;
    }
    const accepted = incoming.filter((file) => supported.split(",").some((suffix) => localPath(file as LocalFile).toLowerCase().endsWith(suffix)));
    if (incoming.length && accepted.length === 0) {
      setError("No supported data files found. Choose a folder with supported tables or upload a .zip archive.");
      return;
    }
    const map = new Map<string, LocalFile>();
    [...files, ...accepted].forEach((file) => {
      const path = localPath(file as LocalFile);
      map.set(path + ":" + file.size + ":" + file.lastModified, file as LocalFile);
    });
    const combined = Array.from(map.values());
    if (combined.length > 100) {
      setError("A run can include up to 100 supported data files. Choose fewer files or split the folder into smaller runs.");
      return;
    }
    if (combined.some((file) => file.size > 200 * 1024 * 1024)) {
      setError("Each selected file must be 200 MB or smaller.");
      return;
    }
    if (combined.reduce((total, file) => total + file.size, 0) > 1024 * 1024 * 1024) {
      setError("The total selected size must be 1 GB or smaller per run.");
      return;
    }
    setFiles(combined);
    setActiveFileIndex(0);
    setUploadPct(null);
    setRunMessage("");
    setError("");
  }, [files, busy, uploading]);

  const onInput = (event: ChangeEvent<HTMLInputElement>) => {
    addFiles(Array.from(event.currentTarget.files || []));
    event.currentTarget.value = "";
  };

  const chooseFolder = async () => {
    if (busy || uploading || readingFolder) return;
    const picker = (window as DirectoryPickerWindow).showDirectoryPicker;
    if (!picker) {
      setError("Folder selection without the bulk-upload confirmation requires Chrome or Edge. You can also upload a ZIP archive or browse individual files.");
      return;
    }
    setReadingFolder(true);
    setError("");
    try {
      const root = await picker.call(window) as DirectoryEntry;
      const found = await readDirectory(root, root.name);
      if (!found.length) {
        setError("No supported data files were found in that folder. Choose a folder containing supported tables or a ZIP archive.");
        return;
      }
      addFiles(found);
    } catch (failure) {
      if (failure instanceof Error && failure.name === "AbortError") return;
      setError(failure instanceof Error ? `Could not read the selected folder: ${failure.message}` : "Could not read the selected folder.");
    } finally {
      setReadingFolder(false);
    }
  };

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDrag(false);
    addFiles(Array.from(event.dataTransfer.files || []));
  };

  const startAnalysis = () => {
    if (!files.length || busy || uploading) return;
    clearJobPolls();
    const uploadBytes = files.reduce((total, file) => total + file.size, 0);
    if (files.length > 100 || files.some((file) => file.size > 200 * 1024 * 1024) || uploadBytes > 1024 * 1024 * 1024) {
      setError("The selection exceeds the 100-file, 200 MB-per-file, or 1 GB-per-run upload limit.");
      return;
    }
    setError("");
    setEmail({ state: "idle", message: "" });
    setBusy(true);
    setUploading(true);
    setUploadPct(0);
    setRunMessage("Uploading selected files to the local agent...");

    const form = new FormData();
    files.forEach((file) => form.append("files", file, localPath(file)));
    form.append("memory_limit", "2GB");
    form.append("use_ai", "true");
    let parsedMappings: Record<string, unknown> = {};
    if (dictJsonText.trim()) {
      try {
        const candidate = JSON.parse(dictJsonText);
        if (candidate && typeof candidate === "object" && !Array.isArray(candidate)) {
          parsedMappings = candidate as Record<string, unknown>;
        }
      } catch {
        setError("Column Alias / Data Dictionary must be valid JSON (e.g. {\"Z_AMT_04\": {\"label\": \"Net Revenue\", \"role\": \"metric\", \"unit\": \"currency:INR\", \"aggregation\": \"sum\"}}).");
        setBusy(false);
        setUploading(false);
        return;
      }
    }
    const defsPayload: Record<string, unknown> = {
      fiscal_year_start_month: fyStartMonth,
      accounting_basis: accountingBasis,
      ambiguous_date_order: dateOrder,
      scd2_mode: scd2Mode,
      ...(currencyOverride.trim() ? { currency_override: currencyOverride.trim().toUpperCase() } : {}),
      ...(Object.keys(parsedMappings).length ? { column_mappings: parsedMappings } : {}),
    };
    form.append("business_definitions", JSON.stringify(defsPayload));

    let publishedRunId: string | null = null;
    const publishRun = (result: Run, exportState: string) => {
      if (publishedRunId !== result.run_id) {
        publishedRunId = result.run_id;
        setPreview(null);
        setPreviewFile("");
        setPreviewPage(1);
        setFiles([]);
        setActiveFileIndex(0);
        setShowUpload(false);
        setView("overview");
      }
      setRun((current) => current?.run_id === result.run_id && current.exports_status === exportState
        ? current
        : { ...result, exports_status: exportState as Run["exports_status"] });
      setBusy(false);
    };

    const poll = async (jobId: string) => {
      const controller = new AbortController();
      jobPollControllersRef.current.add(controller);
      try {
        const job = await api<{ status: string; phase?: string; message: string; result?: Run; exports_status?: string }>("/api/jobs/" + jobId, { signal: controller.signal }, 10000);
        setRunMessage(job.message);
        if (job.status === "failed" || job.phase === "failed" || job.status === "cancelled" || job.status === "canceled") {
          clearJobPolls();
          setError(job.message);
          setBusy(false);
          return;
        }
        const exportState = job.exports_status || job.result?.exports_status
          || (job.phase === "complete" ? "completed" : "running");
        if (job.phase === "exports_failed" || job.exports_status === "failed") {
          if (job.result) publishRun(job.result, "failed");
          clearJobPolls();
          setBusy(false);
          return;
        }
        const coreReady = job.status === "core_ready" || job.phase === "core_ready";
        const exportsPending = ["pending", "running", "building"].includes(exportState);
        if (coreReady || (job.status === "completed" && exportsPending)) {
          if (!job.result) {
            clearJobPolls();
            setError("The core analysis is ready but did not include a run result.");
            setBusy(false);
            return;
          }
          publishRun(job.result, exportState);
          scheduleJobPoll(() => void poll(jobId));
          return;
        }
        if (job.status === "completed") {
          if (!job.result) {
            clearJobPolls();
            setError("The completed analysis did not include a run result.");
            setBusy(false);
            return;
          }
          clearJobPolls();
          const completedExportState = exportState === "ready"
            ? "completed"
            : exportState || "completed";
          publishRun(job.result, completedExportState);
          return;
        }
        scheduleJobPoll(() => void poll(jobId));
      } catch (failure) {
        if (!controller.signal.aborted) {
          setError(failure instanceof Error ? failure.message : "Could not read the run status.");
          clearJobPolls();
          setBusy(false);
        }
      } finally {
        jobPollControllersRef.current.delete(controller);
      }
    };

    const xhr = new XMLHttpRequest();
    analysisXhrRef.current = xhr;
    xhr.open("POST", apiUrl("/api/runs"));
    xhr.timeout = uploadTimeoutMs(uploadBytes);
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) setUploadPct(Math.round(event.loaded / event.total * 100));
    };
    xhr.onerror = () => {
      analysisXhrRef.current = null;
      setError("Could not reach the analysis API. Verify VITE_API_URL and confirm the backend is available.");
      setBusy(false);
      setUploading(false);
      setUploadPct(null);
    };
    xhr.ontimeout = () => {
      setError("The upload request timed out. Check the backend and retry the analysis.");
      setBusy(false);
      setUploading(false);
      setUploadPct(null);
      analysisXhrRef.current = null;
    };
    xhr.onload = () => {
      analysisXhrRef.current = null;
      let response: { job_id?: string; detail?: string };
      try { response = JSON.parse(xhr.responseText || "{}") as { job_id?: string; detail?: string }; }
      catch { response = {}; }
      if (xhr.status < 200 || xhr.status > 299 || !response.job_id) {
        setError(response.detail || "Upload or analysis could not start. Check the selected files and try again.");
        setBusy(false);
        setUploading(false);
        setUploadPct(null);
        return;
      }
      setUploading(false);
      setUploadPct(null);
      setRunMessage("Upload complete. The agent is analyzing your tables and building models...");
      void poll(response.job_id);
    };
    xhr.send(form);
  };

  const sendEmail = async () => {
    if (!run || !recipient.trim() || email.state === "sending") return;

    // Validate recipient emails
    const rawEmails = recipient.split(/[,;\n\r]+/).map((e) => e.trim()).filter(Boolean);
    const emailRegex = /^[^@\s,;<>]+@[^@\s,;<>]+\.[^@\s,;<>]+$/;
    const invalid = rawEmails.filter((addr) => !emailRegex.test(addr));
    if (!rawEmails.length) {
      setEmail({ state: "error", message: "Please enter at least one recipient email address." });
      return;
    }
    if (invalid.length > 0) {
      setEmail({ state: "error", message: `Invalid email address(es): ${invalid.join(", ")}` });
      return;
    }

    setEmail({ state: "sending", message: "Packaging deliverables and initiating email delivery...", progress: 5 });
    try {
      const started = await api<{ job_id: string }>("/api/runs/" + encodeURIComponent(run.run_id) + "/email", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ recipients: recipient }),
      });

      const poll = async () => {
        const controller = new AbortController();
        jobPollControllersRef.current.add(controller);
        try {
          const job = await api<{
            status: string;
            message: string;
            progress?: number;
            drive_folder_url?: string;
            result?: { drive_delivery?: { folder_url?: string } };
          }>("/api/email-jobs/" + encodeURIComponent(started.job_id), { signal: controller.signal }, 10000);

          if (job.status === "completed") {
            setEmail({
              state: "sent",
              message: job.message,
              driveUrl: job.result?.drive_delivery?.folder_url || job.drive_folder_url,
            });
            return;
          }
          if (job.status === "failed" || job.status === "cancelled" || job.status === "canceled") {
            setEmail({ state: "error", message: job.message, driveUrl: job.drive_folder_url });
            return;
          }
          setEmail({ state: "sending", message: job.message, progress: job.progress ?? 40 });
          scheduleJobPoll(() => void poll());
        } catch (failure) {
          if (!controller.signal.aborted) {
            setEmail({ state: "error", message: failure instanceof Error ? failure.message : "Could not poll email delivery status." });
          }
        } finally {
          jobPollControllersRef.current.delete(controller);
        }
      };
      void poll();
    } catch (failure) {
      setEmail({ state: "error", message: failure instanceof Error ? failure.message : "Email submission failed." });
    }
  };

  // Preview loader
  useEffect(() => {
    if (!run) return;
    const csvs = run.files.filter((file) => file.extension === ".csv");
    const chosen = previewFile || csvs.find((file) => file.name.includes("master") || file.name.includes("cleaned"))?.name || csvs[0]?.name;
    if (!chosen) return;
    if (!previewFile) { setPreviewFile(chosen); return; }
    if (view !== "preview" || !exportsAreReady(run.exports_status)) {
      setPreviewBusy(false);
      return;
    }

    let cancelled = false;
    setPreviewBusy(true);
    const query = new URLSearchParams({ page: String(previewPage), page_size: String(previewPageSize) });
    api<Preview>("/api/runs/" + encodeURIComponent(run.run_id) + "/preview/" + encodeURIComponent(chosen) + "?" + query.toString())
      .then((value) => { if (!cancelled) setPreview(value); })
      .catch((failure) => { if (!cancelled) setError(failure instanceof Error ? failure.message : "Preview could not be loaded."); })
      .finally(() => { if (!cancelled) setPreviewBusy(false); });
    return () => { cancelled = true; };
  }, [run?.run_id, run?.files?.length, run?.exports_status, previewFile, previewPage, previewPageSize, view]);

  // Schema loader (Overview ER diagram + Data Model view)
  useEffect(() => {
    if (!run) return;
    if ((view !== "model" && view !== "overview") || !exportsAreReady(run.exports_status)) {
      setSchemaBusy(false);
      return;
    }
    let cancelled = false;
    setSchemaBusy(true);
    api<Schema>("/api/runs/" + encodeURIComponent(run.run_id) + "/model-schema")
      .then((value) => { if (!cancelled) setSchema(value); })
      .catch(() => { if (!cancelled) setSchema(null); })
      .finally(() => { if (!cancelled) setSchemaBusy(false); });
    return () => { cancelled = true; };
  }, [run?.run_id, run?.exports_status, view]);

  const tableRows = useMemo(() => {
    if (!run?.quality?.tables) return [];
    return Object.entries(run.quality.tables).map(([name, item]) => ({
      name,
      input: Number(item.raw_rows || 0),
      kept: Number(item.cleaned_rows || 0),
      retention: Number(item.retention ?? (item.raw_rows ? (item.cleaned_rows || 0) / item.raw_rows : 0)),
      exempt: Boolean(item.retention_gate_exempt),
      exemptionReason: item.retention_gate_reason || "",
      duplicates: Number(item.duplicate_rows_removed || 0),
      blankRows: Number(item.empty_rows_removed || 0),
    })).sort((a, b) => b.input - a.input);
  }, [run]);

  const tableRetentionChartData = useMemo(() => {
    const abbreviateTable = (raw: string) => {
      const cleaned = raw.replace(/_dataset$/i, "").replaceAll("_", " ").trim() || raw;
      return cleaned.length > 28 ? `${cleaned.slice(0, 27)}…` : cleaned;
    };
    return tableRows.map((item) => ({
      table: item.name.replaceAll("_", " "),
      shortTable: abbreviateTable(item.name),
      retainedPct: Number((item.retention * 100).toFixed(1)),
      keptRows: item.kept,
      rawRows: item.input,
    }));
  }, [tableRows]);
  const isSingleTable = tableRows.length === 1;
  const cleaningWaterfallData = useMemo(() => {
    const raw = tableRows.reduce((total, item) => total + item.input, 0);
    const duplicates = tableRows.reduce((total, item) => total + item.duplicates, 0);
    const deduplicated = Math.max(0, raw - duplicates);
    const retained = Math.min(deduplicated, run?.rows_kept ?? 0);
    const rows = [
      { stage: "Raw", range: [0, raw], value: raw },
      { stage: "Deduplicated", range: [0, deduplicated], value: deduplicated },
    ];
    let remaining = deduplicated;
    const reasons = Object.values(run?.quality.tables || {})
      .flatMap((table) => table.business_rule_quarantine_rules || [])
      .filter((item) => Number(item.rows) > 0);
    for (const reason of reasons) {
      const count = Math.min(remaining - retained, Number(reason.rows) || 0);
      if (count <= 0) continue;
      rows.push({ stage: reason.rule || "Quarantined", range: [remaining - count, remaining], value: count });
      remaining -= count;
    }
    if (remaining > retained) {
      rows.push({ stage: "Other exclusions", range: [retained, remaining], value: remaining - retained });
    }
    rows.push({ stage: "Retained", range: [0, retained], value: retained });
    return rows;
  }, [run, tableRows]);

  // Dynamic pipeline stages based on actual run data
  const dynamicPipelineStages = useMemo(() => {
    if (!run) return [];
    const tables = run.quality?.tables || {};
    const tableCount = Object.keys(tables).length || run.table_count || 1;
    const dupsRemoved = Object.values(tables).reduce((s, t) => s + (t.duplicate_rows_removed || 0), 0);
    const rels = Array.isArray(run.quality?.applied_relationships) ? run.quality.applied_relationships : [];
    const hasDax = run.files.some((f) => f.name.endsWith(".dax"));
    const fileExts = Array.from(new Set(run.files.map((f) => f.extension.replace(".", "").toUpperCase())))
      .filter((e) => ["PDF", "DOCX", "CSV", "DAX", "SQL"].includes(e));

    return [
      { id: "ingest", label: "Ingest", sub: `${tableCount} ${tableCount === 1 ? "file" : "files"} · ${n(run.rows_in)} rows`, icon: Upload, done: true },
      { id: "clean",  label: "Clean",  sub: dupsRemoved > 0 ? `${n(dupsRemoved)} duplicates removed` : `${n(run.rows_kept)} rows kept`, icon: Sparkles, done: true },
      { id: "join",   label: "Join",   sub: rels.length > 0 ? `${rels.length} ${rels.length === 1 ? "key" : "keys"} · ${pct(run.retention)} match` : "Single table grain", icon: ArrowLeftRight, done: true },
      { id: "model",  label: "Model",  sub: hasDax ? (rels.length > 0 ? "Star schema · DAX" : "Single Denormalized Fact · DAX") : (rels.length > 0 ? "Relational schema" : "Single denormalized fact"), icon: Layers, done: true },
      { id: "report", label: "Report", sub: fileExts.join(" · ") || `${run.files.length} deliverables`, icon: Database, done: true },
    ];
  }, [run]);

  // Deliverables category breakdown for search & download center
  const csvFiles = run?.files.filter((file) => file.extension === ".csv") || [];
  const rawChartFiles = run?.files.filter((file) => [".png", ".jpg", ".jpeg"].includes(file.extension) && !file.name.toLowerCase().includes("model_schema")) || [];
  const chartFiles = dedupeChartFiles(rawChartFiles);
  const prioritizedChartFiles = [...chartFiles].sort((left, right) => {
    const leftPriority = primaryChartOrder.indexOf(left.name.toLowerCase());
    const rightPriority = primaryChartOrder.indexOf(right.name.toLowerCase());
    return (leftPriority < 0 ? 100 : leftPriority) - (rightPriority < 0 ? 100 : rightPriority)
      || left.name.localeCompare(right.name);
  });
  const chartMatchesGroup = (fileName: string, group: ChartGroup): boolean => {
    if (group === "Executive Overview") {
      return executiveOverviewCharts.has(fileName.toLowerCase()) || prioritizedChartFiles.slice(0, 6).some((f) => f.name === fileName);
    }
    return chartGroupForFile(fileName) === group;
  };
  const filteredChartFiles = prioritizedChartFiles.filter((file) => chartMatchesGroup(file.name, chartGroup));
  const visibleChartFiles = showAllCharts ? filteredChartFiles : filteredChartFiles.slice(0, 6);

  // KPI cards come from the dataset itself: the backend profiles the final table and proposes
  // cards for the categories, measures and time span it actually contains (sales data still
  // gets revenue / order cards). "Joined rows" is skipped because TOTAL ROWS already shows it.
  const joinCount = Array.isArray(run?.quality?.applied_relationships) ? run!.quality.applied_relationships.length : 0;
  const datasetKpiCards = useMemo(() => {
    const availability = run?.quality?.business_analysis as { metric_availability?: Record<string, { available?: boolean }> } | undefined;
    const seenLabels = new Set<string>();
    const cards = (run?.joined_dataset?.kpi_cards ?? []).filter((card) => {
      if (card.key === "joined_rows" || !card.display) return false;
      if (isInternalFieldName(card.key) || isInternalFieldName(card.label)
        || /source sheet|internal metadata|agent classification/i.test(`${card.key} ${card.label}`)) return false;
      const label = `${card.key} ${card.label}`.toLowerCase();
      if (/profit margin|profit_margin/.test(label) && availability?.metric_availability?.profit_margin_pct?.available === false) return false;
      if (/profit/.test(label) && !/margin/.test(label) && availability?.metric_availability?.profit?.available === false) return false;
      // Deduplicate by normalized label (case-insensitive, ignoring whitespace/currency suffixes like 20,349,660.90)
      const normalized = card.label.toLowerCase().replace(/[\s,]+/g, " ").replace(/\s*(?:million|m|bn|billion|b|trillion|t|crore|cr|\£|\$|\€|₹)?$/i, "").trim();
      if (seenLabels.has(normalized)) return false;
      seenLabels.add(normalized);
      return true;
    });
    return cards.slice(0, joinCount > 0 ? 3 : 4);
  }, [run, joinCount]);

  const topInsights = useMemo(() => {
    const seen = new Set<string>();
    const internalNames = Object.values(run?.quality.tables || {})
      .flatMap((table) => table.columns || [])
      .map((column) => column.name)
      .filter((name) => name && isInternalFieldName(name))
      .map((name) => name.toLowerCase());
    const jargonRe = /\b(?:fact table selected|validated relationships applied|iqr_1_5x|internal metadata|retention gate exception)\b/i;
    return (run?.key_insights || []).map((item) => String(item || "").trim()).filter((item) => {
      if (jargonRe.test(item)) return false;
      if (internalNames.some((name) => item.toLowerCase().includes(name))) return false;
      if (containsInternalFieldReference(item, run || undefined)) return false;
      const normalized = item.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
      if (!normalized || seen.has(normalized)) return false;
      seen.add(normalized);
      return true;
    });
  }, [run?.key_insights]);
  const reconciliationBridge = useMemo(() => {
    const audit = (run?.quality?.dataset_reconciliation || {}) as Record<string, unknown>;
    const totals = (audit.metric_totals || {}) as Record<string, unknown>;
    const footed = Array.isArray(totals.revenue_bridge) ? (totals.revenue_bridge as Array<{ label?: string; amount?: number }>) : [];
    if (footed.length > 0) {
      // One footed bridge built by the backend: every step is signed and the last line is the canonical figure.
      return footed.filter((step) => step.label && Number.isFinite(Number(step.amount))).map((step) => [String(step.label), Number(step.amount)] as [string, number | string]);
    }
    const entries = [
      ["Gross", totals.gross_sales_value ?? totals.raw_normalized_total],
      ["Deduplicated", totals.after_deduplication_total],
      ["Quarantined", totals.quarantined_metric_value],
      ["Matched Returns", totals.matched_returns_value],
      ["Unmatched Credits", totals.unmatched_returns_value],
      [String(totals.primary_revenue_label || "Net Revenue"), totals.primary_revenue_value ?? totals.net_revenue_value ?? totals.all_eligible_revenue],
    ].filter(([, value]) => value !== undefined && value !== null);
    return entries as Array<[string, number | string]>;
  }, [run]);
  // Currency comes from the run metadata (declared via DATAPILOT_CURRENCY or inferred from the data), never a hard-coded "$".
  const bridgeCurrencyCode = String(dashboardPayload?.metadata.currency_code || run?.currency?.code || "").toUpperCase();
  const bridgeCurrencySymbol = dashboardPayload?.metadata.currency_symbol || run?.currency?.symbol || CURRENCY_SYMBOLS[bridgeCurrencyCode] || "";
  const qualityBadge: NonNullable<Run["quality_badge"]> = run?.quality_badge
    ?? (["PASS", "GREEN"].includes(String(run?.gate_status || "").trim().toUpperCase())
      ? { status: "PASS", label: "Quality gate passed", reasons: [] }
      : { status: "REVIEW", label: `Quality: ${run?.gate_status ?? "UNKNOWN"}`, reasons: [] });
  const factSchemaTable = schema?.tables?.find((table) => table.name === schema.factTable);
  const profiledColumnCount = schema?.cleanedColumnCount
    ?? factSchemaTable?.columns?.filter((column) => !isInternalFieldName(column.name)).length
    ?? 0;

  const totalBytes = files.reduce((total, file) => total + file.size, 0);
  const tooLarge = files.some((file) => file.size > 200 * 1024 * 1024);
  const activeFile = files[Math.min(activeFileIndex, Math.max(0, files.length - 1))];

  // High-signal dimension drivers: prioritize full-dataset SUM(primary_metric) over 2..50 cardinality dimensions.
  const categoryChartData = useMemo(() => {
    const truncateLabel = (txt: string, maxLen = 20) => (txt.length > maxLen ? txt.slice(0, maxLen - 1) + "…" : txt);
    const primaryMetricLabel = dashboardPayload?.kpis?.[0]?.label
      || prettify(String((dashboardData?.relational_analysis?.kpis as Record<string, unknown> | undefined)?.primary_measure || "Value"));

    // 1. Authoritative full-dataset structured dashboard payload
    if (dashboardPayload?.charts?.length) {
      const validDimCharts = dashboardPayload.charts.filter(
        (c) => !c.key.includes("trend") && Array.isArray(c.labels) && c.labels.length >= 2 && c.values?.length >= 2,
      );
      const segChart = validDimCharts.find((c) => !c.key.includes("volume_breakdown") && /category/i.test(`${c.key} ${c.dimension || ""} ${c.title || ""}`))
        || validDimCharts.find((c) => !c.key.includes("volume_breakdown"))
        || validDimCharts[0];
      if (segChart) {
        const dimMeta = dashboardPayload.filters.dimensions.find((d) => d.key === segChart.dimension);
        const dimLabel = dimMeta?.label || prettify(String(segChart.dimension || "Segment"));
        const rows = segChart.labels.map((label, idx) => ({
          name: String(label),
          shortName: truncateLabel(String(label)),
          value: Number(segChart.values[idx] || 0),
        })).sort((a, b) => b.value - a.value).slice(0, 10);
        const total = segChart.total_value > 0 ? segChart.total_value : rows.reduce((s, r) => s + Math.max(0, r.value), 0);
        const primaryKpiMeta = dashboardPayload.kpis?.find((item) => item.key === "primary_metric") || dashboardPayload.kpis?.[0];
        const isMeanAgg = primaryKpiMeta?.aggregation === "mean";
        return rows.map((row) => ({
          ...row,
          share: !isMeanAgg && total > 0 ? (row.value / total) * 100 : 0,
          dimension: dimLabel,
          total,
          metricLabel: primaryMetricLabel,
          isCount: false,
        }));
      }
    }

    // 2. Full-dataset DuckDB relational breakdown
    const relSeg = dashboardData?.relational_analysis?.queries?.find((q) => q.id === "segment_breakdown" && q.rows?.length >= 2);
    if (relSeg) {
      const dimLabel = prettify(relSeg.title.match(/\bby\s+(.+)$/i)?.[1] || "Segment");
      const rows = relSeg.rows
        .map((row) => ({
          name: String(row.segment ?? row.dimension ?? "").trim(),
          value: finiteNumber(row.total ?? row.value) ?? 0,
        }))
        .filter((r) => Boolean(r.name))
        .sort((a, b) => b.value - a.value)
        .slice(0, 10);
      const total = rows.reduce((s, r) => s + Math.max(0, r.value), 0);
      if (rows.length >= 2) {
        return rows.map((row) => ({
          ...row,
          shortName: truncateLabel(row.name),
          share: total > 0 ? (row.value / total) * 100 : 0,
          dimension: dimLabel,
          total,
          metricLabel: primaryMetricLabel,
          isCount: false,
        }));
      }
    }

    // 3. Bounded fallback from preview rows: enforce 2..50 distinct values, exclude free_text/IDs, sum primary metric
    if (!preview?.rows || !preview.rows.length) return [];
    const schemaCols = schema?.tables?.flatMap((table) => table.columns || []) || [];
    const numericMetricCol = preview.columns.find((col) => {
      if (isInternalFieldName(col) || isIdentifierFieldName(col)) return false;
      const sc = schemaCols.find((c) => c.name === col);
      const role = String(sc?.semantic_role || "").toLowerCase();
      return (role.includes("measure") || /revenue|sales|amount|gmv|total|profit|mrr|arr|value|price/i.test(col))
        && preview.rows.some((r) => finiteNumber(r[col]) !== null);
    });

    const candidates = preview.columns
      .filter((column) => !isInternalFieldName(column) && !isIdentifierFieldName(column))
      .map((name) => {
        const schemaColumn = schemaCols.find((column) => column.name === name);
        const role = String(schemaColumn?.semantic_role || "").toLowerCase();
        if (role === "identifier" || role === "internal_metadata" || role === "free_text" || role === "pii" || role === "sensitive" || role === "datetime" || role.includes("measure") || role.includes("metric") || role === "numeric" || role === "currency") return null;
        if (schemaColumn?.distinct_count != null && (schemaColumn.distinct_count < 2 || schemaColumn.distinct_count > 50)) return null;
        const values = preview.rows.map((row) => String(row[name] ?? "").trim()).filter(Boolean);
        const numericCount = values.filter((v) => /^[+-]?\d+(?:\.\d+)?$/.test(v)).length;
        if (values.length > 0 && numericCount / values.length >= 0.8) return null;
        const distinct = new Set(values);
        const cardinality = schemaColumn?.distinct_count ?? distinct.size;
        if (cardinality < 2 || cardinality > 50 || distinct.size < 2) return null;
        const sums = new Map<string, number>();
        preview.rows.forEach((row) => {
          const k = String(row[name] ?? "").trim();
          if (!k) return;
          const v = numericMetricCol ? (finiteNumber(row[numericMetricCol]) ?? 0) : 1;
          sums.set(k, (sums.get(k) || 0) + v);
        });
        const total = [...sums.values()].reduce((a, b) => a + b, 0);
        const counts = new Map<string, number>();
        values.forEach((val) => counts.set(val, (counts.get(val) || 0) + 1));
        const entropy = [...counts.values()].reduce((score, c) => {
          const p = c / Math.max(1, values.length);
          return score - p * Math.log(p);
        }, 0);
        return { name, sums, total, entropy, cardinality };
      })
      .filter((item): item is NonNullable<typeof item> => item !== null)
      .sort((left, right) => right.entropy - left.entropy || left.cardinality - right.cardinality);
    const selected = candidates[0];
    if (!selected) return [];
    return [...selected.sums.entries()]
      .map(([name, val]) => ({
        name,
        shortName: truncateLabel(name),
        value: val,
        share: selected.total > 0 ? (val / selected.total) * 100 : 0,
        dimension: prettify(selected.name),
        total: selected.total,
        metricLabel: numericMetricCol ? prettify(numericMetricCol) : "Rows",
        isCount: !numericMetricCol,
      }))
      .sort((a, b) => b.value - a.value)
      .slice(0, 10);
  }, [dashboardPayload, dashboardData, preview, schema]);

  return (
    <div className="app-shell" data-theme={themeMode}>
      {/* ── Left Icon Rail Sidebar ── */}
      <aside className="sidebar icon-rail" aria-label="Main Navigation">
        <div className="rail-brand">
          <div className="brand-mark" title="DataPilot AI"><Sparkles size={18} /></div>
        </div>
        <nav className="rail-nav">
          {sidebarNavItems.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                title={item.label}
                aria-label={item.label}
                aria-current={view === item.id ? "page" : undefined}
                className={"rail-btn" + (view === item.id ? " active" : "")}
                onClick={() => setView(item.id)}
              >
                <Icon size={18} />
              </button>
            );
          })}
        </nav>
      </aside>

      {/* ── Main Workspace Column ── */}
      <div className="main-column">
        {/* ── Top Bar ── */}
        <header className="topbar">
          <div className="breadcrumbs">
            <span>Workspace</span>
            <span className="crumb-sep">/</span>
            <strong>{run ? (run.joined_dataset?.file?.replace(".csv", "") || "retail_demo") : "workspace"}</strong>
            <span className="crumb-sep">/</span>
            <span>{run ? run.run_id : "no active run"}</span>
          </div>

          <div className="topbar-right">
            <button className="ask-ai-trigger" type="button" onClick={() => setAskOpen(true)}>
              <Sparkles size={14} /><span>Ask AI</span>
            </button>
            <button
              className="theme-toggle"
              type="button"
              onClick={() => setThemeMode(themeMode === "dark" ? "light" : "dark")}
              aria-label={themeMode === "dark" ? "Switch to light day mode" : "Switch to dark mode"}
              title={themeMode === "dark" ? "Light day mode" : "Dark mode"}
            >
              {themeMode === "dark" ? <Sun size={15} /> : <Moon size={15} />}
              <span>{themeMode === "dark" ? "Light mode" : "Dark mode"}</span>
            </button>
            <span className={"connection pill-engine" + (offline ? " offline" : "")}>
              <i style={{ background: offline ? "var(--accent-warning)" : "var(--accent-primary)" }} />
              {offline ? "Engine Offline" : "DuckDB Engine Ready"}
            </span>
            <span className={"connection pill-llm" + (!health?.llm_configured ? " offline" : "")}>
              <i style={{ background: health?.llm_configured ? "var(--accent-primary)" : "var(--accent-warning)" }} />
              {health?.llm_configured
                ? `LLM Connected (${health.ask_ai_provider || health.llm_provider}${(health.ask_ai_model || health.llm_model) ? ` · ${health.ask_ai_model || health.llm_model}` : ""})`
                : "Deterministic Mode"}
            </span>
            <div className="avatar avatar-top" title="DataPilot AI User">DP</div>
          </div>
        </header>

        <main className="page-content">
          {offline && <Notice tone="error" message="The DataPilot API is not responding at the configured API endpoint. Check the VITE_API_URL setting and restart the app." />}
          {error && <Notice tone="error" message={error} onClose={() => setError("")} />}

          {/* ── Upload Card / Drawer ── */}
          {showUpload && (
            <Card className="upload-card">
              <div className="upload-head">
                <div className="upload-title">
                  <div className="title-icon"><Upload size={17} /></div>
                  <div>
                    <h2>Start Analysis with Your Data</h2>
                    <p>Choose a folder, ZIP archive, or multiple CSV/Excel/Parquet files. Single-action flow: click "Run analysis" to upload and execute.</p>
                  </div>
                </div>
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <Badge>{files.length} selected</Badge>
                  {run && (
                    <button className="icon-button" onClick={() => setShowUpload(false)} title="Close upload drawer">
                      <X size={15} />
                    </button>
                  )}
                </div>
              </div>

              <div
                className={"dropzone" + (drag ? " drag-active" : "")}
                aria-busy={busy || uploading}
                onDragEnter={(event) => { event.preventDefault(); setDrag(true); }}
                onDragOver={(event) => event.preventDefault()}
                onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget as Node)) setDrag(false); }}
                onDrop={onDrop}
              >
                <div className="drop-icon"><FileSpreadsheet size={23} /></div>
                <div className="drop-copy">
                  <strong>{drag ? "Drop files to add them" : "Drag files here to add them"}</strong>
                  <small>CSV · Excel (.xlsx, .xls) · JSON · ZIP archives · Parquet · SQLite · TSV</small>
                </div>
                <div className="drop-actions">
                  <Button variant="secondary" onClick={() => void chooseFolder()} disabled={busy || uploading || readingFolder}>
                    <FolderOpen size={15} />{readingFolder ? "Reading folder…" : "Choose folder"}
                  </Button>
                  <Button variant="outline" onClick={() => fileRef.current?.click()} disabled={busy || uploading}>
                    <Upload size={15} />Browse files
                  </Button>
                </div>
              </div>
              <input ref={fileRef} className="sr-only" type="file" multiple accept={supported} onChange={onInput} />

              {files.length > 0 && (
                <div className="file-queue">
                  <div className="queue-header">
                    <strong>{files.length} selected tables and files</strong>
                    <button className="text-button" onClick={() => { setFiles([]); setActiveFileIndex(0); setRunMessage(""); }} disabled={busy || uploading}>Remove all</button>
                  </div>
                  <nav className="file-navigation" role="tablist" aria-label="Selected input files">
                    {files.map((file, index) => (
                      <button
                        type="button"
                        role="tab"
                        aria-selected={activeFileIndex === index}
                        className={activeFileIndex === index ? "file-nav-item active" : "file-nav-item"}
                        key={localPath(file) + file.size + file.lastModified}
                        title={localPath(file)}
                        onClick={() => setActiveFileIndex(index)}
                      >
                        <i>{String(index + 1).padStart(2, "0")}</i><span>{file.name}</span>
                      </button>
                    ))}
                  </nav>
                  {activeFile && (
                    <div className="queue-row queue-selected-file">
                      <span className="file-ext">{ext(activeFile.name).slice(1, 5).toUpperCase()}</span>
                      <span className="queue-name">
                        <strong>{activeFile.name}</strong>
                        <small>{localPath(activeFile)}</small>
                      </span>
                      <small>{size(activeFile.size)}</small>
                      <button
                        className="icon-button"
                        onClick={() => {
                          const index = files.indexOf(activeFile);
                          setFiles((current) => current.filter((item) => item !== activeFile));
                          setActiveFileIndex(Math.max(0, Math.min(index, files.length - 2)));
                        }}
                        disabled={busy || uploading}
                        aria-label={"Remove " + activeFile.name}
                      >
                        <X size={14} />
                      </button>
                    </div>
                  )}
                  <div className="queue-foot">{files.length} files · {size(totalBytes)} total <span>200 MB per file · 1 GB per run</span></div>
                </div>
              )}

              <div className="business-defs-box" style={{ marginBottom: 12, padding: "10px 12px", borderRadius: 10, border: "1px solid var(--border, #2e3440)" }}>
                <button
                  type="button"
                  className="text-button"
                  onClick={() => setShowDefinitions((prev) => !prev)}
                  style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}
                >
                  {showDefinitions ? "Hide Business Definitions & Data Dictionary" : "Configure Business Definitions & Data Dictionary (Optional)"}
                </button>
                {showDefinitions && (
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: 10, marginTop: 10 }}>
                    <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                      <span>Fiscal Year Start</span>
                      <select value={fyStartMonth} onChange={(e) => setFyStartMonth(Number(e.target.value))}>
                        <option value={1}>January (Calendar Year)</option>
                        <option value={4}>April (India / UK / JP FY)</option>
                        <option value={7}>July</option>
                        <option value={10}>October</option>
                      </select>
                    </label>
                    <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                      <span>Accounting Basis</span>
                      <select value={accountingBasis} onChange={(e) => setAccountingBasis(e.target.value as "auto" | "accrual" | "cash")}>
                        <option value="auto">Auto (Event date)</option>
                        <option value="accrual">Accrual (Order / Invoice)</option>
                        <option value="cash">Cash (Settlement / Payment)</option>
                      </select>
                    </label>
                    <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                      <span>Ambiguous Dates (03/04)</span>
                      <select value={dateOrder} onChange={(e) => setDateOrder(e.target.value as "fail_closed" | "DMY" | "MDY")}>
                        <option value="fail_closed">Fail-Closed (Flag tie)</option>
                        <option value="DMY">DD/MM/YYYY (Day-first)</option>
                        <option value="MDY">MM/DD/YYYY (Month-first)</option>
                      </select>
                    </label>
                    <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                      <span>Currency Override</span>
                      <input type="text" maxLength={3} placeholder="Auto (e.g. INR, USD)" value={currencyOverride} onChange={(e) => setCurrencyOverride(e.target.value)} />
                    </label>
                    <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                      <span>SCD Type 2 History</span>
                      <select value={scd2Mode} onChange={(e) => setScd2Mode(e.target.value as "current_only" | "disabled")}>
                        <option value="current_only">Active / Current only</option>
                        <option value="disabled">Include historical versions</option>
                      </select>
                    </label>
                    <label style={{ gridColumn: "1 / -1", display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                      <span>Column Alias / Data Dictionary JSON (for cryptic ERP fields like Z_AMT_04, KUNNR)</span>
                      <textarea
                        rows={2}
                        placeholder='{"Z_AMT_04": {"label": "Net Revenue", "role": "metric", "unit": "currency:INR", "aggregation": "sum"}}'
                        value={dictJsonText}
                        onChange={(e) => setDictJsonText(e.target.value)}
                      />
                    </label>
                  </div>
                )}
              </div>

              <div className="run-row">
                <span><ShieldCheck size={14} /> Local-first DuckDB processing <i /> Multi-table automated star-schema</span>
                <Button variant="primary" onClick={startAnalysis} disabled={!files.length || busy || uploading || tooLarge}>
                  {uploading ? <><LoaderCircle className="spin" size={16} />Uploading {uploadPct ?? 0}%</> : busy ? <><LoaderCircle className="spin" size={16} />Analyzing...</> : <>Run analysis <ArrowRight size={15} /></>}
                </Button>
              </div>

              {busy && (
                <div className="run-progress">
                  <ProgressBar value={uploading ? uploadPct ?? 0 : 100} label={uploading ? "Uploading selected files to the local agent..." : runMessage} />
                </div>
              )}
            </Card>
          )}

          {run ? (
            <>
              {/* ── Hero Header ── */}
              <div className="hero-header">
                <div className="hero-header-top">
                  <span className="hero-label">ANALYSIS COMPLETE</span>
                  <div className="hero-actions">
                    <button className="hero-btn hero-btn-new" onClick={() => { setShowUpload(!showUpload); setView("overview"); }}>
                      <Plus size={14} />New analysis
                    </button>
                  </div>
                </div>

                <div className="hero-main-row">
                  <div className="hero-left">
                    <h1 className="hero-title">
                      {run.joined_dataset?.file?.replace(".csv", "").replace(/_/g, " ") || run.run_id.replace("run_", "Run ")}
                    </h1>
                    <div className="hero-stats">
                      <span className="hero-stat-pill">{run.table_count} {run.table_count === 1 ? "table" : "tables"}</span>
                      <span className="hero-stat-pill">{n(run.rows_in)} rows received</span>
                      <span className="hero-stat-pill">{n(run.rows_kept)} kept</span>
                      {run.population_funnel?.eligible_orders != null && (
                        <span className="hero-stat-pill">{n(run.population_funnel.eligible_orders)} eligible orders</span>
                      )}
                      <span className="hero-stat-pill">{run.files.length} deliverables</span>
                    </div>
                  </div>

                  <div className="hero-btns">
                    <button
                      className={`hero-action-btn ${qualityBadge.status === "PASS" ? "hero-action-green" : "hero-action-amber"}`}
                      onClick={() => setView("overview")}
                      title={qualityBadge.reasons.length ? qualityBadge.reasons.join(" · ") : "Pipeline gate, QA audit and data-quality scorecard all pass"}
                    >
                      {qualityBadge.status === "PASS" ? <Check size={14} /> : <AlertCircle size={14} />}
                      {qualityBadge.label}
                    </button>

                    <button className="hero-action-btn hero-action-outline" onClick={() => setView("dashboard")} title="View Interactive Dynamic Dashboard">
                      <BarChart3 size={14} />View Dashboard
                    </button>

                    <button className="hero-action-btn hero-action-outline" onClick={() => setView("deliverables")}>
                      <Mail size={14} />Email report
                    </button>

                    <button
                      type="button"
                      className="hero-action-btn hero-action-purple"
                      onClick={() => void authorizedDownload(apiUrl(`/api/runs/${encodeURIComponent(run.run_id)}/archive`), `${run.run_id}_deliverables.zip`)}
                    >
                      <ArrowDownToLine size={14} />Download all (.zip)
                    </button>
                  </div>
                </div>
              </div>

              {/* ── Agent Pipeline Stage Tracker ── */}
              <div className="pipeline-tracker">
                <div className="pipeline-header">
                  <span className="pipeline-title">Agent pipeline</span>
                  <span className="pipeline-sub">all {dynamicPipelineStages.length} stages finished</span>
                </div>
                <div className="pipeline-steps">
                  {dynamicPipelineStages.map((stage, index) => {
                    const StageIcon = stage.icon;
                    return (
                      <div key={stage.id} className="pipeline-step-wrap">
                        <div className="pipeline-step done">
                          <div className="pipeline-circle">
                            <StageIcon size={14} />
                          </div>
                          <span className="pipeline-step-label">{stage.label}</span>
                          <span className="pipeline-step-sub">{stage.sub}</span>
                          <span className="pipeline-badge">✓ done</span>
                        </div>
                        {index < dynamicPipelineStages.length - 1 && <div className="pipeline-connector" />}
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* ── KPI cards: two run-health cards + cards derived from this dataset ── */}
              <div className="kpi-grid">
                <KpiCard
                  label="TOTAL ROWS"
                  value={n(run.rows_kept)}
                  note={`of ${n(run.rows_in)} received`}
                  accent="purple"
                />
                <KpiCard
                  label="RETENTION"
                  value={pct(run.analytical_retention ?? run.retention)}
                  note={
                    (run.quarantined_rows ?? 0) > 0
                      ? `${pct(run.ingestion_retention ?? 1)} ingestion · ${n(run.quarantined_rows)} excluded (gate ≥ ${pct(run.minimum_retention ?? 0.8)})`
                      : `gate ≥ ${pct(run.minimum_retention ?? 0.8)}`
                  }
                  tooltip={run.population_funnel?.note || ((run.quarantined_rows ?? 0) > 0
                    ? `${n(run.population_funnel?.raw_orders ?? run.rows_in)} raw -> ${n(run.population_funnel?.eligible_orders ?? run.rows_kept)} eligible (${n(run.quarantined_rows)} excluded)`
                    : undefined)}
                  accent="green"
                  donut={run.analytical_retention ?? run.retention}
                />
                {joinCount > 0 && (
                  <KpiCard
                    label="JOIN STATUS"
                    value={`${joinCount} joined`}
                    note={`${joinCount} keys validated`}
                    accent="cyan"
                  />
                )}
                {datasetKpiCards.map((card, index) => (
                  <KpiCard
                    key={card.key}
                    label={card.label.toUpperCase()}
                    value={formatJoinedKpiDisplay(card, run?.currency?.code)}
                    note={card.note || "from the final dataset"}
                    accent={["amber", "blue", "cyan", "purple"][index % 4]}
                  />
                ))}
              </div>

              {/* ── Navigation Tabs ── */}
              <div className="tabs" role="tablist">
                {sidebarNavItems.map((item) => (
                  <button
                    key={item.id}
                    role="tab"
                    aria-selected={view === item.id}
                    className={"tab" + (view === item.id ? " selected" : "")}
                    onClick={() => setView(item.id)}
                  >
                    <item.icon size={14} />
                    <span>{item.label}</span>
                  </button>
                ))}
              </div>

              {/* ── VIEW: Overview ── */}
              {view === "overview" && (
                <>
                  <div className="overview-profile-grid">
                    <Card className="overview-profile-card">
                      <PanelTitle title="Dataset Profile" subtitle="Verified scope & data completeness" icon={<Database size={15} />} />
                      <div className="overview-fact-pills">
                        <span><strong>{n(run.table_count)}</strong> {run.table_count === 1 ? "table" : "tables"}</span>
                        <span><strong>{n(profiledColumnCount)}</strong> business columns</span>
                        <span><strong>{n(run.rows_in)}</strong> source rows</span>
                        <span><strong>{n(run.rows_kept)}</strong> clean records ({pct(run.analytical_retention ?? run.retention)})</span>
                        {(run.quarantined_rows ?? 0) > 0 && (
                          <span><strong>{n(run.quarantined_rows)}</strong> quarantined</span>
                        )}
                      </div>
                      {run.population_funnel?.note && (
                        <p className="field-hint" style={{ marginTop: 10, marginBottom: 0 }}>{run.population_funnel.note}</p>
                      )}
                    </Card>
                    <Card className="overview-profile-card">
                      <PanelTitle title="Analytical Configuration" subtitle="Primary grain, currency & model structure" icon={<Network size={15} />} />
                      <div className="overview-fact-pills">
                        <span><strong>{schema?.factTable ? prettify(schema.factTable) : "Primary Dataset"}</strong> core table</span>
                        <span><strong>{run.currency?.code || "Numeric"}</strong> {run.currency?.symbol ? `(${run.currency.symbol})` : "units"}</span>
                        {joinCount > 0 && <span><strong>{n(joinCount)}</strong> relational joins</span>}
                        {run.joined_dataset?.grain && <span><strong>{run.joined_dataset.grain}</strong> grain</span>}
                      </div>
                    </Card>
                  </div>
                  <Card className="top-insights-card">
                    <div className="top-insights-heading"><div><span className="eyebrow">EXECUTIVE BRIEF</span><h2>Executive Summary &amp; Key Findings</h2></div><span>{topInsights.length} findings</span></div>
                    <p className="executive-summary-lead">
                      {topInsights[0]
                        ? renderInsightHighlights(topInsights[0], run.currency?.code)
                        : (
                          <>
                            This analysis evaluates <strong>{n(run.rows_kept)}</strong> verified records
                            {datasetKpiCards[0] ? <> totaling <strong>{formatJoinedKpiDisplay(datasetKpiCards[0], run?.currency?.code)}</strong> in {datasetKpiCards[0].label.toLowerCase()}</> : null}
                            {categoryChartData[0] ? <>, with <strong>{categoryChartData[0].name}</strong> leading {categoryChartData[0].dimension.toLowerCase()} at <strong>{categoryChartData[0].share.toFixed(1)}%</strong></> : null}.
                          </>
                        )}
                    </p>
                    {topInsights.length > 1 ? (
                      <ul>
                        {(showAllInsights ? topInsights.slice(1) : topInsights.slice(1, 5)).map((insight) => (
                          <li key={insight}>{renderInsightHighlights(insight, run.currency?.code)}</li>
                        ))}
                      </ul>
                    ) : topInsights.length === 1 ? null : (
                      <p>Key drivers and quality metrics are summarized below across {n(run.rows_kept)} clean records.</p>
                    )}
                    {topInsights.length > 5 && <button className="insights-expand" type="button" aria-expanded={showAllInsights} onClick={() => setShowAllInsights((value) => !value)}>{showAllInsights ? "Show fewer findings" : `Show all ${topInsights.length} findings`}</button>}
                  </Card>
                  {/* Charts Grid */}
                  <div className="charts-grid">
                    {/* Left Chart: Table Retention / Kept Rows */}
                    <Card className="panel">
                      <PanelTitle
                        title={isSingleTable ? "Data Cleaning & Quarantine Waterfall" : "Dataset rows & retention"}
                        subtitle={isSingleTable ? "Source rows through deduplication, quarantine, and retention" : "Retention quality across source tables"}
                        icon={<BarChart3 size={16} />}
                      />
                      <div className="chart" style={{ height: isSingleTable ? 248 : Math.max(248, tableRetentionChartData.length * 29) }}>
                        {isSingleTable ? (
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={cleaningWaterfallData} layout="vertical" margin={{ top: 8, right: 24, left: 8, bottom: 6 }}>
                              <CartesianGrid stroke="var(--border-subtle)" horizontal={false} />
                              <XAxis type="number" domain={[0, "dataMax"]} tick={{ fill: "var(--text-secondary)", fontSize: 10 }} tickFormatter={(v) => formatAnalyticValue(Number(v))} axisLine={false} tickLine={false} />
                              <YAxis type="category" dataKey="stage" interval={0} tick={{ fill: "var(--text-primary)", fontSize: 10.5 }} axisLine={false} tickLine={false} width={150} />
                              <Tooltip
                                contentStyle={{ background: "var(--bg-elevated)", border: "1px solid var(--border-subtle)", borderRadius: 8, color: "var(--text-primary)", fontSize: 11.5 }}
                                formatter={(value: number | string | Array<number | string> | undefined) => {
                                  const range = Array.isArray(value) ? value.map(Number) : [];
                                  return [n(range.length === 2 ? Math.abs(range[1] - range[0]) : value), "Rows"];
                                }}
                              />
                              <Bar dataKey="range" radius={[0, 5, 5, 0]} maxBarSize={18}>
                                {cleaningWaterfallData.map((_, index) => (
                                  <Cell
                                    key={index}
                                    fill={index === 0 ? "#8b7cf6" : index === cleaningWaterfallData.length - 1 ? "#22c55e" : index === 1 ? "#38bdf8" : "#f59e0b"}
                                    stroke="rgba(255,255,255,0.35)"
                                    strokeWidth={1}
                                  />
                                ))}
                              </Bar>
                            </BarChart>
                          </ResponsiveContainer>
                        ) : (
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={tableRetentionChartData} layout="vertical" margin={{ top: 8, right: 24, left: 10, bottom: 6 }}>
                              <CartesianGrid stroke="var(--border-subtle)" horizontal={false} />
                              <XAxis type="number" domain={[0, 100]} tick={{ fill: "var(--text-secondary)", fontSize: 10 }} axisLine={false} tickLine={false} tickFormatter={(v) => `${v}%`} />
                              <YAxis type="category" dataKey="shortTable" interval={0} tick={{ fill: "var(--text-primary)", fontSize: 10 }} axisLine={false} tickLine={false} width={170} />
                              <Tooltip
                                contentStyle={{ background: "var(--bg-elevated)", border: "1px solid var(--border-subtle)", borderRadius: 8, color: "var(--text-primary)", fontSize: 11.5 }}
                                labelFormatter={(_label, items) => String(items?.[0]?.payload?.table || _label || "")}
                                formatter={(val: number | string | Array<number | string> | undefined, _name: string | undefined, item: { payload?: { keptRows?: number; rawRows?: number } } | undefined) => [
                                  `${val}% (${n(item?.payload?.keptRows ?? 0)} / ${n(item?.payload?.rawRows ?? 0)} rows)`,
                                  "Retention rate",
                                ]}
                              />
                              <Bar dataKey="retainedPct" isAnimationActive={false} radius={[0, 4, 4, 0]} maxBarSize={18}>
                                {tableRetentionChartData.map((_, index) => (
                                  <Cell key={index} fill={regionColors[index % regionColors.length]} />
                                ))}
                              </Bar>
                            </BarChart>
                          </ResponsiveContainer>
                        )}
                      </div>
                    </Card>

                    {/* Right Chart: High-Signal Top Dimension Drivers (SUM of primary metric) */}
                    <Card className="panel">
                      <PanelTitle
                        title={categoryChartData.length > 0 ? `Top Dimension Drivers · ${categoryChartData[0].dimension}` : isSingleTable ? "Top Dimension Drivers" : "Table row comparison"}
                        subtitle={categoryChartData.length > 0
                          ? `Top ${categoryChartData.length} by ${categoryChartData[0].metricLabel} (${formatAnalyticValue(categoryChartData[0].total, categoryChartData[0].isCount ? "" : String(run.currency?.symbol || ""))})`
                          : isSingleTable ? "Primary categorical breakdown by business metric" : "Cleaned vs input rows"}
                        icon={<BarChart3 size={16} />}
                      />
                      <div className="chart" style={{ height: 248 }}>
                        {categoryChartData.length > 0 ? (
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={categoryChartData} layout="vertical" margin={{ top: 8, right: 24, left: 6, bottom: 6 }}>
                              <CartesianGrid stroke="var(--border-subtle)" horizontal={false} />
                              <XAxis
                                type="number"
                                tick={{ fill: "var(--text-secondary)", fontSize: 10 }}
                                tickFormatter={(v) => formatAnalyticValue(Number(v), categoryChartData[0]?.isCount ? "" : String(run.currency?.symbol || ""))}
                                axisLine={false}
                                tickLine={false}
                              />
                              <YAxis type="category" dataKey="shortName" interval={0} tick={{ fill: "var(--text-primary)", fontSize: 10.5 }} axisLine={false} tickLine={false} width={132} />
                              <Tooltip
                                contentStyle={{ background: "var(--bg-elevated)", border: "1px solid var(--border-subtle)", borderRadius: 8, color: "var(--text-primary)", fontSize: 11.5 }}
                                labelFormatter={(_label, items) => String(items?.[0]?.payload?.name || _label || "")}
                                formatter={(value: number | string | Array<number | string> | undefined, _name: string | undefined, item: { payload?: { share?: number; metricLabel?: string; isCount?: boolean } } | undefined) => [
                                  `${formatAnalyticValue(Number(value), item?.payload?.isCount ? "" : String(run.currency?.symbol || ""))} (${Number(item?.payload?.share || 0).toFixed(1)}% share)`,
                                  item?.payload?.metricLabel || "Value",
                                ]}
                              />
                              <Bar dataKey="value" radius={[0, 5, 5, 0]} maxBarSize={18}>
                                {categoryChartData.map((_, index) => (
                                  <Cell key={index} fill={regionColors[index % regionColors.length]} />
                                ))}
                              </Bar>
                            </BarChart>
                          </ResponsiveContainer>
                        ) : isSingleTable ? (
                          <div className="chart-empty-state">No eligible categorical dimension (2–50 segments) is available for breakdown.</div>
                        ) : (
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={tableRetentionChartData} layout="vertical" margin={{ top: 8, right: 20, left: 12, bottom: 6 }}>
                              <CartesianGrid stroke="var(--border-subtle)" horizontal={false} />
                              <XAxis type="number" tick={{ fill: "var(--text-secondary)", fontSize: 10 }} tickFormatter={(v) => formatAnalyticValue(Number(v))} axisLine={false} tickLine={false} />
                              <YAxis type="category" dataKey="table" tick={{ fill: "var(--text-primary)", fontSize: 10.5 }} axisLine={false} tickLine={false} width={120} />
                              <Tooltip
                                contentStyle={{ background: "var(--bg-elevated)", border: "1px solid var(--border-subtle)", borderRadius: 8, color: "var(--text-primary)", fontSize: 11.5 }}
                                formatter={(v: number | string | Array<number | string> | undefined) => [n(v), "Cleaned rows"]}
                              />
                              <Bar dataKey="keptRows" radius={[0, 5, 5, 0]} maxBarSize={18}>
                                {tableRetentionChartData.map((_, index) => (
                                  <Cell key={index} fill={regionColors[index % regionColors.length]} />
                                ))}
                              </Bar>
                            </BarChart>
                          </ResponsiveContainer>
                        )}
                      </div>
                    </Card>
                  </div>
                  {reconciliationBridge.length > 0 && (
                    <Card className="panel reconciliation-bridge-card">
                      <PanelTitle title="Reconciliation Bridge" subtitle="Source-to-net metric tie-out from the run audit" icon={<Network size={16} />} />
                      <div className="reconciliation-bridge-steps">
                        {reconciliationBridge.map(([label, value], index) => (
                          <div className="reconciliation-bridge-step" key={label}>
                            <span>{label}</span>
                            <strong>{formatBridgeCurrency(value, bridgeCurrencyCode, bridgeCurrencySymbol)}</strong>
                            {index < reconciliationBridge.length - 1 && <ArrowRight size={14} aria-hidden="true" />}
                          </div>
                        ))}
                      </div>
                    </Card>
                  )}

                  {/* Visual Analysis Artifacts if any */}
                  {exportsArePending(run.exports_status) && <ExportProgressBanner />}
                  {chartFiles.length > 0 && (
                    <Card className="panel visual-analysis" style={{ marginBottom: 14 }}>
                      <PanelTitle
                        title="Generated visual charts"
                        subtitle={`${chartFiles.length} analytical visualization(s) generated`}
                        icon={<BarChart3 size={16} />}
                      />
                      <div className="chart-gallery-controls">
                        <div className="chart-filter-pills" role="tablist" aria-label="Chart navigation tabs">
                          {chartGroups.map((group) => {
                            const groupCount = prioritizedChartFiles.filter((file) => chartMatchesGroup(file.name, group)).length;
                            return (
                              <button
                                key={group}
                                type="button"
                                role="tab"
                                className={"chart-filter-pill" + (chartGroup === group ? " selected" : "")}
                                aria-selected={chartGroup === group}
                                onClick={() => { setChartGroup(group); setShowAllCharts(false); }}
                              >{group} ({groupCount})</button>
                            );
                          })}
                        </div>
                        <span>{"Showing " + visibleChartFiles.length + " of " + filteredChartFiles.length}</span>
                      </div>
                      {visibleChartFiles.length > 0 ? (
                        <div className="chart-gallery">
                          {visibleChartFiles.map((file) => {
                            const chartFilename = file.name.split(/[\\/]/).pop() || file.name;
                            return (
                              <button key={file.name} type="button" className="chart-gallery-button" onClick={() => setLightboxChart(file)} aria-label={"Zoom chart " + prettify(chartFilename)}>
                                <RunImage src={imageUrl(run.run_id, chartFilename)} alt={prettify(chartFilename)} ready={exportsAreReady(run.exports_status)} />
                                <span>{prettify(chartFilename.replace(/\.[^.]+$/, ""))}</span>
                              </button>
                            );
                          })}
                        </div>
                      ) : (
                        <p className="dashboard-chart-empty" style={{ minHeight: 72 }}>No charts are available under {chartGroup} for this dataset.</p>
                      )}
                      {filteredChartFiles.length > 6 && (
                        <button type="button" className="chart-gallery-toggle" onClick={() => setShowAllCharts((value) => !value)}>
                          {showAllCharts ? "Show fewer charts" : "Show all charts (" + filteredChartFiles.length + ")"}
                        </button>
                      )}
                    </Card>
                  )}

                  {/* 2-col Bottom: Data Model Diagram + Master Table Preview */}
                  <div className="bottom-grid">
                    <Card className="panel">
                      <div className="panel-title">
                        <div>
                          <h2>Data model</h2>
                          <p>Relationship schema auto-detected from key columns</p>
                        </div>
                        <span className="badge badge-accent">auto-detected</span>
                      </div>
                      <DataModelBox run={run} schema={schema} goModel={() => setView("model")} />
                    </Card>

                    <Card className="panel">
                      <div className="panel-title">
                        <div>
                          <h2>Master analytics table</h2>
                          <p>Cleaned dataset preview</p>
                        </div>
                        <span className="badge badge-good">
                          {preview ? `first ${preview.rows.length} of ${n(preview.total_rows)} rows` : "open Data Preview to load rows"}
                        </span>
                      </div>
                      <MasterTablePreview
                        run={run}
                        csvFiles={csvFiles}
                        selectedFile={previewFile}
                        onSelectFile={(f) => { setPreviewFile(f); setPreviewPage(1); }}
                        preview={preview}
                        busy={previewBusy}
                        goPreview={() => setView("preview")}
                      />
                    </Card>
                  </div>
                </>
              )}

              {/* ── VIEW: Preview ── */}
              {view === "preview" && (
                <PreviewPanel
                  run={run}
                  files={csvFiles}
                  selected={previewFile}
                  setSelected={(value) => { setPreviewFile(value); setPreviewPage(1); setPreview(null); }}
                  preview={preview}
                  busy={previewBusy}
                  page={previewPage}
                  setPage={(value) => { setPreviewPage(value); setPreview(null); }}
                  pageSize={previewPageSize}
                  setPageSize={(value) => { setPreviewPageSize(value); setPreviewPage(1); setPreview(null); }}
                />
              )}

              {/* ── VIEW: Model ── */}
              {view === "model" && <ModelPanel run={run} schema={schema} busy={schemaBusy} />}

              {/* ── VIEW: Dashboard ── */}
              {view === "dashboard" && (
                <DashboardPanel run={run} data={dashboardData} payload={dashboardPayload} payloadError={dashboardPayloadError} busy={dashboardBusy} error={dashboardError} />
              )}

              {/* ── VIEW: Deliverables & Email ── */}
              {view === "deliverables" && (
                <Deliverables
                  run={run}
                  exportsStatus={run.exports_status}
                  recipient={recipient}
                  setRecipient={(value) => {
                    setRecipient(value);
                    if (email.state !== "sending") setEmail({ state: "idle", message: "" });
                  }}
                  email={email}
                  send={sendEmail}
                />
              )}
            </>
          ) : (
            <Welcome health={health} onStartUpload={() => setShowUpload(true)} />
          )}

          <footer className="footer">
            <strong>DataPilot AI</strong>
            <span>Local-first analytics workspace. DuckDB embedded engine & automated semantic model.</span>
            <span>v1.0.0</span>
          </footer>
        </main>
      </div>

      {/* ── Search Modal (Ctrl+K) ── */}
      {showSearchModal && (
        <div className="search-modal-backdrop" onClick={() => setShowSearchModal(false)}>
          <div className="search-modal" onClick={(e) => e.stopPropagation()}>
            <div className="search-modal-header">
              <Search size={16} />
              <input
                ref={searchInputRef}
                className="search-modal-input"
                placeholder="Search tables, columns, deliverables..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
              <button className="icon-button" onClick={() => setShowSearchModal(false)}>
                <X size={15} />
              </button>
            </div>
            <div className="search-modal-results">
              {run && (
                <>
                  <div className="search-results-section">Tables & Datasets</div>
                  {tableRows
                    .filter((t) => t.name.toLowerCase().includes(searchQuery.toLowerCase()))
                    .map((t) => (
                      <div
                        key={t.name}
                        className="search-result-item"
                        onClick={() => {
                          setPreviewFile(`cleaned_${t.name}.csv`);
                          setView("preview");
                          setShowSearchModal(false);
                        }}
                      >
                        <Table2 size={13} />
                        <span><strong>{t.name}</strong> - {n(t.kept)} rows ({pct(t.retention)} retained)</span>
                      </div>
                    ))}

                  <div className="search-results-section" style={{ marginTop: 8 }}>Deliverables & Reports</div>
                  {run.files
                    .filter((f) => f.name.toLowerCase().includes(searchQuery.toLowerCase()))
                    .map((f) => (
                      <div
                        key={f.name}
                        className="search-result-item"
                        onClick={() => {
                          setView("deliverables");
                          setShowSearchModal(false);
                        }}
                      >
                        <FileText size={13} />
                        <span><strong>{f.name}</strong> ({size(f.size)})</span>
                        <button
                          type="button"
                          className="icon-button"
                          onClick={(e) => {
                            e.stopPropagation();
                            void authorizedDownload(fileUrl(run.run_id, f.name), f.name);
                          }}
                          style={{ marginLeft: "auto" }}
                          aria-label={"Download " + f.name}
                        >
                          <ArrowDownToLine size={13} />
                        </button>
                      </div>
                    ))}
                </>
              )}
            </div>
          </div>
        </div>
      )}
      {lightboxChart && run && (
        <div className="chart-lightbox" role="dialog" aria-modal="true" aria-label={prettify(lightboxChart.name)} onClick={() => setLightboxChart(null)}>
          <button className="chart-lightbox-close" type="button" onClick={() => setLightboxChart(null)} aria-label="Close chart preview"><X size={18} /></button>
          <figure onClick={(event) => event.stopPropagation()}>
            <RunImage src={imageUrl(run.run_id, lightboxChart.name)} alt={prettify(lightboxChart.name)} ready={exportsAreReady(run.exports_status)} />
            <figcaption>{prettify(lightboxChart.name.replace(/\.[^.]+$/, ""))}</figcaption>
          </figure>
        </div>
      )}
      <AskAiDrawer
        open={askOpen}
        onClose={() => setAskOpen(false)}
        runId={run?.run_id || null}
        schema={schema}
        onProviderActive={(provider, model) => {
          setHealth((prev) => (prev ? { ...prev, llm_provider: provider, ask_ai_provider: provider, llm_model: model ?? prev.llm_model, ask_ai_model: model ?? prev.ask_ai_model } : prev));
        }}
      />
    </div>
  );
}

export function AskAiDrawer({ open, onClose, runId, schema, onProviderActive }: {
  open: boolean;
  onClose: () => void;
  runId: string | null;
  schema: Schema | null;
  onProviderActive?: (provider: string, model?: string | null) => void;
}) {
  const [question, setQuestion] = useState("");
  const [submittedQuestion, setSubmittedQuestion] = useState("");
  const [progressStage, setProgressStage] = useState("");
  const [streamedText, setStreamedText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [response, setResponse] = useState<AskResponse | null>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const busyRef = useRef(false);
  const currentRunIdRef = useRef(runId);
  currentRunIdRef.current = runId;
  const abortControllerRef = useRef<AbortController | null>(null);
  const answerCache = useRef(new Map<string, AskResponse>());
  const cacheKey = (value: string) => `${runId || ""}\u0000${value.trim().replace(/\s+/g, " ").toLowerCase()}`;
  const columns = useMemo(() => {
    const collected = new Map<string, { name: string; type: string }>();
    (schema?.tables || []).forEach((table) => (table.columns || []).forEach((column) => {
      if (column.name) collected.set(column.name, { name: column.name, type: String(column.type || "") });
    }));
    return [...collected.values()];
  }, [schema]);
  const catalogTables = useMemo(() => {
    const seen = new Set<string>();
    return (schema?.tables || []).flatMap((table) => {
      const name = String(table.name || "").trim();
      const key = name.toLocaleLowerCase();
      if (!name || key === "final_analytics_dataset" || seen.has(key)) return [];
      seen.add(key);
      return [{ name, columnCount: Array.isArray(table.columns) ? table.columns.length : 0 }];
    });
  }, [schema]);
  const safeAskColumns = useMemo(() => columns.filter((column) => {
    const normalized = column.name.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "");
    const tokens = new Set(normalized.split("_"));
    return !["id", "key", "zip", "postal", "prefix", "lat", "latitude", "lng", "lon", "longitude"].some((token) => tokens.has(token))
      && !/(?:id|key)$/.test(normalized);
  }), [columns]);
  const starters = useMemo(() => {
    const serverPrompts = (schema?.suggested_questions || []).map((prompt) => sanitizePromptChip(prompt)).filter(Boolean);
    if (serverPrompts.length) return [...new Set(serverPrompts)].slice(0, 3);
    const measures = safeAskColumns
      .filter((column) => /int|float|double|decimal|numeric|real|number/i.test(column.type))
      .sort((left, right) => {
        const priority = (name: string) => /gmv|revenue|sales/i.test(name) ? 0 : /payment_value/i.test(name) ? 1 : /freight_value/i.test(name) ? 2 : 3;
        return priority(left.name) - priority(right.name);
      });
    const dimensions = safeAskColumns
      .filter((column) => /char|text|string|enum|varchar/i.test(column.type))
      .sort((left, right) => {
        const priority = (name: string) => /payment_(?:method|type)/i.test(name) ? 0 : /categor/i.test(name) ? 1 : /state/i.test(name) ? 2 : 3;
        return priority(left.name) - priority(right.name);
      });
    const prompts: string[] = [];
    const hasOrders = columns.some((column) => /(?:^|_)orders?(?:_|$)/i.test(column.name));
    const revenue = measures.find((column) => /gmv|revenue|sales/i.test(column.name));
    const paymentValue = measures.find((column) => /payment_value/i.test(column.name));
    const paymentMethod = dimensions.find((column) => /payment_(?:method|type)/i.test(column.name));
    const category = dimensions.find((column) => /categor/i.test(column.name));
    if (revenue && hasOrders) prompts.push("What are the total GMV or revenue and total orders?");
    else if (hasOrders) prompts.push("How many distinct orders are in this dataset?");
    if (paymentValue && paymentMethod) prompts.push("Which payment method contributes the most payment value?");
    else if (measures[0] && dimensions[0]) prompts.push(`How does ${measures[0].name.replaceAll("_", " ")} vary by ${dimensions[0].name.replaceAll("_", " ")}?`);
    if (category && revenue) prompts.push(`Which product categories generate the most ${/gmv/i.test(revenue.name) ? "GMV" : "revenue"}?`);
    if (!prompts.length && measures[0]) prompts.push(`What are the total and average values for ${measures[0].name.replaceAll("_", " ")}?`);
    return [...new Set(prompts)].slice(0, 3);
  }, [columns, safeAskColumns, schema?.suggested_questions]);

  useEffect(() => {
    if (!open) return;
    window.setTimeout(() => inputRef.current?.focus(), 60);
    const closeOnEscape = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [open, onClose]);

  useEffect(() => {
    abortControllerRef.current?.abort();
    setQuestion("");
    setSubmittedQuestion("");
    setProgressStage("");
    setStreamedText("");
    setResponse(null);
    setError("");
    answerCache.current.clear();
  }, [runId]);

  const executePrompt = async (promptText: string) => {
    const trimmed = promptText.trim();
    if (!runId) {
      setError("Upload and analyze a dataset before asking a question.");
      return;
    }
    if (trimmed.length < 1 || busyRef.current || busy) return;
    const submittedRunId = runId;
    const key = cacheKey(trimmed);
    setSubmittedQuestion(trimmed);
    const cached = answerCache.current.get(key);
    if (cached) {
      setError("");
      setProgressStage("");
      setStreamedText("");
      setResponse(cached);
      return;
    }
    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;
    busyRef.current = true;
    setBusy(true);
    setError("");
    setResponse(null);
    setStreamedText("");
    setProgressStage("Routing query...");
    try {
      const tableContext = catalogTables.length ? `Available source tables: ${catalogTables.slice(0, 25).map((table) => table.name).join(", ")}. ` : "";
      const columnContext = safeAskColumns.length ? `Available business metrics and dimensions: ${safeAskColumns.map((column) => column.name).join(", ")}` : "";
      const datasetContext = `${tableContext}${columnContext}`.slice(0, 4000);
      const answer = await streamChat<AskResponse>(
        "/api/chat",
        { session_id: runId, question: trimmed, dataset_context: datasetContext },
        {
          onStage: (_stage, msg) => {
            if (currentRunIdRef.current === submittedRunId && msg) setProgressStage(msg);
          },
          onToken: (delta) => {
            if (currentRunIdRef.current === submittedRunId) setStreamedText((prev) => prev + delta);
          },
        },
        { signal: controller.signal, timeoutMs: 48_000 },
      );
      if (currentRunIdRef.current !== submittedRunId) return;
      const safeAnswer: AskResponse = {
        ...answer,
        citations: Array.isArray(answer?.citations) ? answer.citations.filter((citation): citation is string => typeof citation === "string") : [],
        evidence: Array.isArray(answer?.evidence) ? answer.evidence.filter((item) => Boolean(item) && typeof item.id === "string" && typeof item.facts === "object") : [],
        suggested_questions: Array.isArray(answer?.suggested_questions) ? answer.suggested_questions.filter((item): item is string => typeof item === "string") : [],
        charts: Array.isArray(answer?.charts) ? answer.charts : [],
        insights: Array.isArray(answer?.insights) ? answer.insights.filter((item): item is string => typeof item === "string") : [],
      };
      answerCache.current.set(key, safeAnswer);
      const nonLlmProviders = new Set(["local-deterministic", "local-deterministic-sql", "schema-validation", "statistical-guard", "configured provider", "fast-greeting"]);
      if (safeAnswer.provider && !nonLlmProviders.has(safeAnswer.provider)) {
        onProviderActive?.(safeAnswer.provider, safeAnswer.model ?? null);
      }
      setProgressStage("");
      setStreamedText("");
      setResponse(safeAnswer);
      if (answerCache.current.size > 50) {
        const oldest = answerCache.current.keys().next().value;
        if (oldest !== undefined) answerCache.current.delete(oldest);
      }
    } catch (failure) {
      if (currentRunIdRef.current !== submittedRunId) return;
      const message = failure instanceof Error ? failure.message : String(failure);
      setProgressStage("");
      setError(message || "The Ask AI request failed without an error message.");
    } finally {
      abortControllerRef.current = null;
      busyRef.current = false;
      setBusy(false);
    }
  };

  const selectStarter = (prompt: string) => {
    setQuestion(prompt);
    setError("");
    void executePrompt(prompt);
  };

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    await executePrompt(question);
  };

  const stopRequest = () => {
    abortControllerRef.current?.abort();
  };

  if (!open) return null;
  const citedEvidence = response?.evidence.filter((item) => response.citations.includes(item.id)) || [];

  return (
    <div className="ask-ai-layer">
      <button className="ask-ai-backdrop" type="button" aria-label="Close Ask AI" onClick={onClose} />
      <section className="ask-ai-drawer" role="dialog" aria-modal="true" aria-labelledby="ask-ai-title">
        <header className="ask-ai-header">
          <div><span className="eyebrow">DATASET Q&amp;A</span><h2 id="ask-ai-title"><Sparkles size={17} />Ask AI</h2><p>Answers use verified aggregates from the active run.</p></div>
          <div className="ask-ai-header-actions">
            {(response || error || submittedQuestion) && (
              <button
                className="ask-ai-back"
                type="button"
                onClick={() => { setResponse(null); setError(""); setSubmittedQuestion(""); setStreamedText(""); setProgressStage(""); }}
              >
                <ArrowLeft size={14} />Back
              </button>
            )}
            <button className="icon-button" type="button" onClick={onClose} aria-label="Close Ask AI"><X size={16} /></button>
          </div>
        </header>
        {!runId ? <div className="ask-ai-empty">Run an analysis to ask questions about its data.</div> : (
          <>
            <div className="ask-ai-content">
              <details className="ask-ai-table-catalog">
                <summary>Available tables ({catalogTables.length})</summary>
                {catalogTables.length ? (
                  <ul>{catalogTables.map((table) => <li key={table.name}><span>{table.name}</span><small>{table.columnCount} fields</small></li>)}</ul>
                ) : <p>No source-table catalog is available yet.</p>}
              </details>
              {submittedQuestion && (response || busy || error) && (
                <div className="ask-ai-user-turn" style={{ padding: "8px 12px", borderRadius: 8, background: "var(--surface-2, rgba(148,163,184,0.12))", marginBottom: 10 }}>
                  <small style={{ opacity: 0.7, display: "block" }}>You</small>
                  <strong>{submittedQuestion}</strong>
                </div>
              )}
              {!response && !busy && !error && <div className="ask-ai-starters"><h3>Start with a dataset question</h3>{starters.length ? starters.map((prompt) => <button key={prompt} type="button" onClick={() => selectStarter(prompt)}>{prompt}<ArrowRight size={13} /></button>) : <p>Dataset columns are still loading. You can enter a question below.</p>}</div>}
              {busy && (
                <div className="ask-ai-loading" role="status">
                  <LoaderCircle size={18} className="spin" />
                  <div style={{ flex: 1 }}>
                    <strong>{progressStage || "Analyzing the active dataset"}</strong>
                    <span>Streaming grounded DuckDB &amp; LLM response…</span>
                  </div>
                  <button type="button" className="ask-ai-stop-btn" onClick={stopRequest} style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                    <Square size={12} /> Stop
                  </button>
                </div>
              )}
              {busy && streamedText && (
                <article className="ask-ai-answer">
                  <div className="ask-ai-answer-meta"><span>Streaming…</span></div>
                  <div className="markdown-content"><ReactMarkdown remarkPlugins={[remarkGfm]} urlTransform={safeMarkdownUrl} components={markdownComponents(runId)}>{streamedText}</ReactMarkdown></div>
                </article>
              )}
              {error && (
                <div className="ask-ai-error" role="alert">
                  <AlertCircle size={15} />
                  <span style={{ flex: 1 }}>{error}</span>
                  {submittedQuestion && (
                    <button type="button" className="ask-ai-retry-btn" onClick={() => void executePrompt(submittedQuestion)} style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                      <RotateCcw size={12} /> Retry
                    </button>
                  )}
                </div>
              )}
              {response && (
                <article className="ask-ai-answer">
                  <div className="ask-ai-answer-meta"><span>Answer</span><small>{response.provider}{response.failover_reason ? ` · fallback: ${response.failover_reason}` : ""}</small></div>
                  <div className="markdown-content"><ReactMarkdown remarkPlugins={[remarkGfm]} urlTransform={safeMarkdownUrl} components={markdownComponents(runId)}>{response.answer}</ReactMarkdown></div>
                  {response.suggested_questions && response.suggested_questions.length > 0 && (
                    <div className="ask-ai-starters" style={{ marginTop: 12 }}>
                      <h3>Suggested next questions</h3>
                      {[...new Set(response.suggested_questions.map((sq) => sanitizePromptChip(sq)).filter(Boolean))].map((sq) => (
                        <button key={sq} type="button" onClick={() => selectStarter(sq)}>{sq}<ArrowRight size={13} /></button>
                      ))}
                    </div>
                  )}
                  {citedEvidence.length > 0 && <details className="ask-ai-sources"><summary>Dataset evidence ({citedEvidence.length})</summary>{citedEvidence.map((item) => <div key={item.id}><strong>[{item.id}] {item.label}</strong><pre>{JSON.stringify(item.facts, null, 2)}</pre></div>)}</details>}
                </article>
              )}
            </div>
            <form className="ask-ai-form" onSubmit={submit}>
              <label htmlFor="ask-ai-question">Ask about this dataset</label>
              <textarea id="ask-ai-question" ref={inputRef} value={question} onChange={(event) => setQuestion(event.target.value)} onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                  event.preventDefault();
                  if (!busy && question.trim().length >= 1) event.currentTarget.form?.requestSubmit();
                }
              }} placeholder="Ask anything or type 'hi' for an overview…" maxLength={2000} rows={3} disabled={busy} />
              <div>
                <small>{question.length}/2000</small>
                {busy ? (
                  <button type="button" onClick={stopRequest}><Square size={14} />Stop</button>
                ) : (
                  <button type="submit" disabled={busy || question.trim().length < 1}><Send size={14} />Ask question</button>
                )}
              </div>
            </form>
          </>
        )}
      </section>
    </div>
  );
}

function finiteNumber(value: unknown): number | null {
  if (value === null || value === undefined || value === "") return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

function isAuditCompanionColumn(columnName: string): boolean {
  return /(?:_raw_audit|_analysis|_missing_flag|_outlier_flag)$/i.test(columnName.trim());
}

function formatPreviewValue(value: string | null | undefined, columnName = ""): string {
  if (value == null || value === "") return "";
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(value.trim())) return value;
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return value;
  if (/(?:^|[^a-z0-9])(?:id|identifier|uuid|guid|key|sku|code|reference|ref|number)(?:$|[^a-z0-9])/i.test(columnName)
    && Number.isInteger(parsed)) return String(parsed);
  const hasFractionalPrecision = /[.e]/i.test(value.trim());
  if (!hasFractionalPrecision) return value;
  return new Intl.NumberFormat("en-US", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  }).format(parsed);
}

function formatBridgeCurrency(value: number | string, code: string, symbol: string): string {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return String(value);
  const amount = Math.abs(parsed).toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const normalizedCode = code.trim().toUpperCase();
  const currencyPrefix = /^[A-Z]{3}$/.test(normalizedCode) ? symbol || normalizedCode : "";
  return `${parsed < 0 ? "−" : ""}${currencyPrefix}${amount}`;
}

function formatAnalyticValue(value: number, unit = "") {
  if (!Number.isFinite(value)) return "Not available";
  const normalizedUnit = unit.toLowerCase();
  if (normalizedUnit.includes("currency") || /^[a-z]{3}$/.test(normalizedUnit) || normalizedUnit === "dollar") {
    return new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value);
  }
  if (normalizedUnit.includes("percent") || normalizedUnit === "%") return `${value.toFixed(1)}%`;
  if (normalizedUnit === "ratio") return `${(value * 100).toFixed(1)}%`;
  return new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 }).format(value);
}

function formatJoinedKpiDisplay(item: JoinedKpi, currencyCode?: string | null): string {
  const display = String(item.display || "").trim();
  const isCountLike = /order.*count|record|row|volume|rate|percent|%|days|score|customers|products|units/i.test(`${item.key} ${item.label}`)
    && !/average.*order.*value|avg.*order.*value/i.test(`${item.key} ${item.label}`);
  const financial = !isCountLike && /revenue|gmv|sales|amount|payment|price|freight|profit|cost|metric_total|average.*order/i.test(`${item.key} ${item.label} ${item.note || ""}`);
  if (!financial) return display;
  const code = String(currencyCode || "").trim().toUpperCase();
  const hasCurrency = /^[A-Z]{3}$/.test(code);
  const numericDisplay = display
    .replace(/^(?:R\$|C\$|A\$|MX\$|S\$|[$€£₹¥]|(?:USD|BRL|EUR|GBP|INR|JPY|CAD|AUD|CHF|CNY|MXN|SEK|NZD|ZAR))\s*/i, "")
    .trim();
  if (/[^\d,.+\-\s]/.test(numericDisplay)) return display;
  const value = Number(numericDisplay.replaceAll(",", ""));
  if (!Number.isFinite(value)) return display;
  const formatted = new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value);
  if (!hasCurrency) return formatted;
  const symbol = CURRENCY_SYMBOLS[code] || `${code} `;
  const spaced = symbol.endsWith(" ") || symbol === "R$" ? (symbol === "R$" ? "R$ " : symbol) : symbol;
  return value < 0 ? `-${spaced}${formatted.replace(/^-/, "")}` : `${spaced}${formatted}`;
}

function DashboardChartFrame({ title, subtitle, children, hide }: { title: string; subtitle: string; children?: ReactNode; hide?: boolean }) {
  if (hide) return null;
  return (
    <Card className="panel dashboard-chart-card">
      <div className="dashboard-chart-heading">
        <div><h2>{title}</h2><p>{subtitle}</p></div>
      </div>
      {children}
    </Card>
  );
}

function DashboardChartImage({ src, alt, ready }: { src: string; alt: string; ready: boolean }) {
  return (
    <div className="dashboard-chart-image-wrap">
      <RunImage src={src} alt={alt} className="dashboard-chart-image" ready={ready} />
    </div>
  );
}

function DashboardPanel({ run, data, payload, payloadError, busy, error }: {
  run: Run;
  data: DashboardData | null;
  payload: DashboardPayload | null;
  payloadError: string;
  busy: boolean;
  error: string;
}) {
  const summary = data?.summary || {};
  const metricRows = data?.metrics.rows || [];
  const relationalAnalysis = data?.relational_analysis;
  const relationalQueries = Array.isArray(relationalAnalysis?.queries) ? relationalAnalysis.queries : [];
  const relationalInsights = Array.isArray(relationalAnalysis?.insights) ? relationalAnalysis.insights : [];
  const summaryKpis = Array.isArray(summary.kpis) ? summary.kpis as Array<Record<string, unknown>> : [];
  const healthScore = finiteNumber(summary.data_health_score ?? summary.data_quality_score ?? summary.quality_score);
  const retention = finiteNumber(run.retention);
  const healthPercent = healthScore === null
    ? retention === null ? null : Math.max(0, Math.min(100, retention * 100))
    : Math.max(0, Math.min(100, healthScore <= 1 ? healthScore * 100 : healthScore));
  const healthLabel = healthPercent === null ? "Not available" : `${healthPercent.toFixed(1)}%`;
  const qualityGatePassed = (run.quality_badge?.status ?? (["PASS", "GREEN"].includes(String(run.gate_status || "").trim().toUpperCase()) ? "PASS" : "REVIEW")) === "PASS";

  const kpis: Array<{ label: string; value: string; subtitle: string; trend?: string }> = [
    { label: "Rows analyzed", value: new Intl.NumberFormat("en-US").format(run.rows_kept), subtitle: `${new Intl.NumberFormat("en-US").format(run.rows_in)} source rows`, trend: healthPercent === null ? undefined : `${healthLabel} retained` },
    { label: "Data quality", value: healthLabel, subtitle: qualityGatePassed ? "Quality gate passed" : `Quality gate ${run.gate_status.toLowerCase()}`, trend: qualityGatePassed ? "On target" : "Review" },
    { label: "Tables analyzed", value: new Intl.NumberFormat("en-US").format(run.table_count), subtitle: "Source tables processed" },
    { label: "Missing values handled", value: data ? new Intl.NumberFormat("en-US").format(data.missing_values_handled) : "Loading", subtitle: "Imputation checks recorded" },
  ];
  const metricAvailability = data?.metric_availability || (run.quality?.business_analysis as { metric_availability?: Record<string, { available?: boolean }> } | undefined)?.metric_availability || {};
  const isUnavailableProfitMetric = (label: string) => {
    const normalized = label.toLowerCase();
    if (/profit.?margin/.test(normalized)) return metricAvailability.profit_margin_pct?.available === false;
    if (/profit/.test(normalized)) return metricAvailability.profit?.available === false;
    return false;
  };
  // Helper to normalize KPI label for deduplication (case-insensitive, ignoring currency suffixes)
  const normalizeKpiLabel = (label: string) => label.toLowerCase().replace(/[\s,]+/g, " ").replace(/\s*(?:million|m|bn|billion|b|trillion|t|crore|cr|\£|\$|\€|₹)?$/i, "").trim();
  const joinedKpis = (run.joined_dataset?.kpi_cards || []).filter((item) =>
    item.key !== "joined_rows"
      && item.display
      && !isInternalFieldName(item.key)
      && !isInternalFieldName(item.label)
      && !containsInternalFieldReference(`${item.key} ${item.label}`, run)
      && !/source sheet|internal metadata|agent classification/i.test(`${item.key} ${item.label}`)
      && !isUnavailableProfitMetric(item.label)
      && !kpis.some((kpi) => normalizeKpiLabel(kpi.label) === normalizeKpiLabel(item.label)),
  ).slice(0, 2);
  joinedKpis.forEach((item) => kpis.push({ label: item.label, value: formatJoinedKpiDisplay(item, run.currency?.code), subtitle: item.note || "Dataset metric" }));
  summaryKpis.forEach((item) => {
    if (kpis.length >= 6) return;
    const label = String(item.name || item.label || item.metric || "").trim();
    const value = finiteNumber(item.value);
    if (!label || value === null || containsInternalFieldReference(label, run)
      || kpis.some((kpi) => kpi.label.toLowerCase() === label.toLowerCase())) return;
    const delta = String(item.delta || item.change || "").trim();
    if (isUnavailableProfitMetric(label)) return;
    kpis.push({ label, value: formatAnalyticValue(value, String(item.unit || "")), subtitle: String(item.subtitle || item.note || "Executive metric"), trend: /\bnan\b/i.test(delta) || /(?<![\d.])0(?:\.0+)?(?![\d])/.test(delta) ? undefined : delta || undefined });
  });

  const trendGroups = new Map<string, DashboardMetric[]>();
  metricRows.filter((row) => row.period && finiteNumber(row.value) !== null).forEach((row) => {
    const key = String(row.metric || row.analysis_type || "Metric");
    trendGroups.set(key, [...(trendGroups.get(key) || []), row]);
  });
  const trendMetric = [...trendGroups.entries()].sort((a, b) => b[1].length - a[1].length)[0];
  const trendUnit = String(trendMetric?.[1][0]?.unit || "");
  const relationalTrend = relationalQueries.find((query) => query.id === "monthly_trend");
  const trendBuckets = new Map<string, number[]>();
  (trendMetric?.[1] || []).forEach((row) => {
    const period = String(row.period);
    const value = finiteNumber(row.value);
    if (value !== null) trendBuckets.set(period, [...(trendBuckets.get(period) || []), value]);
  });
  const trendData = [...trendBuckets.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([period, values]) => ({
    period,
    value: values.reduce((sum, value) => sum + value, 0) / values.length,
  }));
  const relationalTrendData = (relationalTrend?.rows || []).map((row) => ({
    period: String(row.period || ""),
    value: finiteNumber(row.total ?? row.value),
  })).filter((row): row is { period: string; value: number } => Boolean(row.period) && row.value !== null);
  const visibleTrendData = trendData.length ? trendData : relationalTrendData;

  const dimensionMetric = metricRows.find((row) => (row.segment || row.dimension) && finiteNumber(row.value) !== null);
  const relationalBreakdown = relationalQueries.find((query) => query.id === "segment_breakdown");
  const relationalDimensionName = relationalBreakdown?.title.match(/\bby\s+(.+)$/i)?.[1] || "";
  const dimensionName = dimensionMetric
    ? String(dimensionMetric.dimension || (dimensionMetric.segment ? "Segment" : ""))
    : relationalDimensionName;
  const dimensionRows = dimensionName
    ? metricRows.filter((row) => (row.segment || row.dimension) && finiteNumber(row.value) !== null
      && (!dimensionMetric?.metric || String(row.metric || "") === String(dimensionMetric.metric)))
    : [];
  const groupedSegments = new Map<string, number[]>();
  dimensionRows.forEach((row) => {
    const label = String(row.segment || row.dimension);
    const value = finiteNumber(row.value);
    if (value !== null) groupedSegments.set(label, [...(groupedSegments.get(label) || []), value]);
  });
  const metricBreakdown = [...groupedSegments.entries()].map(([name, values]) => ({ name, value: values.reduce((sum, item) => sum + item, 0) / values.length }))
    .sort((a, b) => b.value - a.value).slice(0, 8);
  const queryBreakdown = (relationalBreakdown?.rows || []).map((row) => ({
    name: String(row.segment ?? row.dimension ?? ""),
    value: finiteNumber(row.total ?? row.aggregate_value ?? row.value),
  })).filter((row): row is { name: string; value: number } => Boolean(row.name) && row.value !== null);
  const breakdownData = metricBreakdown.length ? metricBreakdown : queryBreakdown;
  const tableBreakdown = Object.entries(run.quality?.tables || {}).map(([name, table]) => ({
    name: prettify(name), value: finiteNumber(table.retention) === null ? 0 : Number((Number(table.retention) * 100).toFixed(1)),
  })).filter((item) => item.value > 0).sort((a, b) => b.value - a.value).slice(0, 8);
  const cohortAnalysis = summary.cohort_rfm && typeof summary.cohort_rfm === "object"
    ? summary.cohort_rfm as Record<string, unknown> : {};
  const cohortRfm = cohortAnalysis.rfm && typeof cohortAnalysis.rfm === "object"
    ? cohortAnalysis.rfm as Record<string, unknown> : {};
  const cohortRows = Array.isArray(cohortRfm.segments) ? cohortRfm.segments
    .filter((item): item is Record<string, unknown> => Boolean(item) && typeof item === "object")
    .map((item) => ({
      name: String(item.segment || item.label || ""),
      value: finiteNumber(item.customer_count ?? item.customers ?? item.count),
    }))
    .filter((item): item is { name: string; value: number } => Boolean(item.name) && item.value !== null)
    .sort((a, b) => b.value - a.value) : [];
  const exceptionRows = metricRows.filter((row) => /correlat|outlier|anomal/i.test(`${row.analysis_type || ""} ${row.metric || ""} ${row.statistic || ""}`) && finiteNumber(row.value) !== null && finiteNumber(row.value) !== 0);
  const relationalCorrelations = relationalQueries.find((query) => query.id === "measure_correlations");
  const profileExceptions = exceptionRows.slice(0, 8).map((row) => ({ name: prettify(String(row.metric || row.statistic || row.analysis_type)), value: Number(row.value) }));
  const queryCorrelations = (relationalCorrelations?.rows || []).map((row) => ({
    name: `${String(row.x || "Measure")} × ${String(row.y || "Measure")}`,
    value: finiteNumber(row.correlation),
  })).filter((row): row is { name: string; value: number } => row.value !== null);
  const exceptionData = profileExceptions.length ? profileExceptions : queryCorrelations;
  const topPerformers = breakdownData.length ? breakdownData.slice(0, 5) : tableBreakdown.slice(0, 5);

  const objectTexts = (value: unknown): Array<{ finding: string; recommendation?: string }> => {
    if (!Array.isArray(value)) return [];
    return value.map((item) => {
      if (typeof item === "string") return { finding: item };
      if (!item || typeof item !== "object") return { finding: "" };
      const record = item as Record<string, unknown>;
      return {
        finding: String(record.executive_headline || record.finding || record.insight || record.headline || record.title || record.text || ""),
        recommendation: String(record.prescriptive_action || record.recommendation || record.action || "").trim() || undefined,
      };
    }).filter((item) => item.finding);
  };
  const rawInsights: Array<{ finding: string; recommendation?: string }> = [
    ...(run.key_insights || []).map((finding) => ({ finding })),
    ...objectTexts(summary.insights),
    ...objectTexts(summary.strategic_insights),
    ...objectTexts(summary.recommendations),
    ...objectTexts(run.quality?.recommendations),
    ...objectTexts(relationalInsights),
    ...(run.quality_warnings || []).map((finding) => ({ finding })),
    ...(run.quality?.quality_warnings || []).map((finding) => ({ finding })),
  ];
  const seenInsights = new Set<string>();
  const insightsJargonRe = /\b(?:fact table selected|validated relationships applied|iqr_1_5x|internal metadata|retention gate exception)\b/i;
  const insights = rawInsights.filter(({ finding, recommendation }) => {
    if (insightsJargonRe.test(finding)) return false;
    if (containsInternalFieldReference(finding, run) || containsInternalFieldReference(recommendation || "", run)) return false;
    const key = finding.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
    if (!key || /\bnan\b/i.test(finding) || seenInsights.has(key)) return false;
    seenInsights.add(key);
    return true;
  }).slice(0, 8).map(({ finding, recommendation }) => {
    const lower = finding.toLowerCase();
    const tag = /outlier|anomal|spike|unexpected|skew/i.test(lower) ? "ANOMALY"
      : /risk|warning|retention|duplicate|missing|quality|drift|failed|negative|exposure|concentration|unattributed|leakage/i.test(lower) ? "RISK"
      : /growth|increase|opportun|potential|upward|lift|reinforce/i.test(lower) ? "OPP" : "PERF";
    return { tag, finding, recommendation };
  });

  const chartTick = { fill: "var(--text-secondary)", fontSize: 11 };
  const chartGrid = <CartesianGrid stroke="var(--border-subtle)" strokeDasharray="3 5" vertical={false} />;
  const chartTooltip = { contentStyle: { background: "var(--bg-elevated)", border: "1px solid var(--border-subtle)", borderRadius: 10, color: "var(--text-primary)" } };

  // Generated chart PNGs are discoverable from the run's deliverables list.
  const availableCharts = new Map(run.files
    .filter((file) => file.extension.toLowerCase() === ".png")
    .map((file) => [file.name.toLowerCase(), file.name]));
  const findChart = (...names: string[]) => names
    .map((name) => availableCharts.get(name.toLowerCase()))
    .find((name): name is string => Boolean(name));
  const chartImage = (name: string) => imageUrl(run.run_id, name);

  const trendChart = findChart("chart_trend.png", "revenue_trend.png");
  const correlationChart = findChart("chart_correlation.png", "correlation.png");
  const topPerformersChart = findChart("top_performers.png", "chart_top_performers.png");
  const segmentChart = [...availableCharts.values()].find((name) => /^chart_segment_\d+_.+\.png$/i.test(name));
  const paretoChart = findChart("category_pareto.png");
  const categoryChart = segmentChart || paretoChart;
  const htmlDashboardFile = run.files.find((f) => f.name.toLowerCase() === "interactive_dashboard.html");
  return (
    <section className="executive-dashboard" aria-label="Executive analytics dashboard">
      <div className="dashboard-heading">
        <div>
          <span className="eyebrow">EXECUTIVE ANALYTICS</span>
          <h1>Interactive Executive Analytics Dashboard</h1>
          <p>Cross-filtered executive readout for {run.joined_dataset?.file?.replace(/\.csv$/i, "").replace(/_/g, " ") || "the active dataset"}.</p>
        </div>
        <div className="dashboard-heading-actions">
          {htmlDashboardFile && exportsAreReady(run.exports_status) && (
            <a
              href={fileUrl(run.run_id, htmlDashboardFile.name) + "?inline=true"}
              target="_blank"
              rel="noreferrer"
              className="hero-action-btn hero-action-outline"
              style={{ textDecoration: "none" }}
            >
              <ArrowUpRight size={14} />Open Fullscreen HTML Report
            </a>
          )}
          <div className="dashboard-live-status"><span className="live-status-dot" />{busy ? "Refreshing metrics" : "Live model active"}</div>
        </div>
      </div>
      {error && <Notice tone="error" message={error} />}
      {!exportsAreReady(run.exports_status)
        ? <ExportProgressBanner />
        : <ExecutiveDashboard key={`${run.run_id}:${run.exports_status || "complete"}`} runId={run.run_id} />}
      {!payload && payloadError && !data && (
        <p className="dashboard-payload-status" role="status">Interactive payload unavailable for this run: {payloadError}</p>
      )}
      {relationalAnalysis?.executed && relationalQueries.length > 0 && (
        <section className="relational-query-section" aria-label="DuckDB query results">
          <div className="dashboard-section-title">
            <div><span className="eyebrow">AUTOMATED SQL</span><h2>Relational SQL Queries &amp; Aggregations</h2></div>
            <span>{relationalAnalysis.engine} · {relationalAnalysis.query_count} verified queries</span>
          </div>
          {relationalInsights.length > 0 && <ul className="relational-query-insights">{relationalInsights.map((insight) => <li key={insight}>{insight}</li>)}</ul>}
          <div className="relational-query-grid">
            {relationalQueries.map((query) => (
              <Card className="relational-query-card" key={query.id}>
                <h3>{query.title}</h3>
                {query.rows.length > 0 ? (
                  <div className="relational-query-table-wrap"><table><thead><tr>{query.columns.map((column) => <th key={column}>{prettify(column)}</th>)}</tr></thead><tbody>
                    {query.rows.slice(0, 8).map((row, index) => <tr key={`${query.id}-${index}`}>{query.columns.map((column) => {
                      const value = row[column];
                      const numeric = finiteNumber(value);
                      const isIdentifier = /(?:^|[^a-z0-9])(?:id|identifier|uuid|guid|key|sku|code|reference|ref|number)(?:$|[^a-z0-9])/i.test(column);
                      const display = numeric === null ? String(value ?? "—") : isIdentifier && Number.isInteger(numeric)
                        ? String(numeric)
                        : new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(numeric);
                      return <td key={column} title={display}>{display}</td>;
                    })}</tr>)}
                  </tbody></table></div>
                ) : <p className="dashboard-chart-empty" style={{ minHeight: 80 }}>This query returned no rows.</p>}
                <details className="relational-query-sql"><summary>View executed SQL</summary><pre>{query.sql}</pre></details>
              </Card>
            ))}
          </div>
        </section>
      )}
      {(!payload && (visibleTrendData.length > 1 || breakdownData.length > 0 || trendChart || categoryChart)) && (
        <details className="dashboard-compatibility-preview">
          <summary>Legacy chart view (compatibility fallback)</summary>
          <div className="dashboard-legacy-charts">
            <div className="dashboard-charts-top">
              <DashboardChartFrame title="Trend over time" subtitle={trendMetric?.[0] || relationalTrend?.title || "Time-based measures"}>
                {visibleTrendData.length > 1 ? <ResponsiveContainer width="100%" height={260}><LineChart data={visibleTrendData} margin={{ top: 12, right: 18, bottom: 4, left: 4 }}>
                  {chartGrid}<XAxis dataKey="period" tick={chartTick} angle={-25} textAnchor="end" height={58} interval="preserveStartEnd" axisLine={{ stroke: "var(--border-subtle)" }} tickLine={false} /><YAxis tick={chartTick} axisLine={false} tickLine={false} tickFormatter={(value) => formatAnalyticValue(Number(value), trendUnit)} />
                  <Tooltip {...chartTooltip} formatter={(value) => [formatAnalyticValue(Number(value), trendUnit), trendMetric?.[0] || "Value"]} /><Line type="monotone" dataKey="value" stroke="var(--accent-primary)" strokeWidth={3} dot={{ r: 3, fill: "var(--accent-primary)" }} activeDot={{ r: 6 }} />
                </LineChart></ResponsiveContainer> : trendChart ? <DashboardChartImage src={chartImage(trendChart)} alt="Trend over time" ready={exportsAreReady(run.exports_status)} /> : <DashboardEmptyChart busy={busy} text="Time series measures will appear here when available." />}
              </DashboardChartFrame>
              <DashboardChartFrame title="Category & segment breakdown" subtitle={dimensionName ? `By ${prettify(dimensionName)}` : "Quality retention by source table"}>
                {(breakdownData.length ? breakdownData : tableBreakdown).length ? <ResponsiveContainer width="100%" height={260}><BarChart data={breakdownData.length ? breakdownData : tableBreakdown} layout="vertical" margin={{ top: 8, right: 18, bottom: 4, left: 18 }}>
                  {chartGrid}<XAxis type="number" tick={chartTick} axisLine={false} tickLine={false} tickFormatter={(value) => dimensionName ? formatAnalyticValue(Number(value), String(dimensionMetric?.unit || "")) : `${value}%`} /><YAxis type="category" dataKey="name" tick={chartTick} axisLine={false} tickLine={false} width={125} />
                  <Tooltip {...chartTooltip} formatter={(value) => [dimensionName ? formatAnalyticValue(Number(value), String(dimensionMetric?.unit || "")) : `${Number(value).toFixed(1)}%`, "Value"]} /><Bar dataKey="value" fill="var(--accent-secondary)" radius={[0, 7, 7, 0]} />
                </BarChart></ResponsiveContainer> : categoryChart ? <DashboardChartImage src={chartImage(categoryChart)} alt="Category breakdown" ready={exportsAreReady(run.exports_status)} /> : <DashboardEmptyChart busy={busy} text="No category breakdown is available for this run." />}
              </DashboardChartFrame>
            </div>
            {(cohortRows.length > 0 || exceptionData.length > 0 || topPerformers.length > 0) && (
              <div className="dashboard-charts-bottom">
                <DashboardChartFrame title={cohortRows.length ? "Cohort / RFM segments" : "Segment distribution"} subtitle={cohortRows.length ? `${cohortRows.length} measured segments` : "Top observed values by the selected dimension"} hide={!cohortRows.length && !breakdownData.length}>
                  <ResponsiveContainer width="100%" height={240}><BarChart data={(cohortRows.length ? cohortRows : breakdownData).slice(0, 8)} layout="vertical" margin={{ top: 8, right: 18, bottom: 4, left: 12 }}>{chartGrid}<XAxis type="number" tick={chartTick} axisLine={false} tickLine={false} /><YAxis type="category" dataKey="name" tick={chartTick} axisLine={false} tickLine={false} width={120} /><Tooltip {...chartTooltip} formatter={(value) => [formatAnalyticValue(Number(value)), cohortRows.length ? "Entities" : "Metric value"]} /><Bar dataKey="value" fill="var(--accent-purple)" radius={[0, 7, 7, 0]} /></BarChart></ResponsiveContainer>
                </DashboardChartFrame>
              <DashboardChartFrame title={exceptionData.length ? "Exceptions and outliers" : "Correlation matrix"} subtitle={exceptionData.length ? "Detected measures requiring review" : "Pearson correlation across the profiled measures"} hide={!exceptionData.length && !correlationChart}>
                  {exceptionData.length ? <ResponsiveContainer width="100%" height={240}><BarChart data={exceptionData} margin={{ top: 8, right: 8, bottom: 4, left: 0 }}>{chartGrid}<XAxis dataKey="name" tick={chartTick} axisLine={false} tickLine={false} /><YAxis tick={chartTick} axisLine={false} tickLine={false} /><Tooltip {...chartTooltip} formatter={(value) => [formatAnalyticValue(Number(value)), "Finding"]} /><Bar dataKey="value" fill="var(--accent-warning)" radius={[6, 7, 7, 6]} /></BarChart></ResponsiveContainer> : correlationChart ? <DashboardChartImage src={chartImage(correlationChart)} alt="Pearson correlation matrix" ready={exportsAreReady(run.exports_status)} /> : <DashboardEmptyChart busy={busy} text="No correlation measures were available." />}
                </DashboardChartFrame>
                <DashboardChartFrame title="Top performers" subtitle="Leading measured segments or retained tables" hide={!topPerformers.length && !topPerformersChart}>
                  {topPerformers.length ? <ResponsiveContainer width="100%" height={240}><BarChart data={topPerformers} layout="vertical" margin={{ top: 8, right: 18, bottom: 4, left: 18 }}>{chartGrid}<XAxis type="number" tick={chartTick} axisLine={false} tickLine={false} /><YAxis type="category" dataKey="name" tick={chartTick} axisLine={false} tickLine={false} width={125} /><Tooltip {...chartTooltip} formatter={(value) => [formatAnalyticValue(Number(value)), "Value"]} /><Bar dataKey="value" fill="var(--accent-secondary)" radius={[0, 7, 7, 0]} /></BarChart></ResponsiveContainer> : topPerformersChart ? <DashboardChartImage src={chartImage(topPerformersChart)} alt="Top performers" ready={exportsAreReady(run.exports_status)} /> : null}
                </DashboardChartFrame>
              </div>
            )}
          </div>
        </details>
      )}
      <section className="dashboard-insights-section">
        <div className="dashboard-section-title"><div><span className="eyebrow">DECISION SUPPORT</span><h2>Actionable Insights &amp; Quantified Follow-ups</h2></div><span>{insights.length} executive findings</span></div>
        {insights.length ? <div className="dashboard-insight-grid">{insights.map((item) => <article className={`dashboard-insight-card insight-${item.tag.toLowerCase()}`} key={`${item.tag}-${item.finding}`}>
          <span className="dashboard-insight-tag">[{item.tag}]</span><p className="dashboard-insight-finding">{renderInsightHighlights(item.finding, run.currency?.code)}</p>{item.recommendation && <p className="dashboard-insight-action"><strong>Recommended action</strong>{item.recommendation}</p>}
        </article>)}</div> : <div className="dashboard-insights-empty">No validated risk, opportunity, performance, or anomaly findings are available for this run.</div>}
      </section>
    </section>
  );
}

/** Standalone interactive dashboard for full-payload exploration; kept for optional embedding. */
export function InteractivePayloadDashboard({ payload }: { payload: DashboardPayload }) {
  const [dimensionFilters, setDimensionFilters] = useState<Record<string, string>>({});
  const [yearFilter, setYearFilter] = useState("");
  const [dateStart, setDateStart] = useState("");
  const [dateEnd, setDateEnd] = useState("");
  const [page, setPage] = useState(0);
  const dateField = payload.filters.date_field;
  const primaryMetric = payload.kpis.find((item) => item.key === "primary_metric") || payload.kpis[0];
  const years = payload.filters.years?.length
    ? payload.filters.years
    : [...new Set(payload.records.map((record) => String(record[dateField || ""] ?? "").slice(0, 4)).filter((year) => /^\d{4}$/.test(year)))].sort();
  const filterMatches = useCallback((record: DashboardPayloadRecord, excludeDimension?: string) =>
    Object.entries(dimensionFilters).every(([dimension, selected]) =>
      dimension === excludeDimension || !selected || String(record[dimension] ?? "(missing)") === selected),
  [dimensionFilters]);
  const dateMatches = useCallback((record: DashboardPayloadRecord) => {
    if (!dateField) return true;
    if (!yearFilter && !dateStart && !dateEnd) return true;
    const dateValue = String(record[dateField] ?? "").slice(0, 10);
    if (!dateValue) return false;
    const year = dateValue.slice(0, 4);
    return (!yearFilter || year === yearFilter)
      && (!dateStart || dateValue >= dateStart)
      && (!dateEnd || dateValue <= dateEnd);
  }, [dateEnd, dateField, dateStart, yearFilter]);
  const filteredRows = useMemo(() => payload.records.filter((record) =>
    filterMatches(record) && dateMatches(record)), [dateMatches, filterMatches, payload.records]);
  const activeFilters = Boolean(yearFilter || dateStart || dateEnd || Object.values(dimensionFilters).some(Boolean));
  const rowsForChart = useCallback((dimension?: string) => payload.records.filter((record) =>
    filterMatches(record, dimension) && dateMatches(record)), [dateMatches, filterMatches, payload.records]);
  const formatValue = (value: number | null | undefined, monetary = false) => {
    if (value === null || value === undefined || !Number.isFinite(value)) return "Not available";
    if (monetary) return fmtExact(value, payload.metadata.currency_code, payload.metadata.currency_symbol);
    return new Intl.NumberFormat("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }).format(value);
  };
  const toggleDimension = (dimension: string, value: string) => {
    setDimensionFilters((current) => ({ ...current, [dimension]: current[dimension] === value ? "" : value }));
    setPage(0);
  };
  const periodKey = (value: string, grain: DashboardPayload["charts"][number]["period_grain"] = "M") => {
    const date = value.slice(0, 10);
    if (grain === "Y") return date.slice(0, 4);
    if (grain === "Q") {
      const month = Number(date.slice(5, 7));
      return `${date.slice(0, 4)}-Q${Math.ceil(month / 3)}`;
    }
    if (grain === "D" || grain === "W") return date;
    return date.slice(0, 7);
  };
  const metricValue = (rows: DashboardPayloadRecord[], metricKey: string | null | undefined, aggregation: "sum" | "mean" | "count" = "sum") => {
    if (!metricKey || aggregation === "count") return rows.length;
    const values = rows.map((row) => row[metricKey]).filter((value): value is number => typeof value === "number" && Number.isFinite(value));
    if (!values.length) return null;
    const total = values.reduce((sum, value) => sum + value, 0);
    return aggregation === "mean" ? total / values.length : total;
  };
  const getChartKind = (chart: DashboardPayload["charts"][number]) =>
    chart.kind || (chart.key.includes("trend") ? "trend"
      : chart.key.includes("distribution") ? "distribution"
        : chart.key.includes("correlation") ? "correlation"
          : chart.key.includes("performer") ? "performers" : "breakdown");
  const rowsToGroups = (rows: DashboardPayloadRecord[], dimension: string, metric: DashboardPayload["kpis"][number] | undefined) => {
    const grouped = new Map<string, DashboardPayloadRecord[]>();
    rows.forEach((record) => {
      const name = String(record[dimension] ?? "(missing)");
      grouped.set(name, [...(grouped.get(name) || []), record]);
    });
    return [...grouped.entries()].map(([label, groupRows]) => ({
      label,
      value: metric ? metricValue(groupRows, metric.metric_key, metric.aggregation) ?? 0 : groupRows.length,
    }));
  };
  const chartHasContext = (chart: DashboardPayload["charts"][number]) =>
    yearFilter !== "" || dateStart !== "" || dateEnd !== ""
    || Object.entries(dimensionFilters).some(([dimension, value]) => Boolean(value) && dimension !== chart.dimension);
  const groupedChartValues = (chart: DashboardPayload["charts"][number]) => {
    if (!chart.dimension) return [];
    if (!chartHasContext(chart)) {
      return chart.labels.map((label, index) => ({ label, value: chart.values[index] ?? 0 }));
    }
    const values = rowsToGroups(rowsForChart(chart.dimension), chart.dimension, primaryMetric);
    if (getChartKind(chart) === "performers") {
      const top = [...values].sort((a, b) => b.value - a.value || a.label.localeCompare(b.label)).slice(0, 5);
      const included = new Set(top.map((item) => item.label));
      const bottom = [...values].sort((a, b) => a.value - b.value || a.label.localeCompare(b.label))
        .filter((item) => !included.has(item.label)).slice(0, 5);
      return [...top, ...bottom];
    }
    return values.sort((a, b) => b.value - a.value || a.label.localeCompare(b.label)).slice(0, 12);
  };
  const chartTitle = (chart: DashboardPayload["charts"][number]) => {
    const kind = getChartKind(chart);
    const metricLabel = primaryMetric?.label || "Measure";
    if (kind === "breakdown" && chart.dimension) {
      const values = groupedChartValues(chart);
      const total = chartHasContext(chart)
        ? metricValue(rowsForChart(chart.dimension), chart.metric_key || primaryMetric?.metric_key, primaryMetric?.aggregation)
        : chart.total_value;
      const dimension = payload.filters.dimensions.find((item) => item.key === chart.dimension)?.label || prettify(chart.dimension);
      if (primaryMetric?.aggregation === "mean") {
        return values.length ? `${values[0].label} leads ${metricLabel} by ${dimension}` : `${metricLabel} by ${dimension}`;
      }
      const share = total ? (values[0]?.value || 0) / total * 100 : 0;
      return values.length ? `${values[0].label} contributes ${share.toFixed(1)}% of ${metricLabel} by ${dimension}` : `${metricLabel} by ${dimension}`;
    }
    if (kind === "trend" && activeFilters) {
      return `${metricLabel} trend${yearFilter ? ` in ${yearFilter}` : " for selected filters"}`;
    }
    return chart.title;
  };
  const trendSeriesFor = (chart: DashboardPayload["charts"][number]) => {
    const stored = chart.series?.length ? chart.series : chart.metric_key
      ? [{ key: chart.metric_key, label: primaryMetric?.label || "Measure", values: chart.values }]
      : [];
    if (!activeFilters) {
      return { labels: chart.labels, series: stored.map((item) => ({ ...item, values: item.values })) };
    }
    const grouped = new Map<string, DashboardPayloadRecord[]>();
    rowsForChart().forEach((record) => {
      const date = String(record[dateField || ""] ?? "");
      const period = periodKey(date, chart.period_grain);
      if (period) grouped.set(period, [...(grouped.get(period) || []), record]);
    });
    const labels = [...grouped.keys()].sort();
    const series = stored.map((item) => ({
      ...item,
      values: labels.map((period) => {
        const rows = grouped.get(period) || [];
        return metricValue(rows, item.key, item.key === primaryMetric?.metric_key ? primaryMetric.aggregation : "sum") ?? 0;
      }),
    }));
    return { labels, series };
  };
  const distributionFor = (chart: DashboardPayload["charts"][number]) => {
    const currentRows = chartHasContext(chart) ? rowsForChart() : [];
    if (!chartHasContext(chart)) {
      return {
        labels: chart.labels,
        values: chart.values.filter((value): value is number => value !== null),
        stats: chart.stats || {},
      };
    }
    const values = currentRows.map((row) => row[chart.metric_key || ""])
      .filter((value): value is number => typeof value === "number" && Number.isFinite(value)).sort((a, b) => a - b);
    if (!values.length) return { labels: [], values: [], stats: {} };
    const quantile = (ratio: number) => {
      const index = (values.length - 1) * ratio;
      const lower = Math.floor(index);
      const fraction = index - lower;
      return values[lower] + (values[Math.min(lower + 1, values.length - 1)] - values[lower]) * fraction;
    };
    const low = values[0];
    const high = values[values.length - 1];
    const bins = 20;
    const width = high > low ? (high - low) / bins : 1;
    const counts = Array.from({ length: bins }, () => 0);
    values.forEach((value) => { counts[Math.min(bins - 1, Math.max(0, Math.floor((value - low) / width)))] += 1; });
    return {
      labels: counts.map((_, index) => `${(low + index * width).toPrecision(3)}–${(low + (index + 1) * width).toPrecision(3)}`),
      values: counts,
      stats: { min: low, p25: quantile(0.25), median: quantile(0.5), p75: quantile(0.75), max: high, count: values.length },
    };
  };
  const correlationsFor = (chart: DashboardPayload["charts"][number]) => {
    if (!chartHasContext(chart)) {
      return chart.matrix_pairs?.length
        ? chart.matrix_pairs
        : chart.labels.map((label, index) => {
          const [x, y] = label.split(" × ");
          return { x, y, value: chart.values[index] ?? 0 };
        });
    }
    const rows = rowsForChart();
    const columns = chart.matrix_columns || [];
    const pairs: Array<{ x: string; y: string; value: number }> = [];
    for (let left = 0; left < columns.length; left += 1) {
      for (let right = left + 1; right < columns.length; right += 1) {
        const x = columns[left];
        const y = columns[right];
        const paired = rows.map((row) => [row[x], row[y]] as const)
          .filter((pair): pair is readonly [number, number] => typeof pair[0] === "number" && Number.isFinite(pair[0])
            && typeof pair[1] === "number" && Number.isFinite(pair[1]));
        if (paired.length < 2) continue;
        const meanX = paired.reduce((sum, pair) => sum + pair[0], 0) / paired.length;
        const meanY = paired.reduce((sum, pair) => sum + pair[1], 0) / paired.length;
        const covariance = paired.reduce((sum, pair) => sum + (pair[0] - meanX) * (pair[1] - meanY), 0);
        const varianceX = paired.reduce((sum, pair) => sum + (pair[0] - meanX) ** 2, 0);
        const varianceY = paired.reduce((sum, pair) => sum + (pair[1] - meanY) ** 2, 0);
        const denominator = Math.sqrt(varianceX * varianceY);
        if (denominator) pairs.push({ x, y, value: covariance / denominator });
      }
    }
    return pairs;
  };
  const currentPeriodRows = useMemo(() => {
    if (!dateField) return [];
    const grain = payload.charts.find((chart) => getChartKind(chart) === "trend")?.period_grain;
    const grouped = new Map<string, DashboardPayloadRecord[]>();
    filteredRows.forEach((record) => {
      const period = periodKey(String(record[dateField] ?? ""), grain);
      if (period) grouped.set(period, [...(grouped.get(period) || []), record]);
    });
    return [...grouped.entries()].sort(([a], [b]) => a.localeCompare(b));
  }, [dateField, filteredRows, payload.charts]);
  const latestPeriodRows = currentPeriodRows[currentPeriodRows.length - 1]?.[1];
  const previousPeriodRows = currentPeriodRows[currentPeriodRows.length - 2]?.[1];
  const kpiValues = payload.kpis.map((kpi) => {
    const current = !activeFilters ? kpi.value
      : kpi.key === "latest_period" ? (latestPeriodRows ? metricValue(latestPeriodRows, kpi.metric_key, kpi.aggregation) : null)
        : metricValue(filteredRows, kpi.metric_key, kpi.aggregation);
    const baseline = !activeFilters ? kpi.baseline
      : kpi.key === "latest_period" ? (previousPeriodRows ? metricValue(previousPeriodRows, kpi.metric_key, kpi.aggregation) : null)
        : kpi.key === "primary_metric" ? null : kpi.baseline;
    const variance = current !== null && baseline !== null && baseline !== 0 ? current / baseline - 1 : null;
    return { ...kpi, current, baseline, variance };
  });
  const pageSize = 25;
  const pageCount = Math.max(1, Math.ceil(filteredRows.length / pageSize));
  const columns = Object.keys(filteredRows[0] || payload.records[0] || {}).slice(0, 12);
  const pageRows = filteredRows.slice(page * pageSize, (page + 1) * pageSize);
  const resetFilters = () => {
    setDimensionFilters({});
    setYearFilter("");
    setDateStart("");
    setDateEnd("");
    setPage(0);
  };
  const downloadCsv = () => {
    const quote = (value: unknown) => {
      let text = String(value ?? "");
      if (/^[=+\-@\t\r]/.test(text)) text = `'${text}`;
      return `"${text.replaceAll('"', '""')}"`;
    };
    const csv = `\uFEFF${[columns.map(quote).join(","), ...filteredRows.map((row) => columns.map((column) => quote(row[column])).join(","))].join("\r\n")}`;
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "filtered_dashboard.csv";
    anchor.click();
    URL.revokeObjectURL(url);
  };

  const renderTrend = (chart: DashboardPayload["charts"][number]) => {
    const trend = trendSeriesFor(chart);
    const values = trend.series.flatMap((series) => series.values)
      .filter((value): value is number => value !== null && Number.isFinite(value));
    if (!trend.labels.length || !values.length) {
      return <p className="dashboard-chart-empty">No date-based measure is available for this run.</p>;
    }
    const min = Math.min(0, ...values);
    const max = Math.max(0, ...values);
    const range = max - min || 1;
    const x = (index: number) => 54 + (trend.labels.length === 1 ? 280 : index * 560 / (trend.labels.length - 1));
    const y = (value: number) => 225 - (value - min) / range * 180;
    const colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"];
    return <>
      <svg viewBox="0 0 640 280" role="img" aria-label={chart.title}>
        {[0, 1, 2, 3].map((step) => <line key={step} x1="48" x2="620" y1={45 + step * 60} y2={45 + step * 60} stroke="var(--border-subtle)" strokeDasharray="3 5" />)}
        {trend.series.map((series, seriesIndex) => {
          const color = colors[seriesIndex % colors.length];
          const segments: Array<Array<{ index: number; point: string }>> = [];
          let segment: Array<{ index: number; point: string }> = [];
          series.values.forEach((value, index) => {
            if (value === null || !Number.isFinite(value)) {
              if (segment.length) segments.push(segment);
              segment = [];
              return;
            }
            segment.push({ index, point: `${x(index)},${y(value)}` });
          });
          if (segment.length) segments.push(segment);
          return <g key={series.key}>
            {segments.map((points, index) => {
              const line = points.map((item) => item.point).join(" L ");
              const start = points[0].index;
              const end = points[points.length - 1].index;
              return <g key={`${series.key}-segment-${index}`}>
                {seriesIndex === 0 && points.length > 1 && <path d={`M ${line} L ${x(end)} 225 L ${x(start)} 225 Z`} fill={color} opacity=".10" />}
                <path d={`M ${line}`} fill="none" stroke={color} strokeWidth="3" strokeLinejoin="round" />
              </g>;
            })}
            {series.values.map((value, index) => {
              if (value === null || !Number.isFinite(value)) return null;
              const label = trend.labels[index];
              return <g key={`${series.key}-${label}`} role="button" tabIndex={0}
                aria-pressed={yearFilter === periodKey(label, chart.period_grain).slice(0, 4)}
                onClick={() => { const year = periodKey(label, chart.period_grain).slice(0, 4); if (/^\d{4}$/.test(year)) { setYearFilter(yearFilter === year ? "" : year); setPage(0); } }}
                onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); const year = periodKey(label, chart.period_grain).slice(0, 4); if (/^\d{4}$/.test(year)) { setYearFilter(yearFilter === year ? "" : year); setPage(0); } } }}>
                <title>{`${series.label} · ${label}: ${formatValue(value, series.key === primaryMetric?.metric_key && primaryMetric.aggregation !== "count")}`}</title>
                <circle cx={x(index)} cy={y(value)} r="5" fill={color} stroke="var(--bg-card)" strokeWidth="2" />
              </g>;
            })}
          </g>;
        })}
        {trend.labels.map((label, index) => {
          const grain = chart.period_grain;
          const tick = grain === "Y" ? label.slice(0, 4) : grain === "Q" ? periodKey(label, grain) : grain === "D" || grain === "W" ? label.slice(0, 10) : label.slice(0, 7);
          return <text key={label} x={x(index)} y="254" textAnchor="middle">{tick}</text>;
        })}
      </svg>
      <div className="payload-chart-legend">{trend.series.map((series, index) => <span key={series.key}><i style={{ background: colors[index % colors.length] }} />{series.label}</span>)}</div>
    </>;
  };

  const renderBars = (chart: DashboardPayload["charts"][number]) => {
    const values = groupedChartValues(chart);
    if (!values.length || !chart.dimension) {
      return <p className="dashboard-chart-empty">No categorical dimension is available for this breakdown.</p>;
    }
    const total = chartHasContext(chart)
      ? metricValue(rowsForChart(chart.dimension), chart.metric_key || primaryMetric?.metric_key, primaryMetric?.aggregation) ?? 0
      : chart.total_value;
    const low = Math.min(0, ...values.map((item) => item.value));
    const high = Math.max(0, ...values.map((item) => item.value));
    const range = high - low || 1;
    const zero = 230 + (-low / range) * 280;
    const barHeight = 24;
    const kind = getChartKind(chart);
    return <svg viewBox={`0 0 680 ${values.length * 38 + 18}`} role="img" aria-label={chart.title}>
      <line x1={zero} x2={zero} y1="4" y2={values.length * 38 + 8} stroke="var(--border-strong)" />
      {values.map((item, index) => {
        const width = Math.max(2, Math.abs(item.value) / range * 280);
        const isBottom = kind === "performers" && index >= Math.min(5, values.length);
        const color = item.value < 0 || isBottom ? "#D55E00" : "#0072B2";
        const x = item.value < 0 ? zero - width : zero;
        const selected = dimensionFilters[chart.dimension!] === item.label;
        const share = total ? item.value / total * 100 : 0;
        const monetary = primaryMetric?.aggregation !== "count";
        const tooltip = `${item.label}: ${formatValue(item.value, monetary)} · ${share.toFixed(1)}% share`;
        return <g key={item.label} role="button" tabIndex={0} aria-pressed={selected}
          onClick={() => toggleDimension(chart.dimension!, item.label)}
          onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); toggleDimension(chart.dimension!, item.label); } }}>
          <title>{tooltip}</title>
          <text x="0" y={index * 38 + 19}>{item.label.slice(0, 25)}</text>
          <rect x={x} y={index * 38 + 4} width={width} height={barHeight} rx="4" fill={color} opacity={selected ? 1 : .86} />
          <text x="525" y={index * 38 + 19}>{formatValue(item.value, monetary)}</text>
          <text x="620" y={index * 38 + 19} textAnchor="end">{share.toFixed(1)}%</text>
        </g>;
      })}
    </svg>;
  };

  const renderDistribution = (chart: DashboardPayload["charts"][number]) => {
    const distribution = distributionFor(chart);
    if (!distribution.values.length) return <p className="dashboard-chart-empty">No profiled numeric measure is available for this run.</p>;
    const maxCount = Math.max(1, ...distribution.values);
    const stats = distribution.stats;
    const min = stats.min ?? 0;
    const max = stats.max ?? min;
    const range = max - min || 1;
    const x = (value: number) => 48 + ((value - min) / range) * 560;
    const barWidth = 560 / distribution.values.length;
    return <>
      <svg viewBox="0 0 640 260" role="img" aria-label={chart.title}>
        {[0, 1, 2, 3].map((step) => <line key={step} x1="44" x2="612" y1={24 + step * 45} y2={24 + step * 45} stroke="var(--border-subtle)" strokeDasharray="3 5" />)}
        {distribution.values.map((count, index) => {
          const height = count / maxCount * 165;
          const label = distribution.labels[index] || `Bin ${index + 1}`;
          return <g key={`${label}-${index}`}><title>{`${label}: ${count.toLocaleString()} observations`}</title>
            <rect x={48 + index * barWidth} y={205 - height} width={Math.max(1, barWidth - 1)} height={height} fill="#56B4E9" /></g>;
        })}
        {(["p25", "median", "p75"] as const).map((key, index) => {
          const value = stats[key];
          if (typeof value !== "number" || !Number.isFinite(value)) return null;
          const marker = x(value);
          return <g key={key}><title>{`${key === "median" ? "Median" : key.toUpperCase()}: ${formatValue(value, chart.metric_key === primaryMetric?.metric_key && primaryMetric.aggregation !== "count")}`}</title>
            <line x1={marker} x2={marker} y1="28" y2="207" stroke={["#0072B2", "#D55E00", "#009E73"][index]} strokeWidth="2" strokeDasharray="5 4" />
          </g>;
        })}
        <text x="48" y="235">{formatValue(min, chart.metric_key === primaryMetric?.metric_key && primaryMetric.aggregation !== "count")}</text><text x="608" y="235" textAnchor="end">{formatValue(max, chart.metric_key === primaryMetric?.metric_key && primaryMetric.aggregation !== "count")}</text>
      </svg>
      <div className="payload-quantiles">{(["min", "p25", "median", "p75", "max"] as const).map((key) =>
        <span key={key}>{key === "median" ? "Median" : key.toUpperCase()} <strong>{formatValue(stats[key], chart.metric_key === primaryMetric?.metric_key && primaryMetric.aggregation !== "count")}</strong></span>)}</div>
    </>;
  };

  const renderCorrelation = (chart: DashboardPayload["charts"][number]) => {
    const columns = chart.matrix_columns || [];
    const pairs = correlationsFor(chart);
    if (columns.length < 2 || !pairs.length) {
      return <p className="dashboard-chart-empty">At least two profiled numeric measures are needed for a correlation heatmap.</p>;
    }
    const matrix = new Map(pairs.flatMap((pair) => [
      [`${pair.x}|${pair.y}`, pair.value] as const,
      [`${pair.y}|${pair.x}`, pair.value] as const,
    ]));
    columns.forEach((column) => matrix.set(`${column}|${column}`, 1));
    const cell = 42;
    const xOffset = 126;
    const yOffset = 38;
    const colorFor = (value: number) => value >= 0
      ? `rgba(0, 114, 178, ${Math.max(.15, Math.abs(value))})`
      : `rgba(213, 94, 0, ${Math.max(.15, Math.abs(value))})`;
    return <svg viewBox={`0 0 ${xOffset + columns.length * cell + 10} ${yOffset + columns.length * cell + 10}`} role="img" aria-label={chart.title}>
      {columns.map((column, index) => <g key={column}>
        <text x={xOffset - 8} y={yOffset + index * cell + cell / 2 + 4} textAnchor="end">{prettify(column).slice(0, 16)}</text>
        <text transform={`translate(${xOffset + index * cell + cell / 2},${yOffset - 5}) rotate(-45)`} textAnchor="start">{prettify(column).slice(0, 16)}</text>
      </g>)}
      {columns.flatMap((row, rowIndex) => columns.map((column, columnIndex) => {
        const value = matrix.get(`${row}|${column}`);
        if (value === undefined) return null;
        return <g key={`${row}-${column}`}><title>{`${prettify(row)} × ${prettify(column)}: ${value.toFixed(3)}`}</title>
          <rect x={xOffset + columnIndex * cell} y={yOffset + rowIndex * cell} width={cell - 2} height={cell - 2} rx="3" fill={colorFor(value)} />
          <text x={xOffset + columnIndex * cell + (cell - 2) / 2} y={yOffset + rowIndex * cell + cell / 2 + 4} textAnchor="middle" style={{ fill: Math.abs(value) > .65 ? "#fff" : "var(--text-primary)" }}>{value.toFixed(2)}</text>
        </g>;
      }))}
    </svg>;
  };

  return (
    <section className="interactive-payload-dashboard" aria-label="Interactive filtered dashboard">
      <div className="dashboard-section-title">
        <div><span className="eyebrow">FILTERED DECISION VIEW</span><h2>Clean data · live calculations · presentation</h2></div>
        <span>{activeFilters
          ? `${filteredRows.length.toLocaleString()} rows in the selected drill-down slice`
          : `${payload.metadata.row_count_clean.toLocaleString()} cleaned rows`}</span>
      </div>
      <div className="interactive-dashboard-controls" role="group" aria-label="Global dashboard filters">
        {payload.filters.dimensions.map((dimension) => (
          <label key={dimension.key}>{dimension.label}
            <select value={dimensionFilters[dimension.key] || ""} onChange={(event) => {
              setDimensionFilters((current) => ({ ...current, [dimension.key]: event.target.value }));
              setPage(0);
            }}>
              <option value="">All</option>
              {dimension.values.map((value) => <option key={value} value={value}>{value}</option>)}
            </select>
          </label>
        ))}
        {dateField && years.length > 0 && <label>Year
          <select value={yearFilter} onChange={(event) => { setYearFilter(event.target.value); setPage(0); }}>
            <option value="">All</option>{years.map((year) => <option key={year} value={year}>{year}</option>)}
          </select>
        </label>}
        {dateField && <>
          <label>Date from<input type="date" value={dateStart} onChange={(event) => { setDateStart(event.target.value); setPage(0); }} /></label>
          <label>Date to<input type="date" value={dateEnd} onChange={(event) => { setDateEnd(event.target.value); setPage(0); }} /></label>
        </>}
        <button type="button" className="button-secondary" onClick={resetFilters}>Reset All Filters</button>
        <button type="button" className="button-secondary" onClick={downloadCsv}>Download Filtered CSV</button>
        <button type="button" className="button-secondary" onClick={() => window.print()}>Print / Save PDF</button>
      </div>
      {filteredRows.length === 0 ? <div className="dashboard-chart-empty" role="status">No data available for selected filters</div> : <>
        <div className="payload-kpi-grid">
          {kpiValues.map((kpi) => <Card className="payload-kpi-card" key={kpi.key}>
            <span>{kpi.label}</span><strong>{formatValue(kpi.current, kpi.aggregation !== "count")}</strong>
            <small>Baseline: {formatValue(kpi.baseline, kpi.aggregation !== "count")} · Variance: {kpi.variance === null ? "Not available" : `${(kpi.variance * 100).toFixed(1)}%`}</small>
          </Card>)}
        </div>
        <div className="payload-chart-grid">
          {payload.charts.filter((chart) =>
            getChartKind(chart) !== "distribution" || chartHasContext(chart) || chart.values.length > 1
          ).map((chart) => {
            const kind = getChartKind(chart);
            return <Card className={`payload-chart-card payload-chart-${kind}`} key={chart.key}>
              <h3>{chartTitle(chart)}</h3>
              {kind === "trend" ? renderTrend(chart)
                : kind === "distribution" ? renderDistribution(chart)
                  : kind === "correlation" ? renderCorrelation(chart)
                    : renderBars(chart)}
            </Card>;
          })}
        </div>
        <Card className="payload-records-card">
          <div className="payload-records-heading"><div><h3>Filtered clean records</h3><span>{filteredRows.length.toLocaleString()} rows · page {page + 1} of {pageCount}</span></div>
            <div className="payload-pagination">
              <button type="button" disabled={page === 0} onClick={() => setPage(0)}>First</button>
              <button type="button" disabled={page === 0} onClick={() => setPage((current) => Math.max(0, current - 1))}>Previous</button>
              <button type="button" disabled={page >= pageCount - 1} onClick={() => setPage((current) => Math.min(pageCount - 1, current + 1))}>Next</button>
              <button type="button" disabled={page >= pageCount - 1} onClick={() => setPage(pageCount - 1)}>Last</button>
            </div>
          </div>
          <div className="payload-records-table-wrap"><table><thead><tr>{columns.map((column) => <th key={column}>{column.replaceAll("_", " ")}</th>)}</tr></thead>
            <tbody>{pageRows.map((row, rowIndex) => <tr key={`${page}-${rowIndex}`}>{columns.map((column) => <td key={column} title={formatIdentifierValue(row[column], column)}>{formatIdentifierValue(row[column], column) || "—"}</td>)}</tr>)}</tbody>
          </table></div>
        </Card>
      </>}
      <Card className="payload-governance">
        <h3>Governance &amp; Reconciliation</h3>
        <p><strong>Last refresh (UTC):</strong> {payload.metadata.generated_at}</p>
        <p><strong>Data source:</strong> {payload.metadata.data_source}</p>
        <p><strong>Sample size:</strong> n = {payload.metadata.row_count_clean.toLocaleString()} cleaned rows ({payload.metadata.row_count_raw.toLocaleString()} raw rows)</p>
        <div><strong>KPI definitions</strong><ul>{payload.metadata.kpi_definitions.map((item) => <li key={item.key}>{item.label}: {item.definition}</li>)}</ul></div>
        <details>
          <summary>Governance Rules &amp; Caveats ({payload.metadata.caveats.length}) — Click to expand</summary>
          <ul>{(payload.metadata.caveats.length ? payload.metadata.caveats : ["None recorded."]).map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}</ul>
        </details>
      </Card>
    </section>
  );
}

function DashboardEmptyChart({ busy, text }: { busy: boolean; text: string }) {
  return <div className="dashboard-chart-empty">{busy && <LoaderCircle size={16} className="spin" />}{text}</div>;
}

// ── KPI Card Component ────────────────────────────────────────────────────────
function KpiCard({
  label, value, note, accent, donut, tooltip
}: {
  label: string;
  value: string;
  note: string;
  accent: string;
  donut?: number;
  tooltip?: string;
}) {
  const safeDonut = donut !== undefined && Number.isFinite(donut) ? Math.max(0, Math.min(1, donut)) : null;

  return (
    <Card className={"kpi-card kpi-accent-" + accent} title={tooltip}>
      <div className="kpi-top">
        <span className="kpi-label">{label}</span>
        {safeDonut !== null && (
          <svg width="34" height="34" viewBox="0 0 34 34" className="kpi-donut" aria-hidden="true">
            <circle cx="17" cy="17" r="13" fill="none" stroke="var(--border-subtle)" strokeWidth="4" />
            <circle
              cx="17"
              cy="17"
              r="13"
              fill="none"
              stroke="var(--accent-primary)"
              strokeWidth="4"
              strokeDasharray={`${safeDonut * 81.7} 81.7`}
              strokeLinecap="round"
              transform="rotate(-90 17 17)"
            />
          </svg>
        )}
      </div>
      <strong className="kpi-value" title={value}>{value}</strong>
      <small className="kpi-note" title={tooltip}>{note}</small>
    </Card>
  );
}

type CanonicalSemanticRole = "Identifier" | "Measure" | "Timestamp" | "Free Text" | "Dimension";

function classifySemanticRole(column: {
  name?: string;
  type?: string;
  semantic_role?: string;
  distinct_count?: number | null;
}): CanonicalSemanticRole {
  const role = String(column.semantic_role || "").trim().toLowerCase();
  const colName = String(column.name || "").trim().toLowerCase();
  const sqlType = String(column.type || "").trim().toUpperCase();
  const isNumericSql = /^(BIGINT|INT|INTEGER|DOUBLE|FLOAT|DECIMAL|NUMERIC|REAL|HUGEINT|SMALLINT|TINYINT)/.test(sqlType);
  const isDateSql = /^(DATE|DATETIME|TIMESTAMP)/.test(sqlType);
  const isCoord = role === "geolocation_coordinate"
    || role.includes("coord")
    || /(?:^|_)(lat|lng|lon|latitude|longitude)$/.test(colName);
  if (isCoord) return "Measure";
  const isDimAttr = /(?:^|_)(state|country|region|province|category|status|type|method|tier)$/.test(colName)
    && !/(?:^|_)(id|pk|fk|uuid|guid)$/.test(colName);
  if (
    isDimAttr
    || role.includes("geography")
    || role.includes("lifecycle")
    || role.includes("segment")
    || role.includes("lever")
    || role === "categorical"
    || role === "categorical_dimension"
  ) {
    return "Dimension";
  }
  if (role.includes("ident") || role.includes("key")) return "Identifier";
  if (role.includes("date") || role.includes("time") || isDateSql) return "Timestamp";
  if (role.includes("measure") || role.includes("numeric") || role === "metric") return "Measure";
  if (role.includes("free") || role.includes("text")) return "Free Text";
  if (
    isNumericSql
    && !role.includes("bounded")
    && !role.includes("ordinal")
  ) {
    return "Measure";
  }
  if (
    !isNumericSql
    && column.distinct_count != null
    && column.distinct_count > 100
    && /desc|comment|note|title|reason|narrative|summary|feedback|review/.test(String(column.name || "").toLowerCase())
  ) {
    return "Free Text";
  }
  return "Dimension";
}

type RelRow = Record<string, unknown>;

function dedupeSchemaRelationships(rawRels: RelRow[], tables: SchemaTable[]): RelRow[] {
  const colsByTable = new Map<string, Set<string>>();
  for (const t of tables) {
    colsByTable.set(
      t.name.toLowerCase(),
      new Set((t.columns || []).map((c) => String(c.name || "").toLowerCase()).filter(Boolean)),
    );
  }
  const canonical: RelRow[] = [];
  const seenPairs = new Set<string>();
  const ordered = [...rawRels].sort((a, b) => Number(Boolean(b.usedInMasterTable)) - Number(Boolean(a.usedInMasterTable)));
  for (const rel of ordered) {
    const fromT = String(rel.fromTable || rel.left || "");
    const toT = String(rel.toTable || rel.right || "");
    const fromC = String(rel.fromColumn || "");
    const toC = String(rel.toColumn || "");
    if (!fromT || !toT || !fromC || !toC) continue;
    const fromSet = colsByTable.get(fromT.toLowerCase());
    const toSet = colsByTable.get(toT.toLowerCase());
    if (fromSet && fromSet.size > 0 && !fromSet.has(fromC.toLowerCase())) continue;
    if (toSet && toSet.size > 0 && !toSet.has(toC.toLowerCase())) continue;
    const sideA = `${fromT.toLowerCase()}.${fromC.toLowerCase()}`;
    const sideB = `${toT.toLowerCase()}.${toC.toLowerCase()}`;
    const pairKey = sideA < sideB ? `${sideA}|${sideB}` : `${sideB}|${sideA}`;
    if (seenPairs.has(pairKey)) continue;
    seenPairs.add(pairKey);
    canonical.push(rel);
  }
  return canonical;
}

// ── Data Model Diagram Component ──────────────────────────────────────────────
function DataModelBox({
  run, schema, goModel
}: {
  run: Run;
  schema: Schema | null;
  goModel: () => void;
}) {
  const hasCustomSchema = run.files.some((file) => file.name === "model_schema.png");
  const diagram = apiUrl("/api/runs/" + encodeURIComponent(run.run_id) + "/model-diagram");
  const tables = (schema?.tables || []).filter((table) => table.name !== "final_analytics_dataset");
  const rawRels = schema?.relationships || (Array.isArray(run.quality?.applied_relationships) ? run.quality.applied_relationships : []);
  const rels = dedupeSchemaRelationships(rawRels, tables);

  if (tables.length > 0) {
    if (tables.length === 1 && rels.length === 0) {
      const table = tables[0];
      const groups = new Map<string, string[]>();
      const pluralGroup: Record<CanonicalSemanticRole, string> = {
        Measure: "Measures",
        Dimension: "Dimensions",
        Timestamp: "Timestamps",
        Identifier: "Identifiers",
        "Free Text": "Free text",
      };
      for (const column of table.columns || []) {
        if (isInternalFieldName(column.name)) continue;
        const group = pluralGroup[classifySemanticRole(column)];
        groups.set(group, [...(groups.get(group) || []), column.name]);
      }
      const order = ["Measures", "Dimensions", "Timestamps", "Identifiers", "Free text"];
      const orderedGroups = [...groups.entries()].sort((a, b) => order.indexOf(a[0]) - order.indexOf(b[0]));
      return (
        <div className="data-model-canvas single-table-canvas">
          <div className="model-fact-box">
            <div className="fact-header">
              <span className="fact-title">{prettify(table.name)}</span>
              <span className="fact-pill">FACT GRAIN · {n(table.rows || run.rows_kept)} rows · {table.columns?.filter((c) => !isInternalFieldName(c.name)).length || 0} fields</span>
            </div>
            <div className="fact-body">
              {orderedGroups.map(([group, columns]) => (
                <div className="fact-role-group" key={group}>
                  <strong>{group} ({columns.length})</strong><span>{columns.slice(0, 14).join(" · ")}{columns.length > 14 ? ` +${columns.length - 14} more` : ""}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      );
    }

    const factTable = tables.find((t) => t.role === "fact") || tables[0];
    const relForDim = (dimName: string) =>
      rels.find((r) => String(r.toTable || r.right || "").toLowerCase() === dimName.toLowerCase())
      || rels.find((r) => String(r.fromTable || r.left || "").toLowerCase() === dimName.toLowerCase());
    const allDims = tables.filter((t) => t.name !== factTable?.name);
    const dimTables = allDims.filter((t) => Boolean(relForDim(t.name)));
    const unjoinedTables = allDims.filter((t) => !relForDim(t.name));

    return (
      <div style={{ display: "grid", gap: 10 }}>
      <div className="data-model-canvas">
        {/* Connected Dimension / Child Tables (both direct and multi-hop) */}
        {dimTables.length > 0 ? (
          <div className="model-dim-links">
            {dimTables.map((table, idx) => {
              const rel = relForDim(table.name);
              const cov = rel && typeof rel.fkValueCoverage === "number" ? `${(Number(rel.fkValueCoverage) * 100).toFixed(1)}% match` : "Verified";
              const cardLabel = rel ? String(rel.observed_cardinality || rel.cardinality || "") : "";
              const srcTbl = rel ? String(rel.fromTable || rel.left || table.name || "").trim() : "";
              const tgtTbl = rel ? String(rel.toTable || rel.right || factTable?.name || "").trim() : "";
              const fromCol = rel ? String(rel.fromColumn || "").trim() : "";
              const toCol = rel ? String(rel.toColumn || "").trim() : "";
              const keyHint = rel && (fromCol || toCol)
                ? `${srcTbl ? `${srcTbl}.` : ""}${fromCol} -> ${tgtTbl ? `${tgtTbl}.` : ""}${toCol}`
                : "";
              const badgeText = [cov, cardLabel, keyHint].filter(Boolean).join(" · ");
              return (
                <div className="model-dim-link-row" key={table.name || idx}>
                  <div className="model-table-box dim-box">
                    <strong className="table-box-title">{prettify(table.name)}</strong>
                    <span className="table-box-sub">{String(table.role || "DIM").toUpperCase()} · {n(table.rows || 0)} rows · {table.columns?.length || 0} cols</span>
                  </div>
                  <div className="connector-branch">
                    <span className="match-tag" title={badgeText}>{badgeText}</span>
                  </div>
                </div>
              );
            })}
          </div>
        ) : (
          <div className="model-dim-links">
            <div className="model-dim-link-row">
              <div className="model-table-box dim-box">
                <strong className="table-box-title">No Verified Foreign Links</strong>
                <span className="table-box-sub">Standalone fact table</span>
              </div>
              <div className="connector-branch">
                <span className="match-tag">Standalone fact table</span>
              </div>
            </div>
          </div>
        )}

        {/* Fact Table Card */}
        {factTable && (
          <div className="model-fact-box">
            <div className="fact-header">
              <span className="fact-title">{prettify(factTable.name)}</span>
              <span className="fact-pill">FACT · {n(factTable.rows || run.rows_kept)} rows</span>
            </div>
            <div className="fact-body">
              {factTable.columns && factTable.columns.length > 0 ? (
                factTable.columns.filter((c) => !isInternalFieldName(c.name)).slice(0, 5).map((col, idx) => (
                  <div key={col.name} className={"fact-field " + (idx === 0 || col.isPrimaryKey ? "fact-pk" : "fact-fk")}>
                    {idx === 0 || col.isPrimaryKey ? <Key size={12} className="key-icon" /> : <ArrowUpRight size={12} />}
                    <span>{col.name}</span>
                  </div>
                ))
              ) : (
                <div className="fact-field fact-pk">
                  <Key size={12} className="key-icon" />
                  <span>record_id</span>
                </div>
              )}
              <div className="fact-footer-cols">
                {factTable.columns && factTable.columns.length > 5
                  ? `+${factTable.columns.length - 5} more business fields`
                  : "Denormalized analytical grain"}
              </div>
            </div>
          </div>
        )}

        <div className="model-meta-col">
          <span>{dimTables.length > 0 ? `${dimTables.length} joined (${rels.length} validated relationship${rels.length === 1 ? "" : "s"})` : "single-table"}</span>
          <span>{rels.length > 0 ? "validated relational model" : "denormalized analytical mart"}</span>
          <button className="text-button" style={{ marginTop: 6 }} onClick={goModel}>
            Schema details <ArrowRight size={12} />
          </button>
        </div>
      </div>
      {unjoinedTables.length > 0 && (
        <div style={{ fontSize: 11.5, color: "var(--text-secondary)", padding: "4px 6px" }}>
          <strong>Unjoined reference table{unjoinedTables.length === 1 ? "" : "s"} (no direct join key to fact table):</strong>{" "}
          {unjoinedTables.map((t) => prettify(t.name)).join(", ")}
        </div>
      )}
      </div>
    );
  }

  // Fallback to diagram image if available
  if (hasCustomSchema) {
    return (
      <div className="data-model-box">
        <a href={diagram} target="_blank" rel="noreferrer" className="data-model-img-link">
          <RunImage src={diagram} alt="Data model diagram" className="data-model-thumb" ready={exportsAreReady(run.exports_status)} />
        </a>
        <button className="text-button" style={{ marginTop: 8 }} onClick={goModel}>
          View full schema details <ArrowRight size={11} />
        </button>
      </div>
    );
  }

  return (
    <div className="data-model-canvas" style={{ justifyContent: "center" }}>
      <Empty title="Model schema" detail="Schema data is being processed for this run." icon={<Network size={20} />} />
    </div>
  );
}

// ── Master Table Preview Component ───────────────────────────────────────────
function MasterTablePreview({
  run, csvFiles, selectedFile, onSelectFile, preview, busy, goPreview
}: {
  run: Run;
  csvFiles: OutputFile[];
  selectedFile: string;
  onSelectFile: (name: string) => void;
  preview: Preview | null;
  busy: boolean;
  goPreview: () => void;
}) {
  return (
    <div>
      {csvFiles.length > 1 && (
        <div style={{ display: "flex", gap: 6, marginBottom: 8, overflowX: "auto" }}>
          {csvFiles.map((file) => (
            <button
              key={file.name}
              type="button"
              className={"hero-stat-pill" + (selectedFile === file.name ? " active-pill" : "")}
              style={{
                cursor: "pointer",
                background: selectedFile === file.name ? "rgba(155,139,255,.2)" : "var(--surface-tint)",
                borderColor: selectedFile === file.name ? "rgba(155,139,255,.4)" : "var(--surface-border)",
                color: selectedFile === file.name ? "#c4b8ff" : "#aebbd0",
              }}
              onClick={() => onSelectFile(file.name)}
            >
              {file.name}
            </button>
          ))}
        </div>
      )}

      {busy ? (
        <div style={{ padding: 24, textAlign: "center", color: "#8492a7" }}>
          <LoaderCircle className="spin" size={16} /> Loading table rows...
        </div>
      ) : preview && preview.rows.length > 0 ? (
        <div className="table-wrap master-preview-table">
          <table>
            <thead>
              <tr>
                {preview.columns.filter((col) => !isGenericColumnHeader(col) && !isAuditCompanionColumn(col)).map((col) => (
                  <th key={col} title={col} style={{ whiteSpace: "nowrap" }}>{formatColumnHeader(col)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {preview.rows.slice(0, 5).map((row, idx) => (
                <tr key={idx}>
                  {preview.columns.filter((col) => !isGenericColumnHeader(col) && !isAuditCompanionColumn(col)).map((col, cIdx) => {
                    const val = row[col];
                    const isId = cIdx === 0 || col.toLowerCase().includes("id");
                    return (
                      <td key={col}>
                        {isId ? <span className="order-badge">{formatIdentifierValue(val, col) || "—"}</span> : (val == null || val === "" ? "—" : formatPreviewValue(val, col))}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div style={{ padding: 24, textAlign: "center", color: "#8492a7" }}>
          Open the Data Preview tab to load table rows.
        </div>
      )}

      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 8 }}>
        <button className="text-button" onClick={goPreview}>
          Open full data browser ({preview ? n(preview.total_rows) : 0} rows) <ArrowRight size={11} />
        </button>
        {selectedFile && (
          <button
            type="button"
            className="text-button"
            style={{ color: "var(--accent-primary)" }}
            onClick={() => void authorizedDownload(fileUrl(run.run_id, selectedFile), selectedFile)}
          >
            <ArrowDownToLine size={11} /> Download full CSV
          </button>
        )}
      </div>
    </div>
  );
}

// ── Preview Panel (Full Data Browser) ─────────────────────────────────────────
function PreviewPanel({
  run, files, selected, setSelected, preview, busy, page, setPage, pageSize, setPageSize
}: {
  run: Run;
  files: OutputFile[];
  selected: string;
  setSelected: (value: string) => void;
  preview: Preview | null;
  busy: boolean;
  page: number;
  setPage: (value: number) => void;
  pageSize: number;
  setPageSize: (value: number) => void;
}) {
  const pageCount = preview?.page_count || 1;
  const shownPage = preview?.page || page;
  const [pageInput, setPageInput] = useState(String(page));
  const [showAuditCols, setShowAuditCols] = useState(false);
  useEffect(() => setPageInput(String(page)), [page]);
  const basePreviewColumns = (preview?.columns || []).filter((col) => !isGenericColumnHeader(col));
  const auditCompanionCount = basePreviewColumns.filter((col) => isAuditCompanionColumn(col)).length;
  const visiblePreviewColumns = showAuditCols
    ? basePreviewColumns
    : basePreviewColumns.filter((col) => !isAuditCompanionColumn(col));

  if (!files.length) {
    return (
      <Card className="panel">
        <Empty title="No cleaned CSV outputs" detail="This run did not create a CSV table to preview." icon={<Table2 size={20} />} />
      </Card>
    );
  }

  const goToPage = () => {
    const requested = Number(pageInput);
    if (Number.isFinite(requested)) setPage(Math.max(1, Math.min(pageCount, Math.trunc(requested))));
  };

  return (
    <Card className="panel">
      <PanelTitle
        title="Cleaned data preview"
        subtitle="Browse all cleaned tables, column by column with pagination."
        icon={<Table2 size={16} />}
      />

      <div className="preview-tools">
        <label>
          Choose table
          <select value={selected} onChange={(event) => setSelected(event.target.value)}>
            {files.map((file) => <option key={file.name} value={file.name}>{file.name}</option>)}
          </select>
        </label>
        <label className="preview-page-size">
          Rows per page
          <select value={pageSize} onChange={(event) => setPageSize(Number(event.target.value))}>
            <option value={50}>50</option>
            <option value={100}>100</option>
            <option value={250}>250</option>
          </select>
        </label>
        {preview && (
          <span className="preview-count">
            {n(preview.total_rows)} rows · {visiblePreviewColumns.length} columns
            {run.population_funnel?.eligible_orders && run.population_funnel.eligible_orders !== preview.total_rows && selected === "final_analytics_dataset.csv"
              ? ` (${n(run.population_funnel.eligible_orders)} eligible for KPIs)`
              : ""}
            {!showAuditCols && auditCompanionCount > 0 ? ` (${auditCompanionCount} audit hidden)` : ""}
          </span>
        )}
        {auditCompanionCount > 0 && (
          <label className="preview-audit-toggle" style={{ display: "inline-flex", alignItems: "center", gap: 6, cursor: "pointer", fontSize: 12 }}>
            <input type="checkbox" checked={showAuditCols} onChange={(e) => setShowAuditCols(e.target.checked)} />
            Show audit columns ({auditCompanionCount})
          </label>
        )}
        {preview && (
          <a href={fileUrl(run.run_id, preview.filename)} download>
            <ArrowDownToLine size={13} />Download full file
          </a>
        )}
      </div>

      {busy ? (
        <p className="loading" role="status">
          <LoaderCircle className="spin" size={16} />Loading rows...
        </p>
      ) : preview && (
        <>
          <div className="table-wrap preview-table" aria-label={preview.filename + " data rows"}>
            <table aria-label={preview.filename}>
              <thead>
                <tr>
                  {visiblePreviewColumns.map((column) => (
                    <th key={column} title={column} style={{ whiteSpace: "nowrap" }}>
                      {formatColumnHeader(column)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {preview.rows.map((row, index) => (
                  <tr key={(shownPage - 1) * pageSize + index}>
                    {visiblePreviewColumns.map((column) => {
                      const value = row[column];
                      return (
                        <td key={column} title={value ?? ""}>
                          {value == null || value === "" ? "" : formatPreviewValue(value, column)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
            {!preview.rows.length && <p className="preview-empty">This table has no data rows.</p>}
          </div>

          <nav className="preview-pagination" aria-label="Table pagination">
            <span aria-live="polite">Page <strong>{shownPage}</strong> of <strong>{pageCount}</strong></span>
            <label className="page-jump">
              Go to page
              <input
                type="number"
                min={1}
                max={pageCount}
                value={pageInput}
                disabled={busy}
                aria-label="Go to page number"
                onChange={(event) => setPageInput(event.target.value)}
                onKeyDown={(event) => { if (event.key === "Enter") goToPage(); }}
              />
              <button type="button" className="page-button" onClick={goToPage} disabled={busy}>Go</button>
            </label>
            <div>
              <button type="button" className="page-button" onClick={() => setPage(1)} disabled={busy || shownPage <= 1}>First</button>
              <button type="button" className="page-button" onClick={() => setPage(shownPage - 1)} disabled={busy || !preview.has_previous}>Previous</button>
              <button type="button" className="page-button" onClick={() => setPage(shownPage + 1)} disabled={busy || !preview.has_next}>Next</button>
              <button type="button" className="page-button" onClick={() => setPage(pageCount)} disabled={busy || shownPage >= pageCount}>Last</button>
            </div>
          </nav>
        </>
      )}
    </Card>
  );
}

// ── Model Panel ───────────────────────────────────────────────────────────────
function ModelPanel({ run, schema, busy }: { run: Run; schema: Schema | null; busy: boolean }) {
  const [roleFilter, setRoleFilter] = useState<string>("All");
  const [colSearch, setColSearch] = useState("");
  const [showImageDiagram, setShowImageDiagram] = useState(false);

  const tables = (schema?.tables || []).filter((table) => table.name !== "final_analytics_dataset");
  const rawRelationships = schema?.relationships || (Array.isArray(run.quality?.applied_relationships) ? run.quality.applied_relationships : []);
  const relationships = dedupeSchemaRelationships(rawRelationships, tables);
  const hasSingleTable = tables.length === 1 && relationships.length === 0;
  const businessColumns = tables.flatMap((table) =>
    (table.columns || [])
      .filter((column) => !isInternalFieldName(column.name))
      .map((column) => ({ ...column, tableName: table.name }))
  );
  const diagram = apiUrl("/api/runs/" + encodeURIComponent(run.run_id) + "/model-diagram");
  const hasDiagram = run.files.some((file) => file.name === "model_schema.png");
  const semanticRole = (column: NonNullable<SchemaTable["columns"]>[number]) => classifySemanticRole(column);

  const roleCounts = businessColumns.reduce<Record<string, number>>((acc, col) => {
    const r = semanticRole(col);
    acc[r] = (acc[r] || 0) + 1;
    return acc;
  }, {});
  const avgNullPct = businessColumns.length
    ? businessColumns.reduce((sum, c) => sum + (finiteNumber(c.null_percent) ?? 0), 0) / businessColumns.length
    : 0;
  const filteredColumns = businessColumns.filter((col) => {
    const r = semanticRole(col);
    if (roleFilter !== "All" && r !== roleFilter) return false;
    if (colSearch.trim()) {
      const needle = colSearch.trim().toLowerCase();
      return `${col.tableName} ${col.name} ${col.type || ""} ${r}`.toLowerCase().includes(needle);
    }
    return true;
  });

  return (
    <div className="stack">
      <Card className="panel">
        <div className="dashboard-heading" style={{ marginBottom: 14 }}>
          <PanelTitle
            title="Semantic Data Model & Schema"
            subtitle="Verified entity grain, relationship keys, and column-level completeness profile."
            icon={<Network size={16} />}
          />
          {!hasSingleTable && hasDiagram && (
            <button
              type="button"
              className="model-role-pill"
              onClick={() => setShowImageDiagram((v) => !v)}
            >
              {showImageDiagram ? "Show interactive diagram" : "Show rendered PNG diagram"}
            </button>
          )}
        </div>

        <div className="model-kpi-strip">
          <div className="model-kpi-card"><span>Tables</span><strong>{n(tables.length || run.table_count)}</strong></div>
          <div className="model-kpi-card"><span>Business Fields</span><strong>{n(businessColumns.length)}</strong></div>
          <div className="model-kpi-card"><span>Validated Joins</span><strong>{n(relationships.length)}</strong></div>
          <div className="model-kpi-card"><span>Field Completeness</span><strong>{(100 - avgNullPct).toFixed(1)}%</strong></div>
        </div>

        <div className="schema-image">
          {busy ? (
            <p className="loading"><LoaderCircle size={16} className="spin" />Loading schema...</p>
          ) : (!hasSingleTable && hasDiagram && showImageDiagram) ? (
            <a href={diagram} target="_blank" rel="noreferrer" title="Open full resolution diagram">
              <RunImage src={diagram} alt="Data model diagram" ready={exportsAreReady(run.exports_status)} />
            </a>
          ) : tables.length > 0 ? (
            <DataModelBox run={run} schema={schema} goModel={() => undefined} />
          ) : hasDiagram ? (
            <a href={diagram} target="_blank" rel="noreferrer" title="Open full resolution diagram">
              <RunImage src={diagram} alt="Data model diagram" ready={exportsAreReady(run.exports_status)} />
            </a>
          ) : (
            <Empty title="Diagram not rendered" detail="View columnar details below." icon={<Network size={20} />} />
          )}
        </div>

        {relationships.length > 0 && (
          <div className="model-rel-grid" aria-label="Validated relationships">
            {relationships.map((rel, idx) => {
              const fromT = String(rel.fromTable || rel.left || "");
              const fromC = String(rel.fromColumn || "");
              const toT = String(rel.toTable || rel.right || "");
              const toC = String(rel.toColumn || "");
              const cov = typeof rel.fkValueCoverage === "number" ? `${(rel.fkValueCoverage * 100).toFixed(1)}% FK coverage` : "Validated key";
              return (
                <div className="model-rel-card" key={`${fromT}.${fromC}-${toT}.${toC}-${idx}`}>
                  <div className="model-rel-card-head">
                    <span>{prettify(fromT)} → {prettify(toT)}</span>
                    <span className="match-tag">{cov}</span>
                  </div>
                  <div className="model-rel-card-meta">
                    <code>{fromC} = {toC}</code>
                    {Boolean(rel.observed_cardinality || rel.cardinality) && (
                      <span>· {String(rel.observed_cardinality || rel.cardinality)}</span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {tables.length > 0 && (
          <section className="schema-browser schema-browser-full-width" aria-label="Complete business schema">
            <div className="schema-browser-heading">
              <h3>Business Column Dictionary</h3>
              <span>Showing {filteredColumns.length} of {businessColumns.length} fields across {tables.length} table{tables.length === 1 ? "" : "s"}</span>
            </div>
            <div className="model-filter-bar">
              <input
                type="search"
                className="model-search-input"
                placeholder="Search field name, table, or SQL type..."
                value={colSearch}
                onChange={(e) => setColSearch(e.target.value)}
                aria-label="Filter schema columns"
              />
              <div className="model-role-pills" role="group" aria-label="Filter by semantic role">
                {["All", "Measure", "Dimension", "Timestamp", "Identifier", "Free Text"].map((role) => {
                  const count = role === "All" ? businessColumns.length : (roleCounts[role] || 0);
                  if (role !== "All" && count === 0) return null;
                  return (
                    <button
                      key={role}
                      type="button"
                      className={"model-role-pill" + (roleFilter === role ? " active" : "")}
                      onClick={() => setRoleFilter(role)}
                    >
                      {role} ({count})
                    </button>
                  );
                })}
              </div>
            </div>
            <div className="schema-columns schema-semantic-table">
              <div className="schema-dictionary-table-wrap">
                <table className="schema-dictionary-table">
                  <thead><tr>
                    <th>Table</th><th>Business Column</th><th>SQL Type</th>
                    <th>Semantic Role</th><th>Null %</th><th>Distinct Count</th>
                  </tr></thead>
                  <tbody>
                    {filteredColumns.map((column) => {
                      const nullPct = finiteNumber(column.null_percent);
                      const completePct = nullPct === null ? 100 : Math.max(0, Math.min(100, 100 - nullPct));
                      const roleName = semanticRole(column);
                      return (
                        <tr key={`${column.tableName}.${column.name}`}>
                          <td>{prettify(column.tableName)}</td>
                          <td title={column.name}><strong>{formatColumnHeader(column.name)}</strong></td>
                          <td><code>{column.type || "VARCHAR"}</code></td>
                          <td><span className={"semantic-role-badge role-" + roleName.toLowerCase().replace(/\s+/g, "-")}>{roleName}</span></td>
                          <td>
                            {nullPct === null ? "—" : (
                              <div className="null-cell">
                                <span className="null-bar-track"><span className="null-bar-fill" style={{ width: `${completePct}%`, background: nullPct > 15 ? "var(--accent-warning)" : "var(--accent-primary)" }} /></span>
                                <span>{nullPct.toFixed(1)}%</span>
                              </div>
                            )}
                          </td>
                          <td>{column.distinct_count == null ? "—" : n(column.distinct_count)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </section>
        )}
      </Card>
    </div>
  );
}

// ── Deliverables & Email Component ───────────────────────────────────────────
function Deliverables({
  run, exportsStatus, recipient, setRecipient, email, send
}: {
  run: Run;
  exportsStatus?: string;
  recipient: string;
  setRecipient: (value: string) => void;
  email: EmailState;
  send: () => void;
}) {
  const [previewFile, setPreviewFile] = useState<OutputFile | null>(null);

  // Files produced by the senior-analyst package are grouped by name so they never get buried among cleaned data.
  const analystNames = new Set([
    "analysis_workbook.xlsx", "excel_interactive_dashboard.xlsx", "executive_insight_report.pdf", "executive_insight_report.md", "quality_report.pdf",
    "00_README_deliverables_index.md", "recommendations.csv", "insights.csv", "kpi_definitions.csv", "data_quality_scorecard.csv",
    "metrics_registry.json", "semantic_plan.json", "qa_audit_report.json",
    "column_quality.csv", "cleaning_log.csv", "data_issues_register.csv", "data_dictionary.csv", "reconciliation_report.csv",
    "analysis_queries.sql", "assumptions_and_limitations.md", "analysis_summary.json", "dashboard_payload.json", "data_lineage.md", "analyst_package_status.json",
  ]);
  const categories = [
    ["Analyst Package (dashboards, report, deck, notebook)", [".html", ".pptx", ".ipynb"]],
    ["Reports & Summaries", [".pdf", ".docx", ".md"]],
    ["Cleaned Data", [".csv", ".xlsx"]],
    ["Visualizations", [".png", ".jpg", ".jpeg"]],
    ["Power BI & DAX", [".dax", ".sql", ".py", ".m"]],
    ["Audit & Metadata", [".json", ".log", ".zip"]],
  ] as Array<[string, string[]]>;

  const total = run.files.reduce((sum, file) => sum + file.size, 0);

  return (
    <div className="stack">
      {exportsArePending(exportsStatus) && <ExportProgressBanner />}
      {/* Email Card */}
      <Card className="panel email-card">
        <div className="email-title">
          <div className="title-icon"><Mail size={17} /></div>
          <div>
            <h2>Email Deliverables</h2>
            <p>Send generated reports and clean datasets to stakeholders. Supports multiple recipients.</p>
          </div>
        </div>

        <div className="email-meta">
          {run.files.length} output files <i /> {size(total)} total <i /> Comma, semicolon, or new line separated
        </div>

        <label className="email-label" htmlFor="email-recipients">Recipient email addresses</label>
        <textarea
          id="email-recipients"
          rows={2}
          value={recipient}
          disabled={email.state === "sending"}
          onChange={(event) => setRecipient(event.target.value)}
          placeholder="user@example.com, user@example.com"
        />
        <small className="email-help">
          <ShieldCheck size={13} /> Addresses are sent as BCC. Large run files are shared with the listed recipients.
        </small>

        <Button
          variant="primary"
          className={"wide send-button" + (email.state === "sent" ? " sent" : email.state === "sending" ? " sending" : "")}
          disabled={!recipient.trim() || email.state === "sending" || email.state === "sent"}
          onClick={send}
          aria-live="polite"
        >
          {email.state === "sending" ? (
            <><LoaderCircle className="spin" size={15} />Sending ({email.progress ?? 0}%)…</>
          ) : email.state === "sent" ? (
            <><CheckCircle2 size={15} />Delivered</>
          ) : (
            <><Send size={15} />Send deliverables</>
          )}
        </Button>

        {email.state === "sending" && <ProgressBar value={email.progress ?? 0} label={email.message} />}

        {email.state === "sent" && (
          <div style={{ marginTop: 10 }}>
            <Notice tone="success" message={email.message} />
            {email.driveUrl && (
              <a className="drive-open-link" href={email.driveUrl} target="_blank" rel="noreferrer">
                <ArrowDownToLine size={14} /> Open Drive folder link
              </a>
            )}
          </div>
        )}

        {email.state === "error" && (
          <div style={{ marginTop: 10 }}>
            <Notice tone="error" message={email.message} />
            {email.driveUrl && (
              <a className="drive-open-link" href={email.driveUrl} target="_blank" rel="noreferrer">
                <ArrowDownToLine size={14} /> Open partial Drive upload
              </a>
            )}
          </div>
        )}
      </Card>

      {/* Download Center Card */}
      <Card className="panel">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12, marginBottom: 14 }}>
          <PanelTitle
            title="Download center"
            subtitle="Launch interactive dashboards, preview reports in-app, or download deliverables."
            icon={<ArrowDownToLine size={16} />}
          />
          <a
            href={apiUrl(`/api/runs/${encodeURIComponent(run.run_id)}/archive`)}
            download={`${run.run_id}_deliverables.zip`}
            className="hero-action-btn hero-action-purple"
            style={{ textDecoration: "none" }}
          >
            <ArrowDownToLine size={13} /> Download all as .zip
          </a>
        </div>

        {(() => {
          const htmlDash = run.files.find((f) => f.name.toLowerCase() === "interactive_dashboard.html");
          const pdfRep = run.files.find((f) => f.name.toLowerCase() === "executive_insight_report.pdf");
          const wbXlsx = run.files.find((f) => f.name.toLowerCase() === "analysis_workbook.xlsx");
          const deckPptx = run.files.find((f) => f.name.toLowerCase() === "executive_presentation.pptx");
          if (!htmlDash && !pdfRep && !wbXlsx && !deckPptx) return null;
          return (
            <div className="deliverables-spotlight">
              <div className="deliverables-spotlight-copy">
                <span className="eyebrow">EXECUTIVE ANALYST SUITE</span>
                <h3>{htmlDash ? "Interactive Dynamic Dashboard Ready" : "Core Analyst Package Deliverables Ready"}</h3>
                <p>Interactive cross-filtered HTML dashboard, boardroom PDF report, PowerPoint deck, and reconciliation workbook.</p>
              </div>
              <div className="deliverables-spotlight-actions">
                {htmlDash && exportsAreReady(exportsStatus) && (
                  <>
                    <button type="button" className="hero-action-btn hero-action-green" onClick={() => setPreviewFile(htmlDash)}>
                      <Eye size={14} /> Preview Interactive Dashboard
                    </button>
                  {htmlDash && exportsAreReady(exportsStatus) && (
                    <button
                      type="button"
                      className="hero-action-btn hero-action-outline"
                      onClick={() => void authorizedDownload(fileUrl(run.run_id, htmlDash.name) + "?inline=true", htmlDash.name, true)}
                    >
                      <ArrowUpRight size={14} /> Open Fullscreen
                    </button>
                  )}
                  </>
                )}
                {pdfRep && (
                  <button type="button" className="hero-action-btn hero-action-outline" onClick={() => setPreviewFile(pdfRep)}>
                    <FileText size={14} /> Preview Insight Report (PDF)
                  </button>
                )}
              </div>
            </div>
          );
        })()}

        {categories.map(([name, extensions]) => {
          const isAnalystGroup = name.startsWith("Analyst Package");
          const corePriority = [
            "interactive_dashboard.html",
            "executive_insight_report.pdf",
            "executive_insight_report.md",
            "executive_presentation.pptx",
            "analysis_workbook.xlsx",
            "dashboard_payload.json",
          ];
          const matches = run.files
            .filter((file) =>
              isAnalystGroup
                ? extensions.includes(file.extension) || analystNames.has(file.name)
                : extensions.includes(file.extension) && !analystNames.has(file.name),
            )
            .sort((a, b) => {
              const ia = corePriority.indexOf(a.name.toLowerCase());
              const ib = corePriority.indexOf(b.name.toLowerCase());
              if (ia >= 0 || ib >= 0) return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
              return a.name.localeCompare(b.name);
            });
          return matches.length ? (
            <section className="export-group" key={name}>
              <div className="export-heading">
                <strong>{name}</strong>
                <small>{matches.length} files</small>
              </div>
              <div className="deliverables-grid">
                {matches.map((file) => {
                  const fileType = ({ ".html": "HTML", ".pptx": "PPTX", ".md": "MD", ".json": "JSON", ".xlsx": "XLSX", ".xlsm": "XLSX", ".pdf": "PDF", ".docx": "DOCX", ".sql": "SQL", ".ipynb": "IPYNB", ".csv": "CSV", ".parquet": "PARQUET" } as Record<string, string>)[file.extension.toLowerCase()] || file.extension.replace(".", "").toUpperCase();
                  return (
                    <article className="download-tile" key={file.name}>
                      <div className="download-tile-top"><span className={`download-tile-type type-${fileType.toLowerCase()}`}>{fileType}</span><span className="download-tile-size">{size(file.size)}</span></div>
                      <h3 title={file.name}>{prettify(file.name.replace(/\.[^.]+$/, ""))}</h3>
                      <p className="download-tile-filename">{file.name}</p>
                      <div className="download-tile-actions">
                        <button
                          type="button"
                          className="preview-file-button"
                          disabled={!exportsAreReady(exportsStatus)}
                          onClick={() => setPreviewFile(file)}
                          aria-expanded={previewFile?.name === file.name}
                        >
                          <Eye size={13} /><span>Preview</span>
                        </button>
                        {file.extension.toLowerCase() === ".html" && exportsAreReady(exportsStatus) && (
                          <button
                            type="button"
                            className="download-tile-button"
                            aria-label={"Open " + file.name}
                            onClick={() => void authorizedDownload(fileUrl(run.run_id, file.name) + "?inline=true", file.name, true)}
                          >
                            <ArrowUpRight size={13} /><span>Open</span>
                          </button>
                        )}
                        <button
                          type="button"
                          className="download-tile-button"
                          aria-label={"Download " + file.name}
                          onClick={() => void authorizedDownload(fileUrl(run.run_id, file.name), file.name)}
                        >
                          <ArrowDownToLine size={14} /><span>Download</span>
                        </button>
                      </div>
                    </article>
                  );
                })}
              </div>
            </section>
          ) : null;
        })}

        {previewFile && (
          <OutputPreview key={previewFile.name} run={run} file={previewFile} onClose={() => setPreviewFile(null)} />
        )}
      </Card>
    </div>
  );
}

// ── In-App Output File Preview ────────────────────────────────────────────────
type OutputPreviewProps = { run: Run; file: OutputFile; onClose: () => void };
function OutputPreview({ run, file, onClose }: OutputPreviewProps) {
  const [data, setData] = useState<OutputPreviewData | null>(null);
  const [text, setText] = useState("");
  const [pdfBlobUrl, setPdfBlobUrl] = useState("");
  const [htmlContent, setHtmlContent] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const isImage = [".png", ".jpg", ".jpeg"].includes(file.extension);
  const isPdf = file.extension === ".pdf";
  const isHtml = file.extension === ".html";
  const isBinaryOffice = file.extension === ".pptx";
  const ready = exportsAreReady(run.exports_status);

  useEffect(() => {
    if (!ready || isImage || isBinaryOffice) return;
    let cancelled = false;
    let createdBlobUrl = "";
    setLoading(true);
    setData(null);
    setText("");
    setPdfBlobUrl("");
    setHtmlContent("");
    setError("");

    const previewable = [".csv", ".xlsx", ".xlsm", ".docx", ".zip"].includes(file.extension);
    if (isHtml) {
      fetch(fileUrl(run.run_id, file.name) + "?inline=true")
        .then(async (response) => {
          if (!response.ok) throw new Error("Interactive dashboard preview could not be loaded.");
          return response.text();
        })
        .then((value) => { if (!cancelled) setHtmlContent(value); })
        .catch((failure) => { if (!cancelled) setError(failure instanceof Error ? failure.message : "HTML preview could not be loaded."); })
        .finally(() => { if (!cancelled) setLoading(false); });
    } else if (isPdf) {
      fetch(fileUrl(run.run_id, file.name) + "?inline=true")
        .then(async (response) => {
          if (!response.ok) throw new Error("PDF preview could not be loaded.");
          const blob = await response.blob();
          return new Blob([blob], { type: "application/pdf" });
        })
        .then((blob) => {
          createdBlobUrl = URL.createObjectURL(blob);
          if (!cancelled) {
            setPdfBlobUrl(createdBlobUrl);
          } else {
            URL.revokeObjectURL(createdBlobUrl);
          }
        })
        .catch((failure) => { if (!cancelled) setError(failure instanceof Error ? failure.message : "PDF preview could not be loaded."); })
        .finally(() => { if (!cancelled) setLoading(false); });
    } else if (previewable) {
      const query = new URLSearchParams({ page: "1", page_size: "60" });
      api<OutputPreviewData>("/api/runs/" + encodeURIComponent(run.run_id) + "/preview/" + encodeURIComponent(file.name) + "?" + query.toString())
        .then((value) => { if (!cancelled) setData(value); })
        .catch((failure) => { if (!cancelled) setError(failure instanceof Error ? failure.message : "Preview could not be loaded."); })
        .finally(() => { if (!cancelled) setLoading(false); });
    } else {
      fetch(fileUrl(run.run_id, file.name))
        .then(async (response) => {
          if (!response.ok) throw new Error("This output could not be loaded for preview.");
          return response.text();
        })
        .then((value) => { if (!cancelled) setText(value); })
        .catch((failure) => { if (!cancelled) setError(failure instanceof Error ? failure.message : "Preview could not be loaded."); })
        .finally(() => { if (!cancelled) setLoading(false); });
    }
    return () => {
      cancelled = true;
      if (createdBlobUrl) URL.revokeObjectURL(createdBlobUrl);
    };
  }, [run.run_id, run.exports_status, file.name, file.extension, isImage, isPdf, isHtml, isBinaryOffice, ready]);

  return (
    <section className="output-preview" aria-label={"Preview of " + file.name}>
      <div className="output-preview-head">
        <div>
          <strong>{file.name}</strong>
          <small>{file.extension.toUpperCase()} · {size(file.size)} · in-app preview</small>
        </div>
        <button type="button" className="preview-close" onClick={onClose} aria-label="Close file preview">
          <X size={15} />
        </button>
      </div>
      {!ready ? (
        <p className="loading" role="status">File previews are available after artifact generation completes.</p>
      ) : isHtml ? (
        loading ? (
          <p className="loading" role="status"><LoaderCircle className="spin" size={16} />Loading interactive dashboard…</p>
        ) : error ? (
          <Notice tone="error" message={error} />
        ) : (
          <iframe
            className="pdf-preview"
            sandbox="allow-scripts"
            srcDoc={htmlContent}
            title={"Dashboard preview: " + file.name}
            style={{ minHeight: 720 }}
          />
        )
      ) : isBinaryOffice ? (
        <p className="loading" role="status">PowerPoint files cannot be previewed in the browser. Use the download button to open the deck.</p>
      ) : isPdf ? (
        loading ? (
          <p className="loading" role="status"><LoaderCircle className="spin" size={16} />Loading PDF preview…</p>
        ) : error ? (
          <Notice tone="error" message={error} />
        ) : pdfBlobUrl ? (
          <div className="pdf-preview-wrap">
            <iframe className="pdf-preview" src={pdfBlobUrl} title={"PDF preview: " + file.name} />
            <p className="field-hint" style={{ marginTop: 8 }}>
              <a href={fileUrl(run.run_id, file.name) + "?inline=true"} target="_blank" rel="noreferrer">Open PDF in new browser tab</a>
            </p>
          </div>
        ) : (
          <p className="loading" role="status">Preparing PDF preview…</p>
        )
      ) : isImage ? (
        <div className="image-preview">
          <RunImage src={imageUrl(run.run_id, file.name)} alt={file.name} ready={ready} />
        </div>
      ) : loading ? (
        <p className="loading" role="status"><LoaderCircle className="spin" size={16} />Loading preview…</p>
      ) : error ? (
        <Notice tone="error" message={error} />
      ) : data?.preview_type === "table" || data?.columns ? (
        <div className="output-table-wrap">
          <p>{data.sheet_name ? "Sheet: " + data.sheet_name + " · " : ""}{n(data.total_rows || 0)} rows · {n((data.columns || []).filter((col) => !isGenericColumnHeader(col)).length)} columns</p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>{(data.columns || []).filter((column) => !isGenericColumnHeader(column)).map((column) => <th key={column}>{column}</th>)}</tr>
              </thead>
              <tbody>
                {(data.rows || []).map((row, index) => (
                  <tr key={index}>
                    {(data.columns || []).filter((column) => !isGenericColumnHeader(column)).map((column) => {
                      const value = row[column];
                      return <td key={column} title={value ?? ""}>{value == null || value === "" ? "" : formatPreviewValue(value, column)}</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : data?.preview_type === "archive" ? (
        <div className="archive-preview">
          <p>{(data.files || []).length} files inside archive</p>
          {(data.files || []).map((item) => (
            <div key={item.name}>
              <span>{item.name}</span>
              <small>{size(item.size)}</small>
            </div>
          ))}
        </div>
      ) : (
        /\.(md|markdown)$/i.test(file.name)
          ? <div className="markdown-preview"><div className="markdown-content"><ReactMarkdown remarkPlugins={[remarkGfm]} urlTransform={safeMarkdownUrl} components={markdownComponents(run.run_id)}>{data?.text || text || "This file is empty."}</ReactMarkdown></div></div>
          : <pre className="text-preview">{data?.text || text || "This file is empty."}</pre>
      )}
    </section>
  );
}

// ── Generic Supporting Components ─────────────────────────────────────────────
function PanelTitle({ title, subtitle, icon }: { title: string; subtitle: string; icon: React.ReactNode }) {
  return (
    <div className="panel-title">
      <div><h2>{title}</h2><p>{subtitle}</p></div>
      <span>{icon}</span>
    </div>
  );
}

function Notice({ tone, message, onClose }: { tone: "error" | "success"; message: string; onClose?: () => void }) {
  return (
    <div className={"notice notice-" + tone} role={tone === "error" ? "alert" : "status"}>
      {tone === "error" ? <AlertCircle size={16} /> : <CheckCircle2 size={16} />}
      <span>{message}</span>
      {onClose && <button onClick={onClose} aria-label="Dismiss"><X size={15} /></button>}
    </div>
  );
}

function Empty({ title, detail, icon }: { title: string; detail: string; icon: React.ReactNode }) {
  return (
    <div className="empty-state">
      <span>{icon}</span>
      <strong>{title}</strong>
      <p>{detail}</p>
    </div>
  );
}

function Welcome({ health, onStartUpload }: { health: { llm_configured: boolean } | null; onStartUpload: () => void }) {
  return (
    <div className="welcome-grid">
      <Card className="panel workflow">
        <PanelTitle title="How DataPilot Works" subtitle="From raw business data to decision-ready artifacts." icon={<Layers3 size={16} />} />
        {[
          ["Upload Data", "Select CSVs, Excel files, Parquet, or a ZIP archive containing tables."],
          ["DuckDB Engine Cleans & Models", "Automated duplicate removal, invariant validation, and relational key detection."],
          ["Explore Insights & Deliverables", "Interactive schema diagram, paginated data browser, and downloadable reports."],
        ].map(([title, detail], index) => (
          <div className="workflow-step" key={title}>
            <i>0{index + 1}</i>
            <span><strong>{title}</strong><small>{detail}</small></span>
            <ChevronRight size={14} />
          </div>
        ))}
        <div style={{ marginTop: 14, display: "flex", alignItems: "center", justifyContent: "space-between" }}>
          <Button variant="primary" onClick={onStartUpload}>
            <Upload size={14} /> Start New Analysis
          </Button>
          <small style={{ color: "var(--text-muted)" }}>
            {health?.llm_configured ? "AI Provider: Enabled" : "Deterministic Mode"}
          </small>
        </div>
      </Card>
      <Card className="about-card">
        <div className="about-heading">
          <div className="title-icon"><Layers3 size={17} /></div>
          <div>
            <h2>DataPilot AI Analytics</h2>
            <p>A local-first analytics studio that turns multi-table datasets into validated models, DAX measures, and executive reports.</p>
          </div>
        </div>
        <div className="about-list">
          <div className="about-item"><Database size={16} /><span><strong>Embedded DuckDB</strong><small>High performance SQL engine running completely on your machine.</small></span></div>
          <div className="about-item"><BarChart3 size={16} /><span><strong>Audit & KPI Cards</strong><small>Evidence-backed metrics with row retention guarantees.</small></span></div>
          <div className="about-item"><FileSpreadsheet size={16} /><span><strong>Full Deliverables Suite</strong><small>PDF reports, Word executive summaries, DAX measures, and Power BI models.</small></span></div>
        </div>
      </Card>
    </div>
  );
}
