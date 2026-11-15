export type AppView = "upload" | "dashboard" | "data_schema" | "deliverables" | "logs" | "insights_sql" | "deliverables_audit";

export type OutputFile = { name: string; size: number; extension: string; url: string };
export type QualityTable = {
  raw_rows?: number;
  cleaned_rows?: number;
  retention?: number;
  duplicate_rows_removed?: number;
  empty_rows_removed?: number;
  sparse_rows_removed?: number;
  value_standardizations?: Array<{ column: string; from: string; to: string; rows: number; rule: string }>;
  retention_gate_exempt?: boolean;
  retention_gate_reason?: string;
  columns?: Array<{ name: string; type?: string }>;
};
export type JoinedKpi = { key: string; label: string; display: string; note?: string };
export type JoinedDataset = { file: string; row_count: number; grain: string; kpi_cards: JoinedKpi[] };

export type Run = {
  run_id: string;
  created_at?: string;
  gate_status: string;
  quality_check_status?: string;
  quality_warnings?: string[];
  minimum_retention?: number;
  table_count: number;
  rows_in: number;
  rows_kept: number;
  retention: number;
  kpis: Record<string, unknown>;
  key_insights: string[];
  joined_dataset?: JoinedDataset;
  quality: {
    tables?: Record<string, QualityTable>;
    applied_relationships?: Array<Record<string, unknown>>;
    schema_drift_warnings?: unknown[];
    quality_warnings?: string[];
    [key: string]: unknown;
  };
  files: OutputFile[];
  llm_calls?: number | null;
  domain_analysis?: { detected?: boolean; warnings?: string[] };
};

export type SchemaTable = {
  name: string;
  role?: string;
  rows?: number;
  cleanedFile?: string;
  columns?: Array<{ name: string; type?: string; isPrimaryKey?: boolean; distinct_count?: number }>;
};
export type Schema = {
  modelName?: string;
  factTable?: string;
  factTables?: string[];
  tables?: SchemaTable[];
  relationships?: Array<{
    from?: string;
    to?: string;
    left?: string;
    right?: string;
    fromTable?: string;
    fromColumn?: string;
    toTable?: string;
    toColumn?: string;
    [key: string]: unknown;
  }>;
  [key: string]: unknown;
};

export type Preview = {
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
export type OutputPreviewData = {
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
export type EmailState = {
  state: "idle" | "sending" | "sent" | "error";
  message: string;
  progress?: number;
  driveUrl?: string;
};

export type InsightTag = "RISK" | "OPP" | "PERF" | "ANOMALY";

export type DashboardInsight = {
  title: string;
  finding?: string;
  so_what?: string;
  evidence?: string;
  priority?: number;
  confidence?: string;
  category?: string;
  id?: string;
  tag?: InsightTag;
};

export type DashboardSummary = {
  rows_analysed?: number;
  source_rows?: number;
  data_health_score?: number | null;
  data_quality?: { after?: number | null; rag?: string };
  kpis?: Array<{ name?: string; display?: string; value?: string | number; definition?: string }>;
  insights?: Array<string | DashboardInsight>;
  recommendations?: Array<{ title?: string; action?: string; impact?: string }>;
};
export type DashboardMetricRow = Record<string, string | number | null>;
export type DashboardData = {
  available: boolean;
  run_id: string | null;
  summary: DashboardSummary | null;
  missing_values_handled: number;
  metrics: { columns: string[]; rows: DashboardMetricRow[]; total_rows: number; truncated: boolean };
};
