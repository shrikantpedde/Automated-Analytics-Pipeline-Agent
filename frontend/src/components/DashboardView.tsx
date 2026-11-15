import { useEffect, useMemo, useState } from "react";
import { AlertCircle, Activity, BarChart3, LoaderCircle, Sparkles, Table2, Upload } from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import type { DashboardData, DashboardMetricRow, DashboardInsight, InsightTag } from "../types";
import { Badge, Button, Card } from "./ui";

// ── Insight Tag Helpers ─────────────────────────────────────────────────────────
function getInsightTag(insight: DashboardInsight | string): InsightTag {
  const text = typeof insight === "string" ? insight : (insight.finding || insight.so_what || insight.title || "");
  const lower = text.toLowerCase();
  if (lower.includes("at-risk") || lower.includes("negative margin") || lower.includes("loss") || lower.includes("churn") || lower.includes("declin")) {
    return "RISK";
  }
  if (lower.includes("opportunity") || lower.includes("retention") || lower.includes("lift") || lower.includes("recovery") || lower.includes("reactivation") || lower.includes("growth")) {
    return "OPP";
  }
  if (lower.includes("anomaly") || lower.includes("deviation") || lower.includes("unexpected") || lower.includes("fell below") || lower.includes("rose above") || lower.includes("outlier")) {
    return "ANOMALY";
  }
  if (lower.includes("concentration") || lower.includes("pareto") || lower.includes("top contributor") || lower.includes("dominant") || lower.includes("performance") || lower.includes("share")) {
    return "PERF";
  }
  return "OPP";
}

function getTagIcon(tag: InsightTag) {
  switch (tag) {
    case "RISK": return <AlertCircle size={10} />;
    case "OPP": return <Sparkles size={10} />;
    case "PERF": return <BarChart3 size={10} />;
    case "ANOMALY": return <Activity size={10} />;
  }
}

function getTagClass(tag: InsightTag) {
  switch (tag) {
    case "RISK": return "tag-risk";
    case "OPP": return "tag-opp";
    case "PERF": return "tag-perf";
    case "ANOMALY": return "tag-anomaly";
  }
}

type Props = {
  data: DashboardData | null;
  loading: boolean;
  error: string;
  onUpload: () => void;
  onRetry?: () => void;
};

const numberLabel = (value: unknown) => value !== null && value !== undefined && value !== "" && Number.isFinite(Number(value))
  ? new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 }).format(Number(value))
  : "Not available";
const titleCase = (value: string) => value.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());

export default function DashboardView({ data, loading, error, onUpload, onRetry }: Props) {
  const rows = Array.isArray(data?.metrics?.rows) ? data.metrics.rows : [];
  const columns = Array.isArray(data?.metrics?.columns) ? data.metrics.columns : [];
  const [analysisType, setAnalysisType] = useState("");
  const [metricName, setMetricName] = useState("");
  const metricTypes = useMemo(() => Array.from(new Set(rows.map((row) => String(row.analysis_type || "Other")))), [rows]);

  useEffect(() => {
    setAnalysisType((current) => metricTypes.includes(current) ? current : metricTypes[0] || "");
  }, [metricTypes]);

  const familyRows = useMemo(() => rows.filter((row) => String(row.analysis_type || "Other") === analysisType), [rows, analysisType]);
  const metricNames = useMemo(() => Array.from(new Set(familyRows.map((row) => String(row.metric || "Metric")))), [familyRows]);
  useEffect(() => {
    setMetricName((current) => metricNames.includes(current) ? current : metricNames[0] || "");
  }, [metricNames]);

  const chartRows = useMemo(() => familyRows
    .filter((row) => String(row.metric || "Metric") === metricName)
    .map((row, index) => {
      const raw = row.value;
      if (raw === null || raw === undefined || raw === "") return null;
      const value = typeof raw === "number" ? raw : Number(raw);
      if (!Number.isFinite(value)) return null;
      const statistic = row.statistic || (row.mean !== null && row.mean !== undefined ? "Mean" : "");
      const label = [row.period, row.segment, statistic]
        .filter((part) => part !== null && part !== undefined && String(part).trim())
        .map(String).join(" · ") || titleCase(metricName);
      return { label: label.length > 38 ? `${label.slice(0, 35)}…` : label, value, unit: String(row.unit || ""), key: `${label}-${index}` };
    })
    .filter((row): row is { label: string; value: number; unit: string; key: string } => row !== null)
    .slice(0, 30), [familyRows, metricName]);

  const summary = data?.summary;
  const healthScore = summary?.data_health_score ?? summary?.data_quality?.after;
  const primaryKpi = summary?.kpis?.find((kpi) => kpi.display || kpi.value !== undefined);
  const rawInsights = (summary?.insights || []).slice(0, 4);
  const insights = rawInsights.map((insight, index) => ({
    ...(typeof insight === "string" ? { title: `Finding ${index + 1}`, finding: insight } : insight),
    tag: getInsightTag(insight),
  }));
  const shownColumns = columns.filter((column) => column !== "detail").slice(0, 6);

  const formatMetric = (value: unknown, unit = "") => {
    if (value === null || value === undefined || value === "") return "—";
    const numeric = typeof value === "number" ? value : Number(value);
    if (!Number.isFinite(numeric)) return String(value);
    return unit === "ratio" ? `${(numeric * 100).toFixed(1)}%` : numberLabel(numeric);
  };

  if (loading && !data) {
    return <Card className="panel dashboard-state"><LoaderCircle className="spin" size={20} /><strong>Loading dashboard data…</strong><span>Reading the run summary and advanced metrics.</span></Card>;
  }
  if (error && !data) {
    return <Card className="panel dashboard-state" role="alert">
      <AlertCircle size={21} color="#FB7185" /><strong>Dashboard data could not be loaded</strong><span>{error}</span>
      {onRetry && <Button variant="outline" onClick={onRetry}>Retry</Button>}
    </Card>;
  }
  if (!data?.available || (!summary && rows.length === 0)) {
    return <Card className="panel dashboard-state">
      <BarChart3 size={22} color="#38BDF8" /><strong>No processed dataset yet</strong>
      <span>Upload a dataset and run the pipeline. This page will show run-specific KPIs and charts.</span>
      <Button variant="primary" onClick={onUpload}><Upload size={14} /> Upload & Process</Button>
    </Card>;
  }

  const healthText = healthScore !== undefined && healthScore !== null && Number.isFinite(Number(healthScore))
    ? `${Number(healthScore).toFixed(1)}/100` : "Not available";
  const chartUnit = chartRows[0]?.unit || "";

  return <div className="dashboard-data-page">
    {error && <div className="notice notice-error" role="alert"><AlertCircle size={16} /><span>Showing saved data; refresh failed: {error}</span></div>}
    {loading && <div className="dashboard-refreshing"><LoaderCircle className="spin" size={13} /> Refreshing this run…</div>}
    <header className="dashboard-data-heading">
      <div><span className="hero-label">INTERACTIVE DASHBOARD</span><h2>{data.run_id || "Latest analysis"}</h2><p>KPIs and visualizations from this run’s summary and metric table.</p></div>
      <Badge tone="good">{numberLabel(data.metrics.total_rows)} metric rows</Badge>
    </header>

    <div className="kpi-grid dashboard-data-kpis">
      <KpiCard label="ROWS ANALYSED" value={numberLabel(summary?.rows_analysed)} note={`of ${numberLabel(summary?.source_rows)} source rows`} accent="purple" />
      <KpiCard label="MISSING VALUES HANDLED" value={numberLabel(data.missing_values_handled)} note="Filled during validated cleaning" accent="cyan" />
      <KpiCard label="DATA HEALTH" value={healthText} note={summary?.data_quality?.rag || "From the quality scorecard"} accent="green" />
      <KpiCard label={primaryKpi?.name || "ADVANCED METRICS"} value={primaryKpi?.display || (primaryKpi?.value !== undefined ? formatMetric(primaryKpi.value) : numberLabel(data.metrics.total_rows))} note={primaryKpi?.definition || "First business KPI from this run"} accent="amber" />
    </div>

    <div className="dashboard-data-grid">
      <Card className="panel dashboard-chart-card">
        <PanelTitle title="Advanced metrics explorer" subtitle="Select a metric family and measure from advanced_metrics.csv." icon={<BarChart3 size={16} />} />
        {metricTypes.length > 0 && <div className="dashboard-controls">
          <label>Metric family<select value={analysisType} onChange={(event) => setAnalysisType(event.target.value)}>{metricTypes.map((type) => <option key={type} value={type}>{titleCase(type)}</option>)}</select></label>
          {metricNames.length > 0 && <label>Measure<select value={metricName} onChange={(event) => setMetricName(event.target.value)}>{metricNames.map((name) => <option key={name} value={name}>{titleCase(name)}</option>)}</select></label>}
        </div>}
        {chartRows.length > 0 ? <div className="dashboard-metric-chart">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartRows} layout="vertical" margin={{ top: 8, right: 28, left: 16, bottom: 4 }}>
              <CartesianGrid stroke="#263346" horizontal={false} />
              <XAxis type="number" tick={{ fill: "#94A3B8", fontSize: 10 }} axisLine={false} tickLine={false} tickFormatter={(value: number) => chartUnit === "ratio" ? `${(value * 100).toFixed(0)}%` : numberLabel(value)} />
              <YAxis type="category" dataKey="label" width={160} tick={{ fill: "#CBD5E1", fontSize: 10 }} axisLine={false} tickLine={false} />
              <Tooltip contentStyle={{ background: "#1E293B", border: "1px solid #475569", borderRadius: 8, color: "#F8FAFC" }} formatter={(value: number | string | Array<number | string> | undefined, _name, item) => [formatMetric(value, String(item?.payload?.unit || "")), metricName]} />
              <Bar dataKey="value" fill="#38BDF8" radius={[0, 5, 5, 0]} maxBarSize={20} />
            </BarChart>
          </ResponsiveContainer>
        </div> : <div className="dashboard-chart-empty"><BarChart3 size={18} /><span>No numeric values are available for this metric family. The records remain available below.</span></div>}
        {data.metrics.truncated && <small className="dashboard-footnote">Chart data is limited to the first 5,000 metric rows for responsiveness.</small>}
      </Card>

      <Card className="panel dashboard-insights-card">
        <PanelTitle title="Evidence from this run" subtitle="Findings recorded in analysis_summary.json." icon={<Sparkles size={16} />} />
        {insights.length > 0 ? (
          <ul className="dashboard-insight-list">
            {insights.map((insight, index) => {
              const title = insight.title || `Finding ${index + 1}`;
              const detail = insight.finding || insight.so_what || "No narrative detail was supplied.";
              const tag = insight.tag || "OPP";
              return (
                <li key={`${title}-${index}`}>
                  <span className={`insight-tag ${getTagClass(tag)}`}>{getTagIcon(tag)} {tag}</span>
                  <strong>{title}</strong>
                  <span>{detail}</span>
                </li>
              );
            })}
          </ul>
        ) : (
          <div className="dashboard-chart-empty">No narrative insights were generated for this run.</div>
        )}
      </Card>
    </div>

    <Card className="panel dashboard-metrics-table">
      <PanelTitle title="Metric records" subtitle={`Showing ${Math.min(rows.length, 12)} of ${numberLabel(data.metrics.total_rows)} rows.`} icon={<Table2 size={16} />} />
      {rows.length > 0 && shownColumns.length > 0 ? <div className="table-scroll"><table><thead><tr>{shownColumns.map((column) => <th key={column}>{titleCase(column)}</th>)}</tr></thead><tbody>
        {rows.slice(0, 12).map((row: DashboardMetricRow, index) => <tr key={`${row.analysis_type}-${row.metric}-${index}`}>{shownColumns.map((column) => <td key={column}>{formatMetric(row[column], column === "n" ? "" : String(row.unit || ""))}</td>)}</tr>)}
      </tbody></table></div> : <div className="dashboard-chart-empty">No advanced metric rows are available for this run.</div>}
    </Card>
  </div>;
}

function KpiCard({ label, value, note, accent }: { label: string; value: string; note: string; accent: string }) {
  return <Card className={`kpi-card kpi-accent-${accent}`}><div className="kpi-top"><span className="kpi-label">{label}</span></div><strong className="kpi-value">{value}</strong><small className="kpi-note">{note}</small></Card>;
}

function PanelTitle({ title, subtitle, icon }: { title: string; subtitle: string; icon: React.ReactNode }) {
  return <div className="panel-title"><div><h2>{title}</h2><p>{subtitle}</p></div><span>{icon}</span></div>;
}
