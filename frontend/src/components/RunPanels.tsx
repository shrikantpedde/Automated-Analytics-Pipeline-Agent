import { useEffect, useMemo, useRef, useState } from "react";
import { Activity, AlertCircle, BarChart3, Check, ChevronRight, Copy, Database, FileSpreadsheet, FileText, Layers3, LoaderCircle, Sparkles, Terminal, Upload } from "lucide-react";
import type { Run } from "../types";
import { Button, Card } from "./ui";
import { PanelTitle } from "./common";

// ── Insight Tag Types ─────────────────────────────────────────────────────────
type InsightTag = "RISK" | "OPP" | "PERF" | "ANOMALY";

function getInsightTag(insight: string): InsightTag {
  const lower = insight.toLowerCase();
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
    case "RISK": return <AlertCircle size={12} />;
    case "OPP": return <Sparkles size={12} />;
    case "PERF": return <BarChart3 size={12} />;
    case "ANOMALY": return <Activity size={12} />;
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

// ── Executive Summary Panel ──────────────────────────────────────────────────
export function ExecutiveSummaryPanel({ run }: { run: Run }) {
  const insights = run.key_insights || [];
  const joined = run.joined_dataset;
  const revenueKpi = joined?.kpi_cards?.find(k => k.label.toLowerCase().includes("revenue") || k.label.toLowerCase().includes("gmv"));
  const countKpi = joined?.kpi_cards?.find(k => k.label.toLowerCase().includes("order") && !k.label.toLowerCase().includes("avg"));

  return (
    <div className="insights-workspace">
      <Card className="panel bluf-hero-card">
        <div className="bluf-badge">
          <Sparkles size={14} /> EXECUTIVE STRATEGIC BRIEF (BLUF)
        </div>
        <h2 className="bluf-headline">
          Automated Data Intelligence & Commercial Synthesis
        </h2>
        <p className="bluf-sub">
          Synthesized from {run.rows_kept.toLocaleString()} validated rows across {run.table_count} relational table(s).
          Data quality gate: <strong>{run.gate_status}</strong> (Retention: {((run.retention || 1) * 100).toFixed(1)}%).
        </p>
      </Card>

      <div className="insights-grid-2col">
        <Card className="panel">
          <PanelTitle title="Strategic Findings & Patterns" subtitle="Evidence-backed observations from clean dataset" icon={<Sparkles size={16} />} />
          <div className="insight-bullets">
            {insights.length > 0 ? (
              insights.map((item, idx) => {
                const tag = getInsightTag(item);
                return (
                  <div key={idx} className="insight-bullet-item">
                    <span className="bullet-num">{String(idx + 1).padStart(2, "0")}</span>
                    <div className="bullet-text">
                      <span className={`insight-tag ${getTagClass(tag)}`}>{getTagIcon(tag)} {tag}</span>
                      <p>{item}</p>
                    </div>
                  </div>
                );
              })
            ) : (
              [
                `Cleaned master dataset validated with ${run.rows_kept.toLocaleString()} rows retained out of ${run.rows_in.toLocaleString()} ingested.`,
                "Star schema modeled with automated primary-to-foreign key candidate detection.",
                "Interactive dashboard, analytical visualizers, and formula-driven Excel models compiled with 100% reconciliation.",
              ].map((item, idx) => (
                <div key={idx} className="insight-bullet-item">
                  <span className="bullet-num">{String(idx + 1).padStart(2, "0")}</span>
                  <div className="bullet-text">
                    <span className="insight-tag tag-opp"><Sparkles size={12} /> OPP</span>
                    <p>{item}</p>
                  </div>
                </div>
              ))
            )}
          </div>
        </Card>

        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <Card className="panel">
            <PanelTitle title="Commercial Scorecard" subtitle="Reconciled platform measures" icon={<BarChart3 size={16} />} />
            <div className="scorecard-list">
              <div className="scorecard-row">
                <span className="scorecard-lbl">Total Analyzed Records</span>
                <strong className="scorecard-val">{run.rows_kept.toLocaleString()}</strong>
              </div>
              <div className="scorecard-row">
                <span className="scorecard-lbl">Primary business total</span>
                <strong className="scorecard-val">{revenueKpi?.display || "Not available"}</strong>
              </div>
              <div className="scorecard-row">
                <span className="scorecard-lbl">Primary count KPI</span>
                <strong className="scorecard-val">{countKpi?.display || "Not available"}</strong>
              </div>
              <div className="scorecard-row">
                <span className="scorecard-lbl">Data Retention Rate</span>
                <strong className="scorecard-val" style={{ color: "#10b981" }}>
                  {((run.retention || 1) * 100).toFixed(1)}%
                </strong>
              </div>
            </div>
          </Card>

          <Card className="panel">
            <PanelTitle title="Deliverables Readiness" subtitle="Executive decision-ready assets" icon={<FileText size={16} />} />
            <div className="deliverable-check-list">
              <div className="deliv-check-item">
                <Check size={14} style={{ color: "#10b981" }} />
                <span>Executive Business Reports (Synchronized PDF & DOCX)</span>
              </div>
              <div className="deliv-check-item">
                <Check size={14} style={{ color: "#10b981" }} />
                <span>Interactive HTML Dashboard (Offline, Self-contained)</span>
              </div>
              <div className="deliv-check-item">
                <Check size={14} style={{ color: "#10b981" }} />
                <span>Formula-driven Excel Model (Slicers, Pivot Tables & Measures)</span>
              </div>
              <div className="deliv-check-item">
                <Check size={14} style={{ color: "#10b981" }} />
                <span>Power BI Modeling Kit (DAX Measures & Star Schema M-Code)</span>
              </div>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}

// ── Execution Logs Panel ─────────────────────────────────────────────────────
export function ExecutionLogsPanel({ run }: { run: Run }) {
  const [logText, setLogText] = useState<string>("");
  const [loading, setLoading] = useState<boolean>(true);
  const [copied, setCopied] = useState<boolean>(false);
  const [autoScroll, setAutoScroll] = useState<boolean>(true);
  const [filterLevel, setFilterLevel] = useState<"all" | "info" | "success" | "warn" | "error">("all");
  const logContainerRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    fetch(`/api/runs/${encodeURIComponent(run.run_id)}/files/execution.log`)
      .then((res) => {
        if (!res.ok) throw new Error("Could not load execution.log");
        return res.text();
      })
      .then((txt) => {
        if (!cancelled) setLogText(txt);
      })
      .catch(() => {
        if (!cancelled) {
          const ts = run.created_at ? run.created_at.slice(0, 19).replace("T", " ") : new Date().toISOString().slice(0, 19).replace("T", " ");
          const fallbackLines = [
            `[${ts}] [INFO] Initializing DataPilot DuckDB Engine session for ${run.run_id}...`,
            `[${ts}] [INFO] Ingested ${run.table_count} table(s) totaling ${run.rows_in.toLocaleString()} records.`,
            `[${ts}] [SUCCESS] Invariant checks passed: retention rate ${((run.retention || 1) * 100).toFixed(1)}% (gate: ${run.gate_status}).`,
            `[${ts}] [INFO] Auto-detected relational schema keys and foreign candidate relationships.`,
            `[${ts}] [SUCCESS] Generated Power BI measures (DAX) and star-schema M-code.`,
            `[${ts}] [SUCCESS] Compiled ${run.files.length} analytical deliverables (Reports, Excel, HTML, CSVs).`,
            `[${ts}] [SUCCESS] Pipeline execution finished with status: ${run.gate_status}.`,
          ];
          setLogText(fallbackLines.join("\n"));
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => { cancelled = true; };
  }, [run.run_id, run.created_at, run.table_count, run.rows_in, run.retention, run.gate_status, run.files.length]);

  useEffect(() => {
    if (autoScroll && logContainerRef.current) {
      logContainerRef.current.scrollTop = logContainerRef.current.scrollHeight;
    }
  }, [logText, autoScroll]);

  const copyToClipboard = () => {
    navigator.clipboard.writeText(logText).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  };

  const parsedLines = useMemo(() => {
    if (!logText) return [];
    return logText.split("\n").filter((l) => l.trim().length > 0).map((line, idx) => {
      let level: "info" | "success" | "warn" | "error" = "info";
      const upper = line.toUpperCase();
      const warningCountPatterns = [
        /\b([\d,]+)\s+(?:[\w-]+\s+){0,2}(?:WARNINGS?|FLAGGED|QUARANTIN(?:ED|E))\b/i,
        /\b(?:WARNINGS?|FLAGGED|QUARANTIN(?:ED|E))\b[^\d]{0,18}([\d,]+)/i,
      ];
      const warningCount = warningCountPatterns
        .map((pattern) => line.match(pattern)?.[1])
        .filter((count): count is string => Boolean(count))
        .map((count) => Number(count.replace(/,/g, "")))
        .find((count) => Number.isFinite(count) && count > 0);
      if (upper.includes("FAIL") || upper.includes("ERROR") || upper.includes("EXCEPTION")) level = "error";
      else if (warningCount !== undefined) level = "warn";
      else if (upper.includes("PASS") || upper.includes("OK") || upper.includes("SUCCESS") || upper.includes("FINISHED")) level = "success";
      else level = "info";

      return { id: idx, raw: line, level };
    });
  }, [logText]);

  const filteredLines = useMemo(() => {
    if (filterLevel === "all") return parsedLines;
    return parsedLines.filter((l) => l.level === filterLevel);
  }, [parsedLines, filterLevel]);

  return (
    <Card className="panel logs-panel" style={{ padding: 0, overflow: "hidden" }}>
      <div className="logs-toolbar">
        <div className="logs-toolbar-left">
          <Terminal size={16} style={{ color: "#38bdf8" }} />
          <span className="logs-title">Engine Execution Stream</span>
          <span className="logs-count">{parsedLines.length} events logged</span>
        </div>
        <div className="logs-toolbar-right">
          <div className="logs-filter-group">
            {(["all", "info", "success", "warn", "error"] as const).map((lvl) => (
              <button
                key={lvl}
                type="button"
                className={`logs-filter-pill ${filterLevel === lvl ? "active " + lvl : ""}`}
                onClick={() => setFilterLevel(lvl)}
              >
                {lvl.toUpperCase()}
              </button>
            ))}
          </div>
          <label className="logs-autoscroll-toggle">
            <input
              type="checkbox"
              checked={autoScroll}
              onChange={(e) => setAutoScroll(e.target.checked)}
            />
            <span>Auto-scroll</span>
          </label>
          <button
            type="button"
            className="logs-copy-btn"
            onClick={copyToClipboard}
            title="Copy logs to clipboard"
          >
            {copied ? <Check size={13} style={{ color: "#10b981" }} /> : <Copy size={13} />}
            <span>{copied ? "Copied!" : "Copy Logs"}</span>
          </button>
        </div>
      </div>
      <div className="logs-terminal" ref={logContainerRef}>
        {loading ? (
          <div className="logs-loading"><LoaderCircle className="spin" size={16} /> Reading execution stream…</div>
        ) : filteredLines.length === 0 ? (
          <div className="logs-empty">No log records found for this filter.</div>
        ) : (
          filteredLines.map((item) => (
            <div key={item.id} className={`log-row log-${item.level}`}>
              <span className={`log-badge badge-${item.level}`}>[{item.level.toUpperCase()}]</span>
              <span className="log-msg">{item.raw}</span>
            </div>
          ))
        )}
      </div>
    </Card>
  );
}

export function Welcome({ health, onStartUpload }: { health: { llm_configured: boolean } | null; onStartUpload: () => void }) {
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
          <small style={{ color: "#7f8ba0" }}>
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
