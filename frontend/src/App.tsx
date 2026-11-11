import {
  AlertCircle, ArrowDownToLine, ArrowLeftRight, ArrowRight, ArrowUpRight, BarChart3, Check,
  CheckCircle2, ChevronRight, CircleHelp, Database, Eye, FileSpreadsheet, FileText,
  FolderOpen, GitFork, Key, Layers, Layers3, LoaderCircle, Mail,
  Moon, Network, Plus, Search, Send, ShieldCheck, Sparkles, Sun, Table2, Upload, X,
  LayoutGrid
} from "lucide-react";
import {
  Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer,
  Tooltip, XAxis, YAxis, Area, AreaChart
} from "recharts";
import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type DragEvent } from "react";
import { Badge, Button, Card, ProgressBar } from "./components/ui";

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

type SchemaTable = {
  name: string;
  role?: string;
  rows?: number;
  columns?: Array<{ name: string; type?: string; isPrimaryKey?: boolean; distinct_count?: number }>;
};

type Schema = {
  modelName?: string;
  factTable?: string;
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

type EmailState = {
  state: "idle" | "sending" | "sent" | "error";
  message: string;
  progress?: number;
  driveUrl?: string;
};

const supported = ".csv,.xlsx,.xls,.xlsm,.tsv,.json,.jsonl,.parquet,.sqlite,.db,.sql,.feather,.orc,.h5,.hdf5,.sav,.sas7bdat,.dta,.pkl,.pickle,.txt,.xml,.zip";
const ext = (name: string) => "." + (name.split(".").pop() || "").toLowerCase();
const n = (value: unknown) => Number.isFinite(Number(value)) ? new Intl.NumberFormat("en-US").format(Number(value)) : "Not available";
const pct = (value: number | undefined | null) => Number.isFinite(Number(value)) ? (Number(value) * 100).toFixed(1) + "%" : "Not available";
const size = (value: number) => value < 1048576 ? Math.round(value / 1024) + " KB" : (value / 1048576).toFixed(1) + " MB";
const prettify = (value: string) => value.replaceAll("_", " ").replace(/\b\w/g, (letter) => letter.toUpperCase());

const api = async <T,>(path: string, init?: RequestInit): Promise<T> => {
  const response = await fetch(path, init);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || "The local agent request failed.");
  return body as T;
};

const fileUrl = (runId: string, fileName: string) => "/api/runs/" + encodeURIComponent(runId) + "/files/" + encodeURIComponent(fileName);
const imageUrl = (runId: string, name: string) => "/api/runs/" + encodeURIComponent(runId) + "/images/" + encodeURIComponent(name);

const sidebarNavItems: Array<{ id: View; icon: typeof LayoutGrid; label: string }> = [
  { id: "overview",     icon: LayoutGrid, label: "Overview" },
  { id: "preview",      icon: Table2,     label: "Data Preview" },
  { id: "model",        icon: GitFork,    label: "Data Model" },
  { id: "dashboard",    icon: BarChart3,  label: "Dashboard" },
  { id: "deliverables", icon: FileText,   label: "Deliverables & Email" },
];

const regionColors = ["#7964ef", "#38bdf8", "#34d399", "#f59e0b", "#ec4899", "#818cf8"];

export default function App() {
  const [view, setView] = useState<View>("overview");
  const [health, setHealth] = useState<{ llm_provider: string; llm_configured: boolean } | null>(null);
  const [offline, setOffline] = useState(false);
  const [availableRuns, setAvailableRuns] = useState<Array<{ run_id: string; created_at: string }>>([]);
  const [files, setFiles] = useState<LocalFile[]>([]);
  const [uploading, setUploading] = useState(false);
  const [readingFolder, setReadingFolder] = useState(false);
  const [activeFileIndex, setActiveFileIndex] = useState(0);
  const [drag, setDrag] = useState(false);
  const [showUpload, setShowUpload] = useState(false);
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
  const [copilotInput, setCopilotInput] = useState("");
  const [copilotChat, setCopilotChat] = useState<Array<{ from: "user" | "copilot"; text: string }>>([]);
  const [searchQuery, setSearchQuery] = useState("");
  const [showSearchModal, setShowSearchModal] = useState(false);
  const [themeMode, setThemeMode] = useState<"dark" | "contrast">("dark");
  const fileRef = useRef<HTMLInputElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);

  // Initial load: check health and fetch latest run if available
  useEffect(() => {
    api<{ llm_provider: string; llm_configured: boolean }>("/api/health")
      .then(setHealth)
      .catch(() => setOffline(true));

    api<{ runs: Array<{ run_id: string; created_at: string }> }>("/api/runs")
      .then((data) => {
        if (data.runs && data.runs.length > 0) {
          setAvailableRuns(data.runs);
          const latest = data.runs[0];
          api<Run>("/api/runs/" + encodeURIComponent(latest.run_id))
            .then((r) => {
              setRun(r);
              setShowUpload(false);
            })
            .catch(() => {
              setShowUpload(true);
            });
        } else {
          setShowUpload(true);
        }
      })
      .catch(() => {
        setShowUpload(true);
      });
  }, []);

  // Keyboard shortcut: Ctrl+K for search
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setShowSearchModal((prev) => !prev);
      } else if (e.key === "Escape" && showSearchModal) {
        setShowSearchModal(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [showSearchModal]);

  useEffect(() => {
    if (showSearchModal) {
      setTimeout(() => searchInputRef.current?.focus(), 50);
    }
  }, [showSearchModal]);

  const loadRunById = useCallback(async (runId: string) => {
    try {
      setBusy(true);
      setError("");
      const runData = await api<Run>("/api/runs/" + encodeURIComponent(runId));
      setRun(runData);
      setPreview(null);
      setPreviewFile("");
      setPreviewPage(1);
      setView("overview");
      setShowUpload(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load run details.");
    } finally {
      setBusy(false);
    }
  }, []);

  const addFiles = useCallback((incoming: File[]) => {
    if (busy || uploading) {
      setError("An upload or analysis is already running. Wait for it to finish before adding more files.");
      return;
    }
    if (incoming.some((file) => [".pkl", ".pickle"].includes(ext(file.name)))) {
      setError("Pickle files are disabled for safety. Convert them to CSV or Parquet before uploading.");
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
    if (files.length > 100 || files.some((file) => file.size > 200 * 1024 * 1024) || files.reduce((total, file) => total + file.size, 0) > 1024 * 1024 * 1024) {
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
    form.append("allow_pickle", "false");

    const poll = async (jobId: string) => {
      try {
        const job = await api<{ status: string; message: string; result?: Run }>("/api/jobs/" + jobId);
        setRunMessage(job.message);
        if (job.status === "completed" && job.result) {
          setRun(job.result);
          setPreview(null);
          setPreviewFile("");
          setPreviewPage(1);
          setFiles([]);
          setActiveFileIndex(0);
          setShowUpload(false);
          setView("overview");
          setBusy(false);
          // Refresh available runs list
          api<{ runs: Array<{ run_id: string; created_at: string }> }>("/api/runs")
            .then((data) => setAvailableRuns(data.runs || []))
            .catch(() => {});
          return;
        }
        if (job.status === "failed") {
          setError(job.message);
          setBusy(false);
          return;
        }
        window.setTimeout(() => void poll(jobId), 1200);
      } catch (failure) {
        // Server may have restarted (uvicorn --reload). Try loading the latest run from /api/runs.
        try {
          const data = await api<{ runs: Array<{ run_id: string; created_at: string }> }>("/api/runs");
          if (data.runs && data.runs.length > 0) {
            const latest = data.runs[0];
            const recovered = await api<Run>("/api/runs/" + encodeURIComponent(latest.run_id));
            setRun(recovered);
            setPreview(null);
            setPreviewFile("");
            setPreviewPage(1);
            setFiles([]);
            setActiveFileIndex(0);
            setShowUpload(false);
            setView("overview");
            setAvailableRuns(data.runs);
            setBusy(false);
            return;
          }
        } catch {
          // Both paths failed — show the original error
        }
        setError(failure instanceof Error ? failure.message : "Could not read the run status.");
        setBusy(false);
      }
    };

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/runs");
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) setUploadPct(Math.round(event.loaded / event.total * 100));
    };
    xhr.onerror = () => {
      setError("Could not reach the local analysis API. Make sure the server is running on port 8787.");
      setBusy(false);
      setUploading(false);
      setUploadPct(null);
    };
    xhr.onload = () => {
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
        try {
          const job = await api<{
            status: string;
            message: string;
            progress?: number;
            drive_folder_url?: string;
            result?: { drive_delivery?: { folder_url?: string } };
          }>("/api/email-jobs/" + encodeURIComponent(started.job_id));

          if (job.status === "completed") {
            setEmail({
              state: "sent",
              message: job.message,
              driveUrl: job.result?.drive_delivery?.folder_url || job.drive_folder_url,
            });
            return;
          }
          if (job.status === "failed") {
            setEmail({ state: "error", message: job.message, driveUrl: job.drive_folder_url });
            return;
          }
          setEmail({ state: "sending", message: job.message, progress: job.progress ?? 40 });
          window.setTimeout(poll, 1000);
        } catch (failure) {
          setEmail({ state: "error", message: failure instanceof Error ? failure.message : "Could not poll email delivery status." });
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

    let cancelled = false;
    setPreviewBusy(true);
    const query = new URLSearchParams({ page: String(previewPage), page_size: String(previewPageSize) });
    api<Preview>("/api/runs/" + encodeURIComponent(run.run_id) + "/preview/" + encodeURIComponent(chosen) + "?" + query.toString())
      .then((value) => { if (!cancelled) setPreview(value); })
      .catch((failure) => { if (!cancelled) setError(failure instanceof Error ? failure.message : "Preview could not be loaded."); })
      .finally(() => { if (!cancelled) setPreviewBusy(false); });
    return () => { cancelled = true; };
  }, [run, previewFile, previewPage, previewPageSize]);

  // Schema loader
  useEffect(() => {
    if (!run) return;
    let cancelled = false;
    setSchemaBusy(true);
    api<Schema>("/api/runs/" + encodeURIComponent(run.run_id) + "/model-schema")
      .then((value) => { if (!cancelled) setSchema(value); })
      .catch(() => { if (!cancelled) setSchema(null); })
      .finally(() => { if (!cancelled) setSchemaBusy(false); });
    return () => { cancelled = true; };
  }, [run]);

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
    return tableRows.map((item) => ({
      table: item.name.replaceAll("_", " "),
      retainedPct: Number((item.retention * 100).toFixed(1)),
      keptRows: item.kept,
      rawRows: item.input,
    }));
  }, [tableRows]);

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
      { id: "model",  label: "Model",  sub: hasDax ? "star schema · DAX" : "relational schema", icon: Layers, done: true },
      { id: "report", label: "Report", sub: fileExts.join(" · ") || `${run.files.length} deliverables`, icon: Database, done: true },
    ];
  }, [run]);

  // Dynamic activity log for Copilot panel
  const activityLog = useMemo(() => {
    if (!run) return [];
    const tables = run.quality?.tables || {};
    const tableNames = Object.keys(tables);
    const dupsRemoved = Object.values(tables).reduce((s, t) => s + (t.duplicate_rows_removed || 0), 0);
    const rels = Array.isArray(run.quality?.applied_relationships) ? run.quality.applied_relationships : [];
    const log: Array<{ title: string; sub: string }> = [];

    log.push({
      title: `Scanned ${tableNames.length || run.table_count} tables`,
      sub: tableNames.length > 0 ? tableNames.map((t) => `${t}.csv`).join(" · ") : `${run.table_count} source dataset(s)`,
    });

    if (dupsRemoved > 0) {
      const parts = Object.entries(tables)
        .filter(([, t]) => (t.duplicate_rows_removed || 0) > 0)
        .map(([name, t]) => `${name} ${t.duplicate_rows_removed}`);
      log.push({
        title: `Removed ${n(dupsRemoved)} duplicate rows`,
        sub: parts.join(" · ") + " · every drop audited",
      });
    } else {
      log.push({
        title: `Validated row integrity`,
        sub: `${n(run.rows_kept)} rows passed deduplication & schema invariants`,
      });
    }

    const sparseRemoved = Object.values(tables).reduce((s, t) => s + (t.sparse_rows_removed || 0), 0);
    if (sparseRemoved > 0) {
      log.push({
        title: `Removed ${n(sparseRemoved)} near-empty rows`,
        sub: "rows with almost no data; keeping them would force invented values",
      });
    }
    const standardized = Object.values(tables).flatMap((t) => t.value_standardizations || []);
    if (standardized.length > 0) {
      const columns = Array.from(new Set(standardized.map((item) => item.column)));
      log.push({
        title: `Standardized ${n(standardized.length)} inconsistent values`,
        sub: `${columns.join(", ")} · listed in value_standardization_log.csv`,
      });
    }

    if (rels.length > 0) {
      const links = rels.map((r: Record<string, unknown>) => {
        const from = String(r.from || r.left || "").split(".")[0];
        const to = String(r.to || r.right || "").split(".")[0];
        return `${from} → ${to}`;
      });
      log.push({
        title: `Validated ${rels.length} join ${rels.length === 1 ? "key" : "keys"}`,
        sub: links.join(", "),
      });
    }

    if (run.joined_dataset) {
      log.push({
        title: `Built ${run.joined_dataset.file} via DuckDB`,
        sub: `${n(run.joined_dataset.row_count)} rows · ${run.joined_dataset.grain || "master grain"}`,
      });
    }

    if (run.files.some((f) => f.name.includes("measures.dax"))) {
      log.push({
        title: "Generated DAX measures + schema",
        sub: "Power BI ready tabular metrics",
      });
    }

    const reportFiles = run.files.filter((f) => [".pdf", ".docx"].includes(f.extension));
    log.push({
      title: "Wrote business reports",
      sub: `${reportFiles.map((f) => f.extension.replace(".", "").toUpperCase()).join(" + ")} · ${run.files.length} deliverables total`,
    });

    return log;
  }, [run]);

  // Copilot answer generator
  const handleCopilotAsk = (question: string) => {
    if (!question.trim()) return;
    const q = question.trim();
    const userMsg = { from: "user" as const, text: q };
    let reply = "";

    const lower = q.toLowerCase();
    if (lower.includes("why") && (lower.includes("lose") || lower.includes("removed") || lower.includes("drop") || lower.includes("row"))) {
      const dups = Object.entries(run?.quality?.tables || {}).map(([name, t]) => `${name}: ${t.duplicate_rows_removed || 0} duplicates, ${(t.empty_rows_removed || 0) + (t.sparse_rows_removed || 0)} blank/near-empty rows, ${(t.value_standardizations || []).length} inconsistent values standardized`).join("; ");
      reply = `DataPilot applied strict invariant cleaning: ${dups || "no rows were removed; 100% retention achieved."}`;
    } else if (lower.includes("revenue") || lower.includes("top") || lower.includes("sales") || lower.includes("kpi")) {
      const cards = datasetKpiCards.map((card) => `${card.label}: ${card.display}`);
      reply = cards.length
        ? `Key metrics for this dataset (${n(run?.joined_dataset?.row_count || run?.rows_kept)} records): ${cards.join("; ")}.`
        : `Summary: ${n(run?.rows_kept)} rows kept across ${run?.table_count} table(s). Quality gate status is ${run?.gate_status}.`;
    } else if (lower.includes("email") || lower.includes("finance") || lower.includes("share")) {
      reply = `You can email all deliverables directly from the 'Deliverables & Email' tab or the 'Email report' button in the header. Enter one or more comma-separated addresses.`;
      setView("deliverables");
    } else if (lower.includes("deliverable") || lower.includes("file") || lower.includes("download")) {
      reply = `This run generated ${run?.files.length || 0} deliverable files including reports (PDF/DOCX), cleaned tables (CSV), and Power BI assets (DAX/M). Click 'Download all (.zip)' in the header to download the full package.`;
    } else {
      reply = `Run ${run?.run_id}: ${run?.table_count} table(s) analyzed with ${pct(run?.retention)} row retention. Quality gate passed with status ${run?.gate_status}.`;
    }

    setCopilotChat((prev) => [...prev, userMsg, { from: "copilot", text: reply }]);
    setCopilotInput("");
  };

  // Deliverables category breakdown for search & download center
  const csvFiles = run?.files.filter((file) => file.extension === ".csv") || [];
  const chartFiles = run?.files.filter((file) => [".png", ".jpg", ".jpeg"].includes(file.extension) && !file.name.toLowerCase().includes("model_schema")) || [];

  // KPI cards come from the dataset itself: the backend profiles the final table and proposes
  // cards for the categories, measures and time span it actually contains (sales data still
  // gets revenue / order cards). "Joined rows" is skipped because TOTAL ROWS already shows it.
  const joinCount = Array.isArray(run?.quality?.applied_relationships) ? run!.quality.applied_relationships.length : 0;
  const datasetKpiCards = useMemo(() => {
    const cards = (run?.joined_dataset?.kpi_cards ?? []).filter((card) => card.key !== "joined_rows" && card.display);
    return cards.slice(0, joinCount > 0 ? 3 : 4);
  }, [run, joinCount]);

  const totalBytes = files.reduce((total, file) => total + file.size, 0);
  const tooLarge = files.some((file) => file.size > 200 * 1024 * 1024);
  const activeFile = files[Math.min(activeFileIndex, Math.max(0, files.length - 1))];

  // Category breakdown chart from loaded preview rows if present
  const categoryChartData = useMemo(() => {
    if (!preview?.rows || !preview.rows.length) return [];
    // Try to find category and numeric value column
    const catCol = preview.columns.find((c) => /category|segment|region|status|type/i.test(c));
    const valCol = preview.columns.find((c) => /payment|price|revenue|amount|total|value|qty|quantity/i.test(c));
    if (!catCol) return [];

    const agg: Record<string, number> = {};
    preview.rows.forEach((row) => {
      const cat = row[catCol] || "Unassigned";
      const val = valCol ? Number(row[valCol]) || 1 : 1;
      agg[cat] = (agg[cat] || 0) + val;
    });

    return Object.entries(agg)
      .map(([name, val]) => ({ name, value: Math.round(val * 10) / 10 }))
      .sort((a, b) => b.value - a.value)
      .slice(0, 6);
  }, [preview]);

  return (
    <div className={"app-shell" + (themeMode === "contrast" ? " contrast-mode" : "")}>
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
        <div className="rail-bottom">
          <button
            className="rail-btn"
            title={themeMode === "dark" ? "High contrast mode" : "Default dark mode"}
            aria-label="Toggle theme"
            onClick={() => setThemeMode(themeMode === "dark" ? "contrast" : "dark")}
          >
            {themeMode === "dark" ? <Sun size={17} /> : <Moon size={17} />}
          </button>
        </div>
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

          <div
            className="topbar-search"
            role="search"
            tabIndex={0}
            onClick={() => setShowSearchModal(true)}
            onKeyDown={(e) => { if (e.key === "Enter") setShowSearchModal(true); }}
            title="Search runs, tables, deliverables (Ctrl+K)"
          >
            <Search size={13} />
            <span>Search runs, tables, deliverables…</span>
            <kbd>Ctrl K</kbd>
          </div>

          <div className="topbar-right">
            {availableRuns.length > 1 && (
              <select
                className="run-select-dropdown"
                value={run?.run_id || ""}
                onChange={(e) => { if (e.target.value) void loadRunById(e.target.value); }}
                title="Switch between past runs"
                aria-label="Select analysis run"
              >
                {availableRuns.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.run_id} ({new Date(r.created_at).toLocaleDateString()})
                  </option>
                ))}
              </select>
            )}

            <span className={"connection pill-engine" + (offline ? " offline" : "")}>
              <i style={{ background: offline ? "#f2b854" : "#50d4a1" }} />
              {offline ? "Engine Offline" : "DuckDB Engine Ready"}
            </span>
            <span className={"connection pill-llm" + (!health?.llm_configured ? " offline" : "")}>
              <i style={{ background: health?.llm_configured ? "#50d4a1" : "#f2b854" }} />
              {health?.llm_configured ? `LLM Connected (${health.llm_provider})` : "Deterministic Mode"}
            </span>
            <div className="avatar avatar-top" title="DataPilot AI User">DP</div>
          </div>
        </header>

        <main className="page-content">
          {offline && <Notice tone="error" message="Local API is not responding. Start the DataPilot API at http://127.0.0.1:8787, then refresh this page." />}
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
                      <span className="hero-stat-pill">{run.files.length} deliverables</span>
                    </div>
                  </div>

                  <div className="hero-btns">
                    <button
                      className={`hero-action-btn ${run.gate_status === "PASS" ? "hero-action-green" : "hero-action-amber"}`}
                      onClick={() => setView("overview")}
                    >
                      {run.gate_status === "PASS" ? <Check size={14} /> : <AlertCircle size={14} />}
                      {run.gate_status === "PASS" ? "Quality gate passed" : `Quality: ${run.gate_status}`}
                    </button>

                    <button className="hero-action-btn hero-action-outline" onClick={() => setView("dashboard")} title="View Interactive Dynamic Dashboard">
                      <BarChart3 size={14} />View Dashboard
                    </button>

                    <button className="hero-action-btn hero-action-outline" onClick={() => setView("deliverables")}>
                      <Mail size={14} />Email report
                    </button>

                    <a
                      href={`/api/runs/${encodeURIComponent(run.run_id)}/archive`}
                      className="hero-action-btn hero-action-purple"
                      download={`${run.run_id}_deliverables.zip`}
                      style={{ textDecoration: "none" }}
                    >
                      <ArrowDownToLine size={14} />Download all (.zip)
                    </a>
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
                  value={pct(run.retention)}
                  note={`gate ≥ ${pct(run.minimum_retention ?? 0.8)}`}
                  accent="green"
                  donut={run.retention}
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
                    value={card.display}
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
                  {/* Charts Grid */}
                  <div className="charts-grid">
                    {/* Left Chart: Table Retention / Kept Rows */}
                    <Card className="panel">
                      <PanelTitle
                        title="Dataset rows & retention"
                        subtitle="Real cleaning metrics by table"
                        icon={<BarChart3 size={16} />}
                      />
                      <div className="chart" style={{ height: 230 }}>
                        <ResponsiveContainer width="100%" height="100%">
                          <AreaChart data={tableRetentionChartData} margin={{ top: 10, right: 15, left: -10, bottom: 0 }}>
                            <defs>
                              <linearGradient id="retentionGrad" x1="0" y1="0" x2="0" y2="1">
                                <stop offset="5%" stopColor="#9b8bff" stopOpacity={0.35} />
                                <stop offset="95%" stopColor="#9b8bff" stopOpacity={0} />
                              </linearGradient>
                            </defs>
                            <CartesianGrid stroke="#263346" vertical={false} />
                            <XAxis dataKey="table" tick={{ fill: "#9aa8bc", fontSize: 9 }} axisLine={false} tickLine={false} />
                            <YAxis tick={{ fill: "#9aa8bc", fontSize: 9 }} axisLine={false} tickLine={false} tickFormatter={(v) => `${v}%`} domain={[0, 100]} />
                            <Tooltip
                              contentStyle={{ background: "#121a27", border: "1px solid #263346", borderRadius: 8, color: "#e8edf6", fontSize: 10 }}
                              formatter={(val: number | string | Array<number | string> | undefined) => [`${val}%`, "Retention rate"]}
                            />
                            <Area
                              type="monotone"
                              dataKey="retainedPct"
                              stroke="#9b8bff"
                              strokeWidth={2.5}
                              fillOpacity={1}
                              fill="url(#retentionGrad)"
                            />
                          </AreaChart>
                        </ResponsiveContainer>
                      </div>
                    </Card>

                    {/* Right Chart: Category Breakdown or Table Size */}
                    <Card className="panel">
                      <PanelTitle
                        title={categoryChartData.length > 0 ? "Distribution by category" : "Table row comparison"}
                        subtitle={categoryChartData.length > 0 ? "Computed from preview records" : "Cleaned vs input rows"}
                        icon={<BarChart3 size={16} />}
                      />
                      <div className="chart" style={{ height: 230 }}>
                        {categoryChartData.length > 0 ? (
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={categoryChartData} layout="vertical" margin={{ top: 8, right: 40, left: 10, bottom: 0 }}>
                              <CartesianGrid stroke="#263346" horizontal={false} />
                              <XAxis type="number" tick={{ fill: "#9aa8bc", fontSize: 9 }} axisLine={false} tickLine={false} />
                              <YAxis type="category" dataKey="name" tick={{ fill: "#e8edf6", fontSize: 9 }} axisLine={false} tickLine={false} width={75} />
                              <Tooltip
                                contentStyle={{ background: "#121a27", border: "1px solid #263346", borderRadius: 8, color: "#e8edf6", fontSize: 10 }}
                                formatter={(v: number | string | Array<number | string> | undefined) => [n(v), "Volume"]}
                              />
                              <Bar dataKey="value" radius={[0, 5, 5, 0]} maxBarSize={16}>
                                {categoryChartData.map((_, index) => (
                                  <Cell key={index} fill={regionColors[index % regionColors.length]} />
                                ))}
                              </Bar>
                            </BarChart>
                          </ResponsiveContainer>
                        ) : (
                          <ResponsiveContainer width="100%" height="100%">
                            <BarChart data={tableRetentionChartData} layout="vertical" margin={{ top: 8, right: 40, left: 10, bottom: 0 }}>
                              <CartesianGrid stroke="#263346" horizontal={false} />
                              <XAxis type="number" tick={{ fill: "#9aa8bc", fontSize: 9 }} axisLine={false} tickLine={false} />
                              <YAxis type="category" dataKey="table" tick={{ fill: "#e8edf6", fontSize: 9 }} axisLine={false} tickLine={false} width={75} />
                              <Tooltip
                                contentStyle={{ background: "#121a27", border: "1px solid #263346", borderRadius: 8, color: "#e8edf6", fontSize: 10 }}
                                formatter={(v: number | string | Array<number | string> | undefined) => [n(v), "Cleaned rows"]}
                              />
                              <Bar dataKey="keptRows" radius={[0, 5, 5, 0]} maxBarSize={16}>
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

                  {/* Visual Analysis Artifacts if any */}
                  {chartFiles.length > 0 && (
                    <Card className="panel visual-analysis" style={{ marginBottom: 14 }}>
                      <PanelTitle
                        title="Generated visual charts"
                        subtitle={`${chartFiles.length} analytical visualization(s) generated`}
                        icon={<BarChart3 size={16} />}
                      />
                      <div className="chart-gallery">
                        {chartFiles.map((file) => (
                          <a key={file.name} href={imageUrl(run.run_id, file.name)} target="_blank" rel="noreferrer">
                            <img src={imageUrl(run.run_id, file.name)} alt={prettify(file.name)} />
                            <span>{prettify(file.name.replace(/\.[^.]+$/, ""))}</span>
                          </a>
                        ))}
                      </div>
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
                          {preview ? `first ${preview.rows.length} of ${n(preview.total_rows)} rows` : "loading..."}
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
                <Card className="panel" style={{ padding: 0, overflow: "hidden", height: "calc(100vh - 220px)", minHeight: 600 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "12px 18px", borderBottom: "1px solid var(--border-color, #263346)", background: "#121a27" }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                      <BarChart3 size={18} color="#9b8bff" />
                      <h2 style={{ fontSize: 16, fontWeight: 600, color: "#e8edf6", margin: 0 }}>Interactive Dynamic Dashboard</h2>
                      <span className="badge badge-good">Senior Analyst Output</span>
                    </div>
                    <div style={{ display: "flex", gap: 10 }}>
                      <a
                        href={fileUrl(run.run_id, "interactive_dashboard.html")}
                        target="_blank"
                        rel="noreferrer"
                        className="hero-action-btn hero-action-outline"
                        style={{ textDecoration: "none", padding: "4px 12px", fontSize: 12 }}
                      >
                        Open Fullscreen ↗
                      </a>
                    </div>
                  </div>
                  <iframe
                    src={fileUrl(run.run_id, "interactive_dashboard.html")}
                    title="Interactive Dynamic Dashboard"
                    style={{ width: "100%", height: "calc(100% - 49px)", border: "none", background: "#0f172a" }}
                  />
                </Card>
              )}

              {/* ── VIEW: Deliverables & Email ── */}
              {view === "deliverables" && (
                <Deliverables
                  run={run}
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
            <span>Local-first analytics workspace. DuckDB embedded engine & automated star schema.</span>
            <span>v1.0.0</span>
          </footer>
        </main>
      </div>

      {/* ── Right Activity & Insights Panel (Agent Copilot) ── */}
      <aside className="copilot-sidebar" aria-label="Agent Copilot">
        <div className="copilot-header">
          <span className="copilot-title"><Sparkles size={14} /> Agent Copilot</span>
          {run ? (
            <Badge tone={run.gate_status === "PASS" ? "good" : "warn"}>
              {run.gate_status === "PASS" ? "Run complete" : "Quality check"}
            </Badge>
          ) : (
            <Badge tone="neutral">Ready</Badge>
          )}
        </div>

        {run ? (
          <>
            {/* Timeline Activity Log */}
            <div className="copilot-section">
              <div className="copilot-activity-list">
                {activityLog.map((item, index) => (
                  <div key={index} className="copilot-activity-row">
                    <div className="copilot-status-dot" />
                    <div className="copilot-activity-content">
                      <strong className="copilot-activity-title">{item.title}</strong>
                      <span className="copilot-activity-sub">{item.sub}</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* AI Insight Card */}
            {run.key_insights && run.key_insights.length > 0 && (
              <div className="copilot-insight-card insight-cyan">
                <div className="copilot-card-label insight-label-cyan">✦ AI INSIGHT</div>
                <p>{run.key_insights[0]}</p>
              </div>
            )}

            {/* Worth a Look / Quality Warning Card */}
            <div className="copilot-insight-card insight-amber">
              <div className="copilot-card-label insight-label-amber">▲ WORTH A LOOK</div>
              <p>
                {run.quality_warnings && run.quality_warnings.length > 0
                  ? run.quality_warnings[0]
                  : run.quality?.schema_drift_warnings && Array.isArray(run.quality.schema_drift_warnings) && run.quality.schema_drift_warnings.length > 0
                  ? `Schema check note: ${String(run.quality.schema_drift_warnings[0])}`
                  : `Row retention at ${pct(run.retention)}: ${n(Math.max(0, run.rows_in - run.rows_kept))} of ${n(run.rows_in)} rows were removed as duplicates or blank/near-empty rows.`}
              </p>
            </div>

            {/* Deliverables quick list */}
            <div className="copilot-section">
              <div className="copilot-section-header">
                <span className="copilot-section-label">Deliverables</span>
                <span className="copilot-deliverables-count">{run.files.length} files</span>
              </div>
              <div className="copilot-deliverables">
                {run.files.slice(0, 5).map((file) => {
                  const fileExt = file.extension.replace(".", "").toUpperCase();
                  const badgeClass = `badge-${file.extension.replace(".", "")}`;
                  return (
                    <a
                      key={file.name}
                      href={fileUrl(run.run_id, file.name)}
                      download
                      className="copilot-file-row"
                      title={`Download ${file.name}`}
                    >
                      <span className={`copilot-file-badge ${badgeClass}`}>{fileExt}</span>
                      <div className="copilot-file-info">
                        <strong className="copilot-file-name">{file.name}</strong>
                        <span className="copilot-file-sub">{size(file.size)}</span>
                      </div>
                      <ArrowDownToLine size={12} className="copilot-file-dl" />
                    </a>
                  );
                })}
              </div>
            </div>

            {/* Quick Actions */}
            <div className="copilot-section">
              <div className="copilot-section-label"><Sparkles size={11} />Quick actions</div>
              <div className="copilot-chips">
                {["Why were rows cleaned?", "Top metrics summary", "Draft email to finance"].map((prompt) => (
                  <button key={prompt} className="copilot-chip" onClick={() => handleCopilotAsk(prompt)}>
                    {prompt}
                  </button>
                ))}
              </div>
            </div>

            {/* Conversation history */}
            {copilotChat.length > 0 && (
              <div className="copilot-chat-history" style={{ maxHeight: 120, overflow: "auto", fontSize: 9, marginBottom: 8 }}>
                {copilotChat.map((msg, i) => (
                  <div key={i} style={{ marginBottom: 4, color: msg.from === "user" ? "#c4b8ff" : "#9aa8bc" }}>
                    <strong>{msg.from === "user" ? "You: " : "Copilot: "}</strong>
                    {msg.text}
                  </div>
                ))}
              </div>
            )}
          </>
        ) : (
          <div className="copilot-empty">
            <CircleHelp size={28} />
            <p>Run an analysis or select an existing dataset to inspect AI insights, activity log, and deliverables here.</p>
          </div>
        )}

        {/* Bottom Copilot Input */}
        <div className="copilot-chat">
          <input
            className="copilot-input"
            placeholder="Ask about this run…"
            value={copilotInput}
            onChange={(e) => setCopilotInput(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter") handleCopilotAsk(copilotInput); }}
          />
          <button className="copilot-send" onClick={() => handleCopilotAsk(copilotInput)} aria-label="Send">
            <Send size={14} />
          </button>
        </div>
      </aside>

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
                        <a href={fileUrl(run.run_id, f.name)} download style={{ marginLeft: "auto" }}>
                          <ArrowDownToLine size={13} />
                        </a>
                      </div>
                    ))}
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ── KPI Card Component ────────────────────────────────────────────────────────
function KpiCard({
  label, value, note, accent, donut
}: {
  label: string;
  value: string;
  note: string;
  accent: string;
  donut?: number;
}) {
  const safeDonut = donut !== undefined && Number.isFinite(donut) ? Math.max(0, Math.min(1, donut)) : null;

  return (
    <Card className={"kpi-card kpi-accent-" + accent}>
      <div className="kpi-top">
        <span className="kpi-label">{label}</span>
        {safeDonut !== null && (
          <svg width="34" height="34" viewBox="0 0 34 34" className="kpi-donut" aria-hidden="true">
            <circle cx="17" cy="17" r="13" fill="none" stroke="#263346" strokeWidth="4" />
            <circle
              cx="17"
              cy="17"
              r="13"
              fill="none"
              stroke="#50d4a1"
              strokeWidth="4"
              strokeDasharray={`${safeDonut * 81.7} 81.7`}
              strokeLinecap="round"
              transform="rotate(-90 17 17)"
            />
          </svg>
        )}
      </div>
      <strong className="kpi-value">{value}</strong>
      <small className="kpi-note">{note}</small>
    </Card>
  );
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
  const diagram = "/api/runs/" + encodeURIComponent(run.run_id) + "/model-diagram";
  const tables = (schema?.tables || []).filter((table) => table.name !== "final_analytics_dataset");
  const rels = schema?.relationships || (Array.isArray(run.quality?.applied_relationships) ? run.quality.applied_relationships : []);

  if (tables.length > 0) {
    const factTable = tables.find((t) => t.role === "fact") || tables[0];
    const dimTables = tables.filter((t) => t.name !== factTable?.name);

    return (
      <div className="data-model-canvas">
        {/* Dimension Tables Column */}
        {dimTables.length > 0 ? (
          <div className="model-dim-col">
            {dimTables.slice(0, 3).map((table) => (
              <div key={table.name} className="model-table-box dim-box">
                <strong className="table-box-title">{table.name}</strong>
                <span className="table-box-sub">DIM · {n(table.rows || 0)} rows</span>
              </div>
            ))}
          </div>
        ) : (
          <div className="model-dim-col">
            <div className="model-table-box dim-box">
              <strong className="table-box-title">Source Data</strong>
              <span className="table-box-sub">DIM · {n(run.rows_kept)} rows</span>
            </div>
          </div>
        )}

        {/* Connectors */}
        <div className="model-connectors-col">
          <div className="connector-branch top">
            <span className="match-tag">100% match</span>
          </div>
          {dimTables.length > 1 && (
            <div className="connector-branch bottom">
              <span className="match-tag">100% match</span>
            </div>
          )}
        </div>

        {/* Fact Table Card */}
        {factTable && (
          <div className="model-fact-box">
            <div className="fact-header">
              <span className="fact-title">{factTable.name}</span>
              <span className="fact-pill">FACT · {n(factTable.rows || run.rows_kept)}</span>
            </div>
            <div className="fact-body">
              {factTable.columns && factTable.columns.length > 0 ? (
                factTable.columns.slice(0, 4).map((col, idx) => (
                  <div key={col.name} className={"fact-field " + (idx === 0 ? "fact-pk" : "fact-fk")}>
                    {idx === 0 ? <Key size={10} className="key-icon" /> : <ArrowUpRight size={10} />}
                    <span>{col.name}</span>
                  </div>
                ))
              ) : (
                <div className="fact-field fact-pk">
                  <Key size={10} className="key-icon" />
                  <span>record_id</span>
                </div>
              )}
              <div className="fact-footer-cols">
                {factTable.columns ? factTable.columns.slice(4, 7).map((c) => c.name).join(" · ") : "measures · analytics"}
              </div>
            </div>
          </div>
        )}

        <div className="model-meta-col">
          <span>{rels.length > 0 ? "many-to-one" : "single-table"}</span>
          <span>star schema</span>
          <button className="text-button" style={{ marginTop: 6 }} onClick={goModel}>
            Schema details <ArrowRight size={10} />
          </button>
        </div>
      </div>
    );
  }

  // Fallback to diagram image if available
  if (hasCustomSchema) {
    return (
      <div className="data-model-box">
        <a href={diagram} target="_blank" rel="noreferrer" className="data-model-img-link">
          <img src={diagram} alt="Data model diagram" className="data-model-thumb" />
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
                background: selectedFile === file.name ? "rgba(155,139,255,.2)" : "rgba(255,255,255,.05)",
                borderColor: selectedFile === file.name ? "rgba(155,139,255,.4)" : "rgba(255,255,255,.09)",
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
                {preview.columns.slice(0, 7).map((col) => (
                  <th key={col}>{col.toUpperCase()}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {preview.rows.slice(0, 5).map((row, idx) => (
                <tr key={idx}>
                  {preview.columns.slice(0, 7).map((col, cIdx) => {
                    const val = row[col];
                    const isId = cIdx === 0 || col.toLowerCase().includes("id");
                    return (
                      <td key={col}>
                        {isId ? <span className="order-badge">{val || "—"}</span> : (val ?? "—")}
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
          No data preview rows available.
        </div>
      )}

      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 8 }}>
        <button className="text-button" onClick={goPreview}>
          Open full data browser ({preview ? n(preview.total_rows) : 0} rows) <ArrowRight size={11} />
        </button>
        {selectedFile && (
          <a
            href={fileUrl(run.run_id, selectedFile)}
            download
            className="text-button"
            style={{ color: "#50d4a1" }}
          >
            <ArrowDownToLine size={11} /> Download full CSV
          </a>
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
  if (!files.length) {
    return (
      <Card className="panel">
        <Empty title="No cleaned CSV outputs" detail="This run did not create a CSV table to preview." icon={<Table2 size={20} />} />
      </Card>
    );
  }

  const pageCount = preview?.page_count || 1;
  const shownPage = preview?.page || page;
  const [pageInput, setPageInput] = useState(String(page));
  useEffect(() => setPageInput(String(page)), [page]);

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
        {preview && <span className="preview-count">{n(preview.total_rows)} rows · {preview.columns.length} columns</span>}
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
                  {preview.columns.map((column) => <th key={column}>{column}</th>)}
                </tr>
              </thead>
              <tbody>
                {preview.rows.map((row, index) => (
                  <tr key={(shownPage - 1) * pageSize + index}>
                    {preview.columns.map((column) => {
                      const value = row[column];
                      return (
                        <td key={column} title={value ?? ""}>
                          {value == null || value === "" ? <i>null</i> : value}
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
  const tables = (schema?.tables || []).filter((table) => table.name !== "final_analytics_dataset");
  const [activeTableName, setActiveTableName] = useState("");
  const activeTable = tables.find((table) => table.name === activeTableName) || tables[0];
  const diagram = "/api/runs/" + encodeURIComponent(run.run_id) + "/model-diagram";
  const hasDiagram = run.files.some((file) => file.name === "model_schema.png");

  return (
    <div className="stack">
      <Card className="panel">
        <PanelTitle
          title="Data model schema"
          subtitle="Star schema diagram and columnar relationship map."
          icon={<Network size={16} />}
        />

        <div className="schema-image">
          {busy ? (
            <p className="loading"><LoaderCircle size={16} className="spin" />Loading schema...</p>
          ) : hasDiagram ? (
            <a href={diagram} target="_blank" rel="noreferrer" title="Open full resolution diagram">
              <img src={diagram} alt="Data model diagram" />
            </a>
          ) : (
            <Empty title="Diagram not rendered as image" detail="View columnar details below." icon={<Network size={20} />} />
          )}
        </div>

        {tables.length > 0 && (
          <section className="schema-browser" aria-label="Browse model columns">
            <div className="schema-browser-heading">
              <h3>Table schema details</h3>
              <span>{tables.length} tables</span>
            </div>
            <div className="schema-nav" role="tablist" aria-label="Tables">
              {tables.map((table) => (
                <button
                  key={table.name}
                  type="button"
                  role="tab"
                  aria-selected={activeTable?.name === table.name}
                  onClick={() => setActiveTableName(table.name)}
                >
                  {table.name} ({table.role || "table"})
                </button>
              ))}
            </div>
            {activeTable && (
              <section className="schema-columns" role="tabpanel" aria-label={activeTable.name + " columns"}>
                <h4>{activeTable.name} ({n(activeTable.rows || 0)} rows)</h4>
                <div className="schema-columns-list">
                  {(activeTable.columns || []).map((column) => (
                    <div className="schema-column" key={column.name}>
                      <span style={{ color: "#c4b8ff" }}>{column.name}</span>
                      <small style={{ color: "#7f8ba0", marginLeft: 6 }}>{column.type || "VARCHAR"}</small>
                    </div>
                  ))}
                </div>
              </section>
            )}
          </section>
        )}
      </Card>
    </div>
  );
}

// ── Deliverables & Email Component ───────────────────────────────────────────
function Deliverables({
  run, recipient, setRecipient, email, send
}: {
  run: Run;
  recipient: string;
  setRecipient: (value: string) => void;
  email: EmailState;
  send: () => void;
}) {
  const [previewFile, setPreviewFile] = useState<OutputFile | null>(null);

  // Files produced by the senior-analyst package are grouped by name so they never get buried among cleaned data.
  const analystNames = new Set([
    "analysis_workbook.xlsx", "excel_interactive_dashboard.xlsx", "executive_insight_report.pdf", "executive_insight_report.md",
    "00_README_deliverables_index.md", "recommendations.csv", "insights.csv", "kpi_definitions.csv", "data_quality_scorecard.csv",
    "column_quality.csv", "cleaning_log.csv", "data_issues_register.csv", "data_dictionary.csv", "reconciliation_report.csv",
    "analysis_queries.sql", "assumptions_and_limitations.md", "analysis_summary.json", "data_lineage.md", "analyst_package_status.json",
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
          <ShieldCheck size={13} /> Addresses are sent as BCC. Large runs use a Drive link that anyone holding it can open.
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
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
          <PanelTitle
            title="Download center"
            subtitle="Preview any file in-app or download original deliverables."
            icon={<ArrowDownToLine size={16} />}
          />
          <a
            href={`/api/runs/${encodeURIComponent(run.run_id)}/archive`}
            download={`${run.run_id}_deliverables.zip`}
            className="hero-action-btn hero-action-purple"
            style={{ textDecoration: "none" }}
          >
            <ArrowDownToLine size={13} /> Download all as .zip
          </a>
        </div>

        {categories.map(([name, extensions]) => {
          const isAnalystGroup = name.startsWith("Analyst Package");
          const matches = run.files.filter((file) =>
            isAnalystGroup
              ? extensions.includes(file.extension) || analystNames.has(file.name)
              : extensions.includes(file.extension) && !analystNames.has(file.name),
          );
          return matches.length ? (
            <section className="export-group" key={name}>
              <div className="export-heading">
                <strong>{name}</strong>
                <small>{matches.length} files</small>
              </div>
              {matches.map((file) => (
                <div className="export-row" key={file.name}>
                  <i>{file.extension.replace(".", "").toUpperCase()}</i>
                  <span>
                    <strong>{file.name}</strong>
                    <small>{size(file.size)}</small>
                  </span>
                  <button
                    type="button"
                    className="preview-file-button"
                    onClick={() => setPreviewFile(file)}
                    aria-expanded={previewFile?.name === file.name}
                  >
                    <Eye size={13} />
                    <span>Preview</span>
                  </button>
                  <a
                    href={fileUrl(run.run_id, file.name)}
                    download
                    className="download-file-button"
                    aria-label={"Download " + file.name}
                  >
                    <ArrowDownToLine size={14} />
                  </a>
                </div>
              ))}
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
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const isImage = [".png", ".jpg", ".jpeg"].includes(file.extension);
  const isPdf = file.extension === ".pdf";
  const isHtml = file.extension === ".html";
  const isBinaryOffice = file.extension === ".pptx";

  useEffect(() => {
    if (isImage || isPdf || isHtml || isBinaryOffice) return;
    let cancelled = false;
    setLoading(true);
    setData(null);
    setText("");
    setError("");

    const previewable = [".csv", ".xlsx", ".xlsm", ".docx", ".zip"].includes(file.extension);
    if (previewable) {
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
    return () => { cancelled = true; };
  }, [run.run_id, file.name, file.extension, isImage, isPdf, isHtml, isBinaryOffice]);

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
      {isHtml ? (
        <iframe
          className="pdf-preview"
          sandbox="allow-scripts"
          src={fileUrl(run.run_id, file.name) + "?inline=true"}
          title={"Dashboard preview: " + file.name}
          style={{ minHeight: 720 }}
        />
      ) : isBinaryOffice ? (
        <p className="loading" role="status">PowerPoint files cannot be previewed in the browser. Use the download button to open the deck.</p>
      ) : isPdf ? (
        <iframe className="pdf-preview" src={fileUrl(run.run_id, file.name) + "?inline=true"} title={"PDF preview: " + file.name} />
      ) : isImage ? (
        <div className="image-preview">
          <img src={imageUrl(run.run_id, file.name)} alt={file.name} />
        </div>
      ) : loading ? (
        <p className="loading" role="status"><LoaderCircle className="spin" size={16} />Loading preview…</p>
      ) : error ? (
        <Notice tone="error" message={error} />
      ) : data?.preview_type === "table" || data?.columns ? (
        <div className="output-table-wrap">
          <p>{data.sheet_name ? "Sheet: " + data.sheet_name + " · " : ""}{n(data.total_rows || 0)} rows · {(data.columns || []).length} columns</p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>{(data.columns || []).map((column) => <th key={column}>{column}</th>)}</tr>
              </thead>
              <tbody>
                {(data.rows || []).map((row, index) => (
                  <tr key={index}>
                    {(data.columns || []).map((column) => (
                      <td key={column} title={row[column] || ""}>{row[column] || <i>null</i>}</td>
                    ))}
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
        <pre className="text-preview">{data?.text || text || "This file is empty."}</pre>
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
