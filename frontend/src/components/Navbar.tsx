import { BarChart3, Code2, FileText, GitFork, ListChecks, Sparkles, Upload } from "lucide-react";
import type { AppView } from "../types";

type NavigationItem = { id: AppView; label: string; icon: typeof Upload };
const primaryItems: NavigationItem[] = [
  { id: "upload", label: "Upload & Process", icon: Upload },
  { id: "dashboard", label: "Interactive Dashboard", icon: BarChart3 },
  { id: "deliverables", label: "Deliverables & Downloads", icon: FileText },
];
type WorkspaceTabId = "dashboard" | "data_preview" | "data_model" | "insights_sql" | "deliverables_audit";
const workspaceItems: Array<{ id: WorkspaceTabId; label: string; icon: typeof Upload }> = [
  { id: "dashboard", label: "Overview", icon: BarChart3 },
  { id: "data_preview", label: "Data Preview", icon: FileText },
  { id: "data_model", label: "Data Model", icon: GitFork },
  { id: "insights_sql", label: "Insights & SQL", icon: Code2 },
  { id: "deliverables_audit", label: "Deliverables & Audit", icon: ListChecks },
];

export function AppSidebar({ view, onNavigate }: { view: AppView; onNavigate: (view: AppView) => void }) {
  return (
    <aside className="sidebar icon-rail" aria-label="Main Navigation">
      <div className="rail-brand"><div className="brand-mark" title="DataPilot AI"><Sparkles size={18} /></div></div>
      <nav className="rail-nav">
        {primaryItems.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            title={label}
            aria-label={label}
            aria-current={view === id ? "page" : undefined}
            className={`rail-btn${view === id ? " active" : ""}`}
            onClick={() => onNavigate(id)}
          ><Icon size={18} /></button>
        ))}
      </nav>
    </aside>
  );
}

export function WorkspaceTabs({
  view, schemaSubTab, onNavigate,
}: {
  view: AppView;
  schemaSubTab: "preview" | "model";
  onNavigate: (view: AppView, subTab?: "preview" | "model") => void;
}) {
  const activeTab: WorkspaceTabId | null = view === "data_schema"
    ? schemaSubTab === "model" ? "data_model" : "data_preview"
    : view === "dashboard" || view === "insights_sql" || view === "deliverables_audit" ? view : null;

  return (
    <nav className="tabs" role="tablist" aria-label="Run views">
      {workspaceItems.map(({ id, label, icon: Icon }) => (
        <button
          key={id}
          type="button"
          role="tab"
          aria-selected={activeTab === id}
          className={`tab${activeTab === id ? " selected" : ""}`}
          onClick={() => id === "data_preview"
            ? onNavigate("data_schema", "preview")
            : id === "data_model"
              ? onNavigate("data_schema", "model")
              : onNavigate(id)}
        ><Icon size={14} /><span>{label}</span></button>
      ))}
    </nav>
  );
}
