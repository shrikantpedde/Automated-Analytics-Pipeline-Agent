// Needs dev-deps: vitest jsdom @testing-library/react @testing-library/user-event
// Run: npx vitest run --environment jsdom frontend/tests/ExecutiveDashboard.test.tsx
import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { api } from "../src/services/api";
import ExecutiveDashboard from "../src/dashboard/ExecutiveDashboard";
import type { DashboardModel } from "../src/dashboard/types";

vi.mock("../src/services/api", () => ({ api: vi.fn(), apiUrl: (p: string) => p }));

beforeAll(() => {
  (globalThis as unknown as { ResizeObserver: unknown }).ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
});
afterEach(cleanup);

function fixture(): DashboardModel {
  const periods = ["2024-01", "2024-02", "2024-03", "2024-04"];
  const rows: number[][] = [];
  periods.forEach((_, p) => { rows.push([p, 0, 100 + p * 10, 10, 10], [p, 1, 40, 5, 5]); });
  const records = Array.from({ length: 60 }, (_, i) => [
    `2024-0${(i % 3) + 1}-1${i % 9}`, i % 2 === 0 ? "UK" : "DE", i === 0 ? "<img src=x onerror=alert(1)>" : i === 1 ? "=SUM(A1)" : `note ${i}`, 10 + i,
  ]);
  return {
    available: true, run_id: "run_20260101_000000",
    meta: { metric: "Revenue", agg: "sum", rows_label: "Orders", row_unit: "order", title: "Revenue Dashboard" },
    cube: {
      periods, partial: [false, false, false, true], dims: [{ key: "country", label: "Country", values: ["UK", "DE"] }], rows, undated_rows: [],
      missing_date_rows: 0, all_time_value: rows.reduce((s, r) => s + r[2], 0), all_time_rows: rows.reduce((s, r) => s + r[3], 0),
      order_unique: true, grain: "Month", has_time: true,
    },
    period_bounds: [["2024-01-01", "2024-01-31"], ["2024-02-01", "2024-02-29"], ["2024-03-01", "2024-03-31"], ["2024-04-01", "2024-04-30"]],
    dim_keys: { country: "country" }, date_key: "order_date", currency: null,
    kpi_definitions: [{ key: "primary_metric", label: "Revenue", definition: "Sum of revenue" }],
    records: { columns: ["order_date", "country", "note", "revenue"], rows: records, held: 60, truncated: false, total_clean_rows: 60 },
    governance: {
      generated_at: "2026-01-01T10:20:30Z", dataset_version: "v1", data_source: "sales.csv", row_count_raw: 70, row_count_clean: 60,
      caveats: ["Sample caveat one"], reconciliation: { reconciliation_status: "PASS", raw_rows: "70", duplicate_rows: "5", blank_or_sparse_rows: "0", quarantined_rows: "5", eligible_rows: "60" },
    },
  };
}

const noBadText = (el: HTMLElement) => { expect(el.textContent).not.toMatch(/NaN|undefined|Infinity|\[object/); };

describe("ExecutiveDashboard", () => {
  it("renders BLUF, KPI cards with baseline/variance/status, charts and governance footer without NaN", () => {
    const { container } = render(<ExecutiveDashboard model={fixture()} />);
    expect(screen.getByRole("heading", { level: 2 }).textContent).toMatch(/Revenue totals .* across .* orders/i);
    const kpis = screen.getByRole("list", { name: /key performance indicators/i });
    expect(within(kpis).getAllByRole("listitem").length).toBeGreaterThanOrEqual(4);
    expect(kpis.textContent).toMatch(/Baseline/);
    expect(kpis.textContent).toMatch(/Ahead of baseline|Declining|Slightly below/);
    const footer = screen.getByRole("contentinfo", { name: /governance context/i });
    expect(footer.textContent).toMatch(/2026-01-01T10:20:30Z/);
    expect(footer.textContent).toMatch(/sales\.csv/);
    expect(footer.textContent).toMatch(/n = 60 selected of 60/);
    expect(footer.textContent).toMatch(/raw 70 .* duplicates 5 .* quarantined 5 .* eligible 60/);
    expect(footer.textContent).toMatch(/Sum of revenue/);
    noBadText(container);
  });

  it("click-to-filter syncs KPIs, chips and the table; Reset all filters restores everything", async () => {
    const user = userEvent.setup();
    const { container } = render(<ExecutiveDashboard model={fixture()} />);
    const reset = screen.getByRole("button", { name: /reset all filters/i }) as HTMLButtonElement;
    expect(reset.disabled).toBe(true);
    const before = screen.getByRole("list", { name: /key performance indicators/i }).textContent;
    await user.click(screen.getByRole("button", { name: /^DE: / }));
    expect(reset.disabled).toBe(false);
    expect(reset.textContent).toMatch(/\(1\)/);
    expect(screen.getByRole("group", { name: /active filters/i }).textContent).toMatch(/Country: DE/);
    expect(screen.getByRole("list", { name: /key performance indicators/i }).textContent).not.toBe(before);
    expect(screen.getByText(/Drill-down: 30 matching records/)).toBeTruthy();
    noBadText(container);
    await user.click(reset);
    expect(screen.getByText(/Drill-down: 60 matching records/)).toBeTruthy();
    expect(screen.getByRole("list", { name: /key performance indicators/i }).textContent).toBe(before);
    expect((screen.getByRole("button", { name: /reset all filters/i }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("shows the zero-state (never NaN/undefined) when filters match nothing", async () => {
    const user = userEvent.setup();
    const m = fixture();
    m.cube.rows = m.cube.rows.filter((r) => !(r[0] === 3 && r[1] === 1)); // DE has no April rows
    const { container } = render(<ExecutiveDashboard model={m} />);
    await user.selectOptions(screen.getByLabelText("Date range start"), "3");
    await user.click(screen.getByRole("button", { name: /^Country filter/ }));
    await user.click(screen.getByRole("checkbox", { name: "DE" }));
    expect(screen.getAllByText(/No data available for selected filters/).length).toBeGreaterThan(2);
    expect(screen.getByRole("heading", { level: 2 }).textContent).toBe("No data available for selected filters.");
    noBadText(container);
    await user.click(screen.getByRole("button", { name: /reset all filters/i }));
    expect(screen.getByRole("heading", { level: 2 }).textContent).toMatch(/Revenue totals/);
    noBadText(container);
  });

  it("renders hostile cell content as inert text and exports a formula-safe CSV of the FILTERED rows", async () => {
    const user = userEvent.setup();
    const { container } = render(<ExecutiveDashboard model={fixture()} />);
    expect(container.querySelector("table img")).toBeNull();
    expect(container.textContent).toContain("<img src=x onerror=alert(1)>");
    let captured = "";
    const OrigBlob = globalThis.Blob;
    globalThis.Blob = class extends OrigBlob { constructor(parts: BlobPart[], o?: BlobPropertyBag) { super(parts, o); captured = String(parts[0]); } } as typeof Blob;
    (URL as unknown as { createObjectURL: () => string }).createObjectURL = vi.fn(() => "blob:x");
    (URL as unknown as { revokeObjectURL: () => void }).revokeObjectURL = vi.fn();
    await user.click(screen.getByRole("button", { name: /download filtered csv \(60 rows/i }));
    globalThis.Blob = OrigBlob;
    expect(captured.startsWith("\uFEFForder_date,country,note,revenue\r\n")).toBe(true);
    expect(captured).toContain("'=SUM(A1)");        // formula neutralised
    expect(captured.split("\r\n").length).toBe(60 + 2); // header + 60 rows + trailing newline
    await user.click(screen.getByRole("button", { name: /^DE: / }));
    await user.click(screen.getByRole("button", { name: /download filtered csv \(30 rows/i }));
  });

  it("paginates the drill-down table", async () => {
    const user = userEvent.setup();
    render(<ExecutiveDashboard model={fixture()} />);
    expect(screen.getByText(/Page 1 of 3/)).toBeTruthy();
    await user.click(screen.getByRole("button", { name: "Next" }));
    expect(screen.getByText(/Page 2 of 3/)).toBeTruthy();
    await user.selectOptions(screen.getByLabelText(/rows per page/i), "100");
    expect(screen.getByText(/Page 1 of 1/)).toBeTruthy();
  });

  it("shows empty and unavailable states instead of blank boxes", () => {
    const { container, rerender } = render(<ExecutiveDashboard runId={null} />);
    expect(container.textContent).toMatch(/Select or run an analysis/);
    rerender(<ExecutiveDashboard model={{ ...fixture(), available: false, reason: "No dashboard for this run." }} />);
    expect(container.textContent).toMatch(/No dashboard for this run\./);
  });

  it("falls back to the legacy view (with a note) when the model is unavailable", () => {
    const { container } = render(
      <ExecutiveDashboard model={{ ...fixture(), available: false, reason: "no cube in this run" }} fallback={<div data-testid="legacy">LEGACY VIEW</div>} />,
    );
    expect(screen.getByTestId("legacy").textContent).toBe("LEGACY VIEW");
    expect(container.textContent).toMatch(/Interactive executive view unavailable \(no cube in this run\)/);
  });

  it("falls back when the model request fails, and offers a retry", async () => {
    const user = userEvent.setup();
    const mocked = vi.mocked(api);
    mocked.mockRejectedValueOnce(new Error("HTTP 404"));
    render(<ExecutiveDashboard runId="run_x" fallback={<div data-testid="legacy">LEGACY VIEW</div>} />);
    expect(await screen.findByTestId("legacy")).toBeTruthy();
    expect(screen.getByRole("status").textContent).toMatch(/HTTP 404/);
    mocked.mockResolvedValueOnce(fixture());
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByTestId("executive-dashboard")).toBeTruthy();
    expect(screen.queryByTestId("legacy")).toBeNull();
  });

  it("loads the model from the API for a run id", async () => {
    vi.mocked(api).mockResolvedValueOnce(fixture());
    render(<ExecutiveDashboard runId="run_20260101_000000" />);
    expect(await screen.findByTestId("executive-dashboard")).toBeTruthy();
    expect(vi.mocked(api)).toHaveBeenLastCalledWith("/api/runs/run_20260101_000000/dashboard-model");
  });
});
