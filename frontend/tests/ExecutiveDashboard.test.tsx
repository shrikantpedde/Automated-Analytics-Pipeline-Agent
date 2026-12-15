// Needs dev-deps: vitest jsdom @testing-library/react @testing-library/user-event
// Run: npx vitest run --environment jsdom frontend/tests/ExecutiveDashboard.test.tsx
import { StrictMode } from "react";
import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { api } from "../src/services/api";
import { loadRunImage, renderInsightHighlights, uploadTimeoutMs } from "../src/App";
import ExecutiveDashboard from "../src/dashboard/ExecutiveDashboard";
import { normalizeDashboardModel, type DashboardModel } from "../src/dashboard/types";

vi.mock("../src/services/api", () => ({ api: vi.fn(), streamChat: vi.fn(), apiUrl: (p: string) => p }));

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
      periods, period_labels: periods, partial: [false, false, false, true], dims: [{ key: "country", label: "Country", values: ["UK", "DE"] }], rows, undated_rows: [],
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
    expect(screen.getByText(/Drill-down: n = 30 of 60 cleaned rows/)).toBeTruthy();
    noBadText(container);
    await user.click(reset);
    expect(screen.getByText(/Drill-down: n = 60 of 60 cleaned rows/)).toBeTruthy();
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
    await user.click(screen.getByRole("button", { name: /download filtered csv \(n = 60 of 60 cleaned rows/i }));
    globalThis.Blob = OrigBlob;
    expect(captured.startsWith("\uFEFForder_date,country,note,revenue\r\n")).toBe(true);
    expect(captured).toContain("'=SUM(A1)");        // formula neutralised
    expect(captured.split("\r\n").length).toBe(60 + 2); // header + 60 rows + trailing newline
    await user.click(screen.getByRole("button", { name: /^DE: / }));
    await user.click(screen.getByRole("button", { name: /download filtered csv \(n = 30 of 60 cleaned rows/i }));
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

  it("shows the unavailable reason when the model is unavailable", () => {
    const { container } = render(
      <ExecutiveDashboard model={{ ...fixture(), available: false, reason: "no cube in this run" }} />,
    );
    expect(container.textContent).toMatch(/no cube in this run/);
  });

  it("shows the model request error and offers a retry", async () => {
    const user = userEvent.setup();
    const mocked = vi.mocked(api);
    mocked.mockReset();
    mocked.mockRejectedValueOnce(new Error("HTTP 404"));
    render(<ExecutiveDashboard runId="run_x" />);
    expect((await screen.findByRole("alert")).textContent).toMatch(/HTTP 404/);
    mocked.mockResolvedValueOnce(fixture());
    await user.click(screen.getByRole("button", { name: "Retry" }));
    expect(await screen.findByTestId("executive-dashboard")).toBeTruthy();
  });

  it("loads the model from the API for a run id", async () => {
    vi.mocked(api).mockResolvedValueOnce(fixture());
    render(<ExecutiveDashboard runId="run_20260101_000000" />);
    expect(await screen.findByTestId("executive-dashboard")).toBeTruthy();
    expect(vi.mocked(api)).toHaveBeenLastCalledWith("/api/runs/run_20260101_000000/dashboard-model");
  });

  it("deduplicates the dashboard model request during StrictMode effect replay", async () => {
    vi.mocked(api).mockReset();
    vi.mocked(api).mockResolvedValueOnce(fixture());
    render(<StrictMode><ExecutiveDashboard runId="run_20260101_000000" /></StrictMode>);

    expect(await screen.findByTestId("executive-dashboard")).toBeTruthy();
    expect(vi.mocked(api)).toHaveBeenCalledTimes(1);
  });

  it("normalizes incomplete and sparse canonical periods to partial periods", () => {
    const model = normalizeDashboardModel({
      ...fixture(),
      metrics_registry: {
        version: 1,
        canonical_revenue: { label: "Revenue", value: 100 },
        country_shares: { dimension: null, denominator: 100, values: [] },
        periods: {
          grain: "month",
          values: [
            { period: "2018-09", value: 100, status: "incomplete", label: "2018-09 (incomplete)" },
            { period: "2018-10", value: 0, status: "sparse", label: "2018-10 (sparse / cutoff period)" },
            { period: "2018-11", value: 0, status: "no_observations", label: "2018-11 (no observations)" },
          ],
        },
        revenue_bridge: { steps: [], foots: true, difference: 0 },
      },
    });

    expect(model.metrics_registry?.periods.values).toEqual([
      { period: "2018-09", value: 100, status: "partial", label: "2018-09 (incomplete)" },
      { period: "2018-10", value: 0, status: "partial", label: "2018-10 (sparse / cutoff period)" },
      { period: "2018-11", value: 0, status: "partial", label: "2018-11 (no observations)" },
    ]);
  });

  it("renders numeric insight tokens once", () => {
    const insight = "13.49M · 98,207 · 04 Sep 2016 · 94,990 · 41% · 22 orders";
    const { container } = render(<p>{renderInsightHighlights(insight)}</p>);

    expect(container.textContent).toBe(insight);
    expect(container.querySelectorAll("strong")).toHaveLength(7);
  });
});

describe("upload timeout", () => {
  it("scales the request timeout with the selected upload size and caps it", () => {
    expect(uploadTimeoutMs(0)).toBe(120_000);
    expect(uploadTimeoutMs(200 * 1024 * 1024)).toBe(400_000);
    expect(uploadTimeoutMs(1024 * 1024 * 1024)).toBe(600_000);
  });
});

describe("run image retry", () => {
  it("polls transient 202 responses after artifacts are ready", async () => {
    vi.useFakeTimers();
    const response = (status: number) => ({
      status,
      ok: status >= 200 && status < 300,
      blob: async () => new Blob(["png"]),
    }) as Response;
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(response(202))
      .mockResolvedValueOnce(response(202))
      .mockResolvedValueOnce(response(200));
    vi.stubGlobal("fetch", fetchMock);
    const createObjectUrl = vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:ready-image");

    try {
      const loadedImage = loadRunImage("/api/runs/retry-test/images/chart.png");
      await vi.runAllTimersAsync();
      await expect(loadedImage).resolves.toBe("blob:ready-image");
      expect(fetchMock).toHaveBeenCalledTimes(3);
    } finally {
      createObjectUrl.mockRestore();
      vi.unstubAllGlobals();
      vi.useRealTimers();
    }
  });

  it("does not request images before artifacts are ready", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    try {
      await expect(loadRunImage("/api/runs/pending/images/chart.png", false)).resolves.toBeNull();
      expect(fetchMock).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("does not retry a 409 delivery gate response", async () => {
    const response = { status: 409, ok: false } as Response;
    const fetchMock = vi.fn().mockResolvedValue(response);
    vi.stubGlobal("fetch", fetchMock);
    try {
      await expect(loadRunImage("/api/runs/blocked/images/chart.png")).rejects.toThrow("Image request failed (409)");
      expect(fetchMock).toHaveBeenCalledTimes(1);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe("P0.4 and P1.1 ExecutiveDashboard live accuracy", () => {
  it("uses eligible baseline denominator (98,207) over raw rows (99,441) and enforces [from, to] trend bounds", async () => {
    const user = userEvent.setup();
    const m = fixture();
    m.governance.row_count_raw = 99441;
    m.governance.row_count_clean = 98207;
    m.metrics_registry = {
      canonical_revenue: { label: "GMV", value: 480 },
      canonical_orders: { label: "Eligible Orders", value: 98207 },
      country_shares: { dimension: null, denominator: 480, values: [] },
      periods: { grain: "month", values: [] },
      revenue_bridge: { steps: [], foots: true, difference: 0 },
    };
    const { container } = render(<ExecutiveDashboard model={m} />);
    const footer = screen.getByRole("contentinfo", { name: /governance context/i });
    expect(footer.textContent).toMatch(/of 98,207/);
    expect(footer.textContent).not.toMatch(/n = .* of 99,441/);

    await user.selectOptions(screen.getByLabelText("Date range start"), "1");
    await user.selectOptions(screen.getByLabelText("Date range end"), "2");
    expect(screen.getByRole("heading", { level: 2 }).textContent).toMatch(/2024-02.*2024-03/);
    expect(container.querySelector("#xd-trend-title")?.textContent).toMatch(/peaked in 2024-03 at 160/);
    expect(container.querySelector("#xd-trend-title")?.textContent).not.toMatch(/2024-04/);
    expect(screen.getByRole("img", { name: /peaked in 2024-03/ })).toBeTruthy();
  });

  it("queries live /drilldown endpoint when truncated records are filtered", async () => {
    const user = userEvent.setup();
    const apiMock = vi.mocked(api);
    apiMock.mockResolvedValue({
      columns: ["order_date", "country", "note", "revenue"],
      rows: [["2024-02-15", "DE", "live row", 99.5]],
      total_rows: 42,
      page: 1,
      page_size: 25,
      page_count: 2,
    });
    const m = fixture();
    m.records.truncated = true;
    m.records.held = 60;
    m.records.total_clean_rows = 98207;
    m.governance.row_count_raw = 99441;
    m.governance.row_count_clean = 98207;
    render(<ExecutiveDashboard model={m} />);

    await user.click(screen.getByRole("button", { name: /^DE: / }));
    expect(await screen.findByText(/Drill-down: n = 42 of 98,207 cleaned rows/)).toBeTruthy();
    expect(await screen.findByText("live row")).toBeTruthy();
    expect(apiMock).toHaveBeenCalled();
    apiMock.mockReset();
  });
});
