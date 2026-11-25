// Run: npx tsx frontend/tests/dashboard-engine.selftest.ts   (no test runner needed)
import assert from "node:assert/strict";
import {
  activeFilterCount, aggregateCube, breakdown, buildKpis, csvCell, defaultFilters, filterRecords, fmtCompact, fmtPct,
  metricOf, periodSeries, toCsv, toggleDimValue, bottomLine,
} from "../src/dashboard/engine";
import type { DashboardModel } from "../src/dashboard/types";

// periods: 2024-01..2024-04 (last partial). dim0: country [UK, DE, Other]
const model: DashboardModel = {
  available: true, run_id: "run_x", meta: { metric: "Revenue", agg: "sum", rows_label: "Orders", row_unit: "order" },
  cube: {
    periods: ["2024-01", "2024-02", "2024-03", "2024-04"], partial: [false, false, false, true],
    dims: [{ key: "country", label: "Country", values: ["UK", "DE", "Other"] }],
    // [p, d0, val, n, nn]
    rows: [[0, 0, 100, 10, 10], [0, 1, 50, 5, 5], [1, 0, 120, 12, 12], [1, 1, 30, 3, 3], [2, 0, 150, 15, 15], [2, 2, 20, 2, 2], [3, 0, 10, 1, 1]],
    undated_rows: [[1, 40, 4, 4]], missing_date_rows: 4, all_time_value: 520, all_time_rows: 52, order_unique: true, grain: "Month", has_time: true,
  },
  period_bounds: [["2024-01-01", "2024-01-31"], ["2024-02-01", "2024-02-29"], ["2024-03-01", "2024-03-31"], ["2024-04-01", "2024-04-30"]],
  dim_keys: { country: "country" }, date_key: "order_date", currency: null, kpi_definitions: [],
  records: { columns: ["order_date", "country", "note"], held: 4, truncated: false, total_clean_rows: 52, rows: [
    ["2024-01-05", "UK", "=HYPERLINK(\"x\")"], ["2024-02-10", "DE", "ok"], ["2024-03-02", "Brazil", "<img src=x onerror=alert(1)>"], ["2024-03-09", "UK", "a,b"] ] },
  governance: { generated_at: "2026-01-01T00:00:00Z", dataset_version: "v", data_source: "s.csv", row_count_raw: 60, row_count_clean: 52, caveats: [], reconciliation: null },
};

const f0 = defaultFilters(model);
// totals tie: dated 480 + undated 40 = 520 == all_time_value
assert.equal(aggregateCube(model, f0).val, 520);
assert.equal(aggregateCube(model, f0).n, 52);

// narrowing the date range drops undated rows (no invented period) and re-aggregates
const feb = { ...f0, from: 1, to: 1 };
assert.equal(aggregateCube(model, feb).val, 150);
assert.equal(activeFilterCount(model, feb), 1);

// dimension filter synchronised across aggregate, series, breakdown (own dim ignored in its breakdown)
const uk = toggleDimValue(f0, 0, 0);
assert.equal(aggregateCube(model, uk).val, 100 + 120 + 150 + 10); // undated excluded? dim filter passes only d0==UK; undated row d0=1 -> excluded
const series = periodSeries(model, uk);
assert.equal(series[0].value, 100);
assert.equal(series[3].partial, true);
assert.ok(Math.abs((series[1].changePct as number) - 20) < 1e-9);
const bd = breakdown(model, uk, 0);
assert.deepEqual(bd.map((r) => r.label), ["UK", "DE", "Other"]);
assert.equal(bd.find((r) => r.label === "UK")!.selected, true);
assert.ok(Math.abs(bd.reduce((s, r) => s + (r.share ?? 0), 0) - 100) < 1e-9);

// zero state: impossible filter -> n=0, null value, no NaN anywhere
const none = toggleDimValue(toggleDimValue({ ...f0, from: 3, to: 3 }, 0, 2), 0, 2); // toggled twice -> cleared
const impossible = toggleDimValue({ ...f0, from: 3, to: 3 }, 0, 2);
assert.equal(aggregateCube(model, impossible).n, 0);
assert.equal(metricOf("sum", aggregateCube(model, impossible)), null);
const cards = buildKpis(model, impossible, {}, null);
for (const c of cards) { assert.ok(!/NaN|undefined/.test(c.display + c.exact + c.note + c.baselineLabel)); assert.equal(c.display, "\u2014"); }
assert.equal(bottomLine(model, impossible, null), "No data available for selected filters.");
assert.equal(activeFilterCount(model, none), 1); // only the date filter remains

// KPI baseline: window Feb..Mar compares with prior window (none: lo<0 for len 2? from=1 -> lo=-1) -> no card variance
const defaults = buildKpis(model, f0, {}, null);
const latest = defaults.find((c) => c.key === "latest_period")!;
assert.equal(latest.label.includes("2024-03"), true);           // latest COMPLETE period (April is partial)
assert.ok(latest.variancePct !== null && Math.abs(latest.variancePct - ((170 / 150 - 1) * 100)) < 1e-9);
const mar = buildKpis(model, { ...f0, from: 2, to: 2 }, { primary_metric: 100 }, "GBP");
const prim = mar.find((c) => c.key === "primary_metric")!;
assert.ok(prim.variancePct !== null);                            // Mar vs Feb
assert.equal(prim.status.tone, "good");                          // 170 >= target 100
assert.match(prim.display, /£/);

// drill-down records follow the same filters; "Other" bucket catches unknown values; XSS payload stays inert text
const recUK = filterRecords(model, uk);
assert.equal(recUK.rows.length, 2);
const recOther = filterRecords(model, toggleDimValue(f0, 0, 2));
assert.equal(recOther.rows.length, 1);
assert.equal(recOther.rows[0][1], "Brazil");
assert.equal(filterRecords(model, feb).rows.length, 1);

// CSV: formula injection neutralised, quoting correct, BOM present
assert.equal(csvCell("=HYPERLINK(\"x\")"), "\"'=HYPERLINK(\"\"x\"\")\"");
assert.equal(csvCell("a,b"), "\"a,b\"");
assert.equal(csvCell(-5), "-5");                                 // numbers are not text-prefixed
assert.equal(csvCell(null), "");
assert.ok(toCsv(["a", "b"], [[1, "x"]]).startsWith("\uFEFFa,b\r\n1,x"));

// formatting never leaks NaN/undefined
for (const v of [NaN, Infinity, undefined, null]) { assert.equal(fmtCompact(v as number), "\u2014"); assert.equal(fmtPct(v as number), "\u2014"); }
console.log("dashboard engine: all assertions passed");
