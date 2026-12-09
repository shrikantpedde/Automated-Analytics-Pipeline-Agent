import { describe, expect, it } from "vitest";
import {
  aggregateCube, breakdown, defaultFilters, filterRecords, periodSeries, setDimValues,
} from "../src/dashboard/engine";
import type { DashboardModel, Filters } from "../src/dashboard/types";

function multiFilterModel(): DashboardModel {
  const periods = ["2026-01", "2026-02"];
  const dims = [
    { key: "state", label: "State", values: ["CA", "NY"] },
    { key: "category", label: "Category", values: ["A", "B"] },
    { key: "payment_method", label: "Payment Method", values: ["Card", "Wire"] },
    { key: "status", label: "Status", values: ["Paid", "Refunded"] },
  ];
  const rows: number[][] = [];
  const records: (string | number)[][] = [];
  for (let period = 0; period < periods.length; period += 1) {
    for (let state = 0; state < 2; state += 1) {
      for (let category = 0; category < 2; category += 1) {
        for (let payment = 0; payment < 2; payment += 1) {
          for (let status = 0; status < 2; status += 1) {
            // A realistic sparse cell: this filtered slice has no records.
            if (period === 1 && state === 1 && category === 1 && payment === 0 && status === 1) continue;
            const revenue = 100 + period * 100 + state * 20 + category * 10 + payment * 5 + status * 3;
            rows.push([period, state, category, payment, status, revenue, 1, 1]);
            records.push([
              `${periods[period]}-10`, dims[0].values[state], dims[1].values[category],
              dims[2].values[payment], dims[3].values[status], revenue,
            ]);
          }
        }
      }
    }
  }
  const total = rows.reduce((sum, row) => sum + row[5], 0);
  return {
    available: true,
    run_id: "run_multi_filter",
    meta: { metric: "Revenue", agg: "sum", rows_label: "Orders", row_unit: "order" },
    cube: {
      periods, period_labels: periods, partial: [false, false], dims, rows, undated_rows: [],
      missing_date_rows: 0, all_time_value: total, all_time_rows: rows.length,
      order_unique: true, grain: "Month", has_time: true,
    },
    period_bounds: [["2026-01-01", "2026-01-31"], ["2026-02-01", "2026-02-28"]],
    dim_keys: { state: "state", category: "category", payment_method: "payment_method", status: "status" },
    date_key: "event_date", currency: null, kpi_definitions: [],
    records: {
      columns: ["event_date", "state", "category", "payment_method", "status", "revenue"],
      rows: records, held: records.length, truncated: false, total_clean_rows: records.length,
    },
    governance: {
      generated_at: "2026-01-01T00:00:00Z", dataset_version: "v1", data_source: "multi.csv",
      row_count_raw: records.length, row_count_clean: records.length, caveats: [], reconciliation: null,
    },
  };
}

function expectSliceConsistent(model: DashboardModel, filters: Filters): void {
  const recordRows = filterRecords(model, filters).rows;
  const recordRevenue = recordRows.reduce((sum, row) => sum + Number(row[5] ?? 0), 0);
  const aggregate = aggregateCube(model, filters);
  expect(aggregate.n).toBe(recordRows.length);
  expect(aggregate.val).toBe(recordRevenue);
  expect(periodSeries(model, filters)
    .filter((point) => point.inRange && !point.partial)
    .reduce((sum, point) => sum + (point.value ?? 0), 0)).toBe(recordRevenue);
  for (let dimension = 0; dimension < model.cube.dims.length; dimension += 1) {
    expect(breakdown(model, filters, dimension).reduce((sum, row) => sum + row.value, 0)).toBe(recordRevenue);
  }
}

describe("dashboard multi-filter consistency", () => {
  it("keeps payment-only and category + state + date slices aligned across KPIs, charts, and records", () => {
    const model = multiFilterModel();
    const defaults = defaultFilters(model);
    const paymentOnly = setDimValues(defaults, 2, [0]);
    const categoryStateDate = setDimValues(
      setDimValues({ ...defaults, from: 1, to: 1 }, 0, [1]),
      1,
      [0],
    );

    expectSliceConsistent(model, paymentOnly);
    expectSliceConsistent(model, categoryStateDate);
    expect(aggregateCube(model, categoryStateDate).val).not.toBe(aggregateCube(model, defaults).val);
  });

  it("returns consistent zero rows for a sparse combination and restores all totals after reset", () => {
    const model = multiFilterModel();
    const defaults = defaultFilters(model);
    const impossible = setDimValues(
      setDimValues(
        setDimValues(
          setDimValues({ ...defaults, from: 1, to: 1 }, 0, [1]),
          1,
          [1],
        ),
        2,
        [0],
      ),
      3,
      [1],
    );

    expectSliceConsistent(model, impossible);
    expect(filterRecords(model, impossible).rows).toHaveLength(0);
    expect(breakdown(model, impossible, 0)).toHaveLength(0);
    expectSliceConsistent(model, defaults);
    expect(aggregateCube(model, defaults).val).toBe(model.cube.all_time_value);
  });
});
