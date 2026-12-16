import { describe, expect, it } from "vitest";
import { chartGroupForFile, chartGroups, dedupeChartFiles, sanitizePromptChip } from "../src/App";

describe("5-tab chart gallery grouping, deduplication, and prompt chip hygiene", () => {
  it("exposes the exact 5 domain-neutral navigation tabs", () => {
    expect(chartGroups).toEqual([
      "Executive Overview",
      "Revenue & Growth",
      "Customers & Retention",
      "Operations & Logistics",
      "Data Quality & Governance",
    ]);
  });

  it("assigns charts to clean tabs and deduplicates overlapping charts", () => {
    const deduped = dedupeChartFiles([
      { name: "delivery_delay_analysis.png" },
      { name: "delivery_sla_breach.png" },
      { name: "delivery_review_impact.png" },
      { name: "review_score_vs_delivery_delay.png" },
      { name: "freight_to_price_by_state.png" },
      { name: "freight_economics_by_state.png" },
      { name: "chart_correlation.png" },
      { name: "correlation_heatmap.png" },
      { name: "cohort_retention.png" },
      { name: "product_pareto.png" },
    ]).map((item) => item.name);

    expect(deduped).toEqual([
      "delivery_delay_analysis.png",
      "delivery_review_impact.png",
      "freight_to_price_by_state.png",
      "chart_correlation.png",
      "cohort_retention.png",
      "product_pareto.png",
    ]);
    expect(chartGroupForFile("product_pareto.png")).toBe("Revenue & Growth");
    expect(chartGroupForFile("cohort_retention.png")).toBe("Customers & Retention");
    expect(chartGroupForFile("delivery_review_impact.png")).toBe("Operations & Logistics");
    expect(chartGroupForFile("freight_to_price_by_state.png")).toBe("Operations & Logistics");
    expect(chartGroupForFile("chart_data_quality.png")).toBe("Data Quality & Governance");
  });

  it("strips stray citation suffixes from prompt chips", () => {
    expect(sanitizePromptChip("Repeat customer rate is 3.09%7? [E1]")).toBe("Repeat customer rate is 3.09%?");
    expect(sanitizePromptChip("Why is repeat rate (3.04%) low?")).toBe("Why is repeat rate (3.04%) low?");
  });
});
