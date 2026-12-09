import { describe, expect, it } from "vitest";
import { resolveRunMarkdownImageUrl } from "./markdown";

describe("resolveRunMarkdownImageUrl", () => {
  it("routes relative PNG references through the owning run image endpoint", () => {
    expect(resolveRunMarkdownImageUrl("run 1", "category_pareto.png")).toBe(
      "/api/runs/run%201/images/category_pareto.png",
    );
    expect(resolveRunMarkdownImageUrl("run-1", "charts/category_pareto.png?rev=2#plot")).toBe(
      "/api/runs/run-1/images/category_pareto.png?rev=2#plot",
    );
  });

  it("leaves external, absolute, data, and non-PNG references untouched", () => {
    for (const source of [
      "https://cdn.example.com/chart.png",
      "/assets/chart.png",
      "data:image/png;base64,AAAA",
      "table.csv",
    ]) {
      expect(resolveRunMarkdownImageUrl("run-1", source)).toBe(source);
    }
    expect(resolveRunMarkdownImageUrl("run-1")).toBeUndefined();
  });
});
