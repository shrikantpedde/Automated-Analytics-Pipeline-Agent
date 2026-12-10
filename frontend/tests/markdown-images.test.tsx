import { cleanup, render, screen } from "@testing-library/react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { afterEach, describe, expect, it, vi } from "vitest";
import { markdownComponents, rewriteMarkdownImageSrc } from "../src/App";

vi.mock("../src/services/api", () => ({ api: vi.fn(), apiUrl: (p: string) => p }));

afterEach(cleanup);

describe("Markdown run image rewriting", () => {
  it("rewrites relative png/jpg image paths to /api/runs/{runId}/images/{filename}", () => {
    expect(rewriteMarkdownImageSrc("category_pareto.png", "run_123")).toBe("/api/runs/run_123/images/category_pareto.png");
    expect(rewriteMarkdownImageSrc("./chart_trend.png", "run_123")).toBe("/api/runs/run_123/images/chart_trend.png");
    expect(rewriteMarkdownImageSrc("/category_pareto.png", "run_123")).toBe("/api/runs/run_123/images/category_pareto.png");
    expect(rewriteMarkdownImageSrc("nested/product_pareto.png?t=1", "run 1/2")).toBe("/api/runs/run%201%2F2/images/product_pareto.png");
    expect(rewriteMarkdownImageSrc("photo.jpeg", "run_123")).toBe("/api/runs/run_123/images/photo.jpeg");
  });

  it("leaves external URLs, already-rewritten API URLs, and non-image paths unchanged", () => {
    expect(rewriteMarkdownImageSrc("https://cdn.example.com/a.png", "run_123")).toBe("https://cdn.example.com/a.png");
    expect(rewriteMarkdownImageSrc("data:image/png;base64,AAA", "run_123")).toBe("data:image/png;base64,AAA");
    expect(rewriteMarkdownImageSrc("blob:http://localhost/1", "run_123")).toBe("blob:http://localhost/1");
    expect(rewriteMarkdownImageSrc("/api/runs/other/images/x.png", "run_123")).toBe("/api/runs/other/images/x.png");
    expect(rewriteMarkdownImageSrc("methodology.md", "run_123")).toBe("methodology.md");
    expect(rewriteMarkdownImageSrc("category_pareto.png", "")).toBe("category_pareto.png");
  });

  it("renders ReactMarkdown images against the active run image route", () => {
    render(
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents("run_20261210")}>
        {"![Category Pareto](category_pareto.png)"}
      </ReactMarkdown>,
    );
    const img = screen.getByRole("img", { name: "Category Pareto" });
    expect(img.getAttribute("src")).toBe("/api/runs/run_20261210/images/category_pareto.png");
  });
});
