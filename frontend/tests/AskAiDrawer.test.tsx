import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AskAiDrawer } from "../src/App";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

const TEST_SCHEMA = {
  tables: [{ name: "orders", columns: [{ name: "revenue", type: "DOUBLE" }, { name: "state", type: "VARCHAR" }] }],
  suggested_questions: [],
};

describe("AskAiDrawer", () => {
  it("enables Submit on 1-char input ('hi'), renders optimistic user prompt, and consumes SSE stages/tokens", async () => {
    const user = userEvent.setup();
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/chat")) {
        expect(init?.method).toBe("POST");
        const encoder = new TextEncoder();
        const sse = [
          'event: stage\ndata: {"stage":"routing","message":"Routing query..."}\n\n',
          'event: token\ndata: {"delta":"Hello! "}\n\n',
          'event: done\ndata: {"answer":"Hello! Your dataset has 100 rows [E1].","provider":"groq","model":"llama-3.3-70b-versatile","intent":"GREETING_OR_HELP","suggested_questions":["What is total revenue?","Show top states?","Any anomalies?"],"citations":["E1"],"run_id":"run_test_01","session_id":"run_test_01","evidence":[{"id":"E1","label":"Overview","facts":{"row_count":100}}],"error":null}\n\n',
        ].join("");
        const stream = new ReadableStream({
          start(controller) {
            controller.enqueue(encoder.encode(sse));
            controller.close();
          },
        });
        return new Response(stream, { status: 200, headers: { "Content-Type": "text/event-stream" } });
      }
      return new Response("{}", { status: 200, headers: { "Content-Type": "application/json" } });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<AskAiDrawer open={true} onClose={vi.fn()} runId="run_test_01" schema={TEST_SCHEMA as never} />);

    const textarea = await screen.findByLabelText(/Ask about this dataset/i);
    const submitBtn = screen.getByRole("button", { name: /Ask question/i }) as HTMLButtonElement;
    expect(submitBtn.disabled).toBe(true);

    await user.type(textarea, "h");
    expect(submitBtn.disabled).toBe(false);
    await user.type(textarea, "i");
    expect(submitBtn.disabled).toBe(false);
    await user.click(submitBtn);

    await waitFor(() => {
      expect(screen.getByText(/Hello! Your dataset has 100 rows/i)).toBeTruthy();
    });
    expect(screen.getByRole("button", { name: /What is total revenue\?/i })).toBeTruthy();
  });

  it("supports Stop cancellation and Retry recovery", async () => {
    const user = userEvent.setup();
    let callCount = 0;
    const fetchMock = vi.fn((_input: RequestInfo | URL, init?: RequestInit) => {
      callCount += 1;
      if (callCount === 1) {
        return new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            reject(new DOMException("Aborted", "AbortError"));
          });
        });
      }
      return Promise.resolve(
        new Response(
          JSON.stringify({
            answer: "Recovered revenue total is 500 [E1].",
            provider: "gemini",
            model: "gemini-2.5-flash",
            citations: ["E1"],
            run_id: "run_test_01",
            evidence: [{ id: "E1", label: "KPI", facts: { total: 500 } }],
            error: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<AskAiDrawer open={true} onClose={vi.fn()} runId="run_test_01" schema={TEST_SCHEMA as never} />);
    const textarea = await screen.findByLabelText(/Ask about this dataset/i);
    await user.type(textarea, "revenue total");
    await user.click(screen.getByRole("button", { name: /Ask question/i }));

    const stopButtons = await screen.findAllByRole("button", { name: /Stop/i });
    await user.click(stopButtons[0]);

    const retryBtn = await screen.findByRole("button", { name: /Retry/i });
    await user.click(retryBtn);

    await waitFor(() => {
      expect(screen.getByText(/Recovered revenue total is 500/i)).toBeTruthy();
    });
  });
});
