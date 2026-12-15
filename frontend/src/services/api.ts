export const API_BASE_URL = (import.meta.env.DEV ? "" : import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");

export const apiUrl = (path: string) => `${API_BASE_URL}${path}`;

function responseMessage(body: unknown, status: number): string {
  if (body && typeof body === "object") {
    const value = body as Record<string, unknown>;
    if (typeof value.error === "string" && value.error.trim()) return value.error;
    if (value.error && typeof value.error === "object") {
      const error = value.error as Record<string, unknown>;
      const details = Array.isArray(error.attempts)
        ? error.attempts.map((attempt) => {
            if (!attempt || typeof attempt !== "object") return "";
            const item = attempt as Record<string, unknown>;
            return [item.provider, item.model, item.status_code ? `HTTP ${item.status_code}` : "", item.reason]
              .filter((part) => typeof part === "string" && part.trim())
              .join(": ");
          }).filter(Boolean).join("; ")
        : "";
      const message = typeof error.message === "string" ? error.message : "";
      if (message) return details && !message.includes(details) ? `${message} (${details})` : message;
    }
    if (typeof value.detail === "string" && value.detail.trim()) return value.detail;
  }
  return `The API request failed with HTTP ${status}.`;
}

export async function api<T>(path: string, init?: RequestInit, timeoutMs = 30000): Promise<T> {
  const controller = new AbortController();
  const callerSignal = init?.signal;
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  const abortFromCaller = () => controller.abort();
  if (callerSignal?.aborted) controller.abort();
  else callerSignal?.addEventListener("abort", abortFromCaller, { once: true });
  try {
    const headers = new Headers(init?.headers);
    if (!headers.has("Accept")) headers.set("Accept", "application/json");
    const response = await fetch(apiUrl(path), {
      ...init,
      headers,
      signal: controller.signal,
    });

    const rawText = await response.text();
    const contentType = response.headers.get("content-type")?.toLowerCase() || "";
    let body: unknown = null;
    if (rawText.trim()) {
      try {
        body = JSON.parse(rawText);
      } catch {
        const htmlResponse = /text\/html/.test(contentType) || /^\s*<!doctype html|^\s*<html/i.test(rawText);
        const reason = htmlResponse
          ? "The API returned an HTML page. Verify the Vite /api proxy and that FastAPI is running."
          : "The API returned a response that was not valid JSON.";
        throw new Error(response.ok ? reason : `${reason} HTTP ${response.status}.`);
      }
    }

    if (!response.ok) throw new Error(responseMessage(body, response.status));
    if (!/application\/(?:[\w.+-]*\+)?json\b/.test(contentType)) {
      throw new Error("The API response was not marked as JSON. Verify the API URL and proxy configuration.");
    }
    if (body === null || typeof body !== "object") {
      throw new Error("The API returned an empty or invalid JSON response.");
    }
    return body as T;
  } catch (error) {
    if (controller.signal.aborted && !callerSignal?.aborted) {
      throw new Error(`The API request timed out after ${Math.ceil(timeoutMs / 1000)} seconds.`);
    }
    if (callerSignal?.aborted) throw error;
    if (error instanceof Error && error.name === "AbortError") throw error;
    if (error instanceof Error && !error.message.startsWith("Could not reach the DataPilot API.")) {
      if (error.message.includes("fetch") || error instanceof TypeError) {
        throw new Error(`Could not reach the DataPilot API. Check the backend and VITE_API_URL. ${error.message}`);
      }
      throw error;
    }
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(`Could not reach the DataPilot API. Check the backend and VITE_API_URL. ${detail}`);
  } finally {
    window.clearTimeout(timeout);
    callerSignal?.removeEventListener("abort", abortFromCaller);
  }
}

export type ChatStreamCallbacks<T> = {
  onStage?: (stage: string, message: string) => void;
  onToken?: (delta: string) => void;
  onDone?: (payload: T) => void;
};

export async function streamChat<T>(
  path: string,
  payload: Record<string, unknown>,
  callbacks: ChatStreamCallbacks<T> = {},
  options: { signal?: AbortSignal; timeoutMs?: number } = {},
): Promise<T> {
  const timeoutMs = options.timeoutMs ?? 45_000;
  const controller = new AbortController();
  const callerSignal = options.signal;
  const timeout = window.setTimeout(() => controller.abort(), timeoutMs);
  const abortFromCaller = () => controller.abort();
  if (callerSignal?.aborted) controller.abort();
  else callerSignal?.addEventListener("abort", abortFromCaller, { once: true });

  try {
    const response = await fetch(apiUrl(path), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream, application/json",
      },
      body: JSON.stringify({ ...payload, stream: true }),
      signal: controller.signal,
    });

    const contentType = response.headers.get("content-type")?.toLowerCase() || "";
    if (!response.ok) {
      const rawErr = await response.text();
      let body: unknown = null;
      try {
        body = rawErr.trim() ? JSON.parse(rawErr) : null;
      } catch {
        body = null;
      }
      throw new Error(responseMessage(body, response.status));
    }

    if (/application\/(?:[\w.+-]*\+)?json\b/.test(contentType)) {
      const jsonBody = (await response.json()) as T;
      callbacks.onDone?.(jsonBody);
      return jsonBody;
    }

    if (!response.body || !contentType.includes("text/event-stream")) {
      throw new Error("The streaming chat endpoint did not return SSE or JSON.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let finalPayload: T | null = null;

    const processFrame = (rawFrame: string) => {
      const lines = rawFrame.split(/\r?\n/);
      let eventName = "message";
      const dataLines: string[] = [];
      for (const line of lines) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (!dataLines.length) return;
      const rawData = dataLines.join("\n");
      let parsed: unknown = null;
      try {
        parsed = JSON.parse(rawData);
      } catch {
        return;
      }
      if (eventName === "stage" && parsed && typeof parsed === "object") {
        const rec = parsed as Record<string, unknown>;
        callbacks.onStage?.(String(rec.stage || ""), String(rec.message || ""));
      } else if (eventName === "token" && parsed && typeof parsed === "object") {
        const rec = parsed as Record<string, unknown>;
        if (typeof rec.delta === "string") callbacks.onToken?.(rec.delta);
      } else if (eventName === "error") {
        throw new Error(responseMessage(parsed, 502));
      } else if (eventName === "done") {
        finalPayload = parsed as T;
        callbacks.onDone?.(finalPayload);
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() ?? "";
      for (const frame of frames) {
        if (frame.trim()) processFrame(frame);
      }
    }
    if (buffer.trim()) processFrame(buffer);
    if (finalPayload === null) {
      throw new Error("The chat stream ended before delivering a final response.");
    }
    return finalPayload;
  } catch (error) {
    if (callerSignal?.aborted) {
      throw new Error("Request stopped by user.");
    }
    if (controller.signal.aborted) {
      throw new Error(`The API request timed out after ${Math.ceil(timeoutMs / 1000)} seconds.`);
    }
    if (error instanceof Error) throw error;
    throw new Error(String(error));
  } finally {
    window.clearTimeout(timeout);
    callerSignal?.removeEventListener("abort", abortFromCaller);
  }
}
