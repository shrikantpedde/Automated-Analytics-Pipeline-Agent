export const API_BASE_URL = (import.meta.env.DEV ? "" : import.meta.env.VITE_API_URL || "").replace(/\/+$/, "");

export const apiUrl = (path: string) => `${API_BASE_URL}${path}`;

export const WORKSPACE_KEY_STORAGE = "datapilot_workspace_api_key";

export function getWorkspaceApiKey(): string {
  try {
    return typeof window !== "undefined" ? (window.sessionStorage.getItem(WORKSPACE_KEY_STORAGE) || "").trim() : "";
  } catch {
    return "";
  }
}

export function setWorkspaceApiKey(key: string): void {
  try {
    if (typeof window === "undefined") return;
    const cleaned = key.trim();
    if (cleaned) window.sessionStorage.setItem(WORKSPACE_KEY_STORAGE, cleaned);
    else window.sessionStorage.removeItem(WORKSPACE_KEY_STORAGE);
  } catch {
    // Ignore storage restriction errors in sandboxed frames
  }
}

export function workspaceAuthHeaders(): Record<string, string> {
  const key = getWorkspaceApiKey();
  return key ? { "X-API-Key": key } : {};
}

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
    const apiKey = getWorkspaceApiKey();
    if (apiKey && !headers.has("X-API-Key") && !headers.has("Authorization")) {
      headers.set("X-API-Key", apiKey);
    }
    const response = await fetch(apiUrl(path), {
      ...init,
      headers,
      signal: controller.signal,
    });
    if ((response.status === 401 || response.status === 403) && typeof window !== "undefined") {
      window.dispatchEvent(new CustomEvent("datapilot:auth-required", { detail: { status: response.status, path } }));
    }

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
