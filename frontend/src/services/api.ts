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

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    const headers = new Headers(init?.headers);
    if (!headers.has("Accept")) headers.set("Accept", "application/json");
    response = await fetch(apiUrl(path), {
      ...init,
      headers,
    });
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new Error(`Could not reach the DataPilot API. Check the backend and VITE_API_URL. ${detail}`);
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
}
