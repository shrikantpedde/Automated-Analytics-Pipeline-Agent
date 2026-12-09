import { apiUrl } from "./api";

export function resolveRunMarkdownImageUrl(runId: string, source?: string): string | undefined {
  if (!source) return source;
  if (/^(?:[a-z][a-z0-9+.-]*:|\/\/|\/|#)/i.test(source)) return source;

  const match = source.match(/^([^?#]*)([?#].*)?$/);
  const path = (match?.[1] || "").replace(/\\/g, "/");
  const fileName = path.split("/").filter(Boolean).at(-1);
  if (!fileName || !/\.png$/i.test(fileName)) return source;

  const imagePath = `/api/runs/${encodeURIComponent(runId)}/images/${encodeURIComponent(fileName)}`;
  return apiUrl(imagePath) + (match?.[2] || "");
}
