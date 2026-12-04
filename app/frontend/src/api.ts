import type { AppConfig, Predictions } from "./types";

async function call<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(`/api${path}`, body === undefined ? undefined : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const data = await res.json();
      if (typeof data.detail === "string") detail = data.detail;
    } catch { /* not JSON */ }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const getConfig = () => call<AppConfig>("/config");

export const predict = (fen: string) =>
  call<{ fen: string; predictions: Predictions; timings_ms: Record<string, number> }>("/predict", { fen });

export const botMove = (fen: string, level: string) =>
  call<{ uci: string; san: string }>("/bot-move", { fen, level });
