import type { Cohort, Meta, Prediction, Report } from "./types";

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function call<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, body === undefined ? undefined : {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!res.ok) {
    let msg = res.statusText;
    try { const j = await res.json(); msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch { /* keep statusText */ }
    throw new ApiError(res.status, msg);
  }
  return res.json();
}

export const getMeta = () => call<Meta>("/api/meta");
export const predict = (student: Record<string, string | number>) => call<Prediction>("/api/predict", { student });
export const scoreClass = (opts: { csv?: string; sample?: boolean }) => call<Cohort>("/api/cohort", opts);
export const getReport = () => call<Report>("/api/report");
