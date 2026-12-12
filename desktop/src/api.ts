import { invoke } from "@tauri-apps/api/core";

export type Row = Record<string, string | number | boolean | null | number[]>;
export type Settings = { aht?: number; sla?: number; shrinkage?: number; hourly_cost?: number; first_slot?: string; last_slot?: string; holidays_country?: string };
export type Workspace = { id: string; name: string; notes: string; settings: Settings };
export type Dataset = { id: string; name: string };
export type Preview = { columns: string[]; rows: number; preview: Row[]; sheets: string[]; suggested_mapping: {date_col: string | null; value_col: string | null} };
export type Quality = { frequency_label: string; blocking: boolean; issues: { level: string; code: string; message: string }[] };
export type Module = "forecast" | "capacity" | "schedule" | "adherence";
export type Parameters = { module: Module } & Record<string, unknown>;
export type RunSummary = { id: string; name: string; created_at: string; engine_version: string; parameters: Parameters };
export type Run = RunSummary & { result: { summary: Row; tables: Record<string, Row[]>; quality?: Quality } };
export type Scenario = { id: string; name: string; parameters: Parameters };

export function request<T>(path: string, method = "GET", body?: unknown) {
  return invoke<T>("api_request", { path, method, body: body ?? null });
}

export async function upload<T>(path: string, file: File) {
  const name = JSON.stringify(file.name).replace(/[^\x00-\x7f]/g, c => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0"));
  return invoke<T>("upload", await file.arrayBuffer(), { headers: { "x-ccx-path": path, "x-ccx-filename": name } });
}

export async function download(path: string, name: string) {
  const bytes = await invoke<ArrayBuffer>("download", { path });
  const url = URL.createObjectURL(new Blob([bytes]));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
