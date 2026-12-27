import type { components } from "@contracts/api";
import type { Prediction } from "./fraud";

export type Advisory = components["schemas"]["Advisory"];
export type Job = components["schemas"]["Analysis"];
export type Comparison = components["schemas"]["ExperimentalResult"];
export type RecordData = {
  id: string; date: string; text: string;
  advisory?: Advisory; fraud?: Prediction; audio?: Job; comparison?: Comparison;
};

const KEY = "sada.session.v1";
const MAX_AGE = 60 * 60 * 1000;

export function records(): RecordData[] {
  const raw = sessionStorage.getItem(KEY);
  if (!raw) return [];
  const rows = JSON.parse(raw) as RecordData[];
  const active = rows.filter(r => Date.now() - Date.parse(r.date) < MAX_AGE);
  if (active.length !== rows.length) save(active);
  return active;
}

export function save(rows: RecordData[]) {
  if (rows.length) sessionStorage.setItem(KEY, JSON.stringify(rows.slice(0, 20)));
  else sessionStorage.removeItem(KEY);
}

export function remember(record: RecordData) {
  // Never persist the bearer token, raw media, filename or an unsaved edit.
  const { id, date, text, fraud, audio, comparison, advisory } = record;
  const current = records().filter(r => r.id !== id);
  save([{ id, date, text, fraud, audio, comparison, advisory }, ...current]);
}

export function fraudLabel(row: RecordData) {
  return row.fraud ? (row.fraud.label === "scam" ? "Scam language" : "Non-scam language")
    : row.audio?.fraud?.status.replaceAll("_", " ") || "Unavailable";
}
export function voiceLabel(row: RecordData) {
  const stage = row.audio?.authenticity;
  return stage?.result ? (stage.result.label === "spoof" ? "Synthetic" : "Bona fide")
    : stage?.status.replaceAll("_", " ") || "Not analyzed";
}

export function when(row: RecordData) {
  return new Date(row.date).toLocaleString("en-GB", { dateStyle: "medium", timeStyle: "short" });
}
