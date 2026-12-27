"use client";

import { useEffect, useState } from "react";
import { Download, FlaskConical, ArrowRight, LoaderCircle } from "lucide-react";
import Link from "next/link";
import { Assessment } from "./assessment";
import type { paths, components } from "@contracts/api";
import { fraudLabel, remember, type Comparison, type RecordData } from "@/lib/records";

export function DownloadReport({ record }: { record: RecordData }) {
  const [status, setStatus] = useState<"ready" | "busy" | "error">("ready");
  async function download() {
    setStatus("busy");
    try {
      const { createPdf } = await import("@/lib/report");
      const url = URL.createObjectURL(await createPdf(record));
      const a = document.createElement("a");
      a.href = url;
      a.download = "SADA-Shield-" + record.id.slice(0, 12) + ".pdf";
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
      setStatus("ready");
    } catch { setStatus("error"); }
  }
  return <button type="button" className="primary" onClick={download} disabled={status === "busy"}>
    <Download size={17}/>{status === "busy" ? "Preparing PDF…" : status === "error" ? "PDF failed · Retry" : "Download PDF"}
  </button>;
}

export function ComparisonResult({ value }: { value: Comparison }) {
  return <section className="comparison">
    <div className="section-head"><h3>CAMeLBERT-DA</h3><span className="planned">Experimental</span></div>
    <strong>{value.label === "scam" ? "Scam language" : "Non-scam language"}</strong>
    <p>Raw score {value.score.toFixed(7)} · Frozen threshold {value.threshold.toFixed(7)} · {value.processing_s.toFixed(3)} s</p>
    <p>{value.execution === "kaggle_batch" ? "Saved Kaggle inference" : value.execution==="local_cache" ? "Cached local inference" : "Live inference"} · {value.model} · <code>{value.revision.slice(0,12)}</code></p>
    <p>The decision uses the frozen threshold. Neither score is calibrated for real calls.</p>
  </section>;
}

export function AnalysisTools({ initial }: { initial: Omit<RecordData,"date"> }) {
  const [record, setRecord] = useState<RecordData>(() => ({ ...initial, date: new Date().toISOString() }));
  const [error, setError] = useState("");
  const [stored, setStored] = useState(true);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    try { remember(record); } catch { setStored(false); }
  }, [record]);

  async function compare() {
    setBusy(true);
    setError("");
    try {
      const path = "/api/v1/fraud/experimental" satisfies keyof paths;
      const result = await fetch(path, { method: "POST", cache: "no-store", signal: AbortSignal.timeout(108000),
        headers: { "Content-Type":"application/json" }, body: JSON.stringify({ text: record.text }) });
      if (!result.ok) throw new Error();
      const {advisory,...comparison}: components["schemas"]["Compared"] = await result.json();
      if (!Number.isFinite(comparison.score) || comparison.score < 0 || comparison.score > 1 ||
          !Number.isFinite(comparison.threshold) || !Number.isFinite(comparison.processing_s) ||
          comparison.label !== (comparison.score >= comparison.threshold ? "scam" : "not_scam") ||
          !comparison.revision || !comparison.model) throw new Error();
      setRecord({ ...record, comparison, advisory });
    } catch { setError("CAMeLBERT is unavailable for this text. A saved result requires the exact original transcript. Your baseline result is unchanged."); }
    finally { setBusy(false); }
  }

  const advanced = record.audio?.profile === "advanced_demo";
  const optional = !advanced && record.audio?.profile !== "live_local" && record.fraud && !record.comparison;
  return <section className="panel tools">
    {record.advisory && <Assessment value={record.advisory} text={record.text}/>}
    {record.fraud && record.comparison && record.fraud.label !== record.comparison.label &&
      <p className="disagreement"><strong>Classifiers disagree.</strong> Review the transcript and its context. Neither decision establishes intent.</p>}
    {record.comparison && <div className="side-by-side">
      <div className="comparison">
        <div className="section-head"><h3>TF-IDF + Logistic Regression</h3><span className="planned">Default</span></div>
        <strong>{fraudLabel(record)}</strong>
        {record.fraud && <p>Scam score {record.fraud.scam_probability.toFixed(7)} · Cutoff 0.5 · Uncalibrated</p>}
        {record.fraud && <p>Live inference · {record.fraud.model_id}</p>}
        <p>A non-scam classification cannot establish safety.</p>
      </div>
      <ComparisonResult value={record.comparison}/>
    </div>}
    {advanced && !record.comparison && <p role="status">CAMeLBERT-DA unavailable for this revision. Saved inference requires an exact transcript match.</p>}
    <div className="tool-row"><DownloadReport record={record}/>
      {optional && <button className="secondary" type="button" onClick={compare} disabled={busy}>
        {busy ? <LoaderCircle className="spin" size={17}/> : <FlaskConical size={17}/>}
        {busy ? "Comparing…" : "Compare CAMeLBERT-DA"}</button>}
      <Link className="inline-link" href="/history">History <ArrowRight size={16}/></Link>
    </div>
    {optional && <p>Optional experiment. Uses the configured local or private worker, or an exact saved result.</p>}
    {error && <p role="alert">{error}</p>}

    {!stored && <p role="status">Tab history is unavailable. Download your report before leaving.</p>}
  </section>;
}
