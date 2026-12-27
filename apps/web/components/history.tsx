"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { ArrowRight, AudioLines, FileText, History, Trash2 } from "lucide-react";
import { records, save, when, fraudLabel, voiceLabel, type RecordData } from "@/lib/records";
import { Assessment } from "./assessment";
import { ComparisonResult, DownloadReport } from "./analysis-tools";

export function HistoryList({ preview = false }: { preview?: boolean }) {
  const [list, setList] = useState<RecordData[]>();
  const [error, setError] = useState(false);
  const [confirm, setConfirm] = useState(false);
  useEffect(() => {
    function refresh() {
      try { setList(records()); } catch { setError(true); }
    }
    refresh();
    const timer = setInterval(refresh, 30000);
    window.addEventListener("focus", refresh);
    return () => { clearInterval(timer); window.removeEventListener("focus", refresh); };
  }, []);
  function remove(id?: string) {
    try {
      const next = id ? records().filter(r => r.id !== id) : [];
      save(next); setList(next); setConfirm(false); setError(false);
    } catch { setError(true); }
  }
  return <section className="history">
    <div className="section-head"><h2>{preview ? "Recent analyses" : "This browser tab"}</h2>
      {preview ? <Link href="/history" className="inline-link">All history <ArrowRight size={16}/></Link> :
        !!(list?.length || error) && <button className="secondary" onClick={() => confirm ? remove() : setConfirm(true)}>
          <Trash2 size={15}/>{confirm ? "Confirm clear" : "Clear history"}</button>}
    </div>
    {error ? <p role="alert">Browser history is unavailable.</p> : !list ? <p>Loading history…</p> :
      !list.length ? <div className="empty-history"><History/><div><strong>No analyses yet</strong>
        <p>Completed results will appear here for this session.</p></div>
        <Link href="/audio" className="inline-link">Analyze audio <ArrowRight size={16}/></Link></div> :
      <div className="record-list">{list.slice(0,preview ? 3 : 20).map(r =>
        <details key={r.id}><summary>
          {r.audio ? <AudioLines/> : <FileText/>}
          <span><strong>{r.audio ? "Audio" : "Text"} analysis</strong><small>{r.audio?.profile === "advanced_demo" ? "Advanced Demo · Saved · " : r.audio?.profile === "live_local" ? "Live Local · " : ""}{when(r)}</small></span>
          <span><small>{r.advisory ? "Assessment" : "Fraud"}</small>{r.advisory?.status ?? fraudLabel(r)}</span>
          <span><small>Voice</small>{voiceLabel(r)}</span>
        </summary>
        <div className="snapshot">
          {r.advisory ? <Assessment value={r.advisory} text={r.text}/> : <p dir="rtl" lang="ar">{r.text || "—"}</p>}
          {r.fraud && <p>{fraudLabel(r)} · {r.fraud.model_id} · Scam score {(100*r.fraud.scam_probability).toFixed(1)}% · <bdi>{r.fraud.supporting_terms.join("، ")}</bdi></p>}
          {r.audio && <><p>{r.audio.asr?.result?.execution === "kaggle_batch" && "Saved Kaggle inference · "}Transcript revision {r.audio.transcript_revision} · {r.audio.transcript_source ?? "Unavailable"} · {r.audio.asr?.result?.model ?? r.audio.asr?.detail}</p>
            <p>{r.audio.authenticity?.result?.execution === "kaggle_batch" && "Saved Kaggle inference · "}Voice · {r.audio.authenticity?.result?.model ?? r.audio.authenticity?.detail}</p></>}
          {r.comparison && <ComparisonResult value={r.comparison}/>}
          <div className="tool-row"><DownloadReport record={r}/>
            <button className="secondary" onClick={() => remove(r.id)}>Remove from history</button></div>
        </div></details>)}</div>}
  </section>;
}
