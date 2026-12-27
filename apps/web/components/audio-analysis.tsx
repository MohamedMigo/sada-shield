"use client";

import { useEffect, useRef, useState } from "react";
import { AudioLines, Fingerprint, ScanText, Upload } from "lucide-react";
import { Waveform } from "./waveform";
import { AnalysisTools } from "./analysis-tools";
import type { components, paths } from "@contracts/api";

const endpoint = "/api/v1/audio/analyses" satisfies keyof paths;
type Accepted = components["schemas"]["Accepted"];
type Analysis = components["schemas"]["Analysis"];
type Correction = components["schemas"]["Correction"];

async function request<T>(url: string, init: RequestInit): Promise<T> {
  const res = await fetch(url, { cache: "no-store", ...init, signal: AbortSignal.timeout(60000) });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "The API could not complete this request.");
  }
  return res.json();
}

const message = (e: unknown) => e instanceof Error ? e.message : "Request failed. Try again.";
const status = (value?: string) => (value || "queued").replaceAll("_", " ");

type Profile = NonNullable<Analysis["profile"]>;

export function AudioAnalysis({ profile = "configured", sample = false }: { profile?: Profile; sample?: boolean }) {
  const advanced = profile === "advanced_demo";
  const [loadingSample, setLoadingSample] = useState(false);
  const [publicClip, setPublicClip] = useState(false);
  const [file, setFile] = useState<File>();
  const [url, setUrl] = useState("");
  const [job, setJob] = useState<Analysis>();
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");
  const [pollError, setPollError] = useState("");
  const [refresh, setRefresh] = useState(0);
  const [draft, setDraft] = useState<{ text: string; base_revision: number }>();
  const generation = useRef(0);

  useEffect(() => {
    if (!file) return;
    const objectUrl = URL.createObjectURL(file);
    setUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);

  useEffect(() => {
    if (!job || !token || busy || pollError || job.completed_stages === 3) return;
    const current = generation.current;
    let active = true;
    const timer = setTimeout(async () => {
      try {
        const result = await request<Analysis>(endpoint + "/" + job.id, { headers: { Authorization: "Bearer " + token } });
        if (active && current === generation.current) setJob(result);
      } catch (e) {
        if (active && current === generation.current) setPollError(message(e));
      }
    }, 850);
    return () => { active = false; clearTimeout(timer); };
  }, [job, token, busy, pollError, refresh]);

  function choose(next?: File, licensedSample = false) {
    if (!next) return;
    generation.current++;
    setPublicClip(licensedSample); setLoadingSample(false);
    setJob(undefined); setToken(""); setDraft(undefined); setPollError(""); setBusy(false); setUrl("");
    if (!/\.(wav|mp3)$/i.test(next.name) || !next.size || next.size > 8 * 1024 * 1024) {
      setFile(undefined); setError("Choose a nonempty WAV or MP3 of up to 8 MiB."); return;
    }
    setError(""); setFile(next);
  }

  async function loadSample() {
    const current = ++generation.current;
    setLoadingSample(true); setError("");
    try {
      const path = "/api/v1/audio/sample" satisfies keyof paths;
      const response = await fetch(path, { cache: "no-store", signal: AbortSignal.timeout(12000) });
      if (!response.ok || response.headers.get("Content-Type") !== "audio/wav") throw new Error();
      const blob = await response.blob();
      if (current === generation.current) choose(new File([blob], "FLEURS · Arabic.wav", {type:"audio/wav"}), true);
    } catch {
      if (current === generation.current) {
        setError("Verified public sample unavailable. Check the original WAV."); setLoadingSample(false);
      }
    }
  }

  async function submit() {
    if (!file || busy) return;
    const current = ++generation.current;
    setBusy(true); setJob(undefined); setDraft(undefined); setError(""); setPollError("");
    try {
      const route = profile === "configured" ? endpoint : endpoint + "?profile=" + profile;
      const accepted = await request<Accepted>(route, { method: "POST", body: file,
        headers: { "Content-Type": file.name.toLowerCase().endsWith(".wav") ? "audio/wav" : "audio/mpeg" } });
      if (current === generation.current) { setToken(accepted.access_token); setJob(accepted.job); }
    } catch (e) { if (current === generation.current) setError(message(e)); }
    finally { if (current === generation.current) setBusy(false); }
  }

  async function save() {
    if (!job || busy) return;
    const current = ++generation.current;
    const headers = { Authorization: "Bearer " + token, "Content-Type": "application/json" };
    const body: Correction = draft ?? { text: job.transcript, base_revision: job.transcript_revision };
    setBusy(true); setError(""); setPollError("");
    try {
      const updated = await request<Analysis>(endpoint + "/" + job.id + "/transcript", {
        method: "PUT", headers, body: JSON.stringify(body),
      });
      if (current === generation.current) { setJob(updated); setDraft(undefined); }
    } catch (e) {
      if (current !== generation.current) return;
      setError(message(e));
      try {
        const latest = await request<Analysis>(endpoint + "/" + job.id, { headers });
        if (current === generation.current) setJob(latest);
      } catch (retryError) { if (current === generation.current) setPollError(message(retryError)); }
    } finally { if (current === generation.current) setBusy(false); }
  }

  const speech = job?.asr?.result;
  const fraud = job?.fraud?.result;
  const voice = job?.authenticity?.result;
  const text = draft?.text ?? job?.transcript ?? "";
  const conflict = draft && job && draft.base_revision !== job.transcript_revision;
  return <div className={"audio-workspace" + (job ? " with-job" : "")}>
    <section className="audio-panel source-panel" aria-labelledby="recording">
      <div className="row"><h2 id="recording"><AudioLines /> Recording</h2>
        {sample && <button type="button" className="secondary sample-link" disabled={busy || loadingSample || !!job && job.completed_stages < 3}
          onClick={loadSample}>{loadingSample ? "Loading…" : "Load demo sample"}</button>}</div>
      {file && url && <Waveform key={url} file={file} url={url}/>}
      <label className={"audio-drop" + (file ? " compact" : "") + (dragging ? " dragging" : "")}
        onDragOver={e => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}
        onDrop={e => { e.preventDefault(); setDragging(false); choose(e.dataTransfer.files[0]); }}>
        <Upload aria-hidden="true" /><strong>{file ? "Replace recording" : "Choose or drop an audio file"}</strong>
        <span>WAV or MP3 · Up to 8 MiB and 5 minutes</span>
        <input type="file" aria-label="Choose audio file" accept=".wav,.mp3,audio/wav,audio/mpeg"
          onChange={e => { choose(e.target.files?.[0]); e.target.value = ""; }} />
      </label>
      {publicClip && <p className="attribution">Google FLEURS · Arabic read speech · <a href="https://huggingface.co/datasets/google/fleurs">CC BY 4.0</a> · No fraud label</p>}
      {advanced ? <p>Only the original sample matches the saved results. Changing any byte requires Live Local.</p>
        : <p>Use authorized audio only. {profile === "live_local" ? "Audio stays on this device." : "Configured remote providers receive the recording."} Tab history lasts up to an hour.</p>}
      <button className="audio-primary" onClick={submit} disabled={!file || loadingSample || busy || (!!job && job.completed_stages < 3 && !pollError)}>
        {busy && !job ? "Submitting…" : job ? "Analyze recording again" : "Analyze recording"}</button>
      {error && <p role="alert">{error}</p>}
    </section>
    {job && <>
      <div className="audio-progress" role="status">
        <strong>{job.completed_stages} of 3 stages finished</strong>
        <progress max={3} value={job.completed_stages} aria-label="Analysis progress" />
        <span>{job.duration_s.toFixed(1)} s recording</span>
      </div>
      {pollError && <div role="alert">{pollError} <button className="refresh" onClick={() => { setPollError(""); setRefresh(x => x+1); }}>Retry status</button></div>}
      <section className="audio-panel transcript-panel" aria-labelledby="transcript">
        <h2 id="transcript">Arabic transcript <span className="planned">{status(job.asr?.status)}</span></h2>
        {job.asr?.detail && <p>{job.asr.detail}</p>}
        {speech && <p>{speech.execution === "kaggle_batch" ? "Saved Kaggle inference" : "Live inference"} · {speech.model} · {speech.processing_s.toFixed(3)} s <code title={speech.revision}>{speech.revision.slice(0,12)}</code></p>}
        <label htmlFor="transcript-text">Review or correct the transcript</label>
        <textarea id="transcript-text" lang="ar" dir="rtl" rows={4} value={text} disabled={busy}
          onChange={e => setDraft({ text: e.target.value, base_revision: draft?.base_revision ?? job.transcript_revision })} />
        {job.transcript_source && <p>Revision {job.transcript_revision} · {job.transcript_source === "analyst" ? "Analyst correction" : "Machine transcription"}</p>}
        {draft && <p>Unsaved edit. Reanalyze to see the new text result.</p>}
        {conflict && <div role="alert">The transcript changed. Compare your edit with the latest text.
          <p dir="rtl" lang="ar">{job.transcript}</p>
          <button className="refresh" onClick={() => setDraft({ text, base_revision: job.transcript_revision })}>Keep my edit</button>
          <button className="refresh" onClick={() => setDraft(undefined)}>Use latest text</button></div>}
        <button className="audio-primary" disabled={busy || !text.trim() || text.length > 8000 || !!conflict} onClick={save}>Reanalyze fraud</button>
        <p>Reanalysis uses the edited text. Voice authenticity always refers to the original recording.</p>
      </section>
      <div className="audio-results">
        <section className="audio-panel" aria-labelledby="fraud-risk"><h2 id="fraud-risk"><ScanText /> Fraud risk</h2>
          <span className="planned">{draft ? "Edit pending" : status(job.fraud?.status)}</span>
          {job.fraud?.detail && <p>{job.fraud.detail}</p>}
          {draft && <p>Text results are hidden until you submit this edit.</p>}
          {!draft && fraud && <><strong className={fraud.label === "scam" ? "risk" : "neutral"}>{fraud.label === "scam" ? "Scam language detected" : "Classified as non-scam"}</strong>
            <p>Live TF-IDF · Scam score <b>{(fraud.scam_probability * 100).toFixed(1)}%</b> · Uncalibrated</p>
            <p>Supporting terms <bdi lang="ar">{fraud.supporting_terms.join("، ") || "—"}</bdi></p>
            <p>{fraud.model_id} · {fraud.processing_s.toFixed(2)} s · transcript revision {fraud.transcript_revision}</p></>}
          <p>Transcription errors can change this score. A non-scam label cannot establish safety.</p>
        </section>
        <section className="audio-panel" aria-labelledby="voice-auth"><h2 id="voice-auth"><Fingerprint /> Voice authenticity</h2>
          <span className="planned">{status(job.authenticity?.status)}</span>
          {job.authenticity?.detail && <p>{job.authenticity.detail}</p>}
          {voice && <><strong className={voice.label === "spoof" ? "risk" : "neutral"}>{voice.label === "spoof" ? "Classified as synthetic" : "Classified as bona fide"}</strong>
            <p>First {voice.observed_s.toFixed(4)} s · Raw logits (bona fide {voice.bonafide_logit.toFixed(4)}, spoof {voice.spoof_logit.toFixed(4)})</p>
            <p>{voice.execution === "kaggle_batch" ? "Saved Kaggle inference" : "Live inference"} · {voice.model} · {voice.processing_s.toFixed(3)} s <code title={voice.revision}>{voice.revision.slice(0,12)}</code></p></>}
          <p>Logits are uncalibrated. Voice authenticity cannot establish identity or intent.</p>
        </section>
      </div>
      {!draft && job.completed_stages === 3 && <AnalysisTools key={job.id+"-"+job.transcript_revision}
        initial={{ id: job.id+"-"+job.transcript_revision, text: job.transcript, audio: job, advisory:job.advisory ?? undefined, comparison: job.comparison ?? undefined, fraud: fraud ?? undefined }}/>}
    </>}
  </div>;
}
