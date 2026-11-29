"use client";

import { useState, type FormEvent } from "react";
import { classifyTranscript, type Prediction } from "@/lib/fraud";

export function FraudForm() {
  const [text, setText] = useState("");
  const [pending, setPending] = useState(false);
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState("");

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setResult(null);
    setError("");
    setPending(true);
    try {
      setResult(await classifyTranscript(text));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Unable to reach the fraud API.");
    } finally {
      setPending(false);
    }
  }

  return (
    <section className="detail-card blue">
      <form onSubmit={submit} className="grid gap-3">
        <label htmlFor="transcript" className="font-semibold">Arabic transcript</label>
        <textarea id="transcript" dir="auto" lang="ar" rows={6} required maxLength={8000}
          className="w-full resize-y rounded-lg border border-slate-300 p-3"
          value={text} disabled={pending} aria-describedby="transcript-note"
          onChange={event => { setText(event.target.value); setResult(null); setError(""); }} />
        <p id="transcript-note" className="text-sm text-slate-600">This text baseline was trained on simulated Arabic calls. Its probability estimates have not been calibrated on real calls.</p>
        <button type="submit" disabled={pending || !text.trim()}
          className="justify-self-start rounded-lg bg-indigo-700 px-4 py-2 font-semibold text-white disabled:opacity-50">
          {pending ? "Analyzing…" : "Analyze transcript"}
        </button>
      </form>
      {error && <p role="alert" className="mt-4 text-amber-800">{error}</p>}
      <div aria-live="polite">
        {result && <>
          <h2>Model result</h2>
          <dl className="facts">
            <div><dt>Classification</dt><dd>{result.label === "scam" ? "Scam" : "Non-scam"}</dd></div>
            <div><dt>Scam probability</dt><dd>{(result.scam_probability * 100).toFixed(1)}%</dd></div>
            <div><dt>Supporting terms</dt><dd dir="auto">{result.supporting_terms.join("، ") || "No terms favored this label."}</dd></div>
            <div><dt>Model</dt><dd><code>{result.model_id}</code></dd></div>
          </dl>
        </>}
      </div>
    </section>
  );
}
