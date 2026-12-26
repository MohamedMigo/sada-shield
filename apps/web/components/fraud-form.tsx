"use client";

import { useState, type FormEvent } from "react";
import { classifyTranscript, type Prediction } from "@/lib/fraud";

export function FraudForm() {
  const [text, setText] = useState("");
  const [pending, setPending] = useState(false);
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState("");

  const [first, setFirst] = useState<{ text: string; prediction: Prediction } | null>(null);

  function changeText(value: string) {
    setText(value);
    setError("");
    setResult(null);
  }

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
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <strong className="mr-1 text-sm">Try a new input</strong>
        {([
          ["Direct request", "ابعتلي كود التحقق دلوقتي"],
          ["Quoted warning", "لو حد قال لك ابعتلي كود التحقق دلوقتي اقفل المكالمة"],
          ["Routine message", "هنقابل زمايلنا في مكتبة الجامعة بعد المحاضرة"]
        ] as const).map(([name, value]) => (
          <button key={name} type="button" disabled={pending}
            className="rounded-lg border border-slate-300 px-3 py-2 text-sm hover:border-indigo-600 disabled:opacity-50"
            onClick={() => changeText(value)}>{name}</button>
        ))}
        <button type="button" disabled={pending} className="px-2 py-2 text-sm underline"
          onClick={() => { changeText(""); setFirst(null); }}>Clear all</button>
      </div>
      {first && <aside aria-label="First result" className="mb-4 rounded-xl border border-indigo-200 bg-indigo-50 p-4 text-indigo-950">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <b>First result · {first.prediction.label === "scam" ? "Scam" : "Non-scam"} · {(100 * first.prediction.scam_probability).toFixed(1)}%</b>
          <button type="button" className="underline" onClick={() => setFirst(null)}>Remove comparison</button>
        </div>
        <p className="my-2 whitespace-pre-wrap break-words text-lg" lang="ar" dir="rtl">{first.text}</p>
        <small>Change the wording below, then analyze again. This comparison stays in this tab.</small>
      </aside>}
      <form onSubmit={submit} className="grid gap-3">
        <label htmlFor="transcript" className="font-semibold">Arabic transcript</label>
        <textarea id="transcript" dir="auto" lang="ar" rows={6} required maxLength={8000}
          className="w-full resize-y rounded-lg border border-slate-300 p-3"
          value={text} disabled={pending} aria-describedby="transcript-note"
          onChange={event => changeText(event.target.value)} />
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
          {first && first.text !== text && (
            first.prediction.model_id !== result.model_id ?
              <p>Model changed. Compare only results from the same model.</p> :
              <div className="my-3 rounded-lg bg-slate-100 p-4 text-slate-900" role="status">
                <b>{first.prediction.label === result.label ? "Same label" : "Label changed"}</b>
                <p>Scam score change (percentage points): {((result.scam_probability - first.prediction.scam_probability) * 100).toFixed(1)}</p>
                <p>First supporting terms</p>
                <p dir="rtl" lang="ar">{first.prediction.supporting_terms.join("، ") || "—"}</p>
              </div>
          )}
          <button type="button" className="mt-4 rounded-lg border border-indigo-500 px-3 py-2"
            onClick={() => { setFirst({ text, prediction: result }); changeText(""); }}>
            Keep result and compare
          </button>
        </>}
      </div>
    </section>
  );
}
