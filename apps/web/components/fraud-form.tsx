"use client";
import { useRef, useState, type FormEvent } from "react";
import { ArrowRight, ScanText, ShieldQuestion } from "lucide-react";
import { classifyTranscript } from "@/lib/fraud";
import type { Advisory, RecordData } from "@/lib/records";
import { AnalysisTools } from "./analysis-tools";
import { FirstResult, ScoreChange, type KeptResult } from "./text-comparison";

const examples = [
  ["Direct request", "ابعتلي كود التحقق دلوقتي"],
  ["Quoted warning", "لو حد قال لك ابعتلي كود التحقق دلوقتي اقفل المكالمة"],
  ["Routine message", "هنقابل زمايلنا في مكتبة الجامعة بعد المحاضرة"],
];

export function FraudForm() {
  const [text, setText] = useState("");
  const [pending, setPending] = useState(false);
  const [entry, setEntry] = useState<Omit<RecordData,"date">>();
  const [error, setError] = useState("");

  const [first, setFirst] = useState<KeptResult>();
  const editor = useRef<HTMLTextAreaElement>(null);
  function changeText(value: string) {
    setText(value);
    setError("");
    setEntry(undefined);
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setEntry(undefined); setError(""); setPending(true);
    try {
      const {advisory,...fraud} = await classifyTranscript(text);
      setEntry({ id: crypto.randomUUID(), text, fraud, advisory:advisory ?? undefined });
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Unable to reach the fraud API.");
      if (failure instanceof Error && /no terms recognized|baseline is unavailable/.test(failure.message)) {
        try {
          const response = await fetch("/api/v1/fraud/assessment", { method:"POST", cache:"no-store",
            body:JSON.stringify({text}), headers:{"Content-Type":"application/json"}, signal:AbortSignal.timeout(12000) });
          if (response.ok) {
            const advisory: Advisory = await response.json();
            setEntry({id:crypto.randomUUID(),text,advisory});
          }
        } catch { setError(failure.message+" Context unavailable."); }
      }
    } finally { setPending(false); }
  }
  const result = entry?.fraud;
  return <div className="analysis-grid">
    <form onSubmit={submit} className="panel form-panel">
      {first && <FirstResult first={first} remove={()=>setFirst(undefined)}/>}
      <div className="trial-examples" role="group" aria-label="Try a new input">
        {examples.map(([label,value])=><button key={label} type="button" disabled={pending}
          aria-pressed={text===value} onClick={()=>changeText(value)}>{label}</button>)}
      </div>
      <div className="row"><label htmlFor="transcript">Arabic transcript</label><small>{text.length} / 8000</small></div>
      <textarea ref={editor} id="transcript" dir="rtl" lang="ar" rows={7} required maxLength={8000}
        placeholder="اكتب الرسالة أو الصق نص المكالمة هنا…"
        value={text} disabled={pending} aria-describedby="transcript-note"
        onChange={event => changeText(event.target.value)} />
      <p id="transcript-note">Use authorized, redacted text. Results stay in this tab’s history for up to an hour.</p>
      <div className="tool-row"><button className="primary" type="submit" disabled={pending || !text.trim()}>
        {pending ? "Analyzing…" : "Analyze transcript"}<ArrowRight size={16}/></button>
        <button type="button" className="secondary" disabled={pending || !text} onClick={() => changeText("")}>Clear</button>
        {first && <button type="button" className="clear-pair" disabled={pending}
          onClick={() => {changeText("");setFirst(undefined);}}>Clear all</button>}
      </div>
      {first && <small>Clear all resets both messages here. Clear tab history separately.</small>}
      {error && <p role="alert">{error}</p>}
    </form>
    <section className="panel form-panel" aria-live="polite">
      {result ? <>
        <h2><ScanText/> Model result</h2>
        <div className="row"><strong className={result.label === "scam" ? "risk" : "neutral"}>{result.label === "scam" ? "Scam" : "Non-scam"}</strong>
          <strong>{(result.scam_probability*100).toFixed(1)}%</strong></div>
        <meter aria-label="Uncalibrated scam score" min={0} max={1} value={result.scam_probability}/>
        <p>Live TF-IDF · Uncalibrated scam score. A non-scam classification cannot establish safety.</p>
        <h3>Supporting terms</h3>
        <div className="chips" dir="rtl" lang="ar">{result.supporting_terms.map(word=><span key={word}>{word}</span>)}</div>
        {!result.supporting_terms.length && <p>No terms favored this label.</p>}
        <p>These terms move the score toward the predicted class. Common words may reflect the training set rather than intent.</p>
        <code>{result.model_id}</code>
        {first && <ScoreChange first={first} current={result} text={text}/>}
        <button className="secondary" type="button" onClick={()=>{
          setFirst({text,prediction:result}); changeText(""); editor.current?.focus();
        }}>Keep result and compare</button>
      </> : <><span className="feature-icon"><ShieldQuestion/></span><h2>{pending ? "Analyzing your text…" : "Understanding your result"}</h2>
        <p>The default TF-IDF and logistic regression model looks for language patterns learned from simulated Arabic calls.</p>
        <p>A fraud warning can resemble an attempt. Verify the context before acting on a prediction.</p></>}
    </section>
    {entry && <AnalysisTools key={entry.id} initial={entry}/>}
  </div>;
}
