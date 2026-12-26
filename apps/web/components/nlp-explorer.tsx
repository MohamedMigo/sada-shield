"use client";

import { useRef, useState, type FormEvent } from "react";
import { ArrowRight, ArrowRightLeft, BookOpen, ChevronDown, Layers3, ScanText, Sigma } from "lucide-react";
import type { paths } from "@contracts/api";
import { AnalysisTools } from "./analysis-tools";
import { FirstResult, ScoreChange } from "./text-comparison";
import { ContextExercises, similarity } from "./context-exercises";

const endpoint = "/api/v1/fraud/explain" satisfies keyof paths;
type Trace = paths[typeof endpoint]["post"]["responses"][200]["content"]["application/json"];
const examples = [
  ["Request", "المتصل: ابعتلي كُود التحقّق دلوقتي!"],
  ["Warning", "خلي بالك، لو حد قال لك «ابعتلي كود التحقق» ما تردش عليه."],
  ["Quoted warning", "لو حد قال لك ابعتلي كود التحقق دلوقتي اقفل المكالمة"],
  ["Everyday", "هنقابل زمايلنا في المكتبة بعد المحاضرة الساعة ٣."],
];
const signed = (x:number) => (x > 0 ? "+" : "") + x.toFixed(6);

function WordList({ label, words, known }: { label:string; words:string[]; known?:Set<string> }) {
  return <div className="word-list">
    <h3>{label} <small>{words.length}</small></h3>
    {words.length ? <div lang="ar" dir="rtl">{words.map((word,i) =>
      <span className={known && !known.has(word) ? "unknown" : ""} key={i}>{word}</span>)}</div> :
      <p>Two adjacent tokens are needed to form a bigram.</p>}
  </div>;
}

function Weights({ trace }: { trace:Trace }) {
  const [all,setAll] = useState(false);
  const max = Math.max(Math.abs(trace.active[0]?.contribution ?? 0), Number.EPSILON);
  const terms = all ? trace.active : trace.active.slice(0,8);
  const sum = trace.active.reduce((s,t) => s+t.contribution,0);
  return <section className="panel nl-block">
    <h2><Sigma size={21}/> Inside the decision</h2>
    <p>TF-IDF gives each known term a weight using its frequency here and its rarity in training. The vector is L2-normalized. Multiply each weight by its learned coefficient to find its effect on the scam logit.</p>
    <div className="nl-table">
      <div className="nl-line nl-labels" aria-hidden="true"><span>Term</span><span>Count</span><span>IDF</span><span>TF-IDF</span><span>Coefficient</span><span>Contribution</span></div>
      {terms.map(t=><div key={t.index} className="nl-line nl-item">
        <strong lang="ar" dir="rtl">{t.term}</strong>
        <span><small>Count</small>{t.count}</span>
        <span><small>IDF</small>{t.idf.toFixed(4)}</span>
        <span><small>TF-IDF</small>{t.tfidf.toFixed(6)}</span>
        <span><small>Coefficient</small>{signed(t.coefficient)}</span>
        <span className={t.contribution>0 ? "toward" : "away"}>
          <small>Contribution</small><i aria-hidden="true"><b style={{width: Math.abs(t.contribution)/max*50+"%"}}/></i>
          {signed(t.contribution)}
        </span>
      </div>)}
    </div>
    {trace.active.length>8 && <button type="button" className="secondary" aria-expanded={all}
      onClick={()=>setAll(!all)}>{all ? "Show top eight" : "Show all "+trace.active.length+" terms"} <ChevronDown size={16}/></button>}
    <p>Sorted by absolute effect. Positive terms push toward scam language. Negative terms push away. All active terms enter the sum, including collapsed rows.</p>
    <div className="nl-math">
      <span>Intercept<strong>{signed(trace.intercept)}</strong></span>+
      <span>Sum of contributions<strong>{signed(sum)}</strong></span>=
      <span>Logit<strong>{signed(trace.decision!)}</strong></span><ArrowRight size={18}/>
      <span>Sigmoid score<strong>{trace.prediction!.scam_probability.toFixed(6)}</strong></span>
    </div>
    <p>Values are rounded for display. The classifier selects scam for a positive logit, equivalent to a score above {trace.threshold.toFixed(2)}. A tie goes to non-scam.</p>
  </section>;
}

function Stages({trace,id}:{trace:Trace;id:string}) {
  const known = new Set(trace.active.map(t=>t.term));
  return <>
    <section className="panel nl-block">
      <h2><ScanText size={21}/> From text to terms</h2>
      <p>Normalize letter forms, strip diacritics and speaker tags, and replace digit sequences with “num”. Negation stays in the text.</p>
      <div className="nl-pair">{[["Original", trace.original],["Normalized", trace.normalized]].map(([label,value])=>
        <div key={label}><h3>{label}</h3><div dir="rtl" lang="ar">{value}</div></div>)}</div>
      <WordList label="Tokens" words={trace.tokens}/>
      <p>The fitted tokenizer reads words in sequence. Unigrams retain single words. Bigrams capture ordered neighbors. Outlined terms are outside the trained vocabulary.</p>
      <WordList label="Unigrams" words={trace.unigrams} known={known}/>
      <WordList label="Bigrams" words={trace.bigrams} known={known}/>
    </section>
    <ContextExercises trace={trace}/>
    {trace.prediction && <>
      <Weights trace={trace}/>
      <div className="nl-compare"><h2><ArrowRightLeft size={19}/> Model comparison</h2>
        <p>Compare this exact text with the experimental CAMeLBERT-DA classifier. Each model uses its own decision threshold.</p>
      </div>
      <AnalysisTools key={id} initial={{id, text:trace.original, fraud:trace.prediction}}/>
    </>}
  </>;
}

export function NlpExplorer() {
  const [text,setText]=useState(examples[0][1]);
  const editor=useRef<HTMLTextAreaElement>(null);
  const [first,setFirst]=useState<Trace>();
  const [answer,setAnswer]=useState<{trace:Trace;id:string}>();
  const [busy,setBusy]=useState(false);
  const [error,setError]=useState("");
  function edit(next:string) { setText(next); setAnswer(undefined); setError(""); }
  async function inspect(e:FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setBusy(true); setAnswer(undefined); setError("");
    try {
      const res=await fetch(endpoint,{method:"POST",headers:{"Content-Type":"application/json"},
        cache:"no-store",body:JSON.stringify({text}),signal:AbortSignal.timeout(18000)});
      if (!res.ok) {
        setError(res.status===400 || res.status===422 ? "Enter Arabic words, up to 8,000 characters." :
          res.status===503 ? "The saved TF-IDF model is unavailable. Check the local artifact and retry." :
          "The analysis service is unavailable. Check the API and retry.");
        return;
      }
      const trace:Trace=await res.json();
      if (trace.original!==text || !trace.dimensions || !Array.isArray(trace.active) ||
          !Array.isArray(trace.tokens) || !Array.isArray(trace.unigrams) || !Array.isArray(trace.bigrams) ||
          (trace.prediction ? !Number.isFinite(trace.decision) || !Number.isFinite(trace.prediction.scam_probability)
            : trace.status!=="abstained")) throw Error();
      setAnswer({trace,id:crypto.randomUUID()});
    } catch { setError("Could not verify the response. Check the API and try again."); }
    finally { setBusy(false); }
  }
  const t=answer?.trace;
  const kept=first?.prediction && {text:first.original,prediction:first.prediction};
  return <div className="nlp">
    <header><div className="nl-kicker"><BookOpen size={16}/> AIE241 · Arabic NLP</div>
      <h1>NLP Explorer</h1>
      <p>Trace one message from Arabic text to a logistic regression decision.</p></header>
    <div className="nl-start">
      <form className="panel form-panel nl-block" onSubmit={inspect}>
        {kept && <FirstResult first={kept} remove={()=>setFirst(undefined)}/>}
        <div className="row"><label htmlFor="nl-input">Arabic message</label><small>{text.length} / 8000</small></div>
        <textarea ref={editor} id="nl-input" dir="rtl" lang="ar" maxLength={8000} value={text} rows={3} required disabled={busy}
          placeholder="اكتب نصًا عربيًا هنا…" onChange={e=>edit(e.target.value)}/>
        <div className="nl-options"><span>Classroom examples</span>{examples.map(([label,sample])=>
          <button type="button" key={label} disabled={busy} aria-pressed={text===sample} onClick={()=>edit(sample)}>{label}</button>)}</div>
        <div className="tool-row">
          <button type="submit" className="primary" disabled={busy||!text.trim()}>{busy?"Inspecting…":"Explore text"}<ArrowRight size={16}/></button>
          <button type="button" className="secondary" onClick={()=>edit("")} disabled={busy||!text}>Clear</button>
          {kept && <button type="button" className="clear-pair" disabled={busy} onClick={()=>{edit("");setFirst(undefined);}}>Clear all</button>}
        </div>
        <p>Use fictional or redacted text. Results stay in this tab’s history for up to one hour.</p>
        {error && <p role="alert">{error}</p>}
      </form>
      <section className="panel nl-block nl-result" aria-live="polite">
        <div className="nl-kicker"><Layers3 size={16}/> Application baseline</div>
        {t ? <>
          <h2>{t.prediction ? (t.prediction.label==="scam"?"Scam language":"Non-scam language") : "No known terms"}</h2>
          {t.prediction ? <><div className="row"><strong>{t.prediction.scam_probability.toFixed(6)}</strong>
            <small>Threshold {t.threshold.toFixed(2)}</small></div>
            <div className="nl-gauge"><b style={{width:t.prediction.scam_probability*100+"%"}}/><i style={{left:t.threshold*100+"%"}}/></div>
            <p>Uncalibrated scam score. A non-scam result cannot establish safety.</p></> :
            <p>The model abstained. No term matched its vocabulary. Add more context and try again.</p>}
          <div className="nl-vector"><span>Vector <strong>1 × {t.dimensions.toLocaleString("en-US")}</strong></span>
            <span>Nonzero <strong>{t.active.length}</strong></span></div>
          <code>{t.model_id}</code>
          {first && kept && t.prediction && <ScoreChange first={kept} current={t.prediction}
            text={t.original} cosine={similarity(first,t)}/>}
          {t.prediction && <button type="button" className="secondary" onClick={()=>{
            setFirst(t);edit("");editor.current?.focus();
          }}>Keep result and compare</button>}
        </> : <>
          <h2>TF-IDF + Logistic Regression</h2>
          <p>The app uses a saved model trained on 267 simulated ASLC-448 conversations. The separate classroom exercise uses 32 fictional training examples.</p>
          <ol>{["Normalize the message","Tokenize and pair words","Inspect the sparse vector","Explain the classification"].map((s,i)=>
            <li key={s}><span>0{i+1}</span>{s}</li>)}</ol>
        </>}
      </section>
    </div>
    {answer && <Stages key={answer.id} {...answer}/>}
  </div>;
}
