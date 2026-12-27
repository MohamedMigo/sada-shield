import { ScanSearch, ShieldAlert, TextSearch } from "lucide-react";
import type { Advisory } from "@/lib/records";

const categories = {
  DIRECT_SUSPICIOUS_REQUEST:"Direct request", FRAUD_WARNING:"Fraud warning",
  FRAUD_REPORT:"Reported incident", LEGITIMATE_INFORMATION:"Service information",
  ORDINARY_CONVERSATION:"Everyday conversation", MIXED_CONTEXT:"Mixed context",
  UNCERTAIN:"Unresolved intent",
};

type Cues = Advisory["reading"]["spans"];

// Python offsets count Unicode code points. Array.from also preserves two-unit emoji.
function MarkedText({text, spans}:{text:string; spans:Cues}) {
  const characters=Array.from(text);
  const boundaries = new Set([0,characters.length]);
  const begin = new Map<number,Cues>();
  for (const cue of spans) {
    if (characters.slice(cue.start,cue.end).join("")!==cue.text) continue;
    boundaries.add(cue.start);
    boundaries.add(cue.end);
    begin.set(cue.start,[...(begin.get(cue.start)??[]),cue]);
  }
  let active:Cues=[];
  const points=[...boundaries].sort((a,b)=>a-b);
  return <blockquote dir="rtl" lang="ar" className="cx-text">{points.slice(0,-1).map((start,i)=>{
    active=active.filter(c=>c.end>start).concat(begin.get(start)??[]);
    const part=characters.slice(start,points[i+1]).join("");
    if (!active.length) return part;
    const labels=active.map(c=>c.rule);
    const tone=labels.includes("active request")?"direct":
      labels.some(r=>["warning","negation","attribution","quotation","conditional"].includes(r))?"scope":"cue";
    return <mark key={start} data-tone={tone} title={labels.join(" · ")}>{part}</mark>;
  })}</blockquote>;
}

export function Assessment({value,text}:{value: Advisory;text:string}) {
  const {reading,lexical:lex,status,agreement}=value;
  const concern=status==="High Risk" || status==="Suspicious";
  const Icon=concern?ShieldAlert:ScanSearch;
  const grouped=new Map<string,Set<string>>();
  for(const {rule,text} of reading.spans) {
    if(!grouped.has(rule))grouped.set(rule,new Set());
    grouped.get(rule)!.add(text);
  }
  return <section dir="ltr" className="cx" data-level={concern?"concern":status==="Review Required"?"review":"neutral"} aria-label="Overall assessment">
    <div className="cx-head">
      <span className="cx-symbol"><Icon size={24} aria-hidden/></span>
      <div><small>Overall assessment · Heuristic NLP</small>
        <h2 role="status">{status}</h2></div>
      <strong className="cx-category">{categories[reading.category]}</strong>
    </div>
    <div className="cx-why">
      <div><h3>Why this result?</h3><p>{value.reason}</p><strong>{value.action}</strong></div>
      <div dir="rtl" lang="ar"><h3>ليه النتيجة دي؟</h3><p>{value.reason_ar}</p><strong>{value.action_ar}</strong></div>
    </div>
    <div className="cx-evidence">
      <h3><TextSearch size={17} aria-hidden/>Context intelligence</h3>
      <MarkedText text={text} spans={reading.spans}/>
      {grouped.size ? <ul>{Array.from(grouped,([rule,phrases])=>
        <li key={rule}><span>{rule}</span><bdi dir="rtl" lang="ar">{Array.from(phrases).join("، ")}</bdi></li>)}</ul> :
        <p>No recognized cues. Missing evidence cannot establish safety.</p>}
    </div>
    <div className="cx-foot">
      <strong>{agreement==="unavailable"?"Single assessment":agreement==="agree"?"Classifiers agree":"Classifier disagreement"}</strong>
      {lex && <span>{lex.known} / {lex.tokens} known tokens · {lex.weak?"Weak lexical evidence":"Vocabulary match"}</span>}
      {lex?.baseline_s!=null && lex.label && <span>TF-IDF · {(lex.baseline_s*1000).toFixed(2)} ms · Cutoff 0.5</span>}
      {lex?.generic_support.length ? <span>General terms · <bdi lang="ar">{lex.generic_support.join("، ")}</bdi></span> : null}
    </div>
    {!lex?.label && <p>Baseline unavailable or no recognized terms. Context rules cannot supply a missing score.</p>}
    {lex?.weak && <p>Few known words or only general terms support the decision. The headlined assessment uses the role of the request in context.</p>}
    {agreement==="unavailable" && <p>Model agreement requires two results for this exact text. Scores are never averaged.</p>}
  </section>;
}
