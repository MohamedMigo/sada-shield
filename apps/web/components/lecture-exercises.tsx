import type { components } from "@contracts/api";

type Trace = components["schemas"]["Explanation"];

export function similarity(first:Trace, second:Trace) {
  if (first.model_id !== second.model_id || first.dimensions !== second.dimensions ||
      !first.active.length || !second.active.length) return null;
  const terms = new Map(first.active.map(t=>[t.index,t.tfidf]));
  const norm = (x:Trace)=>Math.sqrt(x.active.reduce((acc,t)=>acc+t.tfidf*t.tfidf,0));
  const denom=norm(first)*norm(second);
  const dot=second.active.reduce((sum,t)=>sum+(terms.get(t.index)??0)*t.tfidf,0);
  return denom ? Math.min(1,dot/denom) : null;
}

// Lecture exercise from nlp.py. These fixed teaching vectors never enter a prediction.
const toy = [[1,0],[1,1],[0,1]];
const words = ["ابعتلي","كود","التحقق"];
export const attention = toy.map(([a,b])=>{
  const scaled=toy.map(([x,y])=>(a*x+b*y)/Math.sqrt(2));
  const exps=scaled.map(v=>Math.exp(v-Math.max(...scaled)));
  const total=exps.reduce((s,v)=>s+v,0);
  const weights=exps.map(x=>x/total);
  const output=[0,1].map(i=>weights.reduce((s,w,j)=>s+w*toy[j][i],0));
  return {weights,output};
});

export function LectureExercises({trace}:{trace:Trace}) {
  const counts=new Map<string,number>();
  trace.tokens.forEach(t=>counts.set(t,(counts.get(t)??0)+1));
  const known=new Set(trace.active.map(t=>t.term));
  const missing=[...counts.keys()].filter(t=>!known.has(t));
  const [left,center,right]=trace.tokens;
  return <details className="panel nl-block nl-lessons">
    <summary>Lecture exercises · Word counts, context and self-attention</summary>
    <h3>Raw word counts</h3>
    <p>Counts include every token. Only recognized terms enter the weighted vector.</p>
    <div className="lesson-counts" lang="ar" dir="rtl">
      {[...counts].map(([t,count])=><span key={t}>{t} × {count}</span>)}
    </div>
    <p>Unseen words · <bdi lang="ar" dir="rtl">{missing.join("، ") || "—"}</bdi></p>
    <h3>One neighbor on each side</h3>
    {right ? <>
      <p>CBOW uses both neighbors to predict the center. Skip-gram predicts each neighbor from the center. These are training pairs only.</p>
      <div className="nl-pair">
        <div><h3>CBOW</h3><bdi>{left}</bdi> + <bdi>{right}</bdi> → <bdi>{center}</bdi></div>
        <div><h3>Skip-gram</h3><bdi>{center}</bdi> → <bdi>{left}</bdi> · <bdi>{center}</bdi> → <bdi>{right}</bdi></div>
      </div>
    </> : <p>Use at least three tokens to form a context window.</p>}
    <h3>Term similarity</h3>
    <p>Keep one result and explore a second message. Cosine compares the directions of two TF-IDF vectors in the same vocabulary. The classifier does not use this similarity.</p>
    <h3>Fixed self-attention exercise</h3>
    <p>Illustration only. These three words and vectors stay fixed for every message. Neither classifier supplies these attention weights.</p>
    <p>Use Q = K = V with identity projections. Divide each row of QKᵀ by √2, apply softmax and multiply the resulting weights by V.</p>
    <div className="attention-exercise">
      {attention.map(({weights,output},i)=><div key={i}>
        <strong><bdi>{words[i]}</bdi> · [{toy[i].join(", ")}]</strong>
        {weights.map((weight,j)=><div className="lesson-weight" key={j}>
          <bdi>{words[j]}</bdi><meter min={0} max={1} value={weight} aria-label={words[i]+" to "+words[j]}/>
          {weight.toFixed(6)}
        </div>)}
        <small>Output [{output.map(n=>n.toFixed(6)).join(", ")}]</small>
      </div>)}
    </div>
  </details>;
}
