import type { Prediction } from "@/lib/fraud";

export type KeptResult = { text: string; prediction: Prediction };

export function FirstResult({ first, remove }: {first: KeptResult; remove: () => void}) {
  const {prediction} = first;
  return <aside className="held-result" aria-label="First result">
    <div className="row"><strong>First result · {prediction.label === "scam" ? "Scam" : "Non-scam"}</strong>
      <button type="button" onClick={remove}>Remove comparison</button></div>
    <blockquote dir="rtl" lang="ar">{first.text}</blockquote>
    <small>Uncalibrated scam score {(100*prediction.scam_probability).toFixed(1)}% · {prediction.model_id}</small>
    <p>Change the wording and analyze a second message.</p>
  </aside>;
}

export function ScoreChange({ first, current, text, cosine }: {
  first: KeptResult; current: Prediction; text: string; cosine?: number | null;
}) {
  if (first.prediction.model_id !== current.model_id) {
    return <p role="status">Model changed. Compare only results from the same model.</p>;
  }
  if (first.text === text) return <p role="status">Same message. Edit the wording to compare.</p>;
  const change = (current.scam_probability-first.prediction.scam_probability)*100;
  return <div className="score-change" role="status">
    <strong>{first.prediction.label === current.label ? "Same label" : "Label changed"}</strong>
    <p>Scam score change {change>0?"+":""}{change.toFixed(1)} percentage points</p>
    <p>First supporting terms <bdi lang="ar" dir="rtl">{first.prediction.supporting_terms.join("، ") || "—"}</bdi></p>
    {cosine !== undefined && <p>TF-IDF cosine <strong>{cosine === null ? "Unavailable" : cosine.toFixed(6)}</strong> · Shared terms can express different intentions.</p>}
  </div>;
}
