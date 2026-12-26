"use client";

import { AudioWaveform, Archive } from "lucide-react";
import { useEffect, useState } from "react";
import type { components, paths } from "@contracts/api";
import { AudioAnalysis } from "./audio-analysis";

type Availability = components["schemas"]["Availability"];
type Selection = "live_local" | "advanced_demo";

export function AudioWorkspace() {
  const [mode, setMode] = useState<Selection>("live_local");
  const [available, setAvailable] = useState<Availability>();
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    const path = "/api/v1/audio/profiles" satisfies keyof paths;
    fetch(path, { cache: "no-store", signal: AbortSignal.any([controller.signal,AbortSignal.timeout(10000)]) })
      .then(res => { if (!res.ok) throw new Error(); return res.json(); })
      .then((value: Availability) => { if (!controller.signal.aborted) setAvailable(value); })
      .catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [attempt]);

  if (failed) return <section className="panel"><p role="alert">Inference profiles could not be checked.</p>
    <button className="secondary" onClick={() => {setFailed(false); setAttempt(attempt + 1);}}>Retry availability</button>
  </section>;
  if (!available) return <p role="status">Checking inference profiles…</p>;
  if (!available.live_local) return <AudioAnalysis/>;
  const saved = mode === "advanced_demo";
  return <>
    <section className="mode-bar" aria-label="Inference profile">
      <div className="modes">
        <button type="button" aria-pressed={!saved} onClick={() => setMode("live_local")}>
          <AudioWaveform size={18}/>Live Local</button>
        <button type="button" aria-pressed={saved} disabled={!available.advanced_demo}
          onClick={() => setMode("advanced_demo")}><Archive size={17}/>Advanced Demo</button>
      </div>
      <div><strong>{saved ? "Saved Kaggle inference" : "Live CPU inference"}</strong>
        <p>{saved ? "Whisper Small, ArA-DF and CAMeLBERT on matching inputs only. TF-IDF runs live."
          : "Whisper Tiny, AASIST-L and TF-IDF run locally on your recording."}</p></div>
    </section>
    {!available.advanced_demo && <p role="status">Advanced Demo unavailable. Check the original result files and their hashes.</p>}
    <AudioAnalysis key={mode} profile={mode} sample={available.sample}/>
  </>;
}
