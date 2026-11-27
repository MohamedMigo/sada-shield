"use client";

import { Check, CircleHelp, Database, LoaderCircle, RefreshCw, Server, TriangleAlert } from "lucide-react";
import { useEffect, useState } from "react";
import { healthPath, readHealth } from "@/lib/health";

type State = "checking" | "healthy" | "degraded" | "unavailable";

function Status({ label, tone }: { label: string; tone: "ok" | "warn" | "muted" }) {
  const Icon = tone === "ok" ? Check : tone === "warn" ? TriangleAlert : CircleHelp;
  return <span className={`service-status ${tone}`}><Icon size={13} />{label}</span>;
}

export function HealthPanel() {
  const [state, setState] = useState<State>("checking");
  const [attempt, setAttempt] = useState(0);
  const [checked, setChecked] = useState<Date | null>(null);

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 5000);
    async function check() {
      let next: State;
      try {
        next = (await readHealth(controller.signal)).status;
      } catch {
        next = "unavailable";
      } finally {
        clearTimeout(timer);
      }
      if (active) {
        setState(next);
        setChecked(new Date());
      }
    }
    void check();
    return () => {
      active = false;
      clearTimeout(timer);
      controller.abort();
    };
  }, [attempt]);

  const checking = state === "checking";
  const apiUp = state === "healthy" || state === "degraded";

  return (
    <section className="health-section" aria-labelledby="services-title">
      <div className="section-head">
        <h2 id="services-title">Service health</h2>
        <button type="button" className="refresh" disabled={checking} onClick={() => {
          setState("checking");
          setAttempt(value => value + 1);
        }}>
          {checking ? <LoaderCircle className="spin" size={14} /> : <RefreshCw size={14} />}
          {checking ? "Checking" : "Refresh"}
        </button>
      </div>
      <div className="services" aria-live="polite" aria-atomic="true">
        <div className="service-row">
          <span className="service-icon"><Server size={18} /></span>
          <div className="service-copy"><strong>FastAPI backend</strong><span className="mono">GET {healthPath}</span></div>
          <Status tone={checking ? "muted" : apiUp ? "ok" : "warn"} label={checking ? "Checking" : apiUp ? "Reachable" : "Unavailable"} />
        </div>
        <div className="service-row">
          <span className="service-icon"><Database size={18} /></span>
          <div className="service-copy"><strong>SQLite database</strong><span>Local storage</span></div>
          <Status tone={state === "healthy" ? "ok" : state === "degraded" ? "warn" : "muted"}
            label={checking ? "Checking" : state === "healthy" ? "Reachable" : state === "degraded" ? "Unavailable" : "Unknown"} />
        </div>
      </div>
      {checked && <p className="check-time">Last checked <time dateTime={checked.toISOString()}>{checked.toLocaleTimeString()}</time></p>}
    </section>
  );
}
