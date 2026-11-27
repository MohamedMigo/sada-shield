import Link from "next/link";
import { CircuitBoard, Layers3 } from "lucide-react";

// A fixed architectural illustration. It is independent of audio and model output.
const bars = Array.from({ length: 117 }, (_, index) => {
  const x = index / 116;
  const envelope = Math.sin(Math.PI * x) ** 0.7;
  const bands = 0.2 + 0.8 * Math.abs(Math.cos(x * 14 - 1)) ** 2.4;
  const detail = 0.28 + 0.72 * Math.abs(Math.sin(index * 1.83) * Math.cos(index * 0.18));
  return 2 + envelope * bands * detail * 145;
});

export function SignalBanner() {
  return (
    <section className="signal-banner" aria-labelledby="pipeline-title">
      <div className="banner-copy">
        <span className="banner-label"><CircuitBoard size={14} />Platform architecture</span>
        <h2 id="pipeline-title">Voice intelligence pipeline</h2>
        <p>Arabic speech, language, and acoustic analysis in one explainable detection platform.</p>
        <Link className="banner-link" href="/modules"><Layers3 size={15} />Explore modules</Link>
      </div>
      <div className="signal-art" aria-hidden="true">
        <div className="signal-grid" />
        <div className="scope-corners" />
        <div className="wave">{bars.map((height, i) => <i key={i} style={{ height: height + "%", backgroundColor: `hsl(${257 - i * 0.42} 94% ${74 - i * 0.06}%)` }} />)}</div>
        <span className="scope-label">Signal schematic</span>
      </div>
    </section>
  );
}
