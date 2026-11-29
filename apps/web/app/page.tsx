import { HealthPanel } from "@/components/health-panel";
import { ModuleGrid } from "@/components/module-grid";
import { SignalBanner } from "@/components/signal-banner";

export default function Overview() {
  return (
    <>
      <div className="page-heading">
        <div><h1>Workspace overview</h1><p>Your Arabic voice security modules and infrastructure at a glance.</p></div>
        <span className="phase">Phase 1A <span>·</span> Text baseline</span>
      </div>
      <SignalBanner />
      <section aria-labelledby="modules-title">
        <div className="section-head"><h2 id="modules-title">Detection modules</h2><span className="count">3 modules</span></div>
        <ModuleGrid />
      </section>
      <HealthPanel />
    </>
  );
}
