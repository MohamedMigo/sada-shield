import { HealthPanel } from "@/components/health-panel";

export const metadata = { title: "System health" };

export default function HealthPage() {
  return (
    <>
      <div className="page-heading"><div><h1>System health</h1><p>Check API connectivity and the configured SQLite database on demand.</p></div></div>
      <HealthPanel />
    </>
  );
}
