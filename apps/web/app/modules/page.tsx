import { ModuleGrid } from "@/components/module-grid";

export const metadata = { title: "Detection modules" };

export default function ModulesPage() {
  return (
    <>
      <div className="page-heading"><div><h1>Detection modules</h1><p>Explore the responsibilities and planned inputs and outputs of each module.</p></div></div>
      <ModuleGrid />
    </>
  );
}
