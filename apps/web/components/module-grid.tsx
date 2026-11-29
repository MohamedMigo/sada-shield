import Link from "next/link";
import { modules } from "@/lib/modules";

export function ModuleGrid() {
  return (
    <div className="module-grid">
      {modules.map(({ slug, name, kind, description, status, icon: Icon, color }) => (
        <Link key={slug} href={`/modules/${slug}`} className={`module-card ${color}`}>
          <div className="flex items-center justify-between gap-2">
            <span className="module-icon"><Icon size={23} strokeWidth={1.8} /></span>
            <span className="planned">{status}</span>
          </div>
          <div className="module-kind">{kind}</div>
          <h3>{name}</h3>
          <p>{description}</p>
        </Link>
      ))}
    </div>
  );
}
