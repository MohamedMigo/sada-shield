"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, AudioLines, Blocks, ChevronRight, Code2, Hexagon, LayoutDashboard, Shield, Terminal } from "lucide-react";
import type { ReactNode } from "react";

const nav = [
  { href: "/", name: "Overview", compact: "Overview", icon: LayoutDashboard },
  { href: "/modules", name: "Detection modules", compact: "Modules", icon: Blocks },
  { href: "/health", name: "System health", compact: "Health", icon: Activity },
];

export function Shell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const current = nav.find(({ href }) => href === "/" ? pathname === "/" : pathname.startsWith(href + "/") || pathname === href);
  return (
    <div className="shell">
      <a className="skip" href="#main">Skip to content</a>
      <aside className="rail">
        <Link href="/" className="brand" aria-label="SADA Shield overview">
          <span className="brand-glyph"><Shield /><AudioLines /></span>
          <span>SADA<span className="brand-light"> Shield</span></span>
        </Link>
        <span className="rail-label">Workspace</span>
        <nav aria-label="Main navigation">
          {nav.map(({ href, name, compact, icon: Icon }) => (
            <Link key={href} href={href} aria-label={name} aria-current={current?.href === href ? "page" : undefined}>
              <Icon size={18} aria-hidden="true" /><span className="wide-label">{name}</span><span className="compact-label">{compact}</span>
            </Link>
          ))}
        </nav>
        <div className="rail-foot">
          <span className="terminal-icon"><Terminal size={18} /></span>
          <div><strong>Development build</strong><span className="mono">v0.1.0</span></div>
        </div>
      </aside>
      <div className="workspace">
        <header className="topbar">
          <div className="crumb"><Hexagon size={16} /><span>Workspace</span><ChevronRight size={13} /><strong>{current?.name ?? "Page"}</strong></div>
          <span className="environment"><Code2 size={14} /><span className="wide-label">Local environment</span><span className="compact-label">Local</span></span>
        </header>
        <main id="main" tabIndex={-1} className="content">{children}</main>
      </div>
    </div>
  );
}
