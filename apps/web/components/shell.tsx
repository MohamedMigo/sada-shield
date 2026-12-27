"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Braces, Moon, Sun, Activity, AudioLines, ChartNoAxesColumn, FileText, History, LayoutGrid, Mic, Menu, Shield, X } from "lucide-react";
import { useState, type ReactNode } from "react";

const nav = [
  { href: "/", name: "Overview", icon: LayoutGrid },
  { href: "/live", name: "Live", icon: Mic },
  { href: "/audio", name: "Audio analysis", icon: AudioLines },
  { href: "/text", name: "Text analysis", icon: FileText },
  { href: "/nlp", name: "NLP Explorer", icon: Braces },
  { href: "/history", name: "History", icon: History },
  { href: "/models", name: "Models", icon: ChartNoAxesColumn },
];

export function Shell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);
  return <div className="product">
    <a className="skip" href="#main">Skip to content</a>
    <header className="site-head" onKeyDown={e => { if (e.key === "Escape") setOpen(false); }}>
      <div className="frame navbar">
        <Link href="/" className="brand" aria-label="SADA Shield overview" onClick={() => setOpen(false)}>
          <span className="brand-glyph"><Shield/><AudioLines/></span>
          <span>SADA<span className="brand-light"> Shield</span></span>
        </Link>
        <nav aria-label="Main navigation" id="main-nav" className={open ? "expanded" : ""}>
          {nav.map(({ href, name, icon: Icon }) => <Link key={href} href={href} onClick={() => setOpen(false)}
            aria-current={pathname === href || href === "/text" && pathname === "/modules/fraud-nlp" ? "page" : undefined}>
            <Icon size={17} aria-hidden="true"/>{name}
          </Link>)}
        </nav>
        <Link href="/health" className="system" onClick={() => setOpen(false)}><Activity size={17}/>System health</Link>
        <button className="theme-button" aria-label="Switch color theme" title="Switch color theme" onClick={() => {
          const root = document.documentElement;
          root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
          try { localStorage.setItem("sada.theme", root.dataset.theme); } catch { /* Session-only theme */ }
        }}><Moon size={18}/><Sun size={18}/></button>
        <button className="menu" aria-label="Toggle navigation" aria-expanded={open} aria-controls="main-nav"
          onClick={() => setOpen(!open)}>{open ? <X/> : <Menu/>}</button>
      </div>
    </header>
    <main id="main" tabIndex={-1} className="frame">{children}</main>
    <footer className="frame foot"><span>Research MVP · Human review required</span>
      <Link href="/modules">Detection modules</Link><Link href="/models">Evidence &amp; limitations</Link></footer>
  </div>;
}
