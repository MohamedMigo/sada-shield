"""Presentation components. Escape packet and reviewer strings at the HTML boundary."""
from html import escape
from pathlib import Path
from base64 import b64encode

import streamlit as st

from review_metrics import SOURCES, STATUSES
from review_store import LABELS


def e(value):
    return escape(str(value), quote=True)


PATHS = {
    "shield": '<path d="M12 2 21 5.7v6.4c0 4.2-3.8 7.7-9 10-5.2-2.3-9-5.8-9-10V5.7z"/><path d="M6.8 12h2l1.4-3.7 2.6 7.3 1.7-4.4h2.7"/>',
    "layers": '<path d="m12 3 9 5-9 5-9-5zM3 12l9 5 9-5M3 16l9 5 9-5"/>',
    "flag": '<path d="M5 21V4c5-4 9 4 15 0v10c-6 4-10-4-15 0"/>',
    "verified": '<path d="m12 2 8 3v6c0 6-4.5 9-8 11-3.5-2-8-5-8-11V5z"/><path d="m8 11.5 2.8 2.8 5-5.4"/>',
    "people": '<circle cx="9" cy="8" r="3"/><path d="M3 20v-2a6 6 0 0 1 12 0v2m1-15a3 3 0 0 1 0 6m2 3c2 .6 3 2 3 4v2"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1.4"/><rect x="14" y="3" width="7" height="7" rx="1.4"/><rect x="3" y="14" width="7" height="7" rx="1.4"/><rect x="14" y="14" width="7" height="7" rx="1.4"/>',
    "chat": '<path d="M21 13a3 3 0 0 1-3 3H9l-6 4V6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3zM7 8h9M7 12h6"/>',
    "chart": '<path d="M3 3v18h18M7 16v-4m5 4V7m5 9v-6"/>',
    "export": '<path d="M12 3v12m-4-4 4 4 4-4M4 15v5h16v-5"/>',
    "dispute": '<path d="m12 3 10 17H2zM12 9v4m0 3v.2"/>',
    "tag": '<path d="M3 4h8l10 10-7 7L3 10z"/><circle cx="7" cy="7" r="1"/>',
    "pulse": '<path d="M2 12h5l3-8 4 16 3-8h5"/>',
}


def icon(name, size=18):
    # st.html removes inline SVG. Supply only these fixed, local icon paths as CSS masks.
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">{PATHS[name]}</svg>'
    encoded = b64encode(svg.encode()).decode()
    return f'<span aria-hidden="true" class="s-icon" style="width:{size}px;height:{size}px;mask-image:url(data:image/svg+xml;base64,{encoded})"></span>'


def html(body):
    st.html(body)


def styles():
    st.html(Path(__file__).with_name("review_console.css"))


def brand():
    html(f'<div class="s-brand"><i>{icon("shield",27)}</i><strong>SADA <span>Shield</span></strong></div>')


def eyebrow(label):
    html(f'<div class="s-eyebrow">{e(label)}</div>')


def header(page, version, who, role, online):
    status = "Workspace online" if online else "Workspace offline"
    html(f'<div class="s-top"><span class="s-breadcrumb">{icon("shield",17)} <span class="s-desktop-label">Workspace</span><span class="s-mobile-brand">SADA Shield</span> <b>/</b> <strong>{e(page)}</strong></span>'
         f'<span class="s-online"><i class="{"on" if online else "off"}"></i>{status}</span></div>'
         f'<div class="s-intro"><div><h1>Dataset Review Console</h1><p>Build reliable Arabic AI through human-validated data.</p></div>'
         f'<div class="s-badges"><span>{icon("layers",13)} {e(version)}</span><span title="{e(role)}">{icon("people",13)} {e(who or "Guest")} · {e(role)}</span></div></div>')


def welcome():
    # Decorative brand illustration only. The lines do not encode dataset measurements.
    bars = "".join(f'<i style="height:{h}px"></i>' for h in
                   (5,9,17,10,22,35,18,12,25,9,15,7))
    html(f'<div class="s-welcome"><div class="s-welcome-body"><div class="s-greeting">{icon("shield",15)} REVIEWER WORKSPACE</div>'
         '<h2>Welcome to SADA Shield</h2><p>Your workspace for building trustworthy Arabic AI datasets.</p>'
         '<small>Enter your reviewer ID and select your annotation role to begin.</small></div>'
         f'<div class="s-illustration" aria-hidden="true"><span>{bars}</span><strong>{icon("shield",53)}</strong><span>{bars}</span></div></div>')


def heading(title, description="", symbol=None):
    pict = icon(symbol,18) if symbol else ""
    html(f'<div class="s-section"><h2>{pict}{e(title)}</h2>'+ (f'<p>{e(description)}</p>' if description else "")+'</div>')


def kpis(cards):
    body = "".join(f'<div class="s-stat"><div class="s-stat-head"><span>{e(name)}</span><i class="t-{tone}">{icon(symbol,17)}</i></div>'
                   f'<strong>{e(value)}</strong><small>{e(note)}</small></div>'
                   for name,value,note,symbol,tone in cards)
    html('<div class="s-kpis">'+body+'</div>')


def progress_panel(m):
    total,complete = m["total"],m["complete"]
    pct = complete*100/total if total else None
    underway = m["statuses"].get("awaiting_qa",0)
    values = [("reviewed","Reviewed samples",m["reviewed"]),("pending","Pending review",m["statuses"].get("pending",0)),
              ("rejected","Rejected samples",m["statuses"].get("rejected",0)),("disagreement","Disputed samples",m["statuses"].get("disagreement",0))]
    values.extend((k,STATUSES[k],m["statuses"][k]) for k in ("uncertain","context_only") if m["statuses"].get(k))
    chips = "".join(f'<span><i class="dot d-{k}"></i>{e(label)}<b>{n:,}</b></span>' for k,label,n in values)
    html(f'<div class="s-panel"><div class="s-panel-title">{icon("pulse")}<h3>Review progress</h3>'
         f'<b class="s-pct">{f"{pct:.1f}%" if pct is not None else "N/A"} complete</b></div>'
         f'<p>{complete:,} of {total:,} completed · {underway:,} awaiting independent review</p>'
         f'<div class="s-track"><i style="width:{pct or 0:.2f}%"></i></div><div class="s-status">{chips}</div></div>')


def distribution(title, subtitle, counts, names, colors, symbol):
    total = sum(counts.values())
    rows = []
    for i,(key,n) in enumerate(sorted(counts.items(),key=lambda x:(-x[1],x[0]))):
        rows.append(f'<div class="s-barrow"><div><span>{e(names.get(key,key))}</span><b>{n:,}</b></div>'
                    f'<div class="s-track"><i style="width:{100*n/total:.2f}%;background:{colors[i%len(colors)]}"></i></div></div>')
    return (f'<div class="s-panel"><div class="s-panel-title">{icon(symbol)}<h3>{e(title)}</h3></div>'
            f'<p>{e(subtitle)}</p>'+("".join(rows) or '<p>N/A · No samples</p>')+'</div>')


def dashboard(m):
    a = m["agreement"]
    agreement = f'{a["matched"]/a["paired"]:.0%}' if a["paired"] else "N/A"
    heading("Review dashboard","Dataset-wide activity across all splits.","grid")
    kpis([("Total candidates",f'{m["total"]:,}',f'{len(m["sources"])} dataset sources',"layers","blue"),
          ("Priority review queue",f'{m["priority"]:,}',"Open priority candidates","flag","amber"),
          ("Approved samples",f'{m["statuses"].get("approved",0):,}',"Two matching decisions","verified","teal"),
          ("Reviewer agreement",agreement,f'{a["paired"]:,} paired first decisions',"people","violet")])
    progress_panel(m)
    colors = ("#3689c7","#1fa69a","#9585d3","#d79c40","#708096")
    html('<div class="s-two">'+distribution("Class distribution","Proposed labels · all candidates",m["classes"],
                                            dict(LABELS,unspecified="Unspecified"),colors,"tag")+
         distribution("Source distribution",f'{len(m["families"]):,} scenario families across all sources',
                      m["sources"],SOURCES,colors,"layers")+'</div>')


def transcript(text):
    # Preserve all characters, including original speaker prefixes, whitespace and blank lines.
    rows = []
    for i,line in enumerate(text.splitlines(keepends=True) or [text]):
        rows.append(f'<div class="s-turn side-{i%2}"><small>Turn {i+1:02d}</small>'
                    f'<div dir="rtl" lang="ar" class="s-ar">{e(line)}</div></div>')
    html('<div class="s-transcript">'+''.join(rows)+'</div>')


def metadata(pairs):
    html('<dl class="s-meta">'+''.join(f'<div><dt>{e(k)}</dt><dd>{e(v)}</dd></div>' for k,v in pairs)+'</dl>')
