"""Read-only coordinator views and blind audit membership for the existing review console."""
import json
import re
from pathlib import Path

import streamlit as st
from ai_review import directory, hashed
from review_store import LABELS
import review_ui as ui
from training.data import digest, lines


def snapshot(packet):
    root = directory(packet)
    pointer = root/"LATEST"
    if not pointer.exists():
        return None
    key = pointer.read_text(encoding="ascii").strip()
    if not re.fullmatch("[0-9a-f]{64}",key):
        raise ValueError("Invalid snapshot pointer.")
    return root/"snapshots"/key


@st.cache_data(max_entries=2,show_spinner=False)
def _load(path,signature):
    folder = Path(path)
    manifest = json.loads((folder/"manifest.json").read_bytes())
    files = manifest["files"]
    if (folder.name!=manifest["sha256"] or hashed(json.dumps(files,sort_keys=True))!=folder.name
            or any(Path(n).name!=n or digest(folder/n)!=h for n,h in files.items())):
        raise ValueError("AI snapshot integrity check failed.")
    summary = json.loads((folder/"summary.json").read_bytes())
    if summary["source_sha256"]!=signature:
        raise ValueError("AI snapshot belongs to a different packet.")
    return summary,lines(folder/"ai-results.jsonl"),lines(folder/"audit-strata.jsonl")


def load(packet,signature):
    folder = snapshot(packet)
    return _load(str(folder),signature) if folder else None


def show(packet,signature,coordinator):
    ui.heading("AI review results","Contextual AI suggestions and human decisions are recorded separately.","chart")
    info = load(packet,signature)
    if not info:
        st.info("Generate a private snapshot with ai_review.py report to view results.")
        return
    m,rows,audit = info
    n = m["coverage"]
    ui.kpis([("Candidates",f'{m["candidates"]:,}',"Full input inventory","layers","blue"),
             ("Individual first pass",str(m["passes"].get("A",0)),"Accepted model responses","tag","teal"),
             ("Two-pass agreement",str(n.get("agreed",0)),"AI decisions only","verified","violet"),
             ("AI disagreements",str(n.get("disagreement",0)),"Needs human review","flag","amber")])
    st.caption(f'{m["composed_rows"]:,} original drafts have suggestions from verified complete template compositions. Individual model coverage is counted separately.')
    pages = ["Suggested Classifications","Quality Scores","AI Disagreements","Human Audit Queue","Dataset Refinement","Training Readiness"]
    section = st.selectbox("AI review section",pages)
    if section=="Human Audit Queue":
        st.write(f'{len(audit)} conversations in the pinned audit. {m["audit_compared"]} have comparable final human decisions in this snapshot.')
        st.info("Choose Human audit in the Conversation Review queue to review blindly. Use All data sources.")
        if m["expand_audit"]:
            st.warning("Expand the audit and inspect systematic errors before using the weak export.")
        return
    if section=="Training Readiness":
        st.write(f'{m["weak_rows"]} experimental rows. Binary class counts are shown below.')
        st.json(m["weak_classes"])
        st.caption("The official release requires human-approved training data and independently frozen evaluation. AI confidence is ordinal. No comparative quality measurement is available here.")
        return
    if section=="Dataset Refinement":
        st.write(f'{m["designed_or_singleton_groups"]:,} representative groups · {m["revisions"]} proposed rewrites · {m["correction_candidates"]:,} candidates with suggested label changes.')
        st.caption("Rewrites retain their original text, authoring source and hashes. They need fresh human review.")
    if section=="Quality Scores":
        from collections import Counter
        st.json(dict(sorted(Counter(v["quality"] for r in rows for v in r["passes"].values()).items())))
        st.caption("Counts of individual AI assessments on a 1–5 ordinal quality scale. Confidence is a separate uncalibrated judgment.")
    if section=="Suggested Classifications":
        if "primary_classes" in m:
            st.json({LABELS[k]:v for k,v in m["primary_classes"].items()})
            st.caption("First-pass suggestions include verified template compositions where an individual review is pending. Cross-review disagreements remain open.")
        else:
            st.json({LABELS[k]:v for k,v in m["suggested_classes"].items()})
    if section=="AI Disagreements" and m.get("second_classes"):
        st.write("Blind second-pass label counts")
        st.json({LABELS[k]:v for k,v in m["second_classes"].items()})
        if len(m["second_classes"])==1 and m["passes"].get("B",0)>=10:
            st.warning("The second pass returned one class throughout this sample. Audit examples from the other suggested classes before extending this run.")
    if not coordinator:
        st.info("Candidate-level AI evidence is available in a separate coordinator session. Blind review uses the human queue.")
        return
    if section=="AI Disagreements":
        rows = [r for r in rows if r["ai_status"]=="disagreement"]
    elif section=="Dataset Refinement":
        rows = [r for r in rows if any(v.get("revision") for v in r["passes"].values())]
    else:
        rows = [r for r in rows if r["passes"] or r["composition"]]
    if not rows:
        st.info("No matching candidates in this snapshot.")
        return
    lookup = {r["id"]:r for r in rows}
    row = lookup[st.selectbox("Candidate ID",lookup.keys())]
    ui.metadata([("Original proposed label",LABELS.get(row["original_proposal"],"Unspecified")),
                 ("AI suggestion",LABELS.get(row.get("primary_suggestion",row["suggested_label"]),"Pending")),
                 ("Review basis",row.get("primary_basis","See evidence")),("Cross-review status",row["ai_status"]),
                 ("Human decision at snapshot",row["human_status"]),("Human-confirmed class",LABELS.get(row["human_confirmed_label"],"Unconfirmed"))])
    ui.transcript(row["text"])
    st.json(row["passes"])
    if row["composition"]:
        with st.expander("Template composition evidence"):
            st.json(row["composition"])
