"""Local SADA Shield dataset review console. Launch from the repository root."""
import json
import os
from pathlib import Path

import streamlit as st
from sklearn.feature_extraction.text import HashingVectorizer

import review_metrics as metrics
import ai_review_console
import review_store as store
import review_ui as ui
from sada.modules.fraud_nlp.preprocessing import normalize_arabic


PAGES = {"Review Dashboard": "dashboard", "Conversation Review": "forum",
         "Quality Analytics": "bar_chart", "Disagreements": "difference", "Export Center": "file_download",
         "AI Review Results":"fact_check"}
ROLES = {"annotator":"Annotator", "reviewer":"Independent Reviewer"}
QUEUES = {"new":"New reviews · priority", "all":"New reviews · all candidates",
          "reconcile":"Reconciliation", "finished":"Completed decisions","audit":"Human audit"}


@st.cache_data(max_entries=4, show_spinner=False)
def dataset_summary(location, revision):
    packet = Path(location)
    with store.database(packet) as db:
        db.execute("BEGIN")
        return metrics.summarize(db,packet)


@st.cache_resource(max_entries=2, show_spinner=False)
def corpus_index(location, revision):
    with store.database(Path(location)) as db:
        docs = db.execute("SELECT id,text FROM items ORDER BY id").fetchall()
    vectors = HashingVectorizer(analyzer="char",ngram_range=(4,4),n_features=2**18,
                                binary=True,alternate_sign=False)
    return {r["id"]:i for i,r in enumerate(docs)}, vectors.transform(normalize_arabic(r["text"]) for r in docs)


def select_filter(title, keys, names=None, **kwargs):
    options = [None, *keys]
    return st.selectbox(title, options, format_func=lambda k:"All" if k is None else (names or {}).get(k,k),
                        **kwargs)


def navigate(page):
    st.session_state.page = page


def sidebar(summary):
    with st.sidebar:
        ui.brand()
        ui.eyebrow("Workspace")
        for name, symbol in PAGES.items():
            st.button(name,icon=f":material/{symbol}:",key="nav_"+symbol,width="stretch",
                      type="primary" if st.session_state.page==name else "secondary",on_click=navigate,args=(name,))
        ui.eyebrow("Reviewer settings")
        person = st.text_input("Reviewer ID",placeholder="Enter your reviewer ID",max_chars=80,key="reviewer_id")
        role = st.selectbox("Annotation Role",store.ROLES,format_func=ROLES.get,key="review_role")
        ui.eyebrow("Dataset filters")
        with st.expander("Filter review queue",expanded=False):
            st.caption("Filters apply to the conversation and disagreement queues.")
            split = st.selectbox("Dataset Split",("train","validation","test"),format_func=str.capitalize)
            sources = sorted(summary["sources"])
            preferred = 1+sources.index("sada-sim-v2") if split=="train" and "sada-sim-v2" in sources else 0
            source = select_filter("Data Source",sources,metrics.SOURCES,index=preferred,key="source_"+split)
            family = select_filter("Scenario Family",sorted(summary["families"]))
            classification = select_filter("Classification",store.LABELS,store.LABELS,disabled=role=="reviewer",
                                           help="Proposed labels are hidden during independent review.")
            status = select_filter("Review Status",metrics.STATUSES,metrics.STATUSES)
            queue = st.selectbox("Review Queue",list(QUEUES),format_func=QUEUES.get)
        ui.eyebrow("Review options")
        with st.expander("Queue preferences"):
            duplicates = st.checkbox("Show likely duplicates",help="Show only conversations flagged by the packet audit.")
            revisit = st.checkbox("Include skipped samples")
            flagged = st.checkbox("Prioritize flagged conversations")
    return store.identity_key(person), role, dict(split=split,source=source,family=family,
            classification=classification if role=="annotator" else None,status=status,queue="new" if queue=="all" else queue,
            include_variants=queue!="new",revisit=revisit,duplicates=duplicates,flagged=flagged)


def readiness(summary):
    ui.heading("Training readiness","A review export contains curated rows. Training requires a separately verified release.","verified")
    for reason in metrics.blockers(summary):
        st.caption("• "+reason)
    st.info("Training eligibility has not been verified in this console.")


def analytics(m):
    ui.heading("Quality analytics","Live ledger statistics and the fingerprinted audit of the original generated candidates.","chart")
    audit = m["generated_input_audit"] or {}
    lsa = audit.get("lsa",{})
    candidates = m["classes"]
    train_count = sum(m["approved_by_split"]["train"].values())
    ui.kpis([("Exact duplicates",f'{m["exact_duplicate_extras"]:,}',"Extra normalized copies · current text","layers","blue"),
             ("Semantic flags",format(lsa["pairs"],",") if "pairs" in lsa else "N/A","Candidate pairs · original audit","flag","amber"),
             ("Scenario families",f'{len(m["families"]):,}',"Across all candidates","chat","teal"),
             ("Event/outcome pairs",format(audit["designed_pairs"],",") if "designed_pairs" in audit else "N/A",
              "Designed pairs · original audit","tag","violet")])
    st.caption("Semantic flags indicate possible overlap. The generated-input audit predates transcript edits.")
    colors = ("#3689c7","#1fa69a","#9585d3","#d79c40")
    ui.html('<div class="s-two">'+ui.distribution("Candidate class balance","Proposed labels · all splits",candidates,
            dict(store.LABELS,unspecified="Unspecified"),colors,"tag")+ui.distribution("Approved training labels",
            f"{train_count:,} independently approved training samples",m["approved_by_split"]["train"],store.LABELS,colors,"verified")+'</div>')
    ui.progress_panel(m)
    with st.expander("Scenario-family coverage"):
        st.dataframe([{"Scenario family":k,"Candidates":v} for k,v in sorted(m["families"].items(),key=lambda x:-x[1])],
                     hide_index=True,width="stretch")
    readiness(m)


def exports(packet, summary, who, role, split):
    ui.heading("Export center","Download a snapshot from the current review ledger.","export")
    if who:
        split = st.selectbox("Export split",("train","validation","test"),index=("train","validation","test").index(split),
                             format_func=str.capitalize)
        with store.database(packet) as db:
            db.execute("BEGIN")
            count,csv_data,jsonl = metrics.approved_files(db,split)
            decisions = metrics.personal_history(db,who,role)
        with st.container(key="panel_exports"):
            ui.heading("Approved conversations",f"{count:,} eligible rows in the {split} split. Both reviewers must agree on a binary label.")
            left,right = st.columns(2)
            left.download_button("Approved CSV",csv_data,f"{split}-approved.csv","text/csv",icon=":material/download:")
            right.download_button("Approved JSONL",jsonl,f"{split}-approved.jsonl","application/x-ndjson",icon=":material/download:")
        with st.container(key="panel_decisions"):
            ui.heading("Review decisions","Your own actions, quality checks and notes for the selected role, across all splits.")
            fields = ("id","rev","created","role","decision","label","concept","quality","notes")
            st.download_button("Review decisions CSV",metrics.csv_bytes(decisions,fields),"my-review-decisions.csv","text/csv")
    else:
        st.info("Enter your reviewer ID to access conversation and decision exports.")
    st.download_button("Dataset quality report",json.dumps(dict(summary,readiness_blockers=metrics.blockers(summary)),
                       ensure_ascii=False,indent=2).encode(),"dataset-quality.json","application/json")
    readiness(summary)


def save_edit_draft(packet, uid, rev, role, who, widget):
    with store.database(packet) as db:
        store.save_draft(db,uid,rev,role,who,st.session_state[widget])


def workspace(packet, who, role, filters, signature, disputes):
    audit_mode = filters["queue"]=="audit" and not disputes
    audit_ids = None
    if audit_mode:
        info = ai_review_console.load(packet,json.loads(signature[0])["candidates.jsonl"])
        if info is None:
            st.info("Generate the human audit packet first.")
            return
        audit_ids = {r["id"] for r in info[2]}
        filters.update(queue="new",include_variants=True,classification=None)
    if disputes:
        filters.update(queue="reconcile",status="disagreement",include_variants=True)
    title = "Disagreements" if disputes else "Conversation review"
    ui.heading(title,"Resolve conflicting decisions on the current revision." if disputes else
               "Review the original conversation and record your independent judgment.","dispute" if disputes else "chat")
    if not who:
        st.info("Enter your reviewer ID in the sidebar to open a conversation.")
        return
    cursor = (str(packet),who,role,tuple(filters.items()),audit_mode)
    with store.database(packet) as db:
        ids = store.queue_ids(db,role,who,**filters)
        if audit_ids is not None:
            ids = [uid for uid in ids if uid in audit_ids]
        if not ids:
            st.info("No matching conversations found.")
            st.caption("Check the selected split, role and queue in the sidebar.")
            return
        last,selected,idx = st.session_state.get("cursor",(None,None,0))
        idx = ids.index(selected) if last==cursor and selected in ids else min(idx,len(ids)-1) if last==cursor else 0
        uid = ids[idx]
        st.session_state.cursor = (cursor,uid,idx)
        item = db.execute("SELECT * FROM items WHERE id=?",(uid,)).fetchone()
        rev = item["rev"]
        draft = store.read_draft(db,uid,rev,role,who)
        history = metrics.personal_history(db,who,role,uid)
        votes = store.votes_for(db,uid,rev) if filters["queue"]=="reconcile" else []
    original = json.loads(item["original"])
    key = f"{who}/{role}/{uid}/{rev}"
    left,prev,nxt = st.columns([2,1,1],vertical_alignment="center")
    left.caption(f"Sample {idx+1:,} of {len(ids):,}  ·  Revision {rev}")
    if prev.button("Previous Sample",key="previous",disabled=idx==0,width="stretch"):
        st.session_state.cursor = (cursor,ids[idx-1],idx-1)
        st.rerun()
    if nxt.button("Next Sample",key="next",disabled=idx==len(ids)-1,width="stretch"):
        st.session_state.cursor = (cursor,ids[idx+1],idx+1)
        st.rerun()

    editable = original["source"] in ("sada-sim-v1","sada-sim-v2") and item["split"]=="train"
    content,controls = st.columns([1.26,1],gap="medium")
    with content,st.container(key="panel_transcript"):
        ui.heading("Conversation transcript",symbol="chat")
        suggested = store.LABELS.get(original.get("proposed_label"),"Unspecified") if role=="annotator" and not audit_mode else "Withheld during blind review"
        ui.metadata([("Conversation ID",uid),("Source",metrics.SOURCES.get(original["source"],original["source"])),
                     ("Scenario family",original["family"]),("Dialect",original.get("dialect") or "Unspecified"),
                     ("Proposed classification",suggested),("Split",item["split"].capitalize())])
        ui.transcript(item["text"])
        with st.expander("Edit Transcript"):
            if editable:
                widget = "edit_ar/"+key
                edited = st.text_area("Arabic transcript",value=item["text"] if draft is None else draft,
                                      max_chars=8000,key=widget,on_change=save_edit_draft,args=(packet,uid,rev,role,who,widget))
                st.caption("Draft saved privately." if draft is not None else "Edits are saved as a private draft when you leave the field.")
                edit = st.button("Save transcript revision",disabled=edited==item["text"],key=key+"/edit")
            else:
                st.caption("Publisher and independent originals are immutable. Refer corrections to the author.")
                edit,edited = False,item["text"]
    with controls,st.container(key="panel_review"):
        ui.heading("Review decision",symbol="verified")
        label = st.radio("Classification",list(store.LABELS),format_func=store.LABELS.get,index=None,key=key+"/label")
        group = st.text_input("Semantic group",original["family"],key=key+"/group",
                              help="Use the same group identifier for conversations with the same scenario meaning.")
        with st.expander("Quality assessment"):
            checks = [name for n,name in enumerate(store.CHECKS) if st.checkbox(name,key=f"{key}/q{n}")]
        notes = st.text_area("Reviewer notes",max_chars=4000,placeholder="Add context for your decision…",
                             key=key+"/notes",height=78)
        audited = bool(json.loads(item["warnings"]))
        index,matrix = corpus_index(str(packet),signature)
        collision = int(((matrix[index[uid]] @ matrix.T).data >= .86).sum())>1
        if audited or collision:
            st.warning("Possible duplicate. Check whether the event and outcome differ before assigning a semantic group.")
        if original["source"] in ("sada-sim-v1","sada-sim-v2"):
            st.caption("This synthetic scenario has related variants. Check dialogue naturalness and the event/outcome.")
        if len(item["text"].splitlines())<2 or not 20<=len(item["text"])<=8000:
            st.caption("Check length and speaker turns. Some sources contain a single utterance.")
        with st.expander("Review history"):
            if votes:
                for vote in votes:
                    ui.metadata([(ROLES[vote["role"]],vote["decision"].capitalize()),("Classification",store.LABELS.get(vote["label"],"Unspecified")),
                                 ("Semantic group",vote["group"])])
            if history:
                st.dataframe(history,hide_index=True)
            else:
                st.caption("You have no saved actions on this sample in this role.")
        st.caption("Choose a classification to approve or reject. Your decision is saved when you submit it.")
        yes,no = st.columns(2)
        approve = yes.button("Approve",key=key+"/approve",type="primary",disabled=not label,width="stretch")
        reject = no.button("Reject",key="act_reject/"+key,disabled=not label,width="stretch")
        skip = st.button("Skip Sample",key=key+"/skip",width="stretch")
    action = next((a for a,clicked in (("edit",edit),("approve",approve),("reject",reject),("skip",skip)) if clicked),None)
    if action:
        try:
            if action=="approve" and editable and edited.strip()!=item["text"]:
                raise ValueError("Save the transcript revision before approving edited text.")
            with store.database(packet) as db:
                store.record(db,uid,rev,role,who,action,label=label or "",group=group,text=edited,quality=checks,notes=notes)
                status = db.execute("SELECT status FROM items WHERE id=?",(uid,)).fetchone()[0]
        except ValueError as exc:
            st.error(str(exc))
        else:
            message = {"edit":"Transcript updated. Previous approvals have been invalidated.","skip":"Sample skipped."}.get(action,"Annotation saved successfully.")
            if action in ("approve","reject"):
                message += {"awaiting_qa":" Awaiting independent review.","disagreement":" Review disagreement detected."}.get(status,"")
            st.session_state.flash = (status=="disagreement",message)
            if action=="skip" and filters["revisit"] and idx+1<len(ids):
                st.session_state.cursor = (cursor,ids[idx+1],idx+1)
            st.rerun()


def main():
    st.set_page_config(page_title="Dataset Review Console · SADA Shield",page_icon="🛡️",layout="wide")
    ui.styles()
    packet = Path(os.environ.get("SADA_REVIEW_PACKET","kaggle/dist/phase-3b/quality-v2")).resolve()
    if not (packet/"local-review.sqlite3").is_file():
        with st.sidebar:
            ui.brand()
        ui.header("Review Dashboard",packet.name,"","Guest",False)
        ui.welcome()
        st.warning("The review packet has not been initialized. Run review_tools.py init for this packet.")
        return
    with store.database(packet) as db:
        rows,revisions = db.execute("SELECT count(*),coalesce(sum(rev),0) FROM items").fetchone()
        event = db.execute("SELECT coalesce(max(seq),0) FROM events").fetchone()[0]
        manifest = db.execute("SELECT signature FROM metadata").fetchone()[0]
    signature = (manifest,rows,revisions)
    audit_file = packet/"diversity-audit.json"
    m = dataset_summary(str(packet),(signature,event,audit_file.stat().st_mtime_ns if audit_file.exists() else 0))
    st.session_state.setdefault("page","Review Dashboard")
    who,role,filters = sidebar(m)
    page = st.session_state.page
    ui.header(page,packet.name,st.session_state.reviewer_id.strip(),ROLES[role],True)
    if "flash" in st.session_state:
        warning,message = st.session_state.pop("flash")
        (st.warning if warning else st.success)(message)
    if not who:
        ui.welcome()
    coordinator = os.environ.get("SADA_AI_COORDINATOR")=="1"
    if page=="AI Review Results":
        ai_review_console.show(packet,json.loads(manifest)["candidates.jsonl"],coordinator)
    elif coordinator and page in ("Conversation Review","Disagreements"):
        st.info("The coordinator session is read-only. Use a separate blind reviewer for human decisions.")
    elif page=="Review Dashboard":
        ui.dashboard(m)
    elif page=="Quality Analytics":
        analytics(m)
    elif page=="Export Center":
        exports(packet,m,who,role,filters["split"])
    else:
        workspace(packet,who,role,filters,signature,page=="Disagreements")


if __name__ == "__main__":
    main()
