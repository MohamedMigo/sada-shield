"""Build a private, representative-first human review packet and audit. Run from the repo root."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import statistics
from tempfile import TemporaryDirectory

import ai_review as ai
from ai_review_reports import csv_file, human_state
import review_store
from reviewer_diagnostic import controls, WORKBOOK
from training.data import digest, dump, grant, lines, review_sheet, text_hash, write_lines
from training.quality import lexical_checks, RESERVED
from training.release import HISTORY_ROWS, HISTORY_SHA256
from sada.modules.fraud_nlp.preprocessing import normalize_arabic

BASE=ai.DEFAULT.parent
DRAFTS=BASE/"pilot-intake-v1/drafts.jsonl"
OUT=BASE/"training-pilot-v2"
DRAFT_HASH="6719dd08651e8a02c9db60449207c62e3436e1aefff0cd298fa1436c25f80ce6"
SEED=20261211


def protected_history(packet,rows):
    uri=(packet/"local-review.sqlite3").resolve().as_uri()+"?mode=ro"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        db.row_factory=sqlite3.Row
        db.execute("BEGIN")
        for item in db.execute("SELECT original,text,author FROM items ORDER BY id"):
            orig=json.loads(item["original"])
            yield orig
            if orig["text"]!=item["text"]:
                yield dict(orig,text=item["text"],author_group=item["author"])
        for edit in db.execute("SELECT e.id,original,e.content,e.identity FROM events e JOIN items i ON i.id=e.id WHERE decision='edit' ORDER BY seq"):
            yield dict(json.loads(edit["original"]),text=edit["content"],author_group=edit["identity"])
    yield from rows


def stable(rows,tag):
    return sorted(rows,key=lambda r:ai.hashed(str(SEED)+tag+r["id"]))


def review_evidence(row):
    return row["passes"].get("A") or row["composition"]


def negatives(reps,states):
    selected=[]
    families=set()
    for category in ("banking_legitimate","ordinary"):
        pool=[r for r in reps if r["source"]=="sada-sim-v2" and r["primary_suggestion"]=="not_scam"
              and r["category"]==category and states[r["id"]]==("pending",None,False,1)
              and not {"unsafe","privacy","ambiguous","incoherent","unrealistic","unnatural_egyptian"} &
                      set(review_evidence(r)["flags"])]
        choices=[]
        for r in stable(pool,category):
            if r["family"] not in families:
                families.add(r["family"])
                choices.append(r)
            if len(choices)==3:
                break
        if len(choices)!=3:
            raise ValueError("Missing distinct usable representatives for "+category)
        selected.extend(choices)
    return selected


def representative_stats(rows):
    flags=Counter(f for r in rows for f in review_evidence(r)["flags"])
    lengths={}
    for src in sorted({r["source"] for r in rows}):
        part=[r for r in rows if r["source"]==src]
        words=[len(r["text"].split()) for r in part]
        lengths[src]=dict(n=len(part),min_words=min(words),median_words=statistics.median(words),max_words=max(words),
                          classes=dict(Counter(r["primary_suggestion"] for r in part)),
                          turns=dict(Counter(len(r["text"].splitlines()) for r in part)))
    return dict(n=len(rows),classes=dict(Counter(r["primary_suggestion"] for r in rows)),sources=lengths,
                dialects=dict(Counter(r["dialect"] for r in rows)),flags=dict(flags),
                normalized_unique=len({normalize_arabic(r["text"]) for r in rows}),
                families=len({(r["source"],r["family"]) for r in rows}),
                with_similarity_warnings=sum(bool(r["representative_neighbors"]) for r in rows))


def targeted(all_rows,reps,new,states,training_ids):
    tags=defaultdict(list)
    by_id={r["id"]:r for r in all_rows+new}
    for row in all_rows:
        if row["ai_status"]=="disagreement":
            tags[row["id"]].append("ai_disagreement")
    for r in new:
        tags[r["id"]].append("new_unreviewed_draft")
    for uid in training_ids:
        tags[uid].append("pilot_training_candidate")
    groups=[
        ("withheld_direct_attempt",[r for r in all_rows if r["primary_suggestion"]=="scam"],12),
        ("ambiguous",[r for r in reps if r["primary_suggestion"]=="uncertain"],12),
        ("financial_hard_negative",[r for r in reps if r["primary_suggestion"]=="not_scam" and
                                     "financial_hard_negative" in review_evidence(r)["flags"]],12),
        ("warning_or_report",[r for r in reps if r["primary_suggestion"]=="discussion"],8)]
    for src in sorted({r["source"] for r in reps}):
        groups.append(("random/"+src,[r for r in reps if r["source"]==src],5))
    for key,pool,n in groups:
        for r in stable(pool,key)[:n]:
            tags[r["id"]].append(key)
    rep_ids={r["id"] for r in reps}
    return [dict(id=uid,text=by_id[uid]["text"],text_sha256=text_hash(by_id[uid]),source=by_id[uid]["source"],
                 in_refined=uid in rep_ids,selection=tags[uid],human_state=states.get(uid,("pending",))[0],
                 review_packet="pilot" if uid in training_ids else "audit-only",
                 ai_suggestion=by_id[uid].get("primary_suggestion"),
                 origin=by_id[uid]["origin"],original_proposal=by_id[uid].get("proposed_label",by_id[uid].get("original_proposal")))
            for uid in sorted(tags,key=lambda s:ai.hashed("blind-audit/"+s))]


def build(packet,intake,out,workbook):
    if out.exists():
        raise ValueError("Choose a fresh output folder; the previous packet may contain human decisions.")
    originals=ai.source_rows(packet)
    root=ai.directory(packet)
    lock=(root/"LATEST").read_text().strip()
    snap=root/"snapshots"/lock
    files=json.loads((snap/"manifest.json").read_bytes())["files"]
    if ai.hashed(json.dumps(files,sort_keys=True))!=lock or any(digest(snap/n)!=v for n,v in files.items()):
        raise ValueError("AI snapshot mismatch.")
    summary=json.loads((snap/"summary.json").read_bytes())
    if summary["source_sha256"]!=digest(packet/"candidates.jsonl") or digest(packet/"reserved.jsonl")!=RESERVED:
        raise ValueError("Input packet differs from its snapshot or original exclusion register.")
    if digest(intake)!=DRAFT_HASH:
        raise ValueError("Unexpected version of authored supplemental drafts.")
    all_rows=lines(snap/"ai-results.jsonl")
    reps=lines(snap/"refined-candidates.jsonl")
    new=lines(intake)
    if len({r["id"] for r in new})!=len(new) or any(r["split"]!="train" or r["origin"]!="ai_authored_simulation" for r in new):
        raise ValueError("Expected train-only, unique, AI-authored drafts.")
    states,_=human_state(packet,originals)
    selection=negatives(reps,states)
    by_id={r["id"]:r for r in originals}
    samples=new+[by_id[r["id"]] for r in selection]
    diagnostic=controls(workbook)
    local_ids={r["id"] for r in diagnostic if r["basis"]=="published_anti_fraud_guidance"}
    test_controls=[dict(id=r["id"],family="reviewer-diagnostic/"+r["id"],text=r["text"]) for r in diagnostic]
    frozen=lines(packet/"reserved.jsonl")+lines(packet/"additional_frozen.jsonl")
    history=list(protected_history(packet,test_controls))
    lexical_checks(new,[v for v in history+frozen+lines(packet/"history.jsonl") if v.get("text")])
    training_ids={r["id"] for r in samples}
    audit=targeted(all_rows,reps,new,states,training_ids)
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        dest=Path(tmp)/"packet"
        dest.mkdir()
        for name in ("reserved.jsonl","additional_frozen.jsonl","grants.json","aslc_families.csv","massive-reference.jsonl","history.jsonl"):
            shutil.copyfile(packet/name,dest/name)
        with (dest/"history.jsonl").open("rb") as f:
            from hashlib import sha256
            if sha256(b"".join(f.readline() for _ in range(HISTORY_ROWS))).hexdigest()!=HISTORY_SHA256:
                raise ValueError("Historical exposure prefix changed.")
        local_refs=[r for r in test_controls if r["id"] in local_ids]
        write_lines(dest/"local-only-references.jsonl",local_refs)
        with (dest/"history.jsonl").open("a",encoding="utf8",newline="\n") as f:
            for r in history+new:
                if r["id"] in local_ids:
                    continue
                f.write(json.dumps({k:r[k] for k in ("id","family","text","author_group","origin_ref","parent_id","editors") if r.get(k)},ensure_ascii=False)+"\n")
        provenance=json.loads((packet/"provenance.json").read_bytes())
        provenance["sada-defensive-v1"]=dict(credit="SADA Shield, Codex-authored fictional training proposals",
                    revision=DRAFT_HASH,origin="ai_authored_simulation",grants="awaiting project rights decision")
        dump(dest/"provenance.json",provenance)
        write_lines(dest/"candidates.jsonl",samples)
        write_lines(dest/"independent.jsonl",[])
        review_sheet(dest,dest/"reviews.csv")
        review_store.initialize(dest)
        csv_file(dest/"targeted-audit-blind.csv",audit,("id","text","text_sha256"))
        write_lines(dest/"targeted-audit-coordinator.jsonl",({k:v for k,v in r.items() if k!="text"} for r in audit))
        # Case register for independent human work on the audit. Kept outside the training packet.
        audit_packet=dest/"audit-only"
        audit_packet.mkdir()
        write_lines(audit_packet/"candidates.jsonl",[by_id[r["id"]] for r in audit if r["id"] not in training_ids])
        write_lines(audit_packet/"independent.jsonl",[])
        review_sheet(audit_packet,audit_packet/"reviews.csv")
        review_store.initialize(audit_packet)
        result=dict(snapshot=lock,supplement_sha256=DRAFT_HASH,representatives=representative_stats(reps),
                    original_human_states=dict(Counter(s[0] for s in states.values())),
                    pilot_proposed=dict(Counter(r["proposed_label"] for r in samples)),
                    supplemental_proposed=dict(Counter(r["proposed_label"] for r in new)),
                    audit_size=len(audit),audit_strata=dict(Counter(t for r in audit for t in r["selection"])),
                    withheld_direct=sum(r["primary_suggestion"]=="scam" for r in all_rows),
                    audit_only_extra_ledger=True,reviewer_controls_sha256=ai.hashed(json.dumps(test_controls,sort_keys=True)),
                    selection_seed=SEED)
        dump(dest/"admission-audit.json",result)
        dest.rename(out)
    return result


def status(packet):
    rights=json.loads((packet/"grants.json").read_bytes())
    with closing(sqlite3.connect((packet/"local-review.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)) as db:
        db.row_factory=sqlite3.Row
        rows,_,proofs=review_store.snapshot(db)
    votes={r["id"]:r for r in proofs}
    approved=Counter()
    rights_cleared=Counter()
    missing=set()
    for row in rows:
        perm="training_ok" if row["split"]=="train" else "evaluation_ok"
        try:
            grant(rights,row["source"],perm)
            cleared=True
        except ValueError:
            missing.add((row["source"],perm))
            cleared=False
        proof=votes.get(row["id"])
        if proof:
            key=(row["split"],proof["votes"][0]["label"])
            approved[key]+=1
            if cleared:
                rights_cleared[key]+=1
    counts=lambda c:{s:{k:c[(s,k)] for k in ("scam","not_scam")} for s in ("train","validation","test")}
    return dict(human_approved=counts(approved),approved_with_source_grants=counts(rights_cleared),
                missing_grants=sorted(missing),further_checks="review_tools.py freeze, followed by Kaggle prepare_text")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path,default=ai.DEFAULT)
    parser.add_argument("--drafts",type=Path,default=DRAFTS)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--workbook",type=Path,default=WORKBOOK)
    parser.add_argument("--status",action="store_true",help="Read live votes and scoped rights without modifying the packet")
    opts=parser.parse_args()
    result=status(opts.out) if opts.status else build(opts.parent,opts.drafts,opts.out,opts.workbook)
    print(json.dumps(result,indent=2))
