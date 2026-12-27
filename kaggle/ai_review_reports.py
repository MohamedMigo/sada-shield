"""Private, atomic snapshots of coverage, audit membership and weak training candidates."""
from collections import Counter, defaultdict, deque
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory, NamedTemporaryFile
import os

from ai_review import PROTOCOL, directory, hashed, token
from ai_review_composition import suggestions
from ai_review_similarity import screen
import review_store
from training.data import digest, dump, grant, lines, text_hash, write_lines
from sada.modules.fraud_nlp.preprocessing import normalize_arabic


def human_state(packet, rows):
    uri = (packet/"local-review.sqlite3").resolve().as_uri()+"?mode=ro"
    lookup = {r["id"]:r for r in rows}
    states = {}
    with closing(sqlite3.connect(uri,uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        for item in db.execute("SELECT id,text,rev,status FROM items WHERE split='train'"):
            uid = item["id"]
            if uid not in lookup:
                raise ValueError("Unrecognized ledger item.")
            status = item["status"]
            label = None
            if status in ("approved","context_only","rejected"):
                votes = review_store.votes_for(db,uid,item["rev"])
                if (review_store.review_status(votes)!=status or votes[0]["identity"]==votes[1]["identity"]
                        or any(v["sha256"]!=text_hash(item) for v in votes)):
                    raise ValueError("Stale human decision for "+uid)
                label = votes[0]["label"] if status!="rejected" else None
            states[uid] = (status,label,item["text"]!=lookup[uid]["text"],item["rev"])
        if set(states)!=set(lookup):
            raise ValueError("Incomplete ledger membership.")
        independent = [dict(json.loads(r["original"]),text=r["text"]) for r in db.execute(
            "SELECT original,text FROM items WHERE split IN ('validation','test')")]
    return states,independent


def strata(row):
    tags = ["source/"+row["source"],"family/"+row["family"]]
    results = list(row["passes"].values())
    if not results:
        tags.append("coverage/pending")
    for rec in results:
        tags += ["class/"+rec["label"],"confidence/"+rec["confidence"]]
        if rec["label"]!=row["original_proposal"]:
            tags.append("possible_correction")
        if "financial_hard_negative" in rec["flags"]:
            tags.append("financial_hard_negative")
    if row["ai_status"]=="disagreement":
        tags.append("ai_disagreement")
    if row["duplicate_warning"] or row["core_size"]>1:
        tags.append("possible_duplicate")
    if row["category"]=="banking_legitimate":
        tags.append("proposed_banking_negative")
    if row["composition"]:
        tags.append("composition/"+row["composition"]["label"])
    return list(dict.fromkeys(tags))


def audit_queue(records,target):
    # Seeded stratified sample. Oversample special conditions, then balance sources/classes/families.
    groups = defaultdict(deque)
    for row in sorted(records,key=lambda r:hashed("audit-150-v1/"+r["id"])):
        for tag in strata(row):
            groups[tag].append(row)
    seen = {}
    special = ["ai_disagreement","possible_correction","financial_hard_negative","class/discussion",
               "class/uncertain","confidence/low","possible_duplicate","proposed_banking_negative"]
    def take(tag):
        while groups[tag]:
            row = groups[tag].popleft()
            if row["id"] not in seen:
                seen[row["id"]] = row
                break
    for _ in range(3):
        for tag in special:
            if len(seen)<target:
                take(tag)
    keys = sorted(k for k in groups if k.startswith(("source/","class/","confidence/")))
    families = deque(sorted(k for k in groups if k.startswith("family/")))
    while len(seen)<min(target,len(records)):
        before = len(seen)
        for tag in keys+([families[0]] if families else []):
            if len(seen)<target:
                take(tag)
        families.rotate()
        if before==len(seen) and not any(groups[k] for k in keys):
            break
    return list(seen.values())


def csv_file(path, rows, fields):
    with path.open("w",encoding="utf-8-sig",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(review_store.spreadsheet_row(r) for r in rows)


def audit_finding(row):
    if row["original_edited"] or row["human_status"] not in ("approved","context_only","rejected"):
        return None
    label = row["primary_suggestion"]
    if not label:
        return None
    return dict(id=row["id"],source=row["source"],family=row["family"],ai_label=label,
                human_label=row["human_confirmed_label"],human_status=row["human_status"],
                different=row["human_status"]=="rejected" or label!=row["human_confirmed_label"])


def make_records(packet,rows,db):
    evidence = defaultdict(dict)
    for rec in db.execute("SELECT * FROM reviews ORDER BY token,pass"):
        evidence[rec["token"]][rec["pass"]] = dict(json.loads(rec["result"]),model=rec["model"],timestamp=rec["created"])
    states,independent = human_state(packet,rows)
    composed = suggestions(packet,rows)
    warnings = json.loads((packet/"quality-warnings.json").read_bytes())
    near,similarity = screen(packet,rows)
    frozen = lines(packet/"reserved.jsonl")+lines(packet/"independent.jsonl")+lines(packet/"additional_frozen.jsonl")+independent
    frozen_text = {normalize_arabic(r["text"]) for r in frozen if r.get("text")}
    frozen_ids = {r["id"] for r in frozen}
    frozen_groups = {r.get("family") for r in frozen}
    exact = Counter(normalize_arabic(r["text"]) for r in rows)
    core = Counter((r["source"],r.get("core_id",r["id"])) for r in rows)
    grants = json.loads((packet/"grants.json").read_bytes())
    missing_grants = set()
    for source in {r["source"] for r in rows}:
        try:
            grant(grants,source,"training_ok")
        except ValueError:
            missing_grants.add(source)
    records = []
    for row in rows:
        uid,src = row["id"],row["source"]
        votes = evidence.get(token(row),{})
        labels = {v["label"] for v in votes.values()}
        agreed = len(votes)==2 and len(labels)==1
        status = ("agreed" if agreed else "disagreement") if len(votes)==2 else ("single_pass" if votes else "pending")
        label = next(iter(labels)) if len(labels)==1 else None
        composition = composed.get(uid)
        if "A" in votes:
            primary, basis = votes["A"]["label"], "first_pass"
        elif composition:
            primary, basis = composition["label"], "verified_template_composition"
        else:
            primary, basis = None, "pending"
        human,hlabel,edited,rev = states[uid]
        key = row.get("core_id",uid)
        norm = normalize_arabic(row["text"])
        reasons = []
        if src in missing_grants:
            reasons.append("missing_source_training_grant")
        if not agreed:
            reasons.append(status)
        if label not in ("scam","not_scam"):
            reasons.append("no_binary_consensus")
        if human!="pending" or edited or rev!=1:
            reasons.append("human_workflow_or_edited_revision")
        if any(v["action"]!="keep" or v["quality"]<3 or v["confidence"]=="low" or
               set(v["flags"]) & {"unsafe","privacy","incoherent","ambiguous","unrealistic"} for v in votes.values()):
            reasons.append("requires_quality_review")
        if uid in frozen_ids or norm in frozen_text or row["family"] in frozen_groups:
            reasons.append("protected_reference_overlap")
        if src=="aslc-v5-train":
            reasons.append("legacy_source_reserved_in_experimental_mode")
        records.append(dict(id=uid,source=src,family=row["family"],category=row["category"],origin=row["origin"],dialect=row["dialect"],
                     split="train",core=key,core_size=core[(src,key)],text=row["text"],text_sha256=text_hash(row),
                     exact_copies=exact[norm],duplicate_warning=bool(warnings.get(uid) or near.get(uid)),
                     representative_neighbors=near.get(uid,{}),original_proposal=row.get("proposed_label"),
                     passes=votes,composition=composition,ai_status=status,suggested_label=label,
                     primary_suggestion=primary,primary_basis=basis,human_status=human,human_confirmed_label=hlabel,
                     ledger_revision=rev,original_edited=edited,exclusions=reasons))
    return records,independent,similarity


def publish(packet,rows,db,target):
    if not 1<=target<=len(rows):
        raise ValueError("Select a positive audit size within the corpus.")
    db.execute("BEGIN")
    try:
        records,independent,similarity = make_records(packet,rows,db)
    finally:
        db.rollback()
    folder = directory(packet)
    audit = json.loads((packet/"diversity-audit.json").read_bytes())
    if audit.get("candidates_sha256")!=digest(packet/"candidates.jsonl"):
        raise ValueError("Diversity audit belongs to different candidates.")
    queue = audit_queue(records,target)
    # Pin an audit cohort by round. Later snapshots show the same IDs until expansion is requested.
    assignment = folder/f"audit-{target}.json"
    if assignment.exists():
        ids = json.loads(assignment.read_bytes())
        by_id = {r["id"]:r for r in records}
        if len(ids)!=target or len(set(ids))!=target or not set(ids)<=by_id.keys():
            raise ValueError("Invalid saved audit membership.")
        queue = [by_id[uid] for uid in ids]
    else:
        smaller = sorted((int(p.stem.split("-")[1]),p) for p in folder.glob("audit-*.json") if p.stem[6:].isdigit() and int(p.stem[6:])<target)
        previous = json.loads(smaller[-1][1].read_bytes()) if smaller else []
        ids = list(dict.fromkeys(previous+[r["id"] for r in queue]))[:target]
        by_id = {r["id"]:r for r in records}
        queue = [by_id[i] for i in ids]
        with assignment.open("x",encoding="utf8") as f:
            json.dump(ids,f)
    checked = [finding for r in queue if (finding:=audit_finding(r)) is not None]
    errors = [f for f in checked if f["different"]]
    systematic = len(checked)>=10 and len(errors)/len(checked)>=.10
    initial_size = len(queue)
    if systematic:
        ordered_queue = {r["id"]:r for r in queue}
        affected = {(e["source"],e["family"]) for e in errors}
        additional = min(len(rows),target*2)
        candidates = sorted((r for r in records if (r["source"],r["family"]) in affected and r["id"] not in ordered_queue),
                            key=lambda r:hashed("audit-expansion/"+r["id"]))
        for r in candidates[:max(1,target//2)]+audit_queue(records,additional):
            if len(ordered_queue)>=additional:
                break
            ordered_queue.setdefault(r["id"],r)
        queue = list(ordered_queue.values())
    core_labels = defaultdict(set)
    for r in records:
        core_labels[(r["source"],r["core"])].update(v["label"] for v in r["passes"].values())
    taken, texts, weak = set(),set(),[]
    for r in sorted(records,key=lambda x:(-min((v["quality"] for v in x["passes"].values()),default=0),x["id"])):
        group = (r["source"],r["core"])
        norm = normalize_arabic(r["text"])
        if len(core_labels[group])>1:
            r["exclusions"].append("conflict_within_core")
        if not r["exclusions"]:
            if group in taken or norm in texts:
                r["exclusions"].append("redundant_representative")
            elif r["representative_neighbors"].get("char_tfidf"):
                r["exclusions"].append("near_duplicate_requires_review")
            elif systematic:
                r["exclusions"].append("audit_error_hold")
            else:
                taken.add(group)
                texts.add(norm)
                weak.append(dict(id=r["id"],text=r["text"],text_sha256=r["text_sha256"],source=r["source"],
                                 origin=r["origin"],family=r["family"],semantic_group=r["core"],dialect=r["dialect"],
                                 split="train",label=r["suggested_label"],supervision="experimental_ai_only",passes=r["passes"]))
    revisions = [dict(id=r["id"],original=r["text"],original_sha256=r["text_sha256"],source=r["source"],
                      proposed=v["revision"],proposed_sha256=hashed(v["revision"]),model=v["model"],pass_id=p,
                      rationale=v["rationale"],status="pending_human_review") for r in records for p,v in r["passes"].items() if v.get("revision")]
    corrections = [dict(id=r["id"],original=r["original_proposal"],suggestion=v["label"],pass_id=p,
                        rationale=v["rationale"]) for r in records for p,v in r["passes"].items() if v["label"]!=r["original_proposal"]]
    corrections += [dict(id=r["id"],original=r["original_proposal"],suggestion=r["composition"]["label"],
                         pass_id="template_composition",rationale=r["composition"]["rationale"])
                    for r in records if r["composition"] and r["composition"]["label"]!=r["original_proposal"]]
    summary = dict(protocol=PROTOCOL,candidates=len(rows),sources=dict(Counter(r["source"] for r in rows)),
                   coverage=dict(Counter(r["ai_status"] for r in records)),passes=dict(Counter(p for r in records for p in r["passes"])),
                   models=dict(Counter(v["model"] for r in records for v in r["passes"].values())),
                   suggested_classes=dict(Counter(r["suggested_label"] for r in records if r["suggested_label"])),
                   primary_classes=dict(Counter(r["primary_suggestion"] for r in records if r["primary_suggestion"])),
                   primary_bases=dict(Counter(r["primary_basis"] for r in records)),
                   primary_corrections=sum(r["primary_suggestion"] is not None and r["primary_suggestion"]!=r["original_proposal"] for r in records),
                   second_classes=dict(Counter(r["passes"]["B"]["label"] for r in records if "B" in r["passes"])),
                   reference_sha256={n:digest(packet/n) for n in ("reserved.jsonl","additional_frozen.jsonl","independent.jsonl","grants.json")},
                   correction_candidates=len({r["id"] for r in corrections}),revisions=len(revisions),weak_rows=len(weak),
                   weak_classes=dict(Counter(r["label"] for r in weak)),human_states=dict(Counter(r["human_status"] for r in records)),
                   initial_audit_size=initial_size,audit_size=len(queue),audit_compared=len(checked),audit_errors=len(errors),expand_audit=systematic,
                   designed_or_singleton_groups=len({(r["source"],r["core"]) for r in records}),
                   exact_extra=len(rows)-len({normalize_arabic(r["text"]) for r in rows}),
                   composed_rows=sum(bool(r["composition"]) for r in records),
                   composed_classes=dict(Counter(r["composition"]["label"] for r in records if r["composition"])),
                   with_any_suggestion=sum(bool(r["composition"] or r["passes"]) for r in records),
                   generated_semantic_audit=audit.get("combined"),source_sha256=digest(packet/"candidates.jsonl"))
    shapes = {}
    for src in summary["sources"]:
        part = [r["text"] for r in rows if r["source"]==src]
        sizes = sorted(len(t.split()) for t in part)
        shapes[src] = dict(rows=len(part),min_words=min(sizes),median_words=sizes[len(sizes)//2],max_words=max(sizes),
                           turns=dict(Counter(len(t.splitlines()) for t in part)))
    summary["source_length_bias"] = shapes
    summary["representative_similarity"] = similarity
    summary["source_coverage"] = {src:dict(Counter(r["ai_status"] for r in records if r["source"]==src))
                                  for src in summary["sources"]}
    # Prefer a directly reviewed representative, then stable ID. No labels inherited by other members.
    reps = {}
    for r in sorted(records,key=lambda x:(bool(x["exclusions"]),-len(x["passes"]),x["id"])):
        reps.setdefault((r["source"],r["core"]),r["id"])
    for r in records:
        r["representative"] = reps[(r["source"],r["core"])]
    refined = [r for r in records if r["id"]==r["representative"] and (r["passes"] or r["composition"])
               and r["human_status"]!="rejected" and not r["original_edited"] and
               not any(set(v["flags"]) & {"unsafe","privacy"} or v["action"]=="exclude" for v in r["passes"].values())]
    summary["refined_candidates"] = len(refined)
    snapshots = folder/"snapshots"
    snapshots.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)/"snapshot"
        stage.mkdir()
        write_lines(stage/"ai-results.jsonl",records)
        csv_file(stage/"review-coverage.csv",(
            dict(id=r["id"],source=r["source"],text_sha256=r["text_sha256"],status=r["ai_status"],
                 pass_a=r["passes"].get("A",{}).get("model",""),pass_b=r["passes"].get("B",{}).get("model",""),
                 composition=bool(r["composition"]),primary_suggestion=r["primary_suggestion"],primary_basis=r["primary_basis"],
                 human_status=r["human_status"]) for r in records),
                 ("id","source","text_sha256","status","pass_a","pass_b","composition","primary_suggestion","primary_basis","human_status"))
        write_lines(stage/"refined-candidates.jsonl",refined)
        write_lines(stage/"weak-train.jsonl",weak)
        write_lines(stage/"independent-exclusions.jsonl",independent)
        write_lines(stage/"corrections.jsonl",corrections)
        write_lines(stage/"revisions.jsonl",revisions)
        write_lines(stage/"human-confirmed.jsonl",(r for r in records if r["human_confirmed_label"] and not r["original_edited"]))
        csv_file(stage/"audit-blind.csv",queue,("id","text","text_sha256"))
        write_lines(stage/"audit-strata.jsonl",(dict(id=r["id"],strata=strata(r)) for r in queue))
        write_lines(stage/"audit-findings.jsonl",checked)
        dump(stage/"summary.json",summary)
        (stage/"provenance.json").write_bytes((packet/"provenance.json").read_bytes())
        files = {p.name:digest(p) for p in sorted(stage.iterdir())}
        key = hashed(json.dumps(files,sort_keys=True))
        dump(stage/"manifest.json",dict(version=1,files=files,sha256=key))
        dest = snapshots/key
        if not dest.exists():
            stage.rename(dest)
        elif any(digest(dest/name)!=value for name,value in files.items()):
            raise ValueError("Stored snapshot differs from its receipt.")
        with NamedTemporaryFile(mode="w",dir=folder,delete=False,encoding="ascii") as pointer:
            pointer.write(key)
        os.replace(pointer.name,folder/"LATEST")
    return dict(snapshot=str(dest),**{k:v for k,v in summary.items() if k not in ("generated_semantic_audit","source_length_bias")})
