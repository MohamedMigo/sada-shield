"""Local quality audit, blind author intake, approved export and frozen release CLI."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import review_store as store
from training.data import digest, dump, lines, write_lines
from training.diversity import audit
from training.release import reference_audit, test_manifest, verified_rows, freeze_checks
from training.stages import release_id


def quality_audit(packet):
    rows = lines(packet/"candidates.jsonl")
    groups = {src:[r for r in rows if r["source"]==src] for src in ("sada-sim-v1","sada-sim-v2")}
    report, warnings = {}, {}
    for name, part in [*groups.items(), ("combined",groups["sada-sim-v1"]+groups["sada-sim-v2"])]:
        if part:
            report[name], seen = audit(part)
            warnings.update(seen)
    report["candidates_sha256"] = digest(packet/"candidates.jsonl")
    dump(packet/"diversity-audit.json",report)
    dump(packet/"quality-warnings.json", warnings)
    print(json.dumps(report,indent=2))


def prior_rows(path):
    if path.suffix.lower() != ".json":
        return lines(path)
    doc = json.loads(path.read_bytes())
    if "asr" in doc:
        return [dict(id="phase2a:tiny:"+sample,text=r["text"],family="fleurs-read")
                for sample,r in doc["asr"].items() if r["text"]]
    if doc.get("kind")=="whisper":
        return [dict(id="phase2a:"+r["model"]+":"+r["sample"],text=r["transcript"],family="fleurs-read")
                for r in doc["rows"] if r["transcript"]]
    raise ValueError("Expected a historical JSONL manifest or a Phase 2A ASR result.")


def history(packet, manifests):
    dest = packet/"history.jsonl"
    seen = {}
    for path in ([dest] if dest.exists() else [])+manifests:
        for row in prior_rows(path):
            if not row.get("text") or not row.get("id") or not row.get("family"):
                raise ValueError("Each historical reference needs an ID, text and family.")
            keys = ("id","text","family","author_group","editors","parent_id","semantic_group","speaker","origin_ref")
            ref = {k:row[k] for k in keys if row.get(k)}
            seen[json.dumps(ref,sort_keys=True)] = ref
    with TemporaryDirectory(dir=packet) as temp:
        pending = Path(temp)/dest.name
        write_lines(pending,seen.values())
        pending.replace(dest)
    print(len(seen),"historical references",digest(dest))


def import_independent(packet, path):
    store.initialize(packet)
    added = 0
    with path.open(encoding="utf-8-sig",newline="") as src, store.database(packet) as db:
        db.execute("BEGIN IMMEDIATE")
        for row in csv.DictReader(src):
            fields = ("id","text","family","author_group","source","origin","dialect","category","split")
            if (not all(isinstance(row.get(k),str) and row[k].strip() for k in fields)
                    or not store.contains_arabic(row["text"]) or len(row["text"])>8000
                    or row["split"] not in ("validation","test") or row["origin"]!="human_authored_simulation"):
                raise ValueError("Incomplete independently authored submission.")
            existing = db.execute("SELECT original FROM items WHERE id=?",(row["id"],)).fetchone()
            if existing:
                if json.loads(existing[0])!=row:
                    raise ValueError("ID already assigned to different content: "+row["id"])
                continue
            store.insert_item(db,row,{})
            added += 1
    print("Independent submissions imported:",added)


def write_csv(path, rows, fields):
    with path.open("x",encoding="utf-8-sig",newline="") as out:
        w = csv.DictWriter(out,fieldnames=fields,extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def export(packet, dest, freeze):
    if dest.exists():
        raise ValueError("Choose a new export directory to preserve previous versions.")
    store.initialize(packet)
    with store.database(packet) as db:
        all_rows, reviews, evidence = store.snapshot(db)
        edits = list(db.execute("""SELECT e.id,e.rev,e.identity,e.content,i.original FROM events e
                                   JOIN items i ON i.id=e.id WHERE e.decision='edit' ORDER BY e.seq""")) if freeze else []
    approved = {r["id"]:r for r in reviews if r["decision"]=="approve"}
    accepted = [dict(r,label=approved[r["id"]]["label"],semantic_group=approved[r["id"]]["semantic_group"])
                for r in all_rows if r["id"] in approved]
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp)/"export"
        stage.mkdir()
        write_lines(stage/"approved.jsonl",accepted)
        write_csv(stage/"approved.csv",(store.spreadsheet_row(r) for r in accepted),store.EXPORT_FIELDS)
        if freeze:
            for name in ("reserved.jsonl","additional_frozen.jsonl","grants.json","provenance.json","aslc_families.csv",
                         "massive-reference.jsonl","history.jsonl"):
                shutil.copyfile(packet/name,stage/name)
            if edits:
                with (stage/"history.jsonl").open("a",encoding="utf-8",newline="\n") as exposure:
                    for event in edits:
                        ref = dict(id=event["id"],family=json.loads(event["original"])["family"],
                                   author_group=event["identity"],text=event["content"])
                        exposure.write(json.dumps(ref,ensure_ascii=False,sort_keys=True)+"\n")
            write_lines(stage/"candidates.jsonl",(r for r in all_rows if r["split"]=="train"))
            write_lines(stage/"independent.jsonl",(r for r in all_rows if r["split"]!="train"))
            write_csv(stage/"reviews.csv",reviews,list(reviews[0]))
            write_lines(stage/"review-evidence.jsonl",evidence)
            checked = verified_rows(stage)
            if (packet/"admission-audit.json").is_file():
                from training.data import grant
                source_grants=json.loads((stage/"grants.json").read_bytes())
                for source,permission in {(r["source"],"training_ok" if r["split"]=="train" else "evaluation_ok") for r in checked}:
                    grant(source_grants,source,permission)
            audit = reference_audit(stage,checked,semantic=False)
            local_refs=packet/"local-only-references.jsonl"
            if local_refs.is_file():
                from training.quality import lexical_checks
                refs=lines(local_refs)
                lexical_checks(checked,refs)
                audit["local_only_exclusions"]=dict(count=len(refs),sha256=digest(local_refs))
            dump(stage/"test-freeze.json",test_manifest(checked))
            freeze_checks(stage)
            dump(stage/"local-quality.json",audit)
        stage.rename(dest)
    print("Approved rows",len(accepted), dict(Counter(r["split"] for r in accepted)))
    if freeze:
        print("FROZEN_TEST_SHA256",digest(dest/"test-freeze.json"))
        print("RELEASE_SHA256",release_id("fraud",dest))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    for name in ("audit","init","history","import-independent","export","freeze"):
        command = actions.add_parser(name)
        command.add_argument("packet",type=Path)
        if name=="history":
            command.add_argument("manifests",type=Path,nargs="+")
        elif name in ("export","freeze","import-independent"):
            command.add_argument("destination" if name!="import-independent" else "csv",type=Path)
    args = parser.parse_args()
    if args.action=="audit":
        quality_audit(args.packet)
    elif args.action=="history":
        history(args.packet,args.manifests)
    elif args.action=="init":
        store.initialize(args.packet)
    elif args.action=="import-independent":
        import_independent(args.packet,args.csv)
    else:
        export(args.packet,args.destination,args.action=="freeze")
