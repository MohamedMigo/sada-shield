"""Read-only summaries for the local review console."""
import csv
import io
import json
from collections import Counter, defaultdict

import review_store as store
from sada.modules.fraud_nlp.preprocessing import normalize_arabic


STATUSES = {"pending": "Pending review", "awaiting_qa": "Awaiting independent review",
            "approved": "Approved", "rejected": "Rejected", "disagreement": "Disputed",
            "uncertain": "Uncertain", "context_only": "Discussion or warning"}
SOURCES = {"sada-sim-v2": "Egyptian scenarios v2", "sada-sim-v1": "Simulated scenarios v1",
           "aslc-v5-train": "ASLC v5", "massive-ar-sa-train": "MASSIVE Arabic"}


def csv_bytes(rows, fields):
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(store.spreadsheet_row(row) for row in rows)
    return table.getvalue().encode("utf-8-sig")


def approved_files(db, split):
    rows = store.approved_records(db, split)
    raw = "".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows)
    return len(rows), csv_bytes(rows, store.EXPORT_FIELDS), raw.encode()


def personal_history(db, who, role, uid=None):
    # Old packets can be opened read-only before their first new decision.
    migrated = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='event_details'").fetchone()
    details = "d.notes, d.quality" if migrated else "NULL AS notes, NULL AS quality"
    sql = f"SELECT e.id,e.rev,e.created,e.role,e.decision,e.label,e.concept,{details} FROM events e "
    if migrated:
        sql += "LEFT JOIN event_details d ON d.seq=e.seq "
    sql += "WHERE e.identity=? AND e.role=? "
    args = [store.identity_key(who), role]
    if uid is not None:
        sql += "AND e.id=? "
        args.append(uid)
    return [dict(row) for row in db.execute(sql+"ORDER BY e.seq DESC",args)]


def summarize(db, packet):
    statuses, classes, sources, families, normalized = (Counter() for _ in range(5))
    eligible, reviewed = defaultdict(Counter), set()
    independent_pending = 0
    priority = total = 0
    signature = json.loads(db.execute("SELECT signature FROM metadata").fetchone()[0])
    for item in db.execute("SELECT original,text,priority,status,split FROM items"):
        row = json.loads(item["original"])
        statuses[item["status"]] += 1
        classes[row.get("proposed_label") or "unspecified"] += 1
        sources[row["source"]] += 1
        families[row["family"]] += 1
        normalized[normalize_arabic(item["text"])] += 1
        priority += bool(item["priority"] and item["status"] in ("pending","awaiting_qa","disagreement","uncertain"))
        total += 1
        if item["split"] in ("test","validation") and item["status"] not in ("approved","rejected"):
            independent_pending += 1
    pairs = defaultdict(dict)
    for row in db.execute("""SELECT e.* FROM events e JOIN items i ON i.id=e.id AND i.rev=e.rev
                             WHERE e.decision IN ('approve','reject') ORDER BY e.seq"""):
        reviewed.add(row["id"])
        pairs[row["id"]].setdefault(row["role"], dict(row))
    matched = paired = 0
    for votes in pairs.values():
        if len(votes) == 2:
            a,b = (votes[r] for r in store.ROLES)
            paired += 1
            matched += (a["decision"] == b["decision"] and a["label"] == b["label"] and
                        (a["decision"] != "approve" or a["concept"] == b["concept"] or a["label"]=="uncertain"))
    train = store.approved_records(db,"train")
    eligible["train"].update(r["label"] for r in train)
    for split in ("validation", "test"):
        eligible[split].update(row["label"] for row in store.approved_records(db,split))
    audit = None
    audit_file = packet/"diversity-audit.json"
    if audit_file.is_file():
        report = json.loads(audit_file.read_bytes())
        if report.get("candidates_sha256") == signature["candidates.jsonl"]:
            audit = report.get("combined")
    complete = sum(statuses[k] for k in ("approved","rejected","context_only"))
    return dict(total=total,priority=priority,reviewed=len(reviewed),complete=complete,
                statuses=dict(statuses),classes=dict(classes),sources=dict(sources),families=dict(families),
                agreement=dict(matched=matched,paired=paired),approved_by_split=dict(eligible),
                exact_duplicate_extras=sum(count-1 for count in normalized.values()),
                generated_input_audit=audit, input_sha256=signature, unresolved_independent=independent_pending,
                approved_egyptian_training=sum(r.get("dialect")=="arz" for r in train),
                approved_negative_categories=sorted({r.get("category","") for r in train if r["label"]=="not_scam"}))


def blockers(summary):
    issues = []
    for split, counts in summary["approved_by_split"].items():
        missing = [store.LABELS[label] for label in ("scam","not_scam") if not counts.get(label)]
        if missing:
            issues.append(f"{split.capitalize()} needs independently approved examples for " + " and ".join(missing) + ".")
    if summary["unresolved_independent"]:
        issues.append(f'{summary["unresolved_independent"]:,} independent samples still need a binary approval or a rejection.')
    if not summary["approved_egyptian_training"]:
        issues.append("Training needs approved Egyptian Arabic examples.")
    missing = {"banking_legitimate","ordinary"} - set(summary["approved_negative_categories"])
    if missing:
        names = {"banking_legitimate":"legitimate banking","ordinary":"ordinary conversation"}
        issues.append("Missing approved negative coverage for "+" and ".join(names[k] for k in sorted(missing))+".")
    issues.append("The release custodian must verify the frozen test manifest, permissions and independent leakage checks for this snapshot.")
    return issues
