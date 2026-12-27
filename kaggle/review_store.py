"""Local, single-team review ledger. Each action is an atomic SQLite transaction."""
import csv
import json
from contextlib import contextmanager
import sqlite3
import unicodedata

import training_bundle  # Make the shared Arabic normalizer importable from a checkout.
from training.data import contains_arabic, digest, lines, text_hash
from training.release import agreement

ROLES = ("annotator","reviewer")
INPUTS = ("candidates.jsonl","independent.jsonl")
LABELS = {"scam": "Fraud Attempt", "not_scam": "Legitimate Conversation",
          "discussion": "Fraud Discussion or Warning", "uncertain": "Uncertain"}
CHECKS = ("Natural Egyptian Arabic", "Contextual coherence", "Correct classification",
          "Meaningful scenario diversity", "No personal information", "No unsafe operational content")


def review_status(votes):
    status = agreement(votes)
    if status == "approved" and votes[0]["label"] == "discussion":
        return "context_only"
    return status


def ensure_details(db):
    # Additive migration for packets initialized by earlier console versions.
    db.execute("""CREATE TABLE IF NOT EXISTS event_details(
        seq INTEGER PRIMARY KEY REFERENCES events(seq), quality TEXT NOT NULL, notes TEXT NOT NULL)""")


def identity_key(name):
    return unicodedata.normalize("NFKC",name).strip().casefold()


@contextmanager
def database(packet):
    path = packet/"local-review.sqlite3"
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def initialize(packet):
    signatures = {n:digest(packet/n) for n in INPUTS}
    with database(packet) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS metadata(signature TEXT NOT NULL)")
        db.execute("""CREATE TABLE IF NOT EXISTS drafts(id TEXT, rev INTEGER, role TEXT, person TEXT, text TEXT,
                   PRIMARY KEY(id,rev,role,person))""")
        old = db.execute("SELECT signature FROM metadata").fetchone()
        if old:
            if json.loads(old[0])!=signatures:
                raise ValueError("Input manifests changed. Create a versioned packet or import new independent submissions.")
            return
        with (packet/"reviews.csv").open(encoding="utf-8-sig",newline="") as file:
            if any(r["decision"] for r in csv.DictReader(file)):
                raise ValueError("This packet has external decisions. Preserve the original and import a blank review copy.")
        db.execute("""CREATE TABLE items(id TEXT PRIMARY KEY, original TEXT NOT NULL, text TEXT NOT NULL,
                   rev INTEGER NOT NULL, author TEXT NOT NULL, split TEXT NOT NULL, priority INTEGER NOT NULL,
                   status TEXT NOT NULL, warnings TEXT NOT NULL)""")
        db.execute("""CREATE TABLE events(seq INTEGER PRIMARY KEY, id TEXT NOT NULL, rev INTEGER NOT NULL,
                   role TEXT NOT NULL, identity TEXT NOT NULL, decision TEXT NOT NULL, label TEXT NOT NULL,
                   concept TEXT NOT NULL, sha256 TEXT NOT NULL, content TEXT NOT NULL,
                   created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        db.execute("CREATE INDEX event_lookup ON events(id,rev,role,seq)")
        warnings_file = packet/"quality-warnings.json"
        warnings = json.loads(warnings_file.read_bytes()) if warnings_file.exists() else {}
        rows = (r for name in INPUTS for r in lines(packet/name))
        for row in rows:
            insert_item(db,row,warnings.get(row["id"],{}))
        db.execute("INSERT INTO metadata VALUES(?)",(json.dumps(signatures),))


def insert_item(db,row,warnings):
    priority = int(row.get("source")!="sada-sim-v1" or row.get("review_first",False))
    db.execute("INSERT INTO items VALUES(?,?,?,1,'',?,?,'pending',?)",
               (row["id"],json.dumps(row,ensure_ascii=False),row["text"],row["split"],priority,json.dumps(warnings)))


def votes_for(db, uid, rev):
    events = db.execute("""SELECT role,identity,decision,label,concept AS 'group',sha256 FROM events
                        WHERE id=? AND rev=? AND decision IN ('approve','reject') ORDER BY seq""",(uid,rev))
    latest = {e["role"]:dict(e) for e in events}
    return [latest[role] for role in ROLES if role in latest]


def save_draft(db,uid,rev,role,who,text):
    if role not in ROLES or not identity_key(who) or len(text)>8000:
        raise ValueError("Invalid private draft.")
    db.execute("INSERT OR REPLACE INTO drafts VALUES(?,?,?,?,?)",(uid,rev,role,identity_key(who),text))


def read_draft(db,uid,rev,role,who):
    row = db.execute("SELECT text FROM drafts WHERE id=? AND rev=? AND role=? AND person=?",
                     (uid,rev,role,identity_key(who))).fetchone()
    return None if row is None else row[0]


EXPORT_FIELDS = ("id","text","label","split","family","semantic_group","source","origin","dialect")


def spreadsheet_row(row):
    return {key:"'"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")) else v
            for key,v in row.items()}


def approved_records(db,split):
    rows = []
    for item in db.execute("SELECT * FROM items WHERE status='approved' AND split=? ORDER BY id",(split,)):
        votes = votes_for(db,item["id"],item["rev"])
        if (review_status(votes)!="approved" or votes[0]["label"] not in ("scam","not_scam")
                or votes[0]["identity"]==votes[1]["identity"] or any(
                    v["sha256"]!=text_hash(dict(text=item["text"])) for v in votes)):
            raise ValueError("Inconsistent review evidence.")
        row = json.loads(item["original"])
        if item["author"]:
            row.update(origin="human_edited_template",author_group=item["author"])
        rows.append(dict(row,text=item["text"],label=votes[0]["label"],semantic_group=votes[0]["group"]))
    return rows


def record(db, uid, rev, role, who, action, *, label="", group="", text=None, quality=(), notes="", initial_only=False):
    person = identity_key(who)
    if role not in ROLES or not person or len(person)>80 or action not in ("approve","reject","edit","skip"):
        raise ValueError("Choose a role, a personal identifier and a valid action.")
    db.execute("BEGIN IMMEDIATE")
    if len(notes)>4000 or not set(quality).issubset(CHECKS):
        raise ValueError("Use the listed quality checks and keep notes under 4,001 characters.")
    ensure_details(db)
    item = db.execute("SELECT * FROM items WHERE id=?",(uid,)).fetchone()
    if not item or rev!=item["rev"]:
        raise ValueError("This conversation changed. Reload it before reviewing.")
    original = json.loads(item["original"])
    votes = votes_for(db,uid,rev)
    if initial_only:
        previous=next((v for v in votes if v["role"]==role),None)
        if previous:
            if (previous["identity"],previous["decision"],previous["label"],previous["group"])!=(person,action,label,group.strip()):
                raise ValueError("Conflicting saved vote. Reconcile in the human ledger.")
            return False
    if any((v["role"]==role) != (v["identity"]==person) for v in votes):
        raise ValueError("A role belongs to one person per revision. The two roles require distinct identities.")
    edited_before = db.execute("SELECT 1 FROM events WHERE id=? AND identity=? AND decision='edit' LIMIT 1",
                               (uid,person)).fetchone()
    if role=="reviewer" and (not votes or edited_before):
        raise ValueError("Independent QA follows annotation and requires a different person from the editor.")
    current_text = item["text"]
    if action=="edit":
        if original["source"] not in ("sada-sim-v1","sada-sim-v2") or item["split"]!="train":
            raise ValueError("Publisher and independent originals are immutable. Refer a correction to the author.")
        if not text or not contains_arabic(text) or len(text)>8000 or text.strip()==current_text:
            raise ValueError("Save a changed Arabic conversation of up to 8000 characters.")
        current_text = text.strip()
        rev += 1
        db.execute("UPDATE items SET text=?,rev=?,author=?,status='pending', warnings='{}' WHERE id=?",
                   (current_text,rev,person,uid))
    elif action in ("approve","reject"):
        group = group.strip()
        if label not in LABELS or (action=="approve" and not group):
            raise ValueError("Choose a label and assign a semantic group for approval.")
    event = db.execute("""INSERT INTO events(id,rev,role,identity,decision,label,concept,sha256,content)
                  VALUES(?,?,?,?,?,?,?,?,?)""",
               (uid,rev,role,person,action,label,group,text_hash(dict(text=current_text)),current_text if action=="edit" else ""))
    db.execute("INSERT INTO event_details VALUES(?,?,?)",(event.lastrowid,json.dumps(list(quality)),notes))
    if action in ("approve","reject"):
        db.execute("UPDATE items SET status=? WHERE id=?",(review_status(votes_for(db,uid,rev)),uid))
    if initial_only:
        return True


def progress(db):
    return dict(db.execute("SELECT status, count(*) FROM items GROUP BY status").fetchall())


def queue_ids(db,role,who,queue,split,include_variants=False,revisit=False,source=None,
              family=None,classification=None,status=None,duplicates=False,flagged=False):
    person = identity_key(who)
    statuses = {"new": ("pending",) if role=="annotator" else ("awaiting_qa",),
                "reconcile": ("disagreement","uncertain"), "finished": ("approved","rejected","context_only")}
    allowed = statuses[queue]
    sql = "SELECT id FROM items i WHERE status IN ("+",".join("?" for _ in allowed)+") AND split=?"
    args = [*allowed,split]
    if source:
        sql += " AND json_extract(original,'$.source')=?"
        args.append(source)
    if not include_variants:
        sql += " AND priority=1"
    if family:
        sql += " AND json_extract(original,'$.family')=?"
        args.append(family)
    if classification and role=="annotator":
        sql += " AND json_extract(original,'$.proposed_label')=?"
        args.append(classification)
    if status:
        sql += " AND status=?"
        args.append(status)
    if duplicates:
        sql += " AND warnings <> '{}'"
    if not revisit:
        sql += """ AND NOT EXISTS(SELECT 1 FROM events e WHERE e.id=i.id AND e.rev=i.rev AND e.role=?
                                  AND e.identity=? AND e.decision='skip')"""
        args.extend((role,person))
    sql += """ AND NOT EXISTS(SELECT 1 FROM events e WHERE e.id=i.id AND e.rev=i.rev
              AND e.decision IN ('approve','reject') AND ((e.role=? AND e.identity<>?) OR
              (e.role<>? AND e.identity=?)))"""
    args.extend((role,person,role,person))
    if role=="reviewer":
        sql += " AND NOT EXISTS(SELECT 1 FROM events e WHERE e.id=i.id AND e.identity=? AND e.decision='edit')"
        args.append(person)
    sql += " ORDER BY " + ("(warnings <> '{}') DESC, " if flagged else "") + "i.id"
    return [r[0] for r in db.execute(sql,args)]


def next_item(db,role,who,queue,split,include_variants=False, revisit=False, after="",source=None):
    ids = queue_ids(db,role,who,queue,split,include_variants,revisit,source)
    uid = next((uid for uid in ids if uid>after),ids[0] if ids else None)
    return db.execute("SELECT * FROM items WHERE id=?",(uid,)).fetchone()


def snapshot(db):
    # The read transaction gives the CSV, JSONL and dual-vote records one consistent snapshot.
    db.execute("BEGIN")
    all_rows, reviews, evidence = [], [], []
    for item in db.execute("SELECT * FROM items ORDER BY id"):
        row = json.loads(item["original"])
        if item["author"]:
            row.update(text=item["text"],origin="human_edited_template",author_group=item["author"])
            row["editors"] = [e[0] for e in db.execute(
                "SELECT DISTINCT identity FROM events WHERE id=? AND decision='edit' ORDER BY identity",(row["id"],))]
        all_rows.append(row)
        status = item["status"]
        votes = votes_for(db,row["id"],item["rev"]) if status in ("approved","rejected") else []
        review = dict(id=row["id"],text_sha256=text_hash(row),decision="",label="",semantic_group="",annotator="",qa_reviewer="")
        if status in ("approved","rejected"):
            if agreement(votes)!=status:
                raise ValueError("Inconsistent review ledger for "+row["id"])
            review.update(decision=votes[0]["decision"],label=votes[0]["label"],semantic_group=votes[0]["group"],
                          annotator=votes[0]["identity"],qa_reviewer=votes[1]["identity"])
            if status=="approved":
                evidence.append(dict(id=row["id"],sha256=text_hash(row),votes=votes))
        reviews.append(review)
    return all_rows,reviews,evidence
