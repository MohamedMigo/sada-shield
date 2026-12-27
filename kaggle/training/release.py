"""Verify the two recorded votes and the custodian's frozen independent test manifest."""
from collections import Counter
import csv
import json
from hashlib import sha256
from .data import digest, lines, reviewed_rows, text_hash
from .diversity import generated
from .quality import audited_overlap, separate, lexical_checks
from sada.modules.fraud_nlp.preprocessing import normalize_arabic

MASSIVE_REFERENCE = "d050a4a2c4c2f70503fab946cece32bd7cae9f1128404a195a19c1c9b249a413"
HISTORY_ROWS = 9668
HISTORY_SHA256 = "0a0199aabc775cc6c5ee338cdeaec3f85e0cf755762d2a5e434bb2f4742599b5"
GATE_FILES = ("test-freeze.json","review-evidence.jsonl","massive-reference.jsonl","history.jsonl")


def agreement(votes):
    if len(votes) < 2:
        return "awaiting_qa" if votes else "pending"
    a, b = votes
    if a["decision"] != b["decision"] or a["label"] != b["label"]:
        return "disagreement"
    if a["decision"] == "reject":
        return "rejected"
    if a["label"] == "uncertain":
        return "uncertain"
    if a["group"] != b["group"]:
        return "disagreement"
    return "approved"


def verified_rows(folder):
    rows = reviewed_rows(folder)
    evidence = lines(folder/"review-evidence.jsonl")
    if len({r["id"] for r in evidence}) != len(evidence):
        raise ValueError("Duplicate review evidence.")
    records = {r["id"]:r for r in evidence}
    if set(records) != {r["id"] for r in rows}:
        raise ValueError("Each approved transcript requires two matching recorded votes.")
    with (folder/"reviews.csv").open(encoding="utf-8-sig", newline="") as file:
        reviews = {r["id"]:r for r in csv.DictReader(file)}
    for row in rows:
        proof = records[row["id"]]
        review = reviews[row["id"]]
        votes = proof["votes"]
        if (proof["sha256"] != text_hash(row) or [v["role"] for v in votes] != ["annotator","reviewer"]
                or [v["identity"] for v in votes] != [review["annotator"],review["qa_reviewer"]]
                or any(v["decision"]!="approve" or v["label"]!=row["label"] or
                       v["group"]!=row["semantic_group"] or v["sha256"]!=proof["sha256"] for v in votes)
                or votes[1]["identity"] in row.get("editors",[])
                or agreement(votes)!="approved"):
            raise ValueError("Stale or conflicting review evidence for "+row["id"])
    return rows


def test_manifest(rows):
    keys = ("id","author_group","family","source","origin","dialect","category","label","semantic_group")
    entries = [dict({k:r[k] for k in keys}, sha256=text_hash(r)) for r in rows if r["split"]=="test"]
    return dict(version=1, split="test", entries=sorted(entries,key=lambda r:r["id"]))


def freeze_checks(folder, expected=None):
    rows = verified_rows(folder)
    manifest = folder/"test-freeze.json"
    if json.loads(manifest.read_bytes()) != test_manifest(rows) or (expected is not None and digest(manifest)!=expected):
        raise ValueError("Frozen test manifest differs from the custodian's copy.")
    if digest(folder/"massive-reference.jsonl") != MASSIVE_REFERENCE:
        raise ValueError("Incomplete pinned MASSIVE reference corpus.")
    with (folder/"history.jsonl").open("rb") as stream:
        h = sha256()
        for _ in range(HISTORY_ROWS):
            h.update(stream.readline())
        if h.hexdigest()!=HISTORY_SHA256:
            raise ValueError("Restore the project history register before freezing. Append new exposure after it.")
    return rows


def reference_audit(folder, rows, semantic=True):
    """Compare independent texts to all known content, including rejected/edited drafts."""
    reference = (list(generated()) + lines(folder/"candidates.jsonl") + lines(folder/"massive-reference.jsonl")
                 + lines(folder/"reserved.jsonl") + lines(folder/"additional_frozen.jsonl") + lines(folder/"history.jsonl"))
    independent = [r for r in rows if r["split"] != "train"]
    fields = ("id","author_group","family","parent_id","semantic_group","speaker","origin_ref")
    separate(independent+[dict(r,split="reserved") for r in reference], fields)
    contributors = []
    for group, historical in ((independent,False),(reference,True)):
        for r in group:
            for who in [r.get("author_group"),*r.get("editors",[])]:
                if who:
                    contributors.append(dict(id=r["id"],split="reserved" if historical else r["split"],author_group=who))
    separate(contributors, ("author_group",))
    # Check metadata before deduplicating identical reference text for vectorization.
    unique = {normalize_arabic(r["text"]):r for r in reference if r.get("text")}
    references = list(unique.values())
    if semantic:
        scores = audited_overlap(independent, references)
    else:
        lexical_checks(independent, references)
        scores = {"semantic":"pending Kaggle"}
    return dict(reference_entries=len(reference), unique_reference_texts=len(unique),
                accepted_by_split=dict(Counter(r["split"] for r in rows)), checks=scores)
