"""Build a private review packet and enforce the reviewed dataset boundary."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from urllib.request import urlopen

from .diversity import generated
from sada.modules.fraud_nlp.preprocessing import contains_arabic, normalize_arabic

MASSIVE_REV = "88c4768ff44705c6aae8470250a67ae91de09af7"
MASSIVE = f"https://huggingface.co/datasets/SetFit/amazon_massive_intent_ar-SA/resolve/{MASSIVE_REV}/train.jsonl"
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ar_eg/test.tsv"
ASLC = "https://data.mendeley.com/public-files/datasets/p384bgyzz3/files/06b7b823-d3e9-4595-8c0a-3267fc512104/file_downloaded"
ASLC_HASH = "c797ac903e06834ed2b4bbbd71463bdfa2cac1529a2e4b50b89fb2c47f996ee6"
# Bit n-1 encodes CONV_n membership in the original verified Phase 1A training artifact.
TRAIN_MASK = int("33d739cce67af356d6b359e73b55ce5b936b3ce735cf39ae6b9ad72ae739cd716eb3cd4f96e575ab739ae4ed6cf35ce579ae5b37656e575c",16)
ASLC_TRAIN = {f"CONV_{n:04}" for n in range(1,449) if TRAIN_MASK & (1<<(n-1))}
SCRIPT_HASH = "0d85298b560c9b888b00ba016fe933309a903a3e8f877ce5a29fe6bfb706e8fc"
LABELS = {"scam", "not_scam"}
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"


def digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_lines(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)+"\n")


def acquire(url, size, checksum, local=None):
    if local:
        raw = local.read_bytes()
    else:
        with urlopen(url, timeout=45) as response:
            raw = response.read(size+1)
    if len(raw) != size or sha256(raw).hexdigest() != checksum:
        raise ValueError("Acquisition differs from the pinned source: "+url)
    return raw


def packet(destination, scripts, workbook=None):
    from openpyxl import load_workbook
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Choose a new packet directory to preserve existing reviews.")
    raw = acquire(ASLC, 138155, ASLC_HASH, workbook)
    book = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    try:
        rows = iter(book["Sheet1"].values)
        header = next(rows)
        aslc = [dict(zip(header, row)) for row in rows]
    finally:
        book.close()
    if len(aslc) != 448 or len({r["conversation_id"] for r in aslc}) != 448:
        raise ValueError("Unexpected workbook schema or IDs.")
    raw_scripts = scripts.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw_scripts).hexdigest() != SCRIPT_HASH:
        raise ValueError("Frozen Phase 2B script revision mismatch.")
    reserved = [dict(id=r["conversation_id"], text=r["full_conversation"], family="aslc:"+r["category"])
                for r in aslc]
    for r in csv.DictReader(io.StringIO(raw_scripts.decode()), delimiter="\t"):
        turns = [r[f"turn{i}"] for i in range(1, 6)]
        for i, text in enumerate(["\n".join(turns), *turns]):
            reserved.append(dict(id=f"{r['conversation']}-{i}", text=text, family=r["family"]))
    fleurs = acquire(FLEURS, 324236, "af9b9aa3f99c39f90e7f8417f10f2f45a7f783441c6a27abfc2c1bededed4af1")
    for r in csv.reader(io.StringIO(fleurs.decode()), delimiter="\t"):
        if len(r) > 3 and contains_arabic(r[3]):
            reserved.append(dict(id="fleurs:"+r[1], text=r[3], family="fleurs-read"))

    massive = acquire(MASSIVE, 3429762, "dff7a98963027a19b98c9fea1cbb0346f5e46b4bcb814dea70bda57fb5ef0e9f")
    pool = [json.loads(line) for line in massive.splitlines()]
    samples = list(generated())
    simulations = list(samples)
    seen = set()
    for intent in ("cooking_recipe", "weather_query", "alarm_set", "calendar_query", "music_query"):
        eligible = sorted((r for r in pool if r["label_text"] == intent), key=lambda r: int(r["id"]))
        count = 0
        for r in eligible:
            text = r["text"].strip()
            key = normalize_arabic(text)
            if key in seen or not contains_arabic(text):
                continue
            seen.add(key)
            samples.append(dict(id="massive:"+str(r["id"]), text=text, source="massive-ar-sa-train",
                                origin="human_localized_utterance", dialect="ar-SA", category="ordinary",
                                family="massive:"+intent, proposed_label="not_scam", split="train"))
            count += 1
            if count == 20:
                break
        if count != 20:
            raise ValueError("Insufficient MASSIVE candidates for "+intent)
    destination.mkdir(parents=True, exist_ok=True)
    for r in aslc:
        if r["conversation_id"] in ASLC_TRAIN:
            samples.append(dict(id="aslc:"+r["conversation_id"],text=r["full_conversation"],source="aslc-v5-train",
                     origin="published_simulation",dialect="arz" if r["dialect"]=="Egyptian" else r["dialect"],
                     proposed_label=r["label"],category=r["category"],family="aslc:"+r["category"],split="train"))
    with (destination/"aslc_families.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["id","publisher_category","family","reviewer"])
        w.writeheader()
        w.writerows(dict(id=r["conversation_id"],publisher_category=r["category"]) for r in aslc)
    write_lines(destination/"candidates.jsonl", samples)
    write_lines(destination/"massive-reference.jsonl", (
        dict(id="massive:"+str(r["id"]),text=r["text"],family="massive:"+r["label_text"]) for r in pool))
    write_lines(destination/"reserved.jsonl", reserved)
    write_lines(destination/"independent.jsonl", [])
    write_lines(destination/"audio.jsonl", [])
    write_lines(destination/"additional_frozen.jsonl", [])
    write_lines(destination/"history.jsonl", [])
    dump(destination/"grants.json", {})
    review_sheet(destination,destination/"reviews.csv")
    provenance = {
        "sada-sim-v1": {"credit": "SADA Shield original fictional template simulations", "scope": "internal project review/training"},
        "massive-ar-sa-train": {"credit": "Amazon.com Inc. or its affiliates; FitzGerald et al.; SetFit JSONL conversion",
            "license": LICENSE_URL, "url": MASSIVE, "revision": MASSIVE_REV, "upstream_revision": "ff6bd8e4b27c3543e4f8fe2108f32bb95a6f8740",
            "changes": "100 deduplicated Arabic train utterances selected by intent and ID; proposed fraud labels require review"},
        "reserved_aslc": {"credit": "Mohammed Tawfik, ASLC-448 v5", "doi": "10.17632/p384bgyzz3.5", "sha256": ASLC_HASH, "license": LICENSE_URL},
        "reserved_fleurs": {"credit": "Google FLEURS, Conneau et al.", "url": FLEURS, "license": LICENSE_URL},
        "reserved_phase2b": {"source": "SADA Shield Phase 2B original script packet", "sha256": SCRIPT_HASH},
    }
    provenance["aslc-v5-train"] = dict(provenance["reserved_aslc"],changes="original Phase 1A train partition; new review required")
    provenance["sada-sim-v2"] = {"credit":"SADA Shield original Egyptian event and resolution branches",
                                  "scope":"internal project review/training", "origin":"synthetic_template"}
    dump(destination/"provenance.json", provenance)
    counts = dict(simulated_drafts=len(simulations), template_families=len({r["family"] for r in simulations}),
                  substantive_cores=len({r["core_id"] for r in simulations}),
                  proposed_categories=dict(Counter(r["category"] for r in simulations)),
                  massive_train_utterances_read=len(pool), massive_candidates=100,aslc_train_candidates=len(ASLC_TRAIN),
                  aslc_reserved_from_independent_evaluation=len(aslc), aslc_labels=dict(Counter(r["label"] for r in aslc)),
                  aslc_egyptian=sum(r["dialect"]=="Egyptian" for r in aslc), frozen_text_entries=len(reserved),
                  approved_at_creation=0, independent_at_creation=0)
    dump(destination/"inventory.json", counts)
    return counts


def text_hash(row):
    return sha256(row["text"].encode()).hexdigest()


def review_sheet(folder, destination):
    """Generate a new worklist and carry forward decisions only for unchanged text."""
    existing = {}
    prior = folder/"reviews.csv"
    if prior.exists():
        with prior.open(encoding="utf-8-sig",newline="") as f:
            existing = {r["id"]:r for r in csv.DictReader(f)}
    editable = ["decision","label","semantic_group","annotator","qa_reviewer"]
    rows = lines(folder/"candidates.jsonl")+lines(folder/"independent.jsonl")
    with destination.open("x",encoding="utf-8-sig",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=["id","text_sha256","text","family","origin","dialect","priority",*editable])
        writer.writeheader()
        for row in rows:
            reviewed = existing.get(row["id"],{})
            fields = {k:reviewed.get(k,"") for k in editable} if reviewed.get("text_sha256")==text_hash(row) else {}
            writer.writerow(dict(id=row["id"],text_sha256=text_hash(row),text=row["text"],family=row["family"],
                                 origin=row["origin"],dialect=row["dialect"],priority=bool(row.get("review_first")),**fields))


def grant(ledger, source, permission):
    record = ledger.get(source, {})
    if (not all(isinstance(record.get(k), str) and record[k].strip() for k in
                ("rights_ref", "license", "attribution", "revision", "provenance"))
            or any(record.get(k) is not True for k in (permission, "kaggle_ok"))):
        raise ValueError("Missing reviewed rights or provenance for "+source)


def reviewed_rows(folder):
    candidates, independent = lines(folder/"candidates.jsonl"), lines(folder/"independent.jsonl")
    ledger = json.loads((folder/"grants.json").read_bytes())
    with (folder/"reviews.csv").open(encoding="utf-8-sig", newline="") as src:
        reviews = list(csv.DictReader(src))
    by_id = {r["id"]: r for r in candidates+independent}
    if len(by_id) != len(candidates)+len(independent) or len({r["id"] for r in reviews}) != len(reviews):
        raise ValueError("Duplicate candidate or review ID.")
    independent_ids = {r["id"] for r in independent}
    result = []
    for review in reviews:
        if review["decision"] not in ("", "reject", "approve") or review["id"] not in by_id:
            raise ValueError("Unknown review decision or candidate ID.")
        if review["decision"] != "approve":
            continue
        r = by_id[review["id"]]
        if (text_hash(r) != review["text_sha256"] or review["label"] not in LABELS
                or r.get("origin") not in ("synthetic_template","human_edited_template","human_localized_utterance","published_simulation",
                                           "human_authored_simulation","consented_human_transcript","ai_authored_simulation")
                or not all(review[k].strip() for k in ("annotator", "qa_reviewer", "semantic_group"))
                or review["annotator"].strip().casefold() == review["qa_reviewer"].strip().casefold()
                or not all(isinstance(r.get(k), str) and r[k].strip() for k in ("id","text","family","source","origin","dialect","category"))
                or not contains_arabic(r["text"]) or len(r["text"]) > 8000):
            raise ValueError("Invalid human review or stale transcript: "+r["id"])
        if r["id"] in independent_ids:
            if (r["split"] not in ("validation","test") or r["source"] in ("sada-sim-v1","sada-sim-v2","massive-ar-sa-train","aslc-v5-train")
                    or not r.get("author_group") or r["origin"] not in ("human_authored_simulation","consented_human_transcript")):
                raise ValueError("Independent evaluation requires separately sourced, human-authored material.")
            grant(ledger, r["source"], "evaluation_ok")
        elif r["split"] != "train":
            raise ValueError("Training candidates cannot be reassigned to evaluation.")
        elif r["source"] in ("sada-sim-v1","sada-sim-v2"):
            if not r["id"].startswith("sim-"+r["family"]+"-") or r["origin"] not in ("synthetic_template","human_edited_template"):
                raise ValueError("Retain the original template family and simulated origin.")
            if r["origin"] == "human_edited_template" and not str(r.get("author_group") or "").strip():
                raise ValueError("Record the editor's author_group before approving a template rewrite.")
        elif r["source"] == "massive-ar-sa-train":
            if not r["id"].startswith("massive:") or r["origin"]!="human_localized_utterance":
                raise ValueError("Retain MASSIVE source and utterance origin.")
        elif r["source"] == "aslc-v5-train":
            if r["origin"]!="published_simulation" or r["id"].removeprefix("aslc:") not in ASLC_TRAIN:
                raise ValueError("ASLC candidate is outside the frozen baseline training membership.")
        else:
            grant(ledger, r["source"], "training_ok")
            if not r.get("author_group"):
                raise ValueError("Grouped author or speaker provenance is required for custom training text.")
        result.append(dict(r, label=review["label"], semantic_group=review["semantic_group"].strip()))
    for split in ("train","validation","test"):
        if {r["label"] for r in result if r["split"] == split} != LABELS:
            raise ValueError("Both reviewed classes are required in "+split)
    if independent_ids != {r["id"] for r in reviews if r["id"] in independent_ids and r["decision"] in ("approve","reject")}:
        raise ValueError("Finish all independent annotation decisions before freezing evaluation.")
    train = [r for r in result if r["split"]=="train"]
    if {r["source"] for r in train} & {r["source"] for r in result if r["split"]!="train"}:
        raise ValueError("Use a separately collected independent evaluation release.")
    if (not any(r["dialect"]=="arz" for r in train)
            or not {"banking_legitimate","ordinary"} <= {r["category"] for r in train if r["label"]=="not_scam"}):
        raise ValueError("Training needs Egyptian Arabic, legitimate banking and ordinary negatives.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--scripts", type=Path, required=True)
    parser.add_argument("--workbook", type=Path)
    args = parser.parse_args()
    print(json.dumps(packet(args.destination, args.scripts, args.workbook), indent=2))
