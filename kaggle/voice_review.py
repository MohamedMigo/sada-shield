"""Join explicit human decisions to checked candidate IDs. Cannot grant rights or release a model."""
import argparse
import csv
from pathlib import Path
import json

import training_bundle
from training.data import lines, write_lines
from training.voice_qc import preserve_labels


def approved(folder):
    originals = lines(folder/"review.jsonl")
    preserve_labels(folder, originals)
    indexed = {r["id"]:r for r in originals}
    if len(indexed) != len(originals):
        raise ValueError("Duplicate original ID.")
    checks = {r["id"]:r["flags"] for r in lines(folder/"quality.jsonl")}
    with (folder/"review.csv").open(encoding="utf-8-sig",newline="") as stream:
        entries = list(csv.DictReader(stream))
    if (len(entries)!=len(indexed) or set(checks)!=set(indexed) or
            {e["id"] for e in entries}!=set(indexed)):
        raise ValueError("Expected one review and one technical result per candidate.")
    accepted = []
    for entry in entries:
        row = indexed[entry["id"]]
        if any(entry[k] != str(row.get(k) or "") for k in ("split","label","speaker","generator","path","text")):
            raise ValueError("Keep the original text, source, label and partition for "+row["id"])
        decision = entry["decision"].strip()
        if decision in ("","reject","skip","uncertain"):
            continue
        if decision != "approve":
            raise ValueError("Unknown review decision.")
        names = [entry[k].strip() for k in ("annotator","qa_reviewer")]
        flags = checks[row["id"]]
        if (not all(names) or names[0].casefold()==names[1].casefold() or
                set(flags)&{"duplicate","invalid_audio","duration"} or flags and not entry["quality_note"].strip()):
            raise ValueError("Unresolved review or technical issue for "+row["id"])
        revision = entry["generator_revision"].strip()
        if (row["label"]=="spoof" and not revision) or (row["generator_revision"] and revision!=row["generator_revision"]):
            raise ValueError("Supply verified generator provenance for "+row["id"])
        accepted.append(dict(row,annotator=names[0],qa_reviewer=names[1],decision=decision,
                             quality_note=entry["quality_note"].strip(),generator_revision=revision))
    pairs = {}
    for row in accepted:
        pairs.setdefault(row["parent_id"], []).append(row)
    return [r for r in accepted if len(pairs[r["parent_id"]])==2 and
            {item["label"] for item in pairs[r["parent_id"]]}=={"bonafide","spoof"}]


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review",type=Path)
    args=parser.parse_args()
    rows=approved(args.review)
    target=args.review/"audio.jsonl"
    if not rows or target.exists():
        raise SystemExit("No complete reviewed pairs or output already exists. No files written.")
    write_lines(target, rows)
    print(f"Selected {len(rows)} rows from complete reviewed pairs. Rights and release checks still required.")
