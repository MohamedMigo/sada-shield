"""Create an unsigned recording packet from the original Egyptian Arabic scripts."""

from collections import Counter
import csv
from pathlib import Path
import shutil

RIGHTS = ("slot", "speaker", "generator", "source", "license", "rights_ref", "attribution",
          "public_cloud_ok", "derivatives_ok", "release_ok")
ANNOTATION = ("id", "split", "family", "conversation", "scenario", "fraud", "rendition", "turn", "slot",
              "prompt", "reference", "keywords", "reviewer", "accepted")


def plan(scripts):
    with scripts.open(encoding="utf-8-sig", newline="") as f:
        cases = list(csv.DictReader(f, delimiter="\t"))
    ids = {f"D{i:02d}" for i in range(1, 21)}
    if len(cases) != 20 or len({r["family"] for r in cases}) != 20 or {r["conversation"] for r in cases} != ids:
        raise ValueError("Expected twenty distinct script families and conversation IDs.")
    rows = []
    for case in cases:
        if (case["split"] not in {"validation", "test"} or case["engine_slot"] not in {"A", "B"}
                or case["fraud"] not in {"scam", "not_scam"}):
            raise ValueError("Invalid script assignment.")
        for rendition in ("human", "tts"):
            for turn in range(1, 6):
                role = "caller" if turn % 2 else "receiver"
                voice = role if rendition == "human" else "engine-" + case["engine_slot"]
                uid = f"{case['conversation']}-{rendition}-{turn}"
                rows.append(dict(id=uid, split=case["split"], family=case["family"], conversation=case["conversation"],
                                 scenario=case["scenario"], fraud=case["fraud"], rendition=rendition, turn=turn,
                                 slot=f"{case['split']}-{voice}", prompt=case[f"turn{turn}"]))
    counts = Counter((r["split"], r["fraud"], r["rendition"]) for r in rows)
    if any(counts[s, f, v] != n for s, n in [("validation", 20), ("test", 30)]
           for f in ("scam", "not_scam") for v in ("human", "tts")):
        raise ValueError("Unbalanced clean-master design.")
    return rows


def packet(scripts, destination):
    rows = plan(scripts)
    destination.mkdir(parents=True, exist_ok=True)
    for name, fields, records in [
        ("annotations.csv", ANNOTATION, [dict(r, keywords="[]") for r in rows]),
        ("rights.csv", RIGHTS, [dict(slot=s) for s in sorted({r["slot"] for r in rows})]),
    ]:
        with (destination/name).open("x", encoding="utf-8-sig", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    kit = Path(__file__).resolve().parents[1] / "docs/phase-2b-kit"
    if args.destination.exists() and any(args.destination.iterdir()):
        parser.error("Select a new or empty destination to preserve recorded annotations.")
    packet(kit/"scenarios.tsv", args.destination)
    for name in ("scenarios.tsv", "recording-guide.md", "consent-ar.md", "manifest.template.json"):
        shutil.copyfile(kit/name, args.destination/name)
    (args.destination/"clean").mkdir(exist_ok=True)
