"""Private Phase 8 audit before using the existing independent evaluation runner."""
import argparse
from collections import Counter
import json
import re
from typing import get_args

from sada.config import API_ROOT
from sada.modules.fraud_nlp.context import evidence
from sada.modules.fraud_nlp.dataset import load_aslc448
from .evaluate_calls import ROOT, Case, digest, validate


def audit(row, rights, review):
    # 'validate' checks the two actual receipt file digests and split groups.
    for receipt in (rights, review):
        if (receipt.get("recording") != row.recording or receipt.get("case") != row.id
                or receipt.get("approved") is not True):
            raise ValueError("Receipt missing approval or belongs to a different incident")
    if (rights.get("local_evaluation") is not True or rights.get("origin") != row.origin
            or rights.get("source") != row.source or rights.get("speakers") != row.speakers
            or rights.get("redacted") is not True):
        raise ValueError("Check recording provenance and local permissions")
    if row.origin in {"Egyptian conversation","defensive simulation"} and rights.get("all_party_consent") is not True:
        raise ValueError("Missing participant authorization")
    if (review.get("reference_sha256") != digest(row.reference.encode())
            or review.get("category") != row.category or review.get("family") != row.family
            or review.get("split") != row.split or review.get("overlap_cleared") is not True
            or review.get("blind") is not True):
        raise ValueError("Reference, adjudication or overlap check unresolved")
    ids = {s.strip().casefold() for s in row.speakers}
    decisions = review.get("annotations", [])
    if len(decisions) != 2:
        raise ValueError("Two blind annotations required")
    dispute = any(d.get("category") != row.category or
                  d.get("reference_sha256") != review["reference_sha256"] for d in decisions)
    if dispute:
        resolution = review.get("resolution") or {}
        if (resolution.get("category") != row.category or
                resolution.get("reference_sha256") != review["reference_sha256"]):
            raise ValueError("Independent adjudication required")
        decisions = [*decisions, resolution]
    for decision in decisions:
        name = decision.get("reviewer","").strip().casefold()
        if (not name or name in ids or decision.get("category") not in get_args(Case.model_fields["category"].annotation)
                or not re.fullmatch("[0-9a-f]{64}", decision.get("reference_sha256",""))):
            raise ValueError("Missing or non-independent review")
        ids.add(name)


def run(pin, split):
    raw = (ROOT/"cohort.json").read_bytes()
    if digest(raw) != pin:
        raise ValueError("Use the SHA-256 signed off before scoring")
    rows = [Case.model_validate(obj) for obj in json.loads(raw)]
    known = load_aslc448(API_ROOT/"data/aslc448/arabic_scam_dataset_complete.xlsx")
    validate(rows, ROOT, [x.text for x in known])
    for row in rows:
        audit(row, *(json.loads((ROOT/"receipts"/key).read_bytes())
                     for key in (row.rights_receipt, row.review_receipt)))
    counts = Counter((r.split,r.origin,r.channel) for r in rows)
    print("Eligible by split, origin and channel", dict(counts))
    if split:
        selected = [row for row in rows if row.split == split]
        if not selected:
            raise ValueError("Empty evaluation split")
        # Do not print dialogue or any identifiers. Report abstentions explicitly.
        for field in ("reference", "asr"):
            table = Counter()
            for row in selected:
                text = getattr(row, field)
                cue = evidence(text).category if text else "missing"
                table[(row.origin,row.channel,row.category,cue)] += 1
            print(split, field, "context rules", dict(table))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--score", choices=("validation","test"))
    opts = cli.parse_args()
    run(opts.sha256, opts.score)
