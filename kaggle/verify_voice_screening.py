"""Verify the original metadata ZIP and build a private, decision-free review packet."""
from argparse import ArgumentParser
import base64
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import training_bundle
import verify_voice_acquisition as acquisition
from training import arvoice, quality, screening as sc
from training.data import digest, lines
from sada.modules.fraud_nlp.preprocessing import normalize_arabic

ARCHIVE = "11ee22d2ea06dcbda745dca133bf6cc2f0bfb856ec5aaf93f70c94e2f8b5d9b7"
CONTROL_ZIP = "e7b81662be588e0e82fe9fffc40ecdeb7c09fd3862da70f8b75091455564feec"
ROOT = training_bundle.HERE
DIST = ROOT/"dist"
BASE = DIST/"voice-v2"


def original(path):
    if path.stat().st_size != 71233 or digest(path) != ARCHIVE:
        raise ValueError("The original screening evidence ZIP is required.")
    with ZipFile(path) as z:
        if len(z.infolist()) != len(sc.FILES) or set(z.namelist()) != sc.FILES:
            raise ValueError("Unexpected archive inventory.")
        return {n:z.read(n) for n in sc.FILES}


def preserve(path, payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        with path.open("xb") as out:
            out.write(payload)
    if path.read_bytes() != payload:
        raise ValueError(f"Refusing to replace an existing artifact at {path}")


def verify(raw):
    folder = DIST/"source-archive"/sc.SOURCE
    source = folder/"sada-training-source.zip"
    encoded = (folder/"sada-training-source.b64.txt").read_bytes().strip()
    if digest(source) != sc.SOURCE or base64.b64decode(encoded,validate=True) != source.read_bytes():
        raise ValueError("Missing or modified original screening code.")
    records, summary = sc.metadata(raw)
    prior = BASE/"evidence"/acquisition.ARCHIVE/"sada-voice-acquisition-evidence.zip"
    acquisition.verify(prior,DIST/"source-archive"/arvoice.HOSTED_SOURCE/"sada-training-source.zip")
    controls = BASE/"sada-voice-controls.zip"
    if digest(controls) != CONTROL_ZIP:
        raise ValueError("Changed controls.")
    with ZipFile(prior) as a, ZipFile(controls) as b:
        if (a.read("review.jsonl")+b.read("review.jsonl") != raw["review.jsonl"]
                or not raw["quality.jsonl"].endswith(b.read("quality.jsonl"))
                or json.loads(raw["grants.template.json"]) !=
                {**json.loads(a.read("grants.template.json")), **json.loads(b.read("grants.template.json"))}):
            raise ValueError("Screen does not reproduce the two original input manifests.")
    codecs = sc.verify_media(BASE/"controls-packet",records[128:])
    reserved = DIST/"fraud-v2-review/reserved.jsonl"
    if digest(reserved) != quality.RESERVED:
        raise ValueError("Unexpected historical registry.")
    prior_rows = lines(reserved)
    if ({x["script"] for x in records} & {normalize_arabic(x["text"]) for x in prior_rows if x.get("text")}
            or {x["sha256"] for x in records} & {x.get("sha256") for x in prior_rows}):
        raise ValueError("Historical overlap.")
    pairs = sc.matched_pairs(records)
    status = Counter(map(sc.classify, pairs))
    flagged = Counter((r["split"],r["label"],r["generator"] or "recorded",
                       "short" if r["duration_s"]<1 else "long") for r in records if r["flags"])
    report = dict(archive_sha256=ARCHIVE, source_sha256=sc.SOURCE, receipt=sc.RECEIPT, stage_key=sc.KEY,
        receipt_file_sha256=sha256(raw["receipt.json"]).hexdigest(), prior_receipt=arvoice.HOSTED_RECEIPT,
        controls_archive_sha256=CONTROL_ZIP, metadata_payloads=6, receipt_recording_hashes_verified=len(records),
        local_waveforms_rechecked=sum(c["count"] for c in codecs), local_codecs=codecs,
        historical_registry_rows=len(prior_rows), unresolved_grants=len(json.loads(raw["grants.template.json"])),
        original=summary, technical_pass=len(records)-summary["technical_exceptions"],
        excluded_pairs=status["exclude_pair"], clean_pairs=len(pairs)-status["exclude_pair"],
        full_window_pairs=status["full_window_candidate"], partitions=sc.distributions(records),
        exceptions=[dict(split=s,label=l,source=g,duration=d,count=n) for (s,l,g,d),n in sorted(flagged.items())],
        training="NO-GO", operator_note="The hosted run restricted discovery to the current source dataset.")
    return records, report


def table(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


def packet(raw, records, report):
    pairs = sc.matched_pairs(records)
    # Fix the listening shortlist before inference. Use only training rows.
    grouped = Counter()
    shortlist = []
    ledger = []
    exceptions = []
    for pair in sorted(pairs,key=lambda p:sha256(p[0]["parent_id"].encode()).digest()):
        real, stock = pair
        disposition = sc.classify(pair)
        if (real["split"] == "train" and disposition == "full_window_candidate"
                and grouped[stock["generator"]] < 4):
            grouped[stock["generator"]] += 1
            shortlist.append(dict(recorded_id=real["id"], stock_id=stock["id"], engine=stock["generator"],
                recorded_path=real["path"], stock_path=stock["path"], text=real["text"],
                question="After rights and revision checks, confirm matching speech, speaker, intelligibility and channel.",
                observation=""))
        ledger.append(dict(split=real["split"], recorded=real["id"], stock=stock["id"], generator=stock["generator"],
                           recorded_s=real["duration_s"], stock_s=stock["duration_s"], disposition=disposition))
        for r, other in (pair,pair[::-1]):
            if r["flags"]:
                exceptions.append(dict(id=r["id"], split=r["split"], label=r["label"], speaker=r["speaker"],
                    generator=r["generator"] or "", seconds=r["duration_s"], rate=r["sample_rate"],
                    reason="under_1s" if r["duration_s"]<1 else "over_20s", paired_id=other["id"],
                    disposition=disposition))
    if len(shortlist) != 8 or len(grouped) != 2:
        raise ValueError("Insufficient paired training coverage for the planned review.")
    issues = [
        ("ArVoice ASC + Google", "Confirm applicable training and private Kaggle processing rights with attribution."),
        ("Google Standard-A", "Obtain publisher evidence for service revision and stock origin or replace this track."),
        ("Google WaveNet-B", "Obtain publisher evidence for service revision and stock origin or replace this track."),
        ("New sources", "Verify independent speakers, licensed stock engines, scripts, source balance and evaluation rights."),
    ]
    contents = {"01-source-questions.csv":table([dict(priority=i,source=s,question=q,evidence_ref="")
                for i,(s,q) in enumerate(issues,1)]), "02-training-listen.csv":table(shortlist),
                "pair-disposition.csv":table(ledger), "duration-exclusions.csv":table(exceptions),
                "screening.json":(json.dumps(report,indent=2,ensure_ascii=False)+"\n").encode(),
                "README.txt":("Private triage only. Resolve source questions first. Listen only if the rights, revisions "
                "and additional balanced cohort can be secured. Use the saved screen for playback. Leave excluded "
                "pairs out and keep validation and test sealed. The original ledger is included unchanged for provenance. "
                "Work on a separate copy. Each official row still requires real annotator and QA decisions. "
                "Do not upload this packet as a release.\n").encode()}
    contents.update({"original/"+n:v for n,v in raw.items()})
    contents["checksums.json"] = json.dumps({k:sha256(v).hexdigest() for k,v in contents.items()},sort_keys=True).encode()
    out = io.BytesIO()
    with ZipFile(out,"w") as z:
        for name,data in sorted(contents.items()):
            member = ZipInfo(name)
            member.create_system = 3
            z.writestr(member, data)
    return out.getvalue()


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    path=parser.parse_args().archive
    raw=original(path)
    records, report=verify(raw)
    preserve(BASE/"evidence"/ARCHIVE/"sada-voice-screening-evidence.zip",path.read_bytes())
    payload=packet(raw,records,report)
    target=BASE/"sada-voice-screening-review.zip"
    preserve(target,payload)
    report["private_packet_sha256"]=digest(target)
    preserve(ROOT.parent/"docs/evidence/voice-screening.json",(json.dumps(report,indent=2)+"\n").encode())
    print("Verified",report["receipt"],report["original"])
    print("Clean pairs",report["clean_pairs"],"full window pairs",report["full_window_pairs"],"admitted",report["original"]["admitted"])
    print(target,digest(target))


if __name__ == "__main__":
    main()
