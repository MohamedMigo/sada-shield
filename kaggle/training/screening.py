"""Close the hosted screen without turning a diagnostic into a dataset release."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
import json
from statistics import median

from .arvoice import HOSTED_RECEIPT
from .data import dump
from .quality import separate, SPLITS
from .stages import fingerprint, stage, verified
from .voice_qc import CONTROLS, ORIGINAL, duration_ok, inspect_rows
from sada.modules.fraud_nlp.preprocessing import normalize_arabic

SOURCE = "f19450ee36f780ad65269b3ebd98dbf981892a0bb0eb0d6776b93d8be24966ab"
REVIEW = "8da9dd26305d266d592287a4eda6f7f66ac78cb4308a983142377c288bc701de"
RECEIPT = "935c304562beb17940501aa843dab68fd5246db81a290fef778ca554b180180d"
KEY = fingerprint([SOURCE, HOSTED_RECEIPT, CONTROLS])
FILES = {"review.jsonl", "review.csv", "quality.jsonl", "quality-summary.json", "exceptions.jsonl",
         "grants.template.json", "receipt.json"}
# Allow a full natural 64,600-sample reference window too.
PILOT_SECONDS = 64600 / 16000


def matched_pairs(records):
    pairs = defaultdict(list)
    for r in records:
        pairs[r["parent_id"]].append(r)
    for pair in pairs.values():
        if (len(pair) != 2 or {r["label"] for r in pair} != {"bonafide", "spoof"}
                or any(pair[0][k] != pair[1][k] for k in ("split", "text", "family", "semantic_group"))):
            raise ValueError("Incomplete, mismatched or reassigned recording pair.")
        pair.sort(key=lambda r: r["label"])
    return list(pairs.values())


def classify(pair):
    if any(r["flags"] for r in pair):
        return "exclude_pair"
    if min(r["duration_s"] for r in pair) < PILOT_SECONDS:
        return "short_control_only"
    return "full_window_candidate"


def metadata(raw):
    """Pin both prior manifests and every item in the hosted stage inventory."""
    receipt = json.loads(raw["receipt.json"])
    items = receipt["files"]
    if (set(raw) != FILES or receipt["key"] != KEY or receipt["sha256"] != RECEIPT
            or fingerprint([KEY, items]) != RECEIPT
            or any(sha256(raw[n]).hexdigest() != items[n] for n in FILES - {"receipt.json"})
            or items["review.jsonl"] != REVIEW):
        raise ValueError("Unexpected hosted screen or damaged receipt payload.")
    chunks = raw["review.jsonl"].splitlines(keepends=True)
    if [sha256(b"".join(part)).hexdigest() for part in (chunks[:128], chunks[128:])] != [ORIGINAL, CONTROLS]:
        raise ValueError("The hosted source manifests changed.")
    rows = [json.loads(line) for line in chunks]
    checks = [json.loads(line) for line in raw["quality.jsonl"].splitlines()]
    grants = json.loads(raw["grants.template.json"])
    if (len(rows) != 192 or len({r["id"] for r in rows}) != 192
            or any(len({r[k] for r in group}) != 192 for group, k in
                   ((rows,"sha256"), (rows,"path"), (checks,"pcm_sha256"), (checks,"window_sha256")))
            or set(items) != {r["path"] for r in rows} | (FILES - {"receipt.json"})
            or set(grants) != {r["source"] for r in rows}
            or any(g[k] is not False for g in grants.values() for k in ("training_ok","evaluation_ok","kaggle_ok"))):
        raise ValueError("Unexpected recording inventory or grants.")
    records = []
    for r, q in zip(rows, checks, strict=True):
        flags = [] if duration_ok(q["duration_s"]) else ["duration"]
        if (items[r["path"]] != r["sha256"] or r["id"] != q["id"] or q["flags"] != flags
                or q["channels"] != 1 or q["clipped_fraction"] >= .001 or q["quiet_fraction"] >= .5
                or q["sample_rate"] not in (16000, 24000)
                or any(r[k] for k in ("decision","annotator","qa_reviewer"))):
            raise ValueError("Screening record mismatch.")
        records.append(dict(r, **q, script=normalize_arabic(r["text"])))
    separate(records, ("speaker","generator","parent_id","family","semantic_group","origin_ref","script"))
    pairs = matched_pairs(records)
    if (len({r["script"] for r in records}) != 96 or
            Counter(p[0]["split"] for p in pairs) != {"train":64,"validation":16,"test":16}):
        raise ValueError("Unexpected script or partition assignment.")
    exceptions = [q for q in checks if q["flags"]]
    summary = dict(screened=len(records), pending_review=len(records), admitted=0, review_sha256=REVIEW,
                   flags=dict(Counter(f for q in checks for f in q["flags"])), technical_exceptions=len(exceptions),
                   sample_rates=dict(Counter(str(q["sample_rate"]) for q in checks)),
                   labels=dict(Counter(r["label"] for r in rows)))
    if (json.loads(raw["quality-summary.json"]) != summary
            or exceptions != [json.loads(line) for line in raw["exceptions.jsonl"].splitlines()]):
        raise ValueError("Inconsistent technical exceptions or summary.")
    sheet = csv.DictReader(io.StringIO(raw["review.csv"].decode("utf-8-sig")))
    for entry, r in zip(sheet, sorted(records, key=lambda r: not r["flags"]), strict=True):
        if any(v != (",".join(r["flags"]) if k == "flags" else str(r.get(k) or "")) for k,v in entry.items()):
            raise ValueError("Review sheet changed.")
    return records, summary


def distributions(records):
    report = {}
    for split in SPLITS:
        part = [r for r in records if r["split"] == split]
        pairs = matched_pairs(part)
        clean = [p for p in pairs if classify(p) != "exclude_pair"]
        report[split] = dict(pairs=len(pairs), clean_pairs=len(clean),
            dispositions=dict(Counter(map(classify, pairs))),
            shorter_spoof_in_clean_pairs=sum(b["duration_s"] < a["duration_s"] for a,b in clean),
            clean_human_speakers=len({a["speaker"] for a,b in clean}),
            clean_generators=dict(Counter(b["generator"] for a,b in clean)),
            classes={})
        for label in ("bonafide","spoof"):
            rows = [r for r in part if r["label"] == label]
            report[split]["classes"][label] = dict(rows=len(rows),
                flagged=sum(bool(r["flags"]) for r in rows),
                median_seconds=round(median(r["duration_s"] for r in rows),6),
                median_quiet_fraction=round(median(r["quiet_fraction"] for r in rows),6),
                sample_rates=dict(Counter(str(r["sample_rate"]) for r in rows)))
    return report


def verify_media(folder, records):
    """Recheck actual media. Never infer a codec or byte verification from an extension."""
    import soundfile as sf
    codecs = Counter()
    stats = inspect_rows(folder, records)
    for r, q in zip(records, stats, strict=True):
        # Verify historical hashes separately from the new natural model input.
        if (any(q[k] != r[k] for k in ("id","duration_s","channels","sample_rate","pcm_sha256","flags"))
                or q["historical_window_sha256"] != r["window_sha256"]
                or any(abs(q[k]-r[k]) > 1e-6 for k in ("clipped_fraction","quiet_fraction"))):
            raise ValueError("Recomputed waveform differs from the hosted screen: "+r["id"])
        info = sf.info(str(folder/r["path"]))
        if info.format not in ("WAV", "WAVEX") or info.samplerate != q["sample_rate"] or info.channels != 1:
            raise ValueError("Inconsistent or unexpected codec header.")
        codecs[(r["split"],r["label"],info.format,info.subtype,info.samplerate)] += 1
    return [dict(split=s,label=l,container=f,codec=c,rate=rate,count=n)
            for (s,l,f,c,rate),n in sorted(codecs.items())]


def audit_saved(folder, expected):
    """Read-only diagnostic for the exact original screen. Never publishes a release lock."""
    from sada_runtime import WORK
    if any(p.is_symlink() for p in folder.rglob("*")) or verified(folder,KEY) != RECEIPT:
        raise ValueError("Attach the full, unchanged hosted screening stage, including both WAV directories.")
    records, summary = metadata({n:(folder/n).read_bytes() for n in FILES})
    key = fingerprint([expected, RECEIPT])
    def build(out):
        codecs = verify_media(folder, records)
        dump(out/"screen-audit.json", dict(summary, codec_by_class=codecs, partitions=distributions(records),
             screen_receipt=RECEIPT, audit_source=expected, training="NO-GO"))
    output = stage([WORK/"sada-training"], "screen-diagnostic", key, build)[0]
    print((output/"screen-audit.json").read_text(encoding="utf8"))
    print("Candidate diagnostic only. No release lock. Supply a separately approved release for training.")
    return output
