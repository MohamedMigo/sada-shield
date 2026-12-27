"""Signal checks are triage only. They never establish authenticity, rights or approvals."""
from collections import Counter
import csv
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
import shutil

from .data import digest, dump, lines, write_lines

ORIGINAL = "17be6e64fa6f9ec6a4ff70d8820c802a3c0b57992cae9d3acf531c30d8c69a34"
CONTROLS = "5ea686136da47dc9f9c16b06fd9b447ec220d61a67eff929a95a6acbaf668166"
CONTROL_GRANTS = "26e03881768bfdac2ab7f54115bed0328ef80bd1cb39faf961f4fcfa8472852d"
RATE = 16000
WINDOW = 4 * RATE


def duration_ok(seconds):
    return 1 <= seconds <= 20


def preserve_labels(folder, rows):
    """Known candidates may be excluded, never relabeled or reassigned."""
    def group(row):
        if row["source"] == "mbzuai-arvoice-asc" or row["id"].startswith("arvoice-"):
            return ORIGINAL
        if row["source"].startswith(("ll-","stock-")) or row["id"].startswith("ll-"):
            return CONTROLS
        return None

    for lock in (ORIGINAL, CONTROLS):
        selected = [r for r in rows if group(r) == lock]
        if not selected:
            continue
        originals = [r for r in lines(folder/"review.jsonl") if group(r) == lock]
        raw = "".join(json.dumps(r,sort_keys=True,ensure_ascii=False)+"\n" for r in originals)
        if sha256(raw.encode()).hexdigest() != lock:
            raise ValueError("Supply the unchanged original candidate review manifest.")
        index = {r["id"]:r for r in originals}
        selected_ids = {r["id"] for r in selected}
        selected_parents = {r["parent_id"] for r in selected}
        if any(r["id"] not in selected_ids for r in originals if r["parent_id"] in selected_parents):
            raise ValueError("Keep complete original recording pairs or exclude both members.")
        for row in selected:
            orig = index.get(row["id"])
            if not orig or any(row.get(k) != value for k,value in orig.items()
                               if k not in ("decision","annotator","qa_reviewer")
                               and not (k=="generator_revision" and not value)):
                raise ValueError("Changed publisher provenance, label, recording or partition.")


def decode(path, checksum):
    """One decode and anti-aliased rate conversion for QC, extraction and evaluation."""
    import warnings
    import numpy as np
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    if not path.is_file() or not 0 < path.stat().st_size <= 32*2**20 or digest(path) != checksum:
        raise ValueError("Missing, oversized or changed recording.")
    if path.suffix.lower() == ".wav":
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Reached EOF prematurely.*")
            try:
                rate, samples = wavfile.read(path)
            except wavfile.WavFileWarning as exc:
                raise ValueError("Truncated WAV.") from exc
        if samples.dtype.kind == "u":
            samples = (samples.astype("float32")-128)/128
        elif samples.dtype.kind == "i":
            samples = samples.astype("float32") / float(2**(8*samples.dtype.itemsize-1))
    elif path.suffix.lower() == ".flac":
        import soundfile as sf
        with sf.SoundFile(path) as stream:
            if stream.format != "FLAC" or len(stream) > 60*96000 or stream.channels > 2:
                raise ValueError("Invalid or oversized FLAC.")
            rate, samples = stream.samplerate, stream.read(dtype="float32")
    else:
        raise ValueError("Expected a WAV or FLAC recording.")
    channels = 1 if samples.ndim == 1 else samples.shape[1]
    if not (8000 <= rate <= 96000 and channels in (1,2) and 0.2 <= len(samples)/rate <= 60
            and np.isfinite(samples).all()):
        raise ValueError("Invalid duration, sample rate, channel count or samples.")
    clipped = float(np.mean(np.abs(samples) >= .999))
    mono = samples.astype("float32")
    if channels == 2:
        mono = mono.mean(axis=1)
    divisor = gcd(rate, RATE)
    signal = resample_poly(mono,RATE//divisor,rate//divisor)
    if not np.isfinite(signal).all() or np.ptp(signal[:WINDOW]) < 1e-5 or np.ptp(mono[:4*rate]) < 1e-5:
        raise ValueError("Silent or constant model input.")
    return signal, rate, channels, len(samples)/rate, clipped


def measure(path, checksum):
    import numpy as np
    signal, rate, channels, duration, clipped = decode(path, checksum)
    pcm = np.rint(np.clip(signal,-1,1)*32767).astype("<i2")
    frames = signal[:len(signal)//320*320].reshape(-1,320)
    quiet = float(np.mean(np.mean(frames**2,axis=1) < 10**(-45/10)))
    flags = []
    if not duration_ok(duration):
        flags.append("duration")
    if clipped >= .001:
        flags.append("clipping")
    if quiet >= .5:
        flags.append("silence")
    if rate < 16000:
        flags.append("low_rate")
    # Retain the historical repeat-window collision check for evidence and
    # duplicate detection only. No extended signal is produced for the model.
    legacy = sha256()
    for i in range(0, WINDOW, len(pcm)):
        legacy.update(pcm[:WINDOW-i].tobytes())
    return dict(duration_s=round(duration,6), sample_rate=rate, channels=channels,
                clipped_fraction=round(clipped,6), quiet_fraction=round(quiet,6),
                pcm_sha256=sha256(pcm.tobytes()).hexdigest(),
                window_sha256=sha256(pcm[:WINDOW].tobytes()).hexdigest(),
                historical_window_sha256=legacy.hexdigest(), flags=flags)


def inspect_rows(folder, rows, *, triage_only=False):
    seen, results = {}, []
    for row in rows:
        path = (folder/row["path"]).resolve()
        if Path(row["path"]).is_absolute() or not path.is_relative_to(folder.resolve()):
            raise ValueError("Audio path outside cohort.")
        try:
            stats = measure(path,row["sha256"])
        except (ValueError, OSError, EOFError, RuntimeError) as error:
            if not triage_only:
                raise
            results.append(dict(id=row["id"],flags=["invalid_audio"],reason=str(error)))
            continue
        entry = dict(id=row["id"],**stats)
        results.append(entry)
        for field in ("sha256","pcm_sha256","window_sha256","historical_window_sha256"):
            key = (field,row["sha256"] if field=="sha256" else stats[field])
            other = seen.setdefault(key,entry)
            if other is not entry:
                for item in (other,entry):
                    if "duplicate" not in item["flags"]:
                        item["flags"].append("duplicate")
    return results


def triage(folder, rows):
    stats = inspect_rows(folder,rows,triage_only=True)
    flagged = [s for s in stats if s["flags"]]
    write_lines(folder/"quality.jsonl",stats)
    write_lines(folder/"exceptions.jsonl",flagged)
    fields = ["id","split","label","speaker","generator","path","text","flags","generator_revision",
              "quality_note","annotator","qa_reviewer","decision"]
    with (folder/"review.csv").open("w",encoding="utf-8-sig",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        for row, result in sorted(zip(rows,stats,strict=True),key=lambda pair:not pair[1]["flags"]):
            writer.writerow(dict(row,flags=",".join(result["flags"])))
    summary = dict(screened=len(rows),flags=dict(Counter(f for s in stats for f in s["flags"])),
                   technical_exceptions=len(flagged),pending_review=len(rows),admitted=0,
                   labels=dict(Counter(r["label"] for r in rows)), sample_rates=dict(Counter(s["sample_rate"] for s in stats if "sample_rate" in s)),
                   review_sha256=digest(folder/"review.jsonl"))
    dump(folder/"quality-summary.json",summary)
    return summary


def screen(source, expected, original, controls, previous):
    from sada_runtime import require_kaggle, WORK
    from .arvoice import hosted_rows, HOSTED_RECEIPT
    from .runtime import mounted, validate_source
    from .stages import stage, fingerprint
    from .quality import separate
    from sada.modules.fraud_nlp.preprocessing import normalize_arabic

    require_kaggle()
    validate_source(source,expected)
    original = mounted(original)
    groups = [(original,hosted_rows(original,expected))]
    if controls:
        folder = mounted(controls)
        if digest(folder/"review.jsonl") != CONTROLS or digest(folder/"grants.template.json") != CONTROL_GRANTS:
            raise ValueError("Unverified control manifest.")
        groups.append((folder,lines(folder/"review.jsonl")))
    rows = [row for _,records in groups for row in records]
    if len({r["id"] for r in rows}) != len(rows) or len({r["path"] for r in rows}) != len(rows):
        raise ValueError("Conflicting identifiers or recording paths.")
    if any(any(r.get(k) for k in ("decision","annotator","qa_reviewer")) for r in rows):
        raise ValueError("Screen raw candidates before human decisions.")
    separate([dict(r,script=normalize_arabic(r["text"])) for r in rows],
             ("speaker","generator","parent_id","family","semantic_group","origin_ref","script"))
    roots = [WORK/"sada-training",*(mounted(p) for p in previous)]
    key = fingerprint([expected,HOSTED_RECEIPT,CONTROLS if controls else None])

    def collect(out):
        grants = {}
        for base,records in groups:
            for name,record in json.loads((base/"grants.template.json").read_bytes()).items():
                if name in grants or any(record.get(k) is not False for k in ("training_ok","evaluation_ok","kaggle_ok")):
                    raise ValueError("Supply unapproved, distinct grant templates.")
                grants[name] = record
            for row in records:
                rel = Path(row["path"])
                src = (base/rel).resolve()
                if (rel.is_absolute() or len(rel.parts)!=2 or rel.parts[0] not in ("audio","controls")
                        or not src.is_relative_to(base) or not src.is_file()
                        or src.stat().st_size > 32*2**20 or digest(src)!=row["sha256"]):
                    raise ValueError("Unexpected recording or SHA-256 mismatch.")
                (out/rel).parent.mkdir(exist_ok=True)
                shutil.copyfile(src,out/rel)
        dump(out/"grants.template.json",grants)
        write_lines(out/"review.jsonl",rows)
        triage(out,rows)
    return stage(roots,"screen_audio",key,collect)[0]
