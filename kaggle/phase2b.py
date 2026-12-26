"""Offline cohort validation, checkpointing and scoring for the Phase 2B notebook."""

from collections import Counter, defaultdict
from hashlib import sha256
import csv
import json
import math
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from experiments.audio.evaluate import edit_distance, words


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        out.write(data)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_stage(path, key, data):
    doc = dict(key=key, data=data, sha256=fingerprint([key, data]))
    atomic_write(path, json.dumps(doc, ensure_ascii=False, allow_nan=False, indent=2).encode())
    return doc


def read_stage(folder, previous, name, key):
    """Copy a verified previous-session stage only when all upstream inputs match."""
    target = folder / (name + ".json")
    candidates = [target] + ([previous / target.name] if previous else [])
    for path in candidates:
        if path.is_file():
            doc = json.loads(path.read_bytes())
            if doc["key"] != key or doc["sha256"] != fingerprint([key, doc["data"]]):
                raise ValueError(f"Incompatible or damaged stage: {path}")
            if path != target:
                atomic_write(target, path.read_bytes())
            return doc


def manifest(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fields = ("id", "path", "sha256", "split", "speaker", "family", "conversation", "rendition",
              "condition", "recipe", "authenticity", "fraud", "scenario", "reference", "license", "rights_ref", "source")
    seen, assignments, scripts, identities = set(), {}, {}, {}
    layouts, truth, generators, scenarios = defaultdict(dict), defaultdict(set), defaultdict(set), defaultdict(set)
    audio_hashes = set()
    for row in rows:
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in fields):
            raise ValueError("Missing manifest field or empty provenance.")
        uid, split, ref = row["id"], row["split"], words(row["reference"])
        auth, fraud, condition = row["authenticity"], row["fraud"], row["condition"]
        if (uid in seen or split not in {"validation", "test"} or not ref or row.get("public_cloud_ok") is not True
                or row.get("dialect") != "arz" or auth not in {"bonafide", "spoof"} or fraud not in {"scam", "not_scam"}
                or condition not in {"clean", "phone", "noisy_phone"}):
            raise ValueError(f"Invalid label, rights, ID or condition: {uid}")
        seen.add(uid)
        turn, terms = row.get("turn"), row.get("keywords")
        if type(turn) is not int or turn < 1 or not isinstance(terms, list):
            raise ValueError(f"Expected positive turn and keyword list: {uid}")
        if any(not isinstance(t, str) or not words(t) or not occurrences(ref, words(t)) for t in terms):
            raise ValueError(f"Keyword absent from reference: {uid}")
        if len({tuple(words(t)) for t in terms}) != len(terms):
            raise ValueError(f"Duplicate normalized keyword: {uid}")
        gen = row.get("generator")
        if (auth == "spoof" and (not isinstance(gen, str) or not gen.strip())) or (auth == "bonafide" and gen is not None):
            raise ValueError(f"Check voice origin: {uid}")
        audio = (path.parent / row["path"]).resolve()
        if (Path(row["path"]).is_absolute() or not audio.is_relative_to(path.parent.resolve())
                or audio.suffix.lower() not in {".wav", ".mp3"} or not audio.is_file()
                or not 0 < audio.stat().st_size <= 64 * 1024**2 or digest(audio) != row["sha256"]):
            raise ValueError(f"Missing, unapproved or changed audio: {uid}")
        if row["sha256"] in audio_hashes:
            raise ValueError(f"Repeated audio bytes: {uid}")
        audio_hashes.add(row["sha256"])
        for key in ("speaker", "family", "conversation"):
            group = (key, row[key])
            if assignments.setdefault(group, split) != split:
                raise ValueError(f"Cross-split {key}: {row[key]}")
        convo, rendition = row["conversation"], row["rendition"]
        script = (row["family"], fraud, row["scenario"])
        if scripts.setdefault(convo, script) != script:
            raise ValueError(f"Inconsistent conversation labels: {convo}")
        spoken = (tuple(ref), tuple(sorted(tuple(words(t)) for t in terms)))
        if scripts.setdefault((convo, turn), spoken) != spoken:
            raise ValueError(f"Unmatched script or keywords: {uid}")
        if identities.setdefault((convo, rendition), (auth, gen)) != (auth, gen):
            raise ValueError(f"Inconsistent rendition origin: {uid}")
        if identities.setdefault((convo, rendition, turn), row["speaker"]) != row["speaker"]:
            raise ValueError(f"Inconsistent speaker across channels: {uid}")
        slots = layouts[convo, rendition].setdefault(condition, set())
        if turn in slots:
            raise ValueError(f"Duplicate rendition turn: {uid}")
        slots.add(turn)
        truth[convo].add(auth)
        if gen:
            generators[split, fraud].add(gen)
        scenarios[split].add((fraud, row["scenario"]))
    for (convo, rendition), layout in layouts.items():
        turns = layout.get("clean", set())
        expected = {k[1] for k in scripts if isinstance(k, tuple) and k[0] == convo}
        if (set(layout) != {"clean", "phone", "noisy_phone"} or len(turns) < 2
                or turns != set(range(1, max(turns) + 1)) or turns != expected
                or any(s != turns for s in layout.values()) or truth[convo] != {"bonafide", "spoof"}):
            raise ValueError(f"Incomplete multi-turn matched voices/channels: {convo}/{rendition}")
        if identities[convo, rendition][0] == "bonafide" and len({identities[convo, rendition, t] for t in turns}) < 2:
            raise ValueError(f"Human conversation needs independent speaker turns: {convo}/{rendition}")
    by_split = defaultdict(list)
    for convo in truth:
        sequence = sorted((key[1], value[0]) for key, value in scripts.items()
                          if isinstance(key, tuple) and key[0] == convo)
        text = " ".join(word for _, tokens in sequence for word in tokens)
        grams = {text[i:i+4] for i in range(max(1, len(text)-3))}
        by_split[assignments["conversation", convo]].append((convo, grams))
    for a, first in by_split["validation"]:
        for b, second in by_split["test"]:
            if len(first & second) >= .70 * len(first | second):
                raise ValueError(f"Near-duplicate conversation across splits: {a}/{b}")
    for split in ("validation", "test"):
        if (len(generators[split, "scam"] & generators[split, "not_scam"]) < 2 or ("not_scam", "banking") not in scenarios[split]
                or not any(f == "scam" for f, _ in scenarios[split])
                or not any(r["keywords"] for r in rows if r["split"] == split)):
            raise ValueError(f"Missing generators, fraud, legitimate banking or keywords in {split}")
    return rows


def occurrences(sequence, phrase):
    return sum(sequence[i:i + len(phrase)] == phrase for i in range(len(sequence) - len(phrase) + 1))


def asr_metrics(rows):
    word_edits = char_edits = word_count = char_count = retained = expected = 0
    for row in rows:
        ref, hyp = words(row["reference"]), words(row["transcript"])
        a, b = "".join(ref), "".join(hyp)
        word_edits += edit_distance(ref, hyp)
        char_edits += edit_distance(a, b)
        word_count += len(ref)
        char_count += len(a)
        for term in row["keywords"]:
            phrase = words(term)
            n = occurrences(ref, phrase)
            expected += n
            retained += min(n, occurrences(hyp, phrase))
    return dict(clips=len(rows), word_edits=word_edits, reference_words=word_count, wer=word_edits/word_count,
                char_edits=char_edits, reference_chars=char_count, cer=char_edits/char_count,
                retained=retained, keyword_occurrences=expected, keyword_recall=retained/expected if expected else None)


def points(pairs):
    """Sweep distinct scores together. Larger scores always indicate the positive class."""
    counts = defaultdict(Counter)
    for score, positive in pairs:
        if not math.isfinite(score):
            raise ValueError("Nonfinite score")
        counts[score][positive] += 1
    positives = sum(c[True] for c in counts.values())
    negatives = sum(c[False] for c in counts.values())
    tp = fp = 0
    for threshold, counts_at_score in sorted(counts.items(), reverse=True):
        tp += counts_at_score[True]
        fp += counts_at_score[False]
        yield threshold, tp, fp, positives - tp, negatives - fp


def choose_threshold(pairs):
    if {label for _, label in pairs} != {True, False}:
        raise ValueError("Threshold selection requires both scoreable validation classes.")
    return max((2*tp/(2*tp+fp+fn), threshold) for threshold, tp, fp, fn, _ in points(pairs))[1]


def binary_metrics(pairs, threshold):
    if not math.isfinite(threshold) or any(not math.isfinite(score) for score, _ in pairs):
        raise ValueError("Nonfinite decision threshold or score")
    tp = sum(y and s >= threshold for s, y in pairs)
    fp = sum(not y and s >= threshold for s, y in pairs)
    fn = sum(y and s < threshold for s, y in pairs)
    tn = len(pairs) - tp - fp - fn
    area = equal = None
    if tp+fn and tn+fp:
        area, px, py = 0.0, 0.0, 0.0
        for _, hits, alarms, _, _ in points(pairs):
            x, y = alarms/(fp+tn), hits/(tp+fn)
            area += (x-px)*(y+py)/2
            if equal is None and x+y >= 1:
                weight = (1-px-py)/(x+y-px-py)
                equal = px + weight*(x-px)
            px, py = x, y
    return dict(scored=len(pairs), tp=tp, tn=tn, fp=fp, fn=fn, threshold=threshold,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None, roc_auc=area, eer=equal)


def pairs_for(rows, task):
    if task == "authenticity":
        return [(-r["bonafide_score"], r["authenticity"] == "spoof") for r in rows]
    return [(r["scam_probability"], r["fraud"] == "scam") for r in rows if r["scam_probability"] is not None]


def calibrate(split, detector, fraud):
    if split != "validation" or any(r["split"] != split for r in detector + fraud):
        raise ValueError("Calibration accepts validation measurements only.")
    return dict(authenticity=choose_threshold(pairs_for(detector, "authenticity")),
                fraud=choose_threshold(pairs_for([r for r in fraud if r["text_source"] == "asr"], "fraud")))


def evaluate(asr, detector, fraud, thresholds):
    summary = []
    for task, rows in (("asr", asr), ("authenticity", detector), ("fraud", fraud)):
        buckets = defaultdict(list)
        for row in rows:
            source = row.get("text_source", "audio")
            buckets[source, "all", "all"].append(row)
            for key in ("condition", "generator", "scenario", "authenticity"):
                buckets[source, key, row.get(key) or "human"].append(row)
        for (source, field, value), group in sorted(buckets.items()):
            if task == "asr":
                metrics = asr_metrics(group)
            else:
                pairs = pairs_for(group, task)
                metrics = binary_metrics(pairs, thresholds[task])
                metrics.update(total=len(group), abstained=len(group)-len(pairs), coverage=len(pairs)/len(group))
                if task == "fraud":
                    metrics["abstained_scam"] = sum(r["scam_probability"] is None and r["fraud"] == "scam" for r in group)
                    metrics["abstained_not_scam"] = metrics["abstained"] - metrics["abstained_scam"]
            times = sorted(r["inference_s"] for r in group)
            metrics.update(median_s=median(times), p95_s=times[math.ceil(.95*len(times))-1],
                           total_inference_s=sum(times))
            if task == "asr":
                metrics["rtf"] = sum(times)/sum(r["audio_s"] for r in group)
            elif task == "authenticity":
                metrics["cropped_turns"] = sum(r["audio_s"] > 64600/16000 for r in group)
            summary.append(dict(task=task, text_source=source, group=field, value=value, **metrics))
    return summary


def export_table(path, rows):
    from io import StringIO
    out = StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, out.getvalue().encode("utf-8"))
