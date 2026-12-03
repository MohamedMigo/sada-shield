"""Offline evaluation of complete, versioned benchmark exports."""

import hashlib
import json
import math
from pathlib import Path

from experiments.audio import prepare
from experiments.audio.evaluate import edit_distance, words
from sada_models import REVISIONS
from sada_runtime import INPUT, WORK, export, require_kaggle


def number(value, *, positive=False):
    if type(value) not in (float, int) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError("Invalid measurement.")
    return value


def validate(doc, kind):
    if doc.get("kind") != kind or doc.get("schema") != 1 or not doc.get("run_id"):
        raise ValueError(f"Expected a version 1 {kind} export.")
    models = ("base", "small") if kind == "whisper" else ("aradf",)
    expected = {name: (digest, "bonafide") for name, digest in prepare.HUMAN.items()}
    if kind == "aradf":
        expected.update({name + ".wav": (entry[2], "spoof") for name, entry in prepare.SYNTH.items()})
    if doc["metadata"]["model_revisions"] != {m: REVISIONS[m] for m in models}:
        raise ValueError("Incompatible model revision.")
    pending = {(m, name) for m in models for name in expected}
    for row in doc["rows"]:
        model, name = row["model"], row["sample"]
        if (model, name) not in pending:
            raise ValueError("Duplicate or unexpected sample/model.")
        pending.remove((model, name))
        if row["revision"] != REVISIONS[model] or (row["sha256"], row["truth"]) != expected[name]:
            raise ValueError("Sample provenance or model revision mismatch.")
        for field in ("audio_s", "inference_s", "load_s"):
            number(row[field], positive=True)
    if pending:
        raise ValueError("Incomplete benchmark; missing expected samples.")


def summarize(asr, detector):
    validate(asr, "whisper")
    validate(detector, "aradf")
    if asr["metadata"]["source_sha256"] != detector["metadata"]["source_sha256"]:
        raise ValueError("Use the same versioned code bundle for both runs.")
    summary, references = [], {}
    for model in ("base", "small"):
        edits = tokens = 0
        elapsed = duration = 0.0
        for row in (r for r in asr["rows"] if r["model"] == model):
            reference, transcript = row["reference"], row["transcript"]
            if not isinstance(reference, str) or not words(reference) or not isinstance(transcript, str):
                raise ValueError("Missing reference or invalid hypothesis.")
            if references.setdefault(row["sample"], reference) != reference:
                raise ValueError("Reference differs between Whisper models.")
            ref = words(reference)
            edits += edit_distance(ref, words(transcript))
            tokens += len(ref)
            elapsed += row["inference_s"]
            duration += row["audio_s"]
        summary.append(dict(model=model, clips=len(prepare.HUMAN), edits=edits, reference_words=tokens,
                            wer=edits/tokens, inference_s=elapsed, audio_s=duration, rtf=elapsed/duration))
    tp = fp = tn = fn = 0
    scores = {"bonafide": [], "spoof": []}
    for row in detector["rows"]:
        truth, pred = row["truth"], row["predicted"]
        logits = [number(v) for v in row["logits"]]
        if len(logits) != 2 or pred != ("bonafide" if logits[1] > logits[0] else "spoof"):
            raise ValueError("Invalid detector class or logits.")
        score = number(row["bonafide_score"])
        if not math.isclose(score, logits[1], abs_tol=1e-5, rel_tol=1e-5):
            raise ValueError("Score differs from the publisher's class-1 logit.")
        scores[truth].append(score)
        tp += truth == pred == "spoof"
        tn += truth == pred == "bonafide"
        fp += truth == "bonafide" and pred == "spoof"
        fn += truth == "spoof" and pred == "bonafide"
    pairs = [int(h > s) + 0.5 * (h == s) for h in scores["bonafide"] for s in scores["spoof"]]
    count = len(detector["rows"])
    summary.append(dict(model="aradf", clips=count, positive_class="spoof", tp=tp, fp=fp, tn=tn, fn=fn,
                        accuracy=(tp+tn)/count, precision=tp/(tp+fp) if tp+fp else None,
                        recall=tp/(tp+fn), f1=2*tp/(2*tp+fp+fn), bonafide_auc=sum(pairs)/len(pairs),
                        inference_s=sum(row["inference_s"] for row in detector["rows"])))
    return summary


def evaluate(whisper_json, aradf_json):
    from sada_source import SHA256
    require_kaggle()
    documents, inputs = [], {}
    for kind, location in [("whisper", whisper_json), ("aradf", aradf_json)]:
        path = Path(location).resolve()
        if not (path.is_relative_to(INPUT.resolve()) or path.is_relative_to(WORK.resolve())):
            raise ValueError("Select the recorded JSON under Kaggle Input or Working.")
        if path.name != kind + ".json" or path.stat().st_size > 2_000_000:
            raise ValueError(f"Select the measured {kind}.json file (maximum 2 MB).")
        raw = path.read_bytes()
        doc = json.loads(raw)
        inputs[kind] = dict(run_id=doc["run_id"], sha256=hashlib.sha256(raw).hexdigest())
        documents.append(doc)
    summary = summarize(*documents)
    if documents[0]["metadata"]["source_sha256"] != SHA256:
        raise ValueError("Attach the code bundle used to produce the measurements.")
    return export("evaluation", dict(inputs=inputs, source_sha256=SHA256), summary)
