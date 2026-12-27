"""Diagnostic only. Execute from apps/api with installed, pinned local CPU models."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

from sada.audio.persistent import workers
from sada.modules.fraud_nlp import context_nlp as ctx
from sada.modules.fraud_nlp import context, camel_infer, model
from sada.schemas import FraudPrediction

HERE = Path(__file__).resolve().parent
CHALLENGE = "5a2a05c721e991fdb941efbc035e932cf637773c7af8e620277195a5371af4d8"
BASELINE = "ce8a7162dd6fcad07219720fbff61ebc3440308188c8e05bcedb0037e67622c0"
SYSTEMS = ("tfidf","camel","rules","combined")


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def load_rows():
    path = HERE/"challenge.csv"
    if digest(path) != CHALLENGE:
        raise ValueError("Frozen challenge bytes changed")
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len({r["text"] for r in rows}) != 96 or len(rows) != 96:
        raise ValueError("Unexpected diagnostic cohort")
    return rows


def ratio(a, b):
    return a/b if b else None


def summary(rows, system):
    binary = [r for r in rows if r["expected"] != "review"]
    covered = [r for r in binary if r[system] != "review"]
    tn, fp, fn, tp = (sum(r["expected"] == ref and r[system] == label for r in covered)
                      for ref in ("other","risk") for label in ("other","risk"))
    positive = ratio(2*tp, 2*tp+fp+fn)
    negative = ratio(2*tn, 2*tn+fn+fp)
    lat = sorted(r[system+"_ms"] for r in rows)
    ambiguous = [r for r in rows if r["expected"] == "review"]
    pairs = {r["pair"] for r in rows if r["pair"]}
    return dict(binary_n=len(binary), decisions=len(covered), coverage=len(covered)/len(binary),
        abstention_rate=1-len(covered)/len(binary), all_abstained=sum(r[system]=="review" for r in rows),
        ambiguous_n=len(ambiguous), ambiguous_abstained=sum(r[system]=="review" for r in ambiguous),
        accuracy=ratio(tp+tn,len(covered)), precision=ratio(tp,tp+fp), recall=ratio(tp,tp+fn),
        f1=positive, macro_f1=(positive+negative)/2 if None not in (positive,negative) else None,
        false_positives=fp, false_negatives=fn, confusion_matrix=[[tn,fp],[fn,tp]],
        mean_ms=mean(lat), p95_ms=lat[math.ceil(.95*len(lat))-1],
        pair_count=len(pairs), both_correct=sum(all(r[system]==r["expected"] for r in rows if r["pair"]==p) for p in pairs),
        errors=[r["id"] for r in covered if r[system]!=r["expected"]])


def label(status):
    return {"High Risk":"risk","Suspicious":"risk","No Clear Fraud Indicators":"other",
            "Review Required":"review"}[status]


def run(row, pipeline, worker):
    text = row["text"]
    start = perf_counter()
    try:
        pred = FraudPrediction(**model.predict_text(pipeline,text))
    except ValueError:
        if pipeline["tfidf"].transform([text]).nnz:
            raise
        pred = None
    tf_end = perf_counter()
    camel, _ = worker.invoke(text)
    cam_end = perf_counter()
    if camel.execution != "live" or sha256(text.encode()).hexdigest() != camel.text_sha256:
        raise ValueError("Expected fresh, matching CAMeLBERT inference")
    begin = perf_counter()
    reading = ctx.analyze_context(text)
    parsed = perf_counter()
    standalone = ctx.decide(reading)
    rules_end = perf_counter()
    features = ctx.lexical(pipeline, text, pred, tf_end-start)
    final = ctx.decide(reading, features, camel.label)
    end = perf_counter()
    # Combined uses the same two measured inferences and parse, excluding
    # the extra standalone rule decision and the evaluator's digest assertion.
    return dict(**row, tfidf="review" if not pred else "risk" if pred.label=="scam" else "other",
        tfidf_score=pred.scam_probability if pred else None, tfidf_ms=1000*(tf_end-start),
        camel="risk" if camel.label=="scam" else "other", camel_score=camel.score,
        camel_ms=1000*(cam_end-tf_end), rules=label(standalone.status), rules_ms=1000*(rules_end-begin),
        combined=label(final.status), combined_ms=1000*((cam_end-start)+(parsed-begin)+(end-rules_end)),
        status=final.status, context=reading.category, rule_ids="|".join(sorted({s.rule for s in reading.spans})),
        weak=features.weak, known=features.known, tokens=features.tokens, agreement=final.agreement)


def main(out):
    rows = load_rows()
    baseline = Path("data/models/fraud-baseline.joblib")
    if digest(baseline) != BASELINE:
        raise ValueError("Supply the verified original baseline file")
    if any((out/p).exists() for p in ("summary.json","predictions.csv")):
        raise FileExistsError("Use a new output directory to preserve measurements.")
    pipeline = model.load_model(baseline)
    worker = workers({})["camel"]
    try:
        run({"text":"موعد الطبيب غدا"}, pipeline, worker)
        results = [run(r,pipeline,worker) for r in rows]
    finally:
        worker.close()
    compared = [r for r in results if r["agreement"]!="unavailable"]
    n = sum(r["agreement"]=="disagree" for r in compared)
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), device="CPU, warm, serial",
        purpose="AI-authored diagnostic. No real-call or independent validation claim.",
        challenge_sha256=CHALLENGE, baseline_sha256=BASELINE, tfidf_threshold=0.5,
        camel_revision=camel_infer.REVISION, camel_threshold=camel_infer.THRESHOLD,
        rules_sha256=digest(ctx.__file__), lexicon_sha256=digest(context.__file__),
        n=len(rows), compared=len(compared), disagreements=n, disagreement_rate=ratio(n,len(compared)),
        systems={s:summary(results,s) for s in SYSTEMS})
    out.mkdir(exist_ok=True, parents=True)
    with (out/"predictions.csv").open("x",encoding="utf8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    report["predictions_sha256"] = digest(out/"predictions.csv")
    with (out/"summary.json").open("x",encoding="utf8",newline="\n") as f:
        json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    print("Measured",len(rows),"rows in",out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out)
