"""Private threshold experiment on independently reviewed Egyptian text. No model writes."""
import argparse
import json
import math

from scripts import evaluate_calls as calls
from scripts.phase8_calls import audit
from sada.modules.fraud_nlp import camel_infer as camel

TAXONOMY = {"attempt":"suspicious_request", "banking":"legitimate_service", "service":"legitimate_service",
            "warning":"warning", "information":"quotation", "everyday":"ordinary", "ambiguous":"uncertain"}


def select_threshold(split, rows):
    if split != "validation" or not rows or any(row["split"]!="validation" for row in rows):
        raise ValueError("Calibration requires validation predictions only")
    scored = [r for r in rows if r["score"] is not None and r["expected"] is not None]
    if {r["expected"] for r in scored}!={0,1} or any(not math.isfinite(r["score"]) or
            not 0<=r["score"]<=1 for r in scored):
        raise ValueError("Need both independently adjudicated validation classes")
    # Prespecified macro F1, then lower FPR, then higher cutoff.
    def quality(threshold):
        result = operating_point(scored,threshold)
        return result["macro_f1"], -result["fpr"], threshold
    return max({camel.THRESHOLD,1.0,*(r["score"] for r in scored)},key=quality)


def operating_point(rows, threshold):
    data = [dict(r,decision=None if r["score"] is None else int(r["score"]>=threshold)) for r in rows]
    result = calls.metrics(data)
    fn,tp = result["confusion"][1]
    return dict(result,threshold=threshold,fnr=fn/(fn+tp) if fn+tp else None)


def cohort(pin):
    path = calls.ROOT/"cohort.json"
    if not path.is_file() or calls.digest(path.read_bytes())!=pin:
        raise ValueError("Missing or altered approved cohort")
    rows = [calls.Case.model_validate(obj) for obj in json.loads(path.read_bytes())]
    aslc = [r.text for r in calls.load_aslc448(calls.API_ROOT/"data/aslc448/arabic_scam_dataset_complete.xlsx")]
    protected = calls.publisher_inputs((calls.ROOT/"vishguard.json").read_bytes(),aslc)
    probes = json.loads((calls.API_ROOT/"tests/call_probes.json").read_bytes())
    calls.validate(rows, calls.ROOT, aslc+[r[-1] for r in protected]+[p[-1] for p in probes])
    for r in rows:
        rights,review = [json.loads((calls.ROOT/"receipts"/p).read_bytes())
                         for p in (r.rights_receipt,r.review_receipt)]
        audit(r,rights,review)
        if (r.origin not in {"Egyptian conversation","defensive simulation"} or
                review.get("arz_verified") is not True or review.get("intent")!=TAXONOMY[r.category]
                or review.get("independent_authors") is not True or "vishguard" in r.source.casefold()):
            raise ValueError("Need independent Egyptian intent adjudication and author isolation")
    for split in ("validation","test"):
        intents = {TAXONOMY[r.category] for r in rows if r.split==split}
        if not set(TAXONOMY.values())-{"uncertain"} <= intents:
            raise ValueError("Each split requires all five resolved intent strata")
    return rows


def run(split, pin, lock_pin):
    rows = cohort(pin)
    folder = calls.ROOT/"phase9"/pin
    folder.mkdir(parents=True,exist_ok=True)
    lock = folder/"threshold.json"
    identity = dict(cohort=pin, revision=camel.REVISION, original=camel.THRESHOLD, baseline=calls.BASELINE,
                    selector="validation macro F1 / lower FPR / higher threshold",input="reference")
    if split=="test":
        if not lock.is_file() or calls.digest(lock.read_bytes())!=lock_pin:
            raise ValueError("Provide the independent validation lock SHA-256 before testing")
        frozen = json.loads(lock.read_bytes())
        if frozen["identity"]!=identity or not 0<=frozen["threshold"]<=1:
            raise ValueError("Wrong lock")
    elif split!="validation" or lock.exists():
        raise ValueError("Single validation freeze only")
    target = folder/(split+".json")
    if target.exists():
        raise ValueError("Split already assessed")
    model = calls.fraud_model_path()
    if calls.digest(model.read_bytes())!=calls.BASELINE:
        raise ValueError("Wrong TF-IDF baseline")
    inputs = [(r.id,r.category,r.origin,r.reference) for r in rows if r.split==split]
    engine = calls.workers(calls.settings())["camel"]
    try:
        results = calls.assess(inputs, calls.load_model(model), engine)
    finally:
        engine.close()
    values = [dict(r,split=split) for r in results[camel.MODEL]["rows"]]
    if split=="validation":
        frozen = dict(identity=identity,threshold=select_threshold(split,values))
    threshold = frozen["threshold"]
    report = dict(study=frozen, split=split, baseline=results[calls.MODEL_ID]["summary"],
                  original=operating_point(values,camel.THRESHOLD),validation_selected=operating_point(values,threshold),
                  by_intent={label:operating_point([r for r in values if TAXONOMY[r["category"]]==label],threshold)
                             for label in sorted({TAXONOMY[r["category"]] for r in values})})
    if split=="validation":
        with lock.open("xb") as out:
            out.write(json.dumps(frozen,sort_keys=True,allow_nan=False).encode())
    with target.open("xb") as out:
        out.write(json.dumps(report,allow_nan=False,indent=2).encode())
    print(target,"LOCK SHA-256",calls.digest(lock.read_bytes()))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split",choices=("validation","test"))
    cli.add_argument("--sha256",required=True)
    cli.add_argument("--lock")
    args = cli.parse_args()
    run(args.split,args.sha256,args.lock)
