"""Immutable historical benchmark inputs, split identity and paired scoring helpers."""
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from .data import ASLC_HASH, ASLC_TRAIN, digest
from .models import BASELINE_HASH, pr_metrics
from .stages import fingerprint

WORKBOOK_NAME = "arabic_scam_dataset_complete.xlsx"
BASELINE_NAME = "fraud-baseline.joblib"
SOURCE = {
    "title": "Arabic Scam and Legitimate Call Conversation Dataset (ASLC-448)",
    "author": "Mohammed Tawfik", "version": 5, "doi": "10.17632/p384bgyzz3.5",
    "url": "https://data.mendeley.com/datasets/p384bgyzz3/5",
    "methodology": "https://doi.org/10.7717/peerj-cs.3985",
    "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "changes": "Text workbook only; frozen SADA Phase 1A split and original publisher labels.",
    "workbook_sha256": ASLC_HASH,
}
LABELS = ("not_scam", "scam")
SPLIT_HASH = "021c78fd3f6c91dc492fa5504f2ab93f36767254024c92cbe6c4b009ba32951a"
ORIGINAL_ORDER_HASH = "c0fe02a274858296f6e7757c2a0445ad58fc16a43402a8cf4b3ef28707485a5c"
# Bit i-1 denotes CONV_i. Extracted from the SHA-pinned Phase 1A joblib split_ids.
VALIDATION_MASK = int("882084221104088120488410842021202084821088208411104420941082120c11082220480a0844084111101204820a0441208810812082",16)
ROW_HASH = {
    "train": "efbe6e0dc7ad559d2686b68cb6790a7e967ed0f26acd042f3242cf707f9704f6",
    "validation": "089509c7c9d819a5c41b7676e7cc69896ba88cfbeaf793a4134d1b8b8d2cbe37",
    "test": "a5235cf6b9ca04aa1733d426131be132253bf9e26d771be21824e0a00dd1d6a5",
}


def split_ids():
    universe = {f"CONV_{i:04d}" for i in range(1,449)}
    val = {f"CONV_{i:04d}" for i in range(1,449) if VALIDATION_MASK & (1 << (i-1))}
    ids = dict(train=sorted(ASLC_TRAIN), validation=sorted(val), test=sorted(universe-ASLC_TRAIN-val))
    if fingerprint(ids)!=SPLIT_HASH:
        raise ValueError("Historical partition membership changed.")
    return ids


def verify_rows(rows, split):
    if fingerprint(rows)!=ROW_HASH[split]:
        raise ValueError(f"Historical {split} IDs, raw conversations or original labels changed.")
    return rows


def workbook_parts(workbook):
    from sada.modules.fraud_nlp.dataset import duplicate_groups, load_aslc448
    examples = load_aslc448(workbook)
    ids = split_ids()
    by_id = {r.id:r for r in examples}
    if len(examples)!=448 or set(by_id)!=set().union(*ids.values()):
        raise ValueError("ASLC input does not cover exactly the 448 frozen IDs.")
    parts = {split:verify_rows([dict(id=i,text=by_id[i].text,label=by_id[i].label,split=split) for i in keys],split)
             for split,keys in ids.items()}
    unique,groups = duplicate_groups(examples)
    owner = {i:split for split,keys in ids.items() for i in keys}
    membership = {}
    for row,group in zip(unique,groups,strict=True):
        if membership.setdefault(group,owner[row.id])!=owner[row.id]:
            raise ValueError("Near-duplicate family crosses a historical partition.")
    sizes = Counter(groups)
    audit = dict(source=SOURCE,split_sha256=SPLIT_HASH,baseline_sha256=BASELINE_HASH,row_sha256=ROW_HASH,
                 class_counts={s:dict(Counter(r["label"] for r in rows)) for s,rows in parts.items()},
                 exact_duplicates=len(examples)-len(unique),groups=len(sizes),
                 near_duplicate_families=sum(n>1 for n in sizes.values()),char4_jaccard_cutoff=0.70,
                 training_input="full_conversation only")
    return parts,audit


def original_pipeline(path):
    import joblib
    from sada.modules.fraud_nlp.model import load_model
    if digest(path)!=BASELINE_HASH:
        raise ValueError("Baseline checksum mismatch before deserialization.")
    pipeline = load_model(path)  # also checks scikit-learn version and expected classes
    report = joblib.load(path)["report"]
    if (report["dataset_sha256"]!=ASLC_HASH or fingerprint(report["split_ids"])!=ORIGINAL_ORDER_HASH
            or {k:sorted(v) for k,v in report["split_ids"].items()}!=split_ids()):
        raise ValueError("The Phase 1A artifact has different benchmark membership.")
    return pipeline


def baseline_predictor(pipeline):
    def predict(row):
        features = pipeline["tfidf"].transform([row["text"]])
        if features.nnz==0:
            return None,None
        lr = pipeline["lr"]
        return str(lr.predict(features)[0]),float(lr.predict_proba(features)[0,1])
    return predict


def measure(rows, predict, warmup, sync=None):
    predict(warmup)
    records = []
    for r in rows:
        if sync:
            sync()
        start = perf_counter_ns()
        label,score = predict(r)
        if sync:
            sync()
        records.append(dict(id=r["id"],label=label,score=score,ms=(perf_counter_ns()-start)/1e6))
    return records


def summarize(rows, predictions):
    if not rows or [r["id"] for r in predictions]!=[r["id"] for r in rows]:
        raise ValueError("Expected one prediction per paired benchmark ID in original evaluation order.")
    matrix = [[0,0],[0,0]]
    ranked = []
    for r,p in zip(rows,predictions,strict=True):
        if p["label"] is None and p["score"] is None:
            continue
        if p["label"] not in LABELS or not isinstance(p["score"],(float,int)) or not 0<=p["score"]<=1:
            raise ValueError("Invalid prediction or score.")
        matrix[LABELS.index(r["label"])][LABELS.index(p["label"])]+=1
        ranked.append((p["score"],r["label"]=="scam"))
    (tn,fp),(fn,tp) = matrix
    n = len(ranked)
    def ratio(a,b):
        return a/b if b else None
    ms = sorted(p["ms"] for p in predictions)
    if any(not isfinite(t) or t<0 for t in ms):
        raise ValueError("Invalid measurement.")
    return dict(rows=len(rows),scored=n,abstained=len(rows)-n,coverage=n/len(rows),
                accuracy=ratio(tp+tn,n),precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),
                macro_f1=((ratio(2*tp,2*tp+fp+fn) or 0)+(ratio(2*tn,2*tn+fp+fn) or 0))/2 if n else None,
                matrix_order=list(LABELS),confusion_matrix=matrix,**pr_metrics(ranked),
                latency_ms=dict(batch=1,n=len(ms),mean=mean(ms),p50=median(ms),p95=ms[(95*len(ms)+99)//100-1]))


def local_check(workbook,baseline):
    """CPU-only validation of historical inputs and the original validation benchmark."""
    import platform
    parts,audit = workbook_parts(Path(workbook))
    model = original_pipeline(baseline)
    predictions = measure(parts["validation"],baseline_predictor(model),parts["train"][0])
    return dict(**audit,baseline_validation=summarize(parts["validation"],predictions),
                cpu=platform.processor(),baseline_file_bytes=Path(baseline).stat().st_size)
