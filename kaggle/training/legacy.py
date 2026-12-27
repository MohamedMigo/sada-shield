"""Explicit Kaggle experiment using only the frozen Phase 1A benchmark."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from sada_runtime import require_kaggle, INPUT
from .data import ASLC_HASH, digest, dump, write_lines
from .legacy_data import BASELINE_HASH, BASELINE_NAME, SOURCE, SPLIT_HASH, WORKBOOK_NAME, split_ids, workbook_parts
from .legacy_worker import RECIPE, locked_threshold
from .runtime import mounted, run_worker, worker
from .source_bundle import validate_source
from .stages import fingerprint, locate, stage

MODES = ("legacy_prepare","legacy_train","legacy_evaluate","legacy_export")
ROOT = Path("/kaggle/working/sada-legacy-aslc")


def attachment(value,filename,expected):
    if value:
        path=mounted(value)
    else:
        hits=list(INPUT.rglob(filename))
        if len(hits)!=1:
            raise ValueError(f"Attach exactly one {filename} or enter its explicit mounted path.")
        path=mounted(hits[0])
    if not path.is_file() or digest(path)!=expected:
        raise ValueError(f"Incorrect historical attachment: {filename}")
    return path


def prepare(workbook,out):
    parts,audit=workbook_parts(workbook)
    for split in ("train","validation"):
        write_lines(out/(split+".jsonl"),parts[split])
    dump(out/"split-ids.json",split_ids())
    dump(out/"audit.json",audit)


def prior(roots,name,key):
    path,stamp=locate(roots,name,key)
    if path is None:
        raise ValueError(f"Missing verified {name}. Run its earlier stage or mount its saved output.")
    return path,stamp


def export(out,prepared,epochs,evaluated,source_hash):
    checkpoint=epochs[-1]
    locked_threshold(checkpoint)
    shutil.copytree(checkpoint/"model",out/"model")
    shutil.copyfile(checkpoint/"threshold.json",out/"threshold.json")
    shutil.copyfile(checkpoint/"validation-predictions.json",out/"validation-predictions.json")
    for name in ("evaluation.json","predictions.json"):
        shutil.copyfile(evaluated/name,out/name)
    for name in ("audit.json","split-ids.json"):
        shutil.copyfile(prepared/name,out/name)
    history=[json.loads((e/"epoch.json").read_bytes()) for e in epochs]
    report=json.loads((evaluated/"evaluation.json").read_bytes())
    dump(out/"training-history.json",history)
    dump(out/"configuration.json",dict(track="legacy_aslc448_v5",recipe=RECIPE,source_zip_sha256=source_hash,
         split_sha256=SPLIT_HASH,baseline_sha256=BASELINE_HASH,source=SOURCE))
    table=["| Model | Accuracy | Scam precision | Scam recall | Macro F1 | PR-AUC | Coverage |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name,key in (("CAMeLBERT-DA","candidate"),("TF-IDF + logistic regression","baseline")):
        values=[report[key][metric] for metric in ("accuracy","precision","recall","macro_f1","pr_auc","coverage")]
        table.append("| "+name+" | "+" | ".join("undefined" if v is None else f"{v:.4f}" for v in values)+" |")
    card=("# Experimental CAMeLBERT-DA on ASLC-448 v5\n\n"
          "This checkpoint predicts the original publisher's binary scam label for fictional Arabic calls. "
          "Reports and warnings retain the publisher's label. The classifier has no separate direct-attempt or warning class.\n\n"
          "Training used 267 calls, threshold fitting used 90 validation calls, and the final comparison used 91 historical test calls. "
          "Phase 1A previously evaluated this test set. Simulation style, dialect imbalance and recurring topics limit generalization. "
          "Independent Egyptian evaluation and production readiness remain unestablished.\n\n"
          +"\n".join(table)+"\n\n"
          "See evaluation.json for confusion matrices, latency, measured size and GPU allocator peaks. "
          "Training memory and runtime versions are in training-history.json. Scores are uncalibrated.\n\n"
          "Base model: CAMeL-Lab/bert-base-arabic-camelbert-da (Apache-2.0), revision "+RECIPE["base"][1]+". "
          "Adaptation: tokenized the text workbook and fine-tuned a binary head and encoder. "
          "Mohammed Tawfik, ASLC-448 v5, DOI 10.17632/p384bgyzz3.5 (CC BY 4.0). "
          "[Dataset]("+SOURCE["url"]+") · [License]("+SOURCE["license_url"]+") · [Methodology]("+SOURCE["methodology"]+")\n")
    (out/"MODEL_CARD.md").write_text(card,encoding="utf8")


def run(mode,roots,workbook,baseline,source_hash,until,open_test,execute):
    if mode not in MODES or type(until) is not int or not 1<=until<=RECIPE["epochs"]:
        raise ValueError("Choose a legacy stage and an epoch limit from 1 to 3.")
    if mode=="legacy_evaluate" and not open_test:
        raise ValueError("Review the saved validation threshold and explicitly open the historical test.")
    if open_test and mode in ("legacy_train","legacy_prepare"):
        raise ValueError("Keep held-out testing disabled during preparation and fitting.")
    prep_key=fingerprint(["aslc-448-v5",ASLC_HASH,BASELINE_HASH,SPLIT_HASH,source_hash])
    if mode=="legacy_prepare":
        return stage(roots,mode,prep_key,lambda out:prepare(workbook,out))[0]
    prepared,prep_hash=prior(roots,"legacy_prepare",prep_key)
    last_hash=prep_hash
    epochs=[]
    for epoch in range(1,(until if mode=="legacy_train" else RECIPE["epochs"])+1):
        name=f"legacy_epoch_{epoch}"
        key=fingerprint([name,source_hash,RECIPE,prep_hash,last_hash])
        if mode=="legacy_train":
            args=dict(action="epoch",epoch=epoch,prepared=str(prepared),previous=str(epochs[-1]) if epochs else None)
            checkpoint,last_hash=stage(roots,name,key,lambda out:execute(args,out))
        else:
            checkpoint,last_hash=prior(roots,name,key)
        epochs.append(checkpoint)
    if mode=="legacy_train":
        return epochs[-1]
    locked_threshold(epochs[-1])
    eval_key=fingerprint(["legacy_evaluate",source_hash,prep_hash,last_hash,BASELINE_HASH])
    if mode=="legacy_evaluate":
        def evaluate(out):
            parts,_=workbook_parts(workbook)
            with TemporaryDirectory(dir=out.parent) as tmp:
                test=Path(tmp)/"test.jsonl"
                write_lines(test,parts["test"])
                execute(dict(action="evaluate",prepared=str(prepared),checkpoint=str(epochs[-1]),
                             test=str(test),baseline=str(baseline)),out)
        return stage(roots,mode,eval_key,evaluate)[0]
    evaluated,eval_hash=prior(roots,"legacy_evaluate",eval_key)
    export_key=fingerprint(["legacy_export",source_hash,last_hash,eval_hash])
    return stage(roots,mode,export_key,lambda out:export(out,prepared,epochs,evaluated,source_hash))[0]


def launch(mode,source,expected,workbook,baseline,previous,install,until,open_test):
    require_kaggle()
    source=validate_source(source,expected)
    workbook=attachment(workbook,WORKBOOK_NAME,ASLC_HASH)
    baseline=attachment(baseline,BASELINE_NAME,BASELINE_HASH)
    roots=[ROOT,*(mounted(p) for p in previous)]
    runtime=None
    def execute(args,out):
        nonlocal runtime
        if shutil.disk_usage(out).free<2*2**30:
            raise ValueError("Free at least 2 GiB in working storage for the next checkpoint or evaluation.")
        if runtime is None:
            runtime=worker(install)
        python,env=runtime
        run_worker(python,env,source,expected,"training.legacy_worker",dict(args,out=str(out)))
    return run(mode,roots,workbook,baseline,expected,until,open_test,execute)
