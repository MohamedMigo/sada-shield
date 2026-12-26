"""Content-addressed, independently resumable training stages for trusted private Kaggle inputs."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .data import digest, dump, lines, write_lines
from .quality import audio_release, text_release, SPLITS
from . import models
from .release import GATE_FILES, reference_audit, freeze_checks

COMPARISONS = ("compare_aasist", "compare_aradf")
STAGES = ("preview","prepare_text","train_fraud","prepare_audio","extract_audio","train_deepfake","evaluate","export",*COMPARISONS)
PREP = {"fraud":"prepare_text","deepfake":"prepare_audio"}
FILES = {
    "fraud": ("candidates.jsonl","reviews.csv","independent.jsonl","reserved.jsonl","additional_frozen.jsonl","grants.json","provenance.json","aslc_families.csv",*GATE_FILES),
    "deepfake": ("audio.jsonl","reserved.jsonl","additional_frozen.jsonl","grants.json"),
}


def fingerprint(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def release_id(task, data):
    return fingerprint({n:digest(data/n) for n in FILES[task]})


def inventory(stage):
    return {p.relative_to(stage).as_posix():digest(p) for p in sorted(stage.rglob("*"))
            if p.is_file() and p != stage/"receipt.json"}


def verified(stage, key):
    receipt = json.loads((stage/"receipt.json").read_bytes())
    if (receipt.get("key") != key or not receipt.get("files") or receipt["files"] != inventory(stage)
            or receipt.get("sha256") != fingerprint([key,receipt["files"]])):
        raise ValueError("Stale or damaged stage: "+str(stage))
    return receipt["sha256"]


def locate(roots, name, key):
    for root in roots:
        path = root/name/key
        if path.exists():
            return path,verified(path,key)
    return None,None


def stage(roots, name, key, action):
    found,stamp = locate(roots,name,key)
    if found:
        print("Reused",found)
        return found,stamp
    parent = roots[0]/name
    parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=parent) as tmp:
        work = Path(tmp)/"result"
        work.mkdir()
        action(work)
        files = inventory(work)
        if not files:
            raise ValueError("Empty stage output.")
        stamp = fingerprint([key,files])
        dump(work/"receipt.json",dict(key=key,files=files,sha256=stamp))
        try:
            work.rename(parent/key)
        except OSError:
            if not (parent/key).is_dir():
                raise
            return parent/key,verified(parent/key,key)
    print("Completed",parent/key)
    return parent/key,stamp


def historical_audio():
    from experiments.audio.prepare import HUMAN,SYNTH
    from phase2b_public import fleurs
    with TemporaryDirectory() as tmp:
        public = fleurs(Path(tmp))
    return set(HUMAN.values()) | {v[2] for v in SYNTH.values()} | {r["sha256"] for r in public["rows"]}


def prepare(task,data,out):
    if task=="fraud":
        checked = freeze_checks(data)
        rows,audit = text_release(data)
        audit["independent_vs_all_sources"] = reference_audit(data, checked)
        audit["frozen_test_sha256"] = digest(data/"test-freeze.json")
        provenance = json.loads((data/"provenance.json").read_bytes())
    else:
        rows,engines = audio_release(data,historical_audio())
        audit = dict(generators=engines, test_manifest=fingerprint([r for r in rows if r["split"]=="test"]),
                     encoder_weights_sha256=models.XLSR_WEIGHTS)
        provenance = {}
    ledger = json.loads((data/"grants.json").read_bytes())
    provenance.update({k:{field:r[field] for field in ("license","attribution","revision","provenance","rights_ref")}
                       for k,r in ledger.items() if k in {row["source"] for row in rows}})
    counts = {}
    for split in SPLITS:
        part = [r for r in rows if r["split"]==split]
        write_lines(out/(split+".jsonl"),part)
        counts[split] = {k:dict(Counter(str(r.get(k,"")) for r in part)) for k in ("label","dialect","source","origin","category")}
        counts[split]["rows"] = len(part)
        counts[split]["families"] = len({r["family"] for r in part})
    dump(out/"provenance.json",dict(sources=provenance,release=release_id(task,data),counts=counts,checks=audit))


def export(task, prepared, trained, evaluation, out):
    shutil.copytree(trained/"model",out/"model")
    if task == "deepfake":
        shutil.copy2(trained/"training.json", out/"training.json")
    for folder,name in [(prepared,"provenance.json"),(trained,"threshold.json"),(evaluation,"evaluation.json"),
                        (evaluation,"predictions.json"),(trained,"environment.json")]:
        shutil.copy2(folder/name,out/name)
    report = json.loads((out/"evaluation.json").read_bytes())
    base,rev = models.CAMEL if task=="fraud" else models.XLSR
    description = ("Fine-tuned dialectal Arabic BERT. Conversation window logits are averaged. Compare the original "
                   "TF-IDF baseline on the same call IDs and inspect its abstentions." if task=="fraud" else
                   "Frozen XLS-R 300M with a two-class linear head on mean frame features. Uses up to four seconds "
                   "of natural mono 16 kHz audio without repetition or padding. Reconstruct with the pinned encoder and the exported head.")
    (out/"MODEL_CARD.md").write_text(f"# SADA {task} research candidate\n\n{description}\n\n"
        f"Base: {base} at {rev} (Apache-2.0). Seed: {models.SEED}. Independent test rows: {report['test_rows']}. "
        f"Candidate F1: {report['candidate']['f1']}.\n\nThe package contains the validation threshold, exact test "
        "predictions, evaluation report, source credits, split counts and runtime versions. Review dialect, family, "
        "coverage and source biases before any promotion decision. Scores are uncalibrated. This is a private "
        "evaluation export. External redistribution needs a separate rights review. Production activation is manual.\n",
        encoding="utf-8")


def compute(mode,task,data,out,source_hash,lock,prepared=None,trained=None,baseline=None,features=None):
    if mode==PREP[task]:
        return prepare(task,data,out)
    if mode=="evaluate":
        return models.evaluate(task,prepared,trained,data,baseline,out)
    if mode=="extract_audio":
        return models.extract_audio(prepared,data,out)
    if mode in COMPARISONS:
        from .voice_reference import compare
        return compare(mode,prepared,data,baseline,out)
    if mode!="train_"+task:
        raise ValueError("Unknown compute operation.")
    import importlib.metadata as packages
    import subprocess
    import sys
    import torch
    if task=="fraud":
        models.train_fraud(prepared,out)
    else:
        models.train_audio(prepared,features,out)
    dump(out/"environment.json",dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
         device=torch.cuda.get_device_name(0),transformers=packages.version("transformers"),
         packages=subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True).splitlines(),
         seed=models.SEED,source_zip=source_hash,dataset_release=lock))


def run(mode,task,data,lock,source_hash,roots,baseline=None,open_test=False,executor=compute):
    if mode not in STAGES or mode=="preview" or task not in PREP:
        raise ValueError("Unknown task or executable stage.")
    if not lock or release_id(task,data)!=lock:
        raise ValueError("Freeze the reviewed dataset and enter its matching release SHA-256.")
    prep_name,train_name = PREP[task], "train_"+task
    extras = ("extract_audio", *COMPARISONS) if task == "deepfake" else ()
    if mode not in (prep_name,train_name,"evaluate","export",*extras):
        raise ValueError("Stage does not belong to selected task.")
    if task == "deepfake" and open_test and mode not in ("evaluate", *COMPARISONS):
        raise ValueError("Keep held-out testing disabled outside voice evaluation.")
    key = fingerprint([source_hash,task,lock,prep_name])
    if mode==prep_name:
        return stage(roots,prep_name,key,lambda out:executor(mode,task,data,out,source_hash,lock))[0]
    prepared,stamp = locate(roots,prep_name,key)
    if not prepared:
        raise ValueError("Complete "+prep_name+" first.")
    feature_args = {}
    inputs = [source_hash,task,lock,train_name,stamp,models.SEED]
    if task == "deepfake":
        feature_key = fingerprint(["extract_audio",source_hash,lock,stamp,models.XLSR,models.XLSR_WEIGHTS])
        if mode == "extract_audio":
            return stage(roots,mode,feature_key,lambda out:executor(mode,task,data,out,source_hash,lock,prepared))[0]
        features, feature_stamp = locate(roots,"extract_audio",feature_key)
        if not features:
            raise ValueError("Complete extract_audio first.")
        inputs.append(feature_stamp)
        feature_args["features"] = features
    key = fingerprint(inputs)
    if mode==train_name:
        return stage(roots,train_name,key,lambda out:executor(mode,task,data,out,source_hash,lock,prepared,**feature_args))[0]
    trained,trained_stamp = locate(roots,train_name,key)
    if not trained:
        raise ValueError("Complete "+train_name+" first.")
    key = fingerprint([source_hash,task,"evaluate",stamp,trained_stamp,models.BASELINE_HASH if task=="fraud" else None])
    if mode=="evaluate":
        if not open_test:
            raise ValueError("Review the frozen model and validation threshold, then explicitly open the test split.")
        return stage(roots,task+"-evaluate",key,lambda out:executor(mode,task,data,out,source_hash,lock,
                                                                  prepared,trained,baseline))[0]
    evaluation,test_stamp = locate(roots,task+"-evaluate",key)
    if not evaluation:
        raise ValueError("Complete the independent evaluation first.")
    if mode in COMPARISONS:
        if not open_test:
            raise ValueError("Explicitly open the same independent test for the reference detector.")
        key = fingerprint([source_hash,mode,stamp,test_stamp])
        return stage(roots,mode,key,lambda out:executor(mode,task,data,out,source_hash,lock,prepared,
                                                       trained,evaluation))[0]
    key = fingerprint([source_hash,task,"export",stamp,trained_stamp,test_stamp])
    return stage(roots,task+"-export",key,lambda out:export(task,prepared,trained,evaluation,out))[0]
