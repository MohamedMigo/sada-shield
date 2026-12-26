"""Orchestrate isolated workers, bind resumable stages to inputs and freeze thresholds."""

import os
from pathlib import Path
import subprocess

import phase2b as ev
from phase2b_custom import WORKBOOK, WORKBOOK_URL, bounded, overlap_audit
from experiments.audio import prepare
import sada_runtime as rt

NLP_PINS = ("scikit-learn==1.7.1", "numpy==1.26.4", "scipy==1.16.1", "joblib==1.5.2",
            "threadpoolctl==3.6.0", "psutil==7.0.0")


def nlp_worker(source):
    rt.require_kaggle()
    rt.SCRATCH.mkdir(parents=True, exist_ok=True)
    root = rt.SCRATCH / "venv-fraud-3.12.12"
    python = root / "bin/python"
    env = dict(os.environ, PYTHONPATH=str(source), PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PIP_NO_CACHE_DIR="1")
    if not python.is_file():
        interpreter = rt.managed_interpreter(env, "3.12.12")
        subprocess.run([interpreter, "-m", "venv", str(root)], env=env, check=True)
    probe = ("import platform; from importlib.metadata import version; "
             f"pins={NLP_PINS!r}; assert platform.python_version() == '3.12.12'; "
             "assert all(version(k)==v for k,v in (p.split('==') for p in pins)); "
             "from sada.modules.fraud_nlp.model import predict_text")
    if subprocess.run([str(python), "-c", probe], env=env, capture_output=True).returncode:
        subprocess.run([str(python), "-m", "pip", "install", "--only-binary=:all:", *NLP_PINS], env=env, check=True)
        subprocess.run([str(python), "-c", probe], env=env, check=True)
    return python, env


def mounted(path, *, directory=False):
    if not path:
        raise ValueError("Enter the mounted input path in the notebook configuration.")
    target = Path(path).resolve()
    if not target.is_relative_to(rt.INPUT.resolve()) or not (target.is_dir() if directory else target.is_file()):
        raise ValueError(f"Select an existing Kaggle Input {'directory' if directory else 'file'}: {path}")
    return target


def matched_manifest(path):
    target = Path(path).resolve()
    if target.is_relative_to(rt.INPUT.resolve()):
        return mounted(path)
    custom = (rt.WORK / "sada-results/acquisition/custom").resolve()
    if target.name != "manifest.jsonl" or target.parent.parent != custom:
        raise ValueError("Choose a matched cohort under Input or the verified prepare_custom output.")
    proof = ev.read_stage(target.parent, None, "provenance", target.parent.name)
    if not proof or proof["data"]["manifest_sha256"] != ev.digest(target):
        raise ValueError("Missing or mismatched acquisition provenance.")
    return target


def run(mode, source, source_hash, ready_worker, manifest_path, model_path, model_hash, previous=None):
    rt.require_kaggle()
    if mode not in {"check_inputs", "validation", "test"}:
        raise ValueError("Choose check_inputs, validation or test.")
    manifest_path, model_path = matched_manifest(manifest_path), mounted(model_path)
    if len(model_hash) != 64 or ev.digest(model_path) != model_hash:
        raise ValueError("Provide the operator-verified SHA-256 of the trusted Phase 1A artifact.")
    rows = ev.manifest(manifest_path)
    manifest_sha = ev.digest(manifest_path)
    identity = dict(protocol=1, source_sha256=source_hash, manifest_sha256=manifest_sha, fraud_sha256=model_hash)
    run_id = ev.fingerprint(identity)
    folder = rt.WORK / "sada-results/phase-2b" / run_id
    history = mounted(previous, directory=True) if previous else None
    excluded = set(prepare.HUMAN.values()) | {x[2] for x in prepare.SYNTH.values()}
    public_sources = ("aslc-448", "p384bgyzz3", "google/fleurs", "ara-df-2026", "asr-egarbsc")
    if any(r["sha256"] in excluded or r.get("master_sha256") in excluded or
           any(s in r["source"].casefold() for s in public_sources) for r in rows):
        raise ValueError("Public diagnostic or training source in the matched evaluation manifest.")
    audit_key = ev.fingerprint([identity, WORKBOOK])
    if not ev.read_stage(folder, history, "cohort-audit", audit_key):
        custom = (rt.WORK / "sada-results/acquisition/custom").resolve()
        if manifest_path.parent.parent == custom:
            audit = ev.read_stage(manifest_path.parent, None, "overlap", manifest_path.parent.name)["data"]
        else:
            audit = overlap_audit(rows, bounded(WORKBOOK_URL, 138155))
        ev.save_stage(folder/"cohort-audit.json", audit_key, dict(identity=identity, overlap=audit))
    print("Run", run_id, "with", len(rows), "manifest rows.", folder)
    if mode == "check_inputs":
        return
    folder.mkdir(parents=True, exist_ok=True)

    def stage(split, task, upstream, *, compute):
        key = ev.fingerprint([identity, split, task, upstream])
        name = f"{split}-{task}"
        doc = ev.read_stage(folder, history, name, key)
        if doc is None:
            if not compute:
                raise ValueError(f"Complete validation and save its thresholds first. Missing {name}.")
            if task == "fraud":
                python, env = nlp_worker(source)
            else:
                ready_worker(task)
                python, env = rt.environment(task, source, rt.session_resources(task))
            env = dict(env, SADA_MODEL=str(model_path), SADA_MODEL_SHA=model_hash, SADA_MANIFEST_SHA=manifest_sha,
                       SADA_STAGE_KEY=key, SADA_ASR_KEY=ev.fingerprint([identity, split, "whisper", None]))
            subprocess.run([str(python), "-m", "phase2b_worker", task, split, str(manifest_path), str(folder)],
                           env=env, check=True)
            doc = ev.read_stage(folder, None, name, key)
        if doc is None:
            raise RuntimeError(f"Missing completed worker stage: {name}")
        print(name, len(doc["data"]["rows"]), "rows")
        return doc

    def predictions(split, compute, lock=None):
        asr = stage(split, "whisper", None, compute=compute)
        detector = stage(split, "aradf", lock, compute=compute)
        fraud = stage(split, "fraud", [asr["sha256"], lock], compute=compute)
        return asr, detector, fraud

    val = predictions("validation", mode == "validation")
    lock_key = ev.fingerprint([identity, "thresholds", *(d["sha256"] for d in val)])
    lock = ev.read_stage(folder, history, "thresholds", lock_key)
    values = ev.calibrate("validation", val[1]["data"]["rows"], val[2]["data"]["rows"])
    if lock is None:
        if mode == "test":
            raise ValueError("Run validation to freeze thresholds before opening the test set.")
        lock = ev.save_stage(folder / "thresholds.json", lock_key, values)
    if lock["data"] != values:
        raise ValueError("Threshold file conflicts with validation measurements.")
    selected = val if mode == "validation" else predictions("test", True, lock["sha256"])
    data = [d["data"] for d in selected]
    summary = ev.evaluate(*(d["rows"] for d in data), thresholds=values)
    budget = {task: d["memory"] for task, d in zip(("asr", "authenticity", "fraud"), data)}
    cohort = [r for r in rows if r["split"] == mode]
    counts = dict(turn_files=len(cohort), conversations=len({r["conversation"] for r in cohort}),
                  script_families=len({r["family"] for r in cohort}),
                  human_speakers=len({r["speaker"] for r in cohort if r["authenticity"] == "bonafide"}),
                  tts_engines=len({r["generator"] for r in cohort if r["authenticity"] == "spoof"}))
    key = ev.fingerprint([identity, lock["sha256"], *(d["sha256"] for d in selected)])
    ev.save_stage(folder / f"{mode}-evaluation.json", key,
                  dict(identity=identity, split=mode, cohort=counts, thresholds=values, metrics=summary, memory=budget))
    ev.export_table(folder / f"{mode}-metrics.csv", summary)
    lines = [f"# Egyptian Arabic evaluation · {mode}", "", f"Run `{run_id}`", "",
             f"{counts['script_families']} script families, {counts['human_speakers']} human speakers, "
             f"{counts['tts_engines']} generators and {counts['turn_files']} turn files.", "",
             "Unit: ASR and authenticity per spoken turn; fraud per ordered conversation rendition.",
             "", "| Task | Input | Scored / total | WER | CER | Keyword recall | Precision | Recall | F1 | ROC-AUC | EER | p95 s |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in summary:
        if r["group"] == "all":
            total = r.get("total", r.get("clips"))
            cells = [r["task"], r["text_source"], f"{r.get('scored', total)}/{total}"]
            for k in ("wer", "cer", "keyword_recall", "precision", "recall", "f1", "roc_auc", "eer", "p95_s"):
                cells.append("—" if r.get(k) is None else f"{r[k]:.4f}")
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "The JSON and CSV contain counts and subgroup results. Read keyword denominators,",
              "abstention coverage and memory sampling scope alongside the rates. Matched variants share speakers and scripts."]
    ev.atomic_write(folder / f"{mode}-report.md", ("\n".join(lines)+"\n").encode())
    print("Saved", folder / f"{mode}-report.md")
