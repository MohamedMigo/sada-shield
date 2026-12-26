"""Offline verification of the December 2026 legacy Kaggle export, without weights."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import training_bundle  # sets up the Phase 1A import path
from training import legacy_data as legacy, models
from training.data import digest
from training.legacy_worker import RECIPE
from training.stages import fingerprint

SOURCE = "68b684a43c2d295999c4d85b79ceca2c9b8bd5c0a505d9ffba70821b16aa2518"
ARCHIVE = "56d3048739175724f6b7997fc195519659861dda6763d3a8095c6c8d4b9694dc"
WEIGHTS = "model/model.safetensors"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def evidence(archive):
    check(archive.stat().st_size == 334556 and digest(archive) == ARCHIVE, "Unexpected evidence ZIP.")
    with ZipFile(archive) as z:
        check(len(set(z.namelist())) == len(z.namelist()) == 15, "Unexpected or repeated entries.")
        receipt = json.loads(z.read("receipt.json"))
        files, key = receipt["files"], receipt["key"]
        check(receipt["sha256"] == fingerprint([key, files]), "Bad receipt.")
        check(set(files) - set(z.namelist()) == {WEIGHTS} and
              set(z.namelist()) - set(files) == {"receipt.json"}, "Expected cloud-only weights.")
        for name in z.namelist():
            if name != "receipt.json":
                check(sha256(z.read(name)).hexdigest() == files[name], "Checksum mismatch in " + name)
        return receipt, {n: json.loads(z.read(n)) for n in files if n.endswith(".json") and "/" not in n}


def verify(archive, workbook, baseline, source):
    receipt, files = evidence(archive)
    check(digest(source) == SOURCE, "Use the source ZIP of the measured run.")
    cfg, result = files["configuration.json"], files["evaluation.json"]
    parts, audit = legacy.workbook_parts(workbook)
    check(cfg["source_zip_sha256"] == SOURCE and cfg["recipe"] == RECIPE and
          cfg["source"] == legacy.SOURCE and cfg["baseline_sha256"] == legacy.BASELINE_HASH and
          cfg["split_sha256"] == legacy.SPLIT_HASH and files["split-ids.json"] == legacy.split_ids()
          and files["audit.json"] == audit, "Wrong dataset, source or recipe.")
    history = files["training-history.json"]
    check([e["epoch"] for e in history] == [1, 2, 3] and all(e["recipe"] == RECIPE for e in history),
          "Incomplete epoch history.")
    for name, split in (("validation-predictions.json", "validation"), ("predictions.json", "test")):
        check([(p["id"], p["truth"]) for p in files[name]] == [(r["id"], r["label"]) for r in parts[split]],
              "Prediction ID/label mismatch.")
    lock = files["threshold.json"]
    with TemporaryDirectory() as tmp:
        models.freeze_threshold(parts["validation"], [p["score"] for p in files["validation-predictions.json"]],
                                "scam", Path(tmp))
        check(json.loads((Path(tmp) / "threshold.json").read_bytes()) == lock and
              lock["threshold"] == result["threshold"], "Validation lock mismatch.")
    predict = legacy.baseline_predictor(legacy.original_pipeline(baseline))
    predictions = files["predictions.json"]
    for row, pair in zip(parts["test"], predictions, strict=True):
        ref, candidate = pair["baseline"], pair["candidate"]
        label, score = predict(row)
        check(label == ref["label"] and math.isclose(score, ref["score"], abs_tol=1e-10),
              "Baseline prediction mismatch.")
        check(candidate["label"] == ("scam" if candidate["score"] >= lock["threshold"] else "not_scam"),
              "Candidate decision differs from the validation rule.")
    for model in ("candidate", "baseline"):
        metrics = legacy.summarize(parts["test"], [p[model] for p in predictions])
        check(all(result[model][k] == v for k, v in metrics.items()), "Paired metrics mismatch.")
    with ZipFile(archive) as z:
        other_bytes = sum(i.file_size for i in z.infolist() if i.filename.startswith("model/"))
    check(result["candidate"]["model_package_bytes"] == result["candidate"]["weights_bytes"] + other_bytes
          and baseline.stat().st_size == result["baseline"]["model_package_bytes"], "Size mismatch.")
    return dict(evidence_sha256=ARCHIVE, receipt_sha256=receipt["sha256"], verified_payload_files=14,
                export_model_path="/kaggle/working/sada-legacy-aslc/legacy_export/" + receipt["key"] + "/model/",
                cloud_only_weight_sha256_from_receipt=receipt["files"][WEIGHTS], weights_verified_locally=False,
                configuration=cfg, counts=audit["class_counts"], epochs=history, evaluation=result,
                scope="Historical simulated ASLC-448 benchmark only. No promotion or independent validation.")


def preserve(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copyfile(source, destination)
    check(digest(destination) == digest(source), "Archived copy differs.")


if __name__ == "__main__":
    root = training_bundle.HERE
    dist = root / "dist"
    data = training_bundle.bundle.API / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--source", type=Path, default=dist / "source-archive" / SOURCE / "sada-training-source.zip")
    args = parser.parse_args()
    report = verify(args.archive, data / "aslc448" / legacy.WORKBOOK_NAME,
                    data / "models" / legacy.BASELINE_NAME, args.source)
    preserve(args.archive, dist / "legacy-evidence" / ARCHIVE / "sada-fraud-training-evidence.zip")
    preserve(args.source, dist / "source-archive" / SOURCE / "sada-training-source.zip")
    path = root.parent / "docs/evidence/camelbert-aslc448.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode())
    print(path, report["counts"], report["export_model_path"])
