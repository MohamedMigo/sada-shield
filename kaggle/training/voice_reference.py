"""Optional comparisons on the exact scored SADA Voice v2 holdout."""
import importlib.util
import json
import math
import subprocess
from time import perf_counter

import sada_runtime as rt
from phase2b import binary_metrics
from .data import digest, dump, lines
from .models import audio_window
from .stages import fingerprint


def seed_detector_pip(python, env):
    # Bootstrap inside the managed detector venv before pip reads the PyTorch wheel index.
    if subprocess.run([str(python), "-m", "pip", "--version"], env=env, capture_output=True).returncode:
        subprocess.run([str(python), "-m", "ensurepip", "--upgrade"], env=env, check=True)
    pip = [str(python), "-m", "pip", "--isolated", "install", "--no-cache-dir",
           "--disable-pip-version-check", "--only-binary=:all:", "--index-url", "https://pypi.org/simple"]
    for name, minimum in (("pip", "25.3"), ("typing-extensions", "4.15.0")):
        check = ("from importlib.metadata import version; from pip._vendor.packaging.version import Version; "
                 f"raise SystemExit(Version(version({name!r})) < Version({minimum!r}))")
        if subprocess.run([str(python), "-c", check], env=env, capture_output=True).returncode:
            subprocess.run([*pip, "--upgrade", f"{name}=={minimum}"], env=env, check=True)
    check = "from sada_runtime import require_aradf_worker; require_aradf_worker(); import typing_extensions"
    subprocess.run([str(python), "-c", check], env=env, check=True)


def detector_worker(source, install):
    rt.require_kaggle()
    if install:
        rt.prepare_aradf_worker(source)
    python, env = rt.environment("aradf", source, rt.session_resources("aradf"))
    if not python.is_file():
        raise ValueError("Enable INSTALL_WORKER to prepare the isolated ArA-DF worker.")
    if install:
        seed_detector_pip(python, env)
        probe = [str(python), "-c", "from sada_models import check_runtime; check_runtime('aradf')"]
        if subprocess.run(probe, env=env, capture_output=True).returncode:
            rt.install("aradf", source)
    return rt.environment("aradf", source, rt.session_resources("aradf"))


def aasist(rows, media):
    import numpy as np
    import torch
    from experiments.audio import prepare
    prepare.ROOT = rt.SCRATCH / "voice-reference"
    prepare.models("aasist")
    folder = prepare.ROOT / "aasist-l"
    spec = importlib.util.spec_from_file_location("naver_aasist", folder/"AASIST.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.loads((folder/"AASIST-L.conf").read_bytes())["model_config"]
    model = module.Model(config)
    model.load_state_dict(torch.load(folder/"AASIST-L.pth", map_location="cpu", weights_only=True), strict=True)
    model.to("cuda").eval()
    results = []
    with torch.inference_mode():
        for row in rows:
            signal = audio_window(row, media, config["nb_samp"])
            if len(signal) != config["nb_samp"]:
                raise ValueError("AASIST-L requires a full natural input window for every held-out clip.")
            batch = torch.from_numpy(np.asarray(signal, dtype="float32"))[None].to("cuda")
            torch.cuda.synchronize()
            start = perf_counter()
            _, logits = model(batch)
            torch.cuda.synchronize()
            results.append(dict(id=row["id"], logits=logits[0].cpu().tolist(), inference_s=perf_counter()-start))
    return prepare.AASIST, results


def aradf(rows, media):
    import sada_models as sm
    rt.preflight("aradf")
    sm.check_runtime("aradf")
    folder, files = sm.inspect_model("aradf")
    for name in sm.WEIGHTS["aradf"]:
        sm.aradf_checkpoint_space(folder, require_space=True)
        sm.asset("aradf", files[name], folder, weights=True)
    inputs = [(media/r["path"], {"id": r["id"]}) for r in rows]
    return sm.REVISIONS["aradf"], sm.aradf_rows("aradf", folder, inputs)


def compare(mode, prepared, media, evaluation, out):
    rt.require_kaggle()
    rows = lines(prepared/"test.jsonl")
    predictions = json.loads((evaluation/"predictions.json").read_bytes())
    report = json.loads((evaluation/"evaluation.json").read_bytes())
    audit = json.loads((prepared/"provenance.json").read_bytes())["checks"]
    if (not rows or fingerprint(rows) != audit["test_manifest"] or report["task"] != "deepfake" or
            any(r["split"] != "test" for r in rows) or len({r["id"] for r in rows}) != len(rows) or
            [(r["id"], r["label"]) for r in rows] != [(p["id"], p["truth"]) for p in predictions]):
        raise ValueError("Reference comparison requires the same frozen Voice v2 test calls.")
    for r in rows:
        path = (media/r["path"]).resolve()
        if not path.is_relative_to(media.resolve()) or digest(path) != r["sha256"]:
            raise ValueError("Reference audio differs from the admitted recording.")
    revision, outputs = {"compare_aasist": aasist, "compare_aradf": aradf}[mode](rows, media)
    pairs, paired = [], []
    for pred, ref in zip(predictions, outputs, strict=True):
        spoof, real = ref["logits"]
        margin = spoof - real
        if ref["id"] != pred["id"] or not math.isfinite(margin):
            raise ValueError("Misaligned or invalid reference output.")
        pairs.append((margin, pred["truth"] == "spoof"))
        paired.append(dict(id=pred["id"], truth=pred["truth"], candidate_score=pred["score"],
                           reference_margin=margin, reference_forward_s=ref["inference_s"]))
    # Both upstream implementations use argmax([spoof, bonafide]), with ties going to spoof.
    ref = binary_metrics(pairs, 0.)
    ref["confusion_matrix"] = [[ref["tn"],ref["fp"]],[ref["fn"],ref["tp"]]]
    dump(out/"predictions.json", paired)
    dump(out/"comparison.json", dict(model=mode, revision=revision, candidate=report["candidate"],
         reference=ref, matrix_order=["bonafide","spoof"], test_manifest=audit["test_manifest"],
         candidate_evaluation_sha256=digest(evaluation/"evaluation.json"), reference_coverage=1.,
         rule="Publisher argmax. Spoof minus bonafide logit >= 0. Uncalibrated margin. No test tuning."))
