"""Run one real inference stage in its own interpreter on Kaggle."""

from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import phase2b as ev
from phase2b_run import matched_manifest
from sada_runtime import require_kaggle


def conversation_scores(model_path, expected_hash, rows):
    from sada.modules.audio_common import measure_process
    from sada.modules.fraud_nlp.model import load_model, predict_text
    if ev.digest(model_path) != expected_hash:
        raise ValueError("The trusted fraud artifact digest changed.")
    groups = defaultdict(list)
    for row in rows:
        groups[row["conversation"], row["rendition"], row["condition"]].append(row)
    scores = []
    with measure_process() as memory:
        start = perf_counter()
        pipeline = load_model(model_path)
        load_s = perf_counter() - start
        for group in groups.values():
            turns = sorted(group, key=lambda r: r["turn"])
            first = turns[0]
            meta = {k: first.get(k) for k in ("split", "conversation", "rendition", "condition", "fraud",
                                         "scenario", "authenticity", "generator")}
            for source, key in (("reference", "reference"), ("asr", "transcript")):
                transcript = "\n".join(row[key] for row in turns)
                start = perf_counter()
                try:
                    score = predict_text(pipeline, transcript)["scam_probability"]
                    status = "scored"
                except ValueError as exc:
                    if "no terms recognized" not in str(exc):
                        raise
                    score, status = None, "no_known_terms"
                scores.append(dict(meta, text_source=source, scam_probability=score, status=status,
                                   inference_s=perf_counter()-start))
    return dict(rows=scores, memory=memory, load_s=load_s, model_sha256=expected_hash)


def audio_stage(task, manifest_path, rows):
    import sada_models as models
    from sada_runtime import gpu_memory, preflight
    hardware = preflight(task)
    models.check_runtime(task)
    model = "small" if task == "whisper" else "aradf"
    folder, files = models.inspect_model(model)
    for name in models.WEIGHTS[model]:
        if task == "aradf":
            models.aradf_checkpoint_space(folder, require_space=True)
        models.asset(model, files[name], folder, weights=True)
    # Supply audio alone to the model. Join labels and references after inference.
    inputs = [(manifest_path.parent / r["path"], {"id": r["id"]}) for r in rows]
    operation = models.whisper_rows if task == "whisper" else models.aradf_rows
    with models.measure_process() as memory, gpu_memory(hardware["gpu_uuid"]) as vram:
        measured = operation(model, folder, inputs)
    if [r["id"] for r in measured] != [r["id"] for r in rows]:
        raise ValueError("Model returned missing or misordered samples.")
    return dict(rows=[dict(r, **{k: v for k, v in m.items() if k != "id"}) for r, m in zip(rows, measured)],
                memory=dict(memory, gpu=vram), hardware=hardware, revision=models.REVISIONS[model])


def main(task, split, manifest_path, run_folder):
    require_kaggle()
    if task not in {"whisper", "aradf", "fraud"} or split not in {"validation", "test"}:
        raise ValueError("Invalid inference stage.")
    manifest_path = matched_manifest(manifest_path)
    key = os.environ["SADA_STAGE_KEY"]
    if ev.digest(manifest_path) != os.environ["SADA_MANIFEST_SHA"]:
        raise ValueError("Manifest changed before worker launch.")
    if task == "fraud":
        asr = ev.read_stage(run_folder, None, split + "-whisper", os.environ["SADA_ASR_KEY"])
        if not asr:
            raise ValueError("Complete the Whisper stage first.")
        data = conversation_scores(Path(os.environ["SADA_MODEL"]), os.environ["SADA_MODEL_SHA"], asr["data"]["rows"])
    else:
        rows = [r for r in ev.manifest(manifest_path) if r["split"] == split]
        data = audio_stage(task, manifest_path, rows)
    data["python"] = sys.version
    data["packages"] = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines()
    ev.save_stage(run_folder / f"{split}-{task}.json", key, data)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
