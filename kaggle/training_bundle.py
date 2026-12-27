"""Create a deterministic code-only training input, a release lock or a private draft packet."""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile, ZipInfo

import bundle

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(bundle.API))
MODULES = ("ai_review.py","training/ai_jobs.py","training/__init__.py","training/data.py","training/drafts.py","training/quality.py",
           "training/scenario_templates.py","training/diversity.py","training/release.py",
           "training/models.py","training/stages.py","training/runtime.py","training/source_bundle.py","training/legacy.py",
           "training/legacy_data.py","training/legacy_worker.py","phase2b.py","phase2b_public.py","sada_runtime.py",
           "training/arvoice.py","training/voice_reference.py","training/voice_qc.py","training/screening.py","sada_models.py")
API = ("sada/__init__.py","sada/modules/__init__.py","sada/modules/audio_common.py",
       "sada/modules/audio_deepfake/__init__.py","sada/modules/audio_deepfake/score.py",
       "sada/modules/fraud_nlp/__init__.py","sada/modules/fraud_nlp/preprocessing.py","sada/modules/fraud_nlp/model.py",
       "sada/modules/fraud_nlp/dataset.py","experiments/audio/prepare.py","experiments/audio/evaluate.py")


def build(path):
    files = {n:(HERE/n).read_bytes() for n in MODULES}
    files.update({n:(bundle.API/n).read_bytes() for n in API})
    files.update({"experiments/__init__.py":b"", "experiments/audio/__init__.py":b""})
    path.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(path,"w") as z:
        for n,raw in sorted(files.items()):
            info = ZipInfo(n)
            info.create_system = 3
            info.external_attr = 0o600 << 16
            z.writestr(info,raw.replace(b"\r\n",b"\n"))
    return sha256(path.read_bytes()).hexdigest()


def package(directory, notebook):
    """Publish both transports and embed the same pre-import verifier in the notebook."""
    from training.source_bundle import SOURCE_NAME, SOURCE_TEXT, SOURCE_LIMIT
    archive = directory / SOURCE_NAME
    expected = build(archive)
    raw = archive.read_bytes()
    if len(raw) > SOURCE_LIMIT:
        raise ValueError("Training source exceeds the notebook's size limit.")
    (directory / SOURCE_TEXT).write_bytes(base64.b64encode(raw) + b"\n")
    nb = json.loads(notebook.read_bytes())
    cells = {cell["id"]: cell for cell in nb["cells"]}
    settings, count = re.subn(r'^EXPECTED_SOURCE = "[0-9a-f]{64}"$', f'EXPECTED_SOURCE = "{expected}"',
                              "".join(cells["settings"]["source"]), flags=re.MULTILINE)
    marker = "# Run the selected stage\n"
    stage = "".join(cells["stage"]["source"])
    if count != 1 or stage.count(marker) != 1:
        raise ValueError("Check the training notebook settings and bootstrap marker.")
    bootstrap = (HERE / "training/source_bundle.py").read_text(encoding="utf8").rstrip()
    cells["settings"]["source"] = settings.splitlines(keepends=True)
    cells["stage"]["source"] = (bootstrap + "\n\n" + marker + stage.split(marker)[1]).splitlines(keepends=True)
    notebook.write_bytes((json.dumps(nb, ensure_ascii=False, indent=1) + "\n").encode())
    return expected


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action",required=True)
    subs.add_parser("bundle")
    legacy = subs.add_parser("verify-legacy",help="Verify original ASLC inputs and time the frozen TF-IDF model on validation")
    legacy.add_argument("workbook",type=Path)
    legacy.add_argument("baseline",type=Path)
    packet_parser = subs.add_parser("packet")
    packet_parser.add_argument("destination",type=Path)
    packet_parser.add_argument("--workbook",type=Path)
    lock = subs.add_parser("lock")
    lock.add_argument("task",choices=["fraud","deepfake"])
    lock.add_argument("folder",type=Path)
    sheet = subs.add_parser("review-sheet")
    sheet.add_argument("folder",type=Path)
    sheet.add_argument("new_file",type=Path)
    args = parser.parse_args()
    if args.action=="bundle":
        print("ZIP SHA-256", package(HERE/"dist", HERE/"SADA_Shield_Model_Training.ipynb"))
        print("Upload", HERE/"dist/sada-training-source.b64.txt")
    elif args.action=="verify-legacy":
        from training.legacy_data import local_check
        print(json.dumps(local_check(args.workbook,args.baseline),indent=2))
    elif args.action=="packet":
        from training.data import packet
        print(packet(args.destination,HERE.parent/"docs/phase-2b-kit/scenarios.tsv",args.workbook))
    elif args.action=="review-sheet":
        from training.data import review_sheet
        review_sheet(args.folder,args.new_file)
    else:
        from training.stages import release_id
        if args.task == "deepfake":
            from training.quality import audio_release
            from experiments.audio.prepare import HUMAN, SYNTH
            rows, engines = audio_release(args.folder, set(HUMAN.values()) | {r[2] for r in SYNTH.values()})
            print("Local admission checks passed. Kaggle repeats them with the frozen FLEURS controls.")
            for split, names in engines.items():
                print(split, sum(row["split"] == split for row in rows), names)
        print(release_id(args.task,args.folder))
