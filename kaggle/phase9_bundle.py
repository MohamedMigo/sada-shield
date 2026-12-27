"""Build the code-only Phase 9 input and update only its cells in the existing evaluation notebook."""
import ast
import base64
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
import json
import bundle
import phase2b_bundle

HERE = bundle.HERE
BOOK = HERE/"Phase_2B_Egyptian_Audio_Evaluation.ipynb"
MODULES = ("phase8_models.json","phase8_asr.py","p9_common.py","p9_runtime.py","p9_run.py",
           "p9_worker.py","p9_reports.py")


def selected(path,names):
    src = path.read_text(encoding="utf8")
    nodes = {x.name:x for x in ast.parse(src).body if isinstance(x,(ast.FunctionDef,ast.ClassDef))}
    return "\n\n".join(ast.get_source_segment(src,nodes[k]) for k in names)+"\n"


def archive_member(name):
    # Both published SHA-256 pins include the Windows host byte in each central directory record.
    info = ZipInfo(name)
    info.create_system = 0
    return info


def build(dest):
    with TemporaryDirectory() as tmp:
        parent = Path(tmp)/"parent.zip"
        digest = phase2b_bundle.build(parent)
        if digest != "08e35ff6752aa3fca70726df47c1a0819fea6b40c0dc2eec0b7b203c1a439651":
            raise ValueError("Review changed Phase 2B source before rebundling")
        with ZipFile(parent) as z:
            files = {name:z.read(name) for name in z.namelist()}
    files.update({name:(HERE/name).read_bytes() for name in MODULES})
    files["signal_checks.py"] = (bundle.API/"scripts/signal_checks.py").read_bytes()
    files["dialogue.py"] = (bundle.API/"sada/audio/dialogue.py").read_bytes()
    controls = """from hashlib import sha256
import json
from types import ModuleType
import torch
from torch import nn
WINDOW = 64600
RATE = 16000
class InsufficientSpeech(ValueError):
    pass
"""
    controls += selected(bundle.API/"scripts/compare_voice.py",("Block","RawNetLite"))
    controls += selected(bundle.API/"sada/audio/local_worker.py",("load_torch","load_detector"))
    files["p9_controls.py"] = controls.encode()
    files["p9_seed.py"] = ("import subprocess\n"+selected(HERE/"training/voice_reference.py",
                                                         ("seed_detector_pip",))).encode()
    dest.parent.mkdir(exist_ok=True,parents=True)
    with ZipFile(dest,"w") as z:
        for name,data in sorted(files.items()):
            if not name.endswith(".py") and name!="phase8_models.json":
                raise ValueError("Unexpected asset")
            z.writestr(archive_member(name),data.replace(b"\r\n",b"\n"),compress_type=ZIP_DEFLATED)
    raw = dest.read_bytes()
    dest.with_suffix(".b64.txt").write_bytes(base64.b64encode(raw)+b"\n")
    return sha256(raw).hexdigest()


CONFIG = '''# Phase 9 only. Keep MODE in cell 2 at preview.
P9_CODE = ""  # exact mounted .b64.txt or intact .zip
P9_RELEASE = ""  # exact mounted release.json
P9_PIN = ""  # independently approved release SHA-256
P9_TASK = "asr"  # asr | voice | assistant
P9_ACTION = "preview"  # preview | check | validation | freeze | test | assistant | report | export
P9_ASR_PLAN = ["small","egypt","turbo","cleo","cohere"]  # optional appended small-int8, egypt-int8, turbo-int8
P9_MODELS = []  # [] = next unfinished only. Otherwise a contiguous list of pending keys.
P9_PREVIOUS = ""  # saved state.json in /kaggle/input, when resuming across sessions
P9_PREVIOUS_SHA256 = ""
P9_FREEZE_SHA256 = ""  # printed by freeze. Required for test, final report and export
P9_RATINGS = ""  # optional private completed assistant ratings array
P9_RATINGS_SHA256 = ""
P9_RUN_ON_FREE_KAGGLE = False
P9_ALLOW_ARADF = False
P9_USE_COHERE_SECRET = False
'''

BOOT = '''import base64, hashlib, io, json, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
P9_EXPECTED = "__PIN__"


def p9_verified_bytes(path, inputs):
    if not path.is_absolute() or path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(inputs.resolve()):
        raise ValueError("Select an exact trusted input path")
    if path.stat().st_size > 2_000_000:
        raise ValueError("Invalid source bundle size")
    raw = path.read_bytes()
    if path.name.endswith(".b64.txt"):
        raw = base64.b64decode(b"".join(raw.split()), validate=True)
    elif path.suffix != ".zip":
        raise ValueError("Expected the Phase 9 TXT or intact ZIP")
    if hashlib.sha256(raw).hexdigest() != P9_EXPECTED:
        raise ValueError("Phase 9 code SHA-256 mismatch")
    return raw


def p9_execute(action):
    if MODE != "preview" or not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or sys.platform!="linux":
        raise RuntimeError("Keep Phase 2B in preview and run Phase 9 only on Kaggle")
    raw = p9_verified_bytes(Path(P9_CODE),Path("/kaggle/input"))
    cfg = dict(source=P9_EXPECTED, task=P9_TASK, action=action, asr_plan=P9_ASR_PLAN,
               models=P9_MODELS, release=P9_RELEASE, pin=P9_PIN, previous=P9_PREVIOUS,
               previous_sha256=P9_PREVIOUS_SHA256, freeze_sha256=P9_FREEZE_SHA256,
               run_on_free_kaggle=P9_RUN_ON_FREE_KAGGLE, allow_aradf=P9_ALLOW_ARADF,
               ratings=P9_RATINGS, ratings_sha256=P9_RATINGS_SHA256)
    with tempfile.TemporaryDirectory(prefix="sada-p9-") as folder:
        root = Path(folder)
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for name in z.namelist():
                p = root/name
                if not p.resolve().is_relative_to(root) or not (name.endswith(".py") or name=="phase8_models.json"):
                    raise ValueError("Invalid source entry")
                p.parent.mkdir(parents=True,exist_ok=True)
                p.write_bytes(z.read(name))
        env = dict(os.environ, PYTHONPATH=folder,PYTHONDONTWRITEBYTECODE="1",PYTHONNOUSERSITE="1")
        env.pop("HF_TOKEN",None)
        if P9_USE_COHERE_SECRET and P9_TASK=="asr" and action in ("test","validation","export"):
            from kaggle_secrets import UserSecretsClient
            env["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        subprocess.run([sys.executable,"-B",str(root/"p9_run.py")],cwd=root,env=env,
                       input=json.dumps(cfg).encode(),check=True)
print("Phase 9",P9_ACTION,"| expected source",P9_EXPECTED)
'''


def update(p):
    book = json.loads(BOOK.read_bytes())
    cells = [c for c in book["cells"] if not c["id"].startswith("phase9-")]
    if len(cells)!=8:
        raise ValueError("Review existing notebook cell numbering")
    def add(uid,typ,source):
        cell = dict(id="phase9-"+uid,cell_type=typ,metadata={},source=source.splitlines(True))
        if typ=="code":
            cell.update(outputs=[],execution_count=None)
        cells.append(cell)
    add("intro","markdown","## Phase 9 · Advanced Egyptian benchmark\nKeep cell 2 in preview. Run cells 10–13 for one action. Use a private session and a verified evaluation-only release. See docs/phase-9.md for the input contracts, resume and release steps.")
    add("config","code",CONFIG)
    add("source","code",BOOT.replace("__PIN__",p))
    add("check","code",'if P9_ACTION != "preview":\n    p9_execute("check")\nelse:\n    print("Offline preview. No credentials, downloads, inference or uploads.")')
    add("execute","code",'if P9_ACTION not in ("preview","check"):\n    p9_execute(P9_ACTION)')
    book["cells"] = cells
    BOOK.write_bytes((json.dumps(book,ensure_ascii=False,indent=1)+"\n").encode())


def build_starter(starter):
    prompts = HERE.parent/"docs/phase-9/assistant"
    with ZipFile(starter,"w") as z:
        for f in ("questions.json","release.json"):
            z.writestr(archive_member(f),(prompts/f).read_bytes(),compress_type=ZIP_DEFLATED)
    return sha256(starter.read_bytes()).hexdigest()


if __name__=="__main__":
    target = HERE/"dist/sada-phase9-source.zip"
    key = build(target)
    update(key)
    print(key,target)
    starter = target.with_name("sada-phase9-assistant.zip")
    print(build_starter(starter),starter)
