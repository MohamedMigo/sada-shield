"""Run GPU actions only on explicit request and only in an isolated Kaggle worker."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from sada_runtime import require_kaggle, managed_interpreter, SCRATCH, INPUT
from .source_bundle import validate_source, SOURCE_LIMIT
from .data import digest, packet, SCRIPT_HASH
from .stages import compute, release_id, run, stage, fingerprint
from .models import BASELINE_HASH

PYTHON = "3.11.13"
TORCH = "2.8.0+cu126"
PINS = ("transformers==4.55.4","tokenizers==0.21.4","huggingface-hub==0.34.4","safetensors==0.6.2",
        "numpy==1.26.4","scipy==1.16.1","scikit-learn==1.7.1","joblib==1.5.2","threadpoolctl==3.6.0",
        "soundfile==0.13.1","sentencepiece==0.2.1","protobuf==5.29.5")


def worker(install):
    require_kaggle()
    devices = subprocess.check_output(["nvidia-smi","--query-gpu=uuid,memory.free",
                                       "--format=csv,noheader,nounits"],text=True).splitlines()
    candidates = [(int(line.split(",")[1]), line.split(",")[0].strip()) for line in devices]
    if not candidates or max(candidates)[0]<8192:
        raise RuntimeError("Select a GPU with at least 8 GiB free on one device.")
    SCRATCH.mkdir(parents=True,exist_ok=True)
    root = SCRATCH/"training-v1"
    python = root/"bin/python"
    env = dict(os.environ,PYTHONNOUSERSITE="1",HF_HOME=str(SCRATCH/"training-hf"),
               CUDA_VISIBLE_DEVICES=max(candidates)[1],TOKENIZERS_PARALLELISM="false",PIP_NO_CACHE_DIR="1",
               CUBLAS_WORKSPACE_CONFIG=":4096:8")
    env.pop("PYTHONPATH", None)
    check = ("import platform, torch; from importlib.metadata import version; "
             f"assert platform.python_version()=={PYTHON!r} and torch.__version__=={TORCH!r}; "
             f"assert all(version(n)==v for n,v in (p.split('==') for p in {PINS!r})); "
             "assert torch.cuda.is_available(); import transformers, sklearn, soundfile")
    if not python.is_file() or subprocess.run([str(python),"-c",check],env=env,capture_output=True).returncode:
        if not install:
            raise ValueError("Enable INSTALL_WORKER for an explicit isolated worker install.")
        if shutil.disk_usage(SCRATCH).free < 10*2**30:
            raise ValueError("Worker provisioning requires 10 GiB of free scratch.")
        if not python.is_file():
            interp = managed_interpreter(env,PYTHON)
            subprocess.run([interp,"-m","venv",str(root)],env=env,check=True)
        subprocess.run([str(python),"-m","ensurepip","--upgrade"],env=env,check=True)
        pip = [str(python),"-m","pip","--isolated","install","--no-cache-dir","--only-binary=:all:"]
        subprocess.run([*pip,"--index-url","https://pypi.org/simple","pip==25.3","typing-extensions==4.15.0"],env=env,check=True)
        subprocess.run([*pip,"--index-url","https://download.pytorch.org/whl/cu126","torch=="+TORCH],env=env,check=True)
        subprocess.run([*pip,"--index-url","https://pypi.org/simple",*PINS],env=env,check=True)
        subprocess.run([str(python),"-m","pip","check"],env=env,check=True)
        subprocess.run([str(python),"-c",check],env=env,check=True)
    return python,env


# The child starts with no notebook paths. Recheck the bytes after provisioning
# and on every epoch before importing even the training package initializer.
_WORKER_BOOTSTRAP = """
import hashlib, pathlib, runpy, sys
source, expected, limit, module, payload = sys.argv[1:]
path = pathlib.Path(source)
if path.is_symlink() or path.resolve() != path or not path.is_file() or path.stat().st_size > int(limit):
    raise ValueError("Invalid training worker source path.")
with path.open("rb") as stream:
    raw = stream.read(int(limit) + 1)
if len(raw) > int(limit) or hashlib.sha256(raw).hexdigest() != expected:
    raise ValueError("Training worker source SHA-256 mismatch.")
sys.path.insert(0, source)
sys.argv = [module, payload]
runpy.run_module(module, run_name="__main__", alter_sys=True)
"""


def run_worker(python, env, source, expected, module, args):
    source = validate_source(source, expected)
    subprocess.run([str(python), "-I", "-c", _WORKER_BOOTSTRAP, str(source), expected,
                    str(SOURCE_LIMIT), module, json.dumps(args)], env=env, check=True)


def mounted(value):
    path = Path(value).resolve()
    if not path.is_relative_to(INPUT) or not path.exists():
        raise ValueError("Select an existing trusted Kaggle Input path.")
    return path


def review_packet(source,expected,scripts,previous):
    require_kaggle()
    validate_source(source, expected)
    scripts = mounted(scripts)
    roots = [Path("/kaggle/working/sada-training"),*(mounted(p) for p in previous)]
    return stage(roots,"text-review",fingerprint([expected,SCRIPT_HASH]),lambda out:packet(out,scripts))[0]


def audit_audio(source, expected, data):
    """Compute a reviewable lock on mounted data without copying the corpus to a laptop."""
    from .quality import audio_release
    from .stages import historical_audio
    require_kaggle()
    validate_source(source, expected)
    folder = mounted(data)
    if not (folder/"audio.jsonl").exists() and (folder/"receipt.json").is_file():
        from .screening import audit_saved
        return audit_saved(folder, expected)
    lock = release_id("deepfake", folder)
    rows, engines = audio_release(folder, historical_audio())
    if release_id("deepfake", folder) != lock:
        raise ValueError("Voice release changed during audit.")
    counts = {split: sum(row["split"] == split for row in rows) for split in engines}
    print("Admitted audio", counts, "Generators", engines)
    print("Record the reviewed RELEASE_SHA256 before preparation", lock)
    return folder


def launch(mode,task,source,expected,data,lock,previous,baseline,install,open_test,test_sha=""):
    require_kaggle()
    source = validate_source(source, expected)
    data = mounted(data)
    if task=="fraud":
        from .release import freeze_checks
        freeze_checks(data, test_sha)
    if release_id(task,data)!=lock:
        raise ValueError("Dataset release lock mismatch. Freeze before running.")
    if mode=="evaluate" and task=="fraud":
        baseline = mounted(baseline)
        if digest(baseline)!=BASELINE_HASH:
            raise ValueError("Incorrect Phase 1A baseline artifact.")
    roots = [Path("/kaggle/working/sada-training")]
    for saved in ([previous] if isinstance(previous,str) and previous else previous or []):
        roots.append(mounted(saved))

    def execute(mode,task,data,out,source_hash,lock,prepared=None,trained=None,baseline=None,features=None):
        if mode=="prepare_audio":
            return compute(mode,task,data,out,source_hash,lock)
        if mode=="compare_aradf":
            from .voice_reference import detector_worker
            python, env = detector_worker(validate_source(source, expected), install)
        else:
            python, env = worker(install)
        args = dict(mode=mode,task=task,data=str(data),out=str(out),source_hash=source_hash,lock=lock,
                    prepared=str(prepared) if prepared else None,trained=str(trained) if trained else None,
                    baseline=str(baseline) if baseline else None, features=str(features) if features else None)
        run_worker(python, env, source, expected, "training.runtime", args)
    return run(mode,task,data,lock,expected,roots,baseline,open_test,execute)


if __name__=="__main__":
    require_kaggle()
    args = json.loads(sys.argv[1])
    for name in ("data","out","prepared","trained","baseline","features"):
        if args[name]:
            args[name] = Path(args[name])
    compute(**args)
