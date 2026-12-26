"""Opt-in Kaggle runtimes. Each model runs in a fresh child, one visible GPU."""
import os
import shutil
import subprocess

from p9_common import DETECTORS, LLMS, HERE, require
import sada_runtime as rt

COMMON = ["psutil==7.0.0", "numpy==1.26.4"]
AUDIO = COMMON + ["soundfile==0.13.1", "scipy==1.16.1", "librosa==0.11.0"]
PINS = {
    "ct2": AUDIO + ["ctranslate2==4.6.0","faster-whisper==1.2.1","av==15.1.0",
                     "onnxruntime==1.23.2","transformers==4.55.4","huggingface-hub==0.36.0"],
    "cleo": AUDIO + ["qwen-asr==0.0.6","transformers==4.57.6","accelerate==1.12.0",
                      "huggingface-hub==0.36.0"],
    "cohere": AUDIO + ["transformers==5.4.0","huggingface-hub==1.5.0","accelerate==1.12.0",
                        "sentencepiece==0.2.1","protobuf==6.33.5"],
    "assistant": COMMON + ["huggingface-hub==0.36.0",
        "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.2/"
        "llama_cpp_python-0.3.2-cp312-cp312-linux_x86_64.whl"]
}
# Free VRAM MiB, RAM GiB, scratch GiB including wheels and weights, post-install scratch GiB.
FLOOR = {"ct2": (6000,8,13,4), "cleo": (11000,12,17,6), "cohere": (11000,12,17,6),
         "voice": (8192,10,14,1), "assistant": (0,4,4,2)}


def profile(model):
    if model in LLMS:
        return "assistant"
    if model in DETECTORS:
        return "voice"
    return model if model in ("cleo","cohere") else "ct2"


def resources(model, installing):
    rt.require_kaggle()
    rt.SCRATCH.mkdir(parents=True, exist_ok=True)
    family = profile(model)
    vram, ram, install_disk, run_disk = FLOOR[family]
    if vram:
        info = rt.session_resources("aradf" if family=="voice" else "whisper")
        require(info["free_gpu_mib"] >= vram and float(info["compute_capability"])>=7.5,
                "Select a compatible free GPU. Refusing a smaller or busy device.")
    else:
        info = dict(gpu="CPU",gpu_uuid="",available_host_bytes=rt.host_available())
    disk = shutil.disk_usage(rt.SCRATCH).free
    require(info["available_host_bytes"] >= ram*rt.GIB and disk >= (install_disk if installing else run_disk)*rt.GIB
            and shutil.disk_usage(rt.WORK).free > 64*2**20,
            "Not enough free RAM or disk. Save state and resume in a fresh session.")
    print(model, info["gpu"], "free GPU MiB", info.get("free_gpu_mib"), "RAM GiB",
          round(info["available_host_bytes"]/rt.GIB,1), "scratch GiB", round(disk/rt.GIB,1), flush=True)
    return info


def isolated(model):
    from p9_seed import seed_detector_pip
    rt.require_kaggle()
    family = profile(model)
    if family=="voice":
        ready = rt.SCRATCH/rt.ARADF_VENV/"bin/python"
        resources(model, not ready.exists())
        rt.prepare_aradf_worker(HERE)
        python, env = rt.environment("aradf",HERE,rt.session_resources("aradf"))
        seed_detector_pip(python, env)
        probe = [str(python),"-c","from sada_models import check_runtime; check_runtime('aradf')"]
        if subprocess.run(probe,env=env,capture_output=True).returncode:
            rt.install("aradf",HERE)
        python, env = rt.environment("aradf",HERE,rt.session_resources("aradf"))
        if model=="aradf":
            from sada_models import aradf_checkpoint_space, REVISIONS
            folder = rt.SCRATCH / REVISIONS["aradf"]
            folder.mkdir(exist_ok=True)
            aradf_checkpoint_space(folder,require_space=True)
    else:
        prefix = rt.SCRATCH/("phase9-"+family+"-"+os.environ["SADA_P9_PIN"][:12])
        python = prefix/"bin/python"
        marker = prefix/"verified"
        info = resources(model, not marker.exists())
        env = dict(os.environ, PYTHONPATH=str(HERE), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   CUDA_VISIBLE_DEVICES=info["gpu_uuid"], TMPDIR=str(rt.SCRATCH),
                   HF_HOME=str(rt.SCRATCH/"phase9-hub"), HF_HUB_DISABLE_XET="1",
                   PIP_NO_CACHE_DIR="1", WANDB_MODE="disabled")
        if not python.is_file():
            interpreter = rt.managed_interpreter(env,"3.12.12")
            subprocess.run([interpreter,"-m","venv",str(prefix)],env=env,check=True)
        if not marker.exists():
            pip = [str(python),"-m","pip","install","--disable-pip-version-check","--no-cache-dir"]
            subprocess.run([*pip,"pip==25.3","typing-extensions==4.15.0"],env=env,check=True)
            if family != "assistant":
                packages = ["torch==2.8.0+cu126"]
                if family == "cleo":
                    packages += ["torchaudio==2.8.0+cu126","torchvision==0.23.0+cu126"]
                subprocess.run([*pip,"--index-url","https://download.pytorch.org/whl/cu126",*packages],
                               env=env,check=True)
            subprocess.run([*pip,*PINS[family]],env=env,check=True)
        libs = sorted(prefix.glob("lib/python*/site-packages/nvidia/*/lib"))
        env["LD_LIBRARY_PATH"] = ":".join([*(str(p) for p in libs),env.get("LD_LIBRARY_PATH","")])
    subprocess.run([str(python),"-m","pip","check"],env=env,check=True)
    subprocess.run([str(python),"-c","from p9_worker import probe; import sys; probe(sys.argv[1])",model],
                   env=env,check=True)
    if family!="voice":
        marker.touch()
    return python, env


def execute(job, token):
    from p9_common import canonical
    from p9_worker import metadata
    model = job["model"]
    rt.require_kaggle()
    if model!="aasist":
        if model=="cohere":
            require(token, "Attach private HF_TOKEN in Kaggle Secrets")
            os.environ["HF_TOKEN"] = token
        try:
            metadata(model.removesuffix("-int8"))
        finally:
            os.environ.pop("HF_TOKEN",None)
    python, env = isolated(model)
    info = resources(model,False)
    if model=="cohere":
        env["HF_TOKEN"] = token
    if model!="aradf" and model!="aasist":
        env["HF_HUB_OFFLINE"] = "0"
        env["HF_HUB_DISABLE_XET"] = "1"
    job["gpu"] = info["gpu"]
    env.update(CUDA_VISIBLE_DEVICES=info["gpu_uuid"], PYTHONPATH=str(HERE), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([str(python),"-B",str(HERE/"p9_worker.py")],input=canonical(job),env=env,
                   cwd=HERE,check=True)
