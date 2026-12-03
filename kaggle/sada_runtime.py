"""Kaggle environment checks, isolated interpreters and bounded result publishing."""

import csv
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from uuid import uuid4

SCRATCH = Path("/tmp/sada-audio")
WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
DEEPFENSE = "3f2fe1146c48ea4bacc480dd96d806b6c72c09cf"
GIB = 1024**3
# Single GPU free MiB, available host GiB, free scratch GiB (includes wheel installation).
FLOORS = {"whisper": (3072, 3, 6), "aradf": (8192, 10, 14)}
MANAGED_PYTHON = "3.12.12"
ARADF_PYTHON = "3.10.19"
ARADF_VENV = f"venv-aradf-managed-{ARADF_PYTHON}"
UV_VERSION = "0.9.18"


def whisper_pins(minor):
    if minor in ((3, 10), (3, 11), (3, 12)):
        ct2, numpy, onnx = "4.6.0", "1.26.4", "1.23.2"
    elif minor in ((3, 13), (3, 14)):
        ct2, numpy, onnx = "4.6.2", "2.3.5", "1.24.4"
    else:
        raise RuntimeError(f"No verified Whisper wheel profile for Python {minor}.")
    return {"faster-whisper": "1.2.1", "ctranslate2": ct2, "av": "15.1.0", "numpy": numpy,
            "onnxruntime": onnx, "psutil": "7.0.0", "nvidia-cublas-cu12": "12.6.4.1",
            "nvidia-cudnn-cu12": "9.10.2.21"}


def require_kaggle():
    if not (sys.platform == "linux" and INPUT.is_dir() and WORK.is_dir()
            and os.environ.get("KAGGLE_KERNEL_RUN_TYPE")):
        raise RuntimeError("Open a hosted Kaggle Notebook with its input and working mounts.")


def host_available():
    info = Path("/proc/meminfo").read_text()
    available = int(next(line.split()[1] for line in info.splitlines()
                         if line.startswith("MemAvailable:"))) * 1024
    for limit, used in [("memory.max", "memory.current"),
                        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes")]:
        root = Path("/sys/fs/cgroup")
        if (root / limit).is_file() and (root / used).is_file():
            ceiling = (root / limit).read_text().strip()
            if ceiling.isdigit():
                available = min(available, int(ceiling) - int((root / used).read_text()))
    return available


def session_resources(task, installing=False):
    """Plan resources and target interpreter without importing the GPU stack."""
    require_kaggle()
    version = platform.python_version()
    libc, release = platform.libc_ver()
    if (platform.machine() != "x86_64" or libc != "glibc"
            or tuple(int(n) for n in release.split(".")[:2]) < (2, 28)):
        raise RuntimeError(f"{task} wheels need Linux x86_64 with glibc 2.28+. "
                           f"Detected {platform.machine()} {libc} {release}.")
    if task == "whisper":
        managed = (sys.implementation.name != "cpython" or bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
                   or not (3, 10) <= sys.version_info[:2] <= (3, 14)
                   or importlib.util.find_spec("ensurepip") is None)
        worker_version = MANAGED_PYTHON if managed else version
    elif task == "aradf":
        managed, worker_version = True, ARADF_PYTHON
    else:
        raise ValueError(f"Unknown audio workflow: {task}")
    SCRATCH.mkdir(parents=True, exist_ok=True)
    fields = "uuid,name,driver_version,compute_cap,memory.total,memory.free"
    try:
        lines = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"], text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Select an NVIDIA GPU accelerator in Kaggle Session options.") from exc
    devices = list(csv.reader(lines.splitlines(), skipinitialspace=True))
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if selected.startswith("GPU-") and "," not in selected:
        devices = [gpu for gpu in devices if gpu[0] == selected]
    if not devices:
        raise RuntimeError("Kaggle did not expose a GPU.")
    uuid, name, driver, capability, total, free = max(devices, key=lambda gpu: int(gpu[5]))
    ram, disk = host_available(), shutil.disk_usage(SCRATCH).free
    vram_floor, ram_floor, disk_floor = FLOORS[task]
    if not installing:
        # ArA-DF provisioning and header inspection need no full weights.
        disk_floor = 2 if task == "whisper" else 1
    result = dict(gpu_uuid=uuid, gpu=name, driver=driver, compute_capability=capability,
                  total_gpu_mib=int(total), free_gpu_mib=int(free), available_host_bytes=ram,
                  scratch_free_bytes=disk, working_free_bytes=shutil.disk_usage(WORK).free,
                  python=version, executable=sys.executable, worker_python=worker_version,
                  managed_worker=managed, kernel=platform.release())
    if (float(capability) < 7 or int(driver.split(".")[0]) < 560 or int(free) < vram_floor
            or ram < ram_floor * GIB or disk < disk_floor * GIB or result["working_free_bytes"] < 2**20):
        raise RuntimeError(f"Resource preflight failed for {task}: {result}. "
                           f"Required free GPU MiB / RAM GiB / scratch GiB: {vram_floor}/{ram_floor}/{disk_floor}")
    return result


def require_aradf_worker():
    expected = SCRATCH / ARADF_VENV
    if (sys.implementation.name != "cpython" or platform.python_version() != ARADF_PYTHON
            or Path(sys.prefix).resolve() != expected.resolve()):
        raise RuntimeError(f"ArA-DF requires its CPython {ARADF_PYTHON} worker at {expected}. "
                           f"Running {platform.python_version()} at {sys.prefix}. Use the worker setup cell.")


def preflight(task, installing=False):
    if task == "aradf":
        require_aradf_worker()
    return session_resources(task, installing)


def environment(task, source, resources):
    prefix = SCRATCH / ARADF_VENV
    if task == "whisper":
        abi = ".".join(resources["worker_python"].split(".")[:2])
        profile = f"managed-{MANAGED_PYTHON}" if resources["managed_worker"] else f"cp{abi}"
        prefix = SCRATCH / f"venv-whisper-{profile}"
    python = prefix / "bin/python"
    env = dict(os.environ, PYTHONPATH=str(source), CUDA_VISIBLE_DEVICES=resources["gpu_uuid"],
               PIP_NO_CACHE_DIR="1", HF_HOME=str(SCRATCH / "hub"), WANDB_MODE="disabled",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")
    if task == "aradf":
        env["TMPDIR"] = str(SCRATCH)
    libs = sorted(prefix.glob("lib/python*/site-packages/nvidia/*/lib"))
    env["LD_LIBRARY_PATH"] = ":".join([*(str(path) for path in libs), env.get("LD_LIBRARY_PATH", "")])
    return python, env


def managed_interpreter(env, version=MANAGED_PYTHON):
    """Provision the fallback only during an explicitly enabled Kaggle installation."""
    require_kaggle()
    bootstrap = SCRATCH / f"uv-{UV_VERSION}"
    uv = str(bootstrap / "bin/uv")
    if not Path(uv).is_file():
        subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:", "--no-deps",
                        "--target", str(bootstrap), f"uv=={UV_VERSION}"], env=env, check=True)
    uv_env = dict(env, UV_PYTHON_INSTALL_DIR=str(SCRATCH / "interpreters"),
                  UV_PYTHON_BIN_DIR=str(SCRATCH / "bin"), UV_CACHE_DIR=str(SCRATCH / "uv-cache"))
    subprocess.run([uv, "--no-config", "python", "install", version], env=uv_env, check=True)
    return subprocess.check_output([uv, "--no-config", "python", "find", "--managed-python", version],
                                   env=uv_env, text=True).strip()


def _prepare_worker(task, source, installing):
    resources = session_resources(task, installing)
    python, env = environment(task, source, resources)
    if not python.is_file():
        interpreter = (managed_interpreter(env, resources["worker_python"])
                       if resources["managed_worker"] else sys.executable)
        subprocess.run([interpreter, "-m", "venv", str(python.parent.parent)], env=env, check=True)
    if task == "aradf":
        # Check the actual venv even when reusing an existing interpreter on scratch.
        probe = ("import json; from sada_runtime import preflight; "
                 f"print(json.dumps(preflight('aradf', installing={installing!r}), indent=2))")
        subprocess.run([str(python), "-c", probe], env=env, check=True)
    return python, env, resources


def prepare_aradf_worker(source):
    """Opt-in interpreter setup and resource check. No model packages or weights."""
    _prepare_worker("aradf", source, installing=False)


def install(task, source):
    python, env, resources = _prepare_worker(task, source, installing=True)
    pip = [str(python), "-m", "pip", "install", "--disable-pip-version-check"]
    if task == "whisper":
        minor = tuple(map(int, resources["worker_python"].split(".")[:2]))
        pins = [f"{name}=={version}" for name, version in whisper_pins(minor).items()]
        subprocess.run([*pip, "--only-binary=:all:", *pins], env=env, check=True)
    else:
        subprocess.run([*pip, "--index-url", "https://download.pytorch.org/whl/cu126",
                        "torch==2.8.0+cu126", "torchaudio==2.8.0+cu126", "torchvision==0.23.0+cu126"],
                       env=env, check=True)
        subprocess.run([*pip, f"deepfense @ git+https://github.com/Yaselley/deepfense-framework@{DEEPFENSE}",
                        "omegaconf==2.3.0", "transformers==4.55.4", "librosa==0.11.0",
                        "psutil==7.0.0"], env=env, check=True)
    subprocess.run([str(python), "-m", "pip", "check"], env=env, check=True)
    # NVIDIA libraries now exist. Refresh their paths before the worker starts.
    python, env = environment(task, source, resources)
    subprocess.run([str(python), "-c", f"from sada_models import check_runtime; check_runtime({task!r})"],
                   env=env, check=True)


def launch(task, action, source):
    if action not in ("inspect", "run"):
        raise ValueError("Choose inspect or run.")
    python, env = environment(task, source, session_resources(task))
    if not python.is_file():
        raise RuntimeError("Run the optional package installation cell first.")
    subprocess.run([str(python), "-m", "sada_models", task, action], env=env, check=True)


@contextmanager
def gpu_memory(uuid):
    """Sample device-wide VRAM, including allocations outside PyTorch."""
    command = ["nvidia-smi", "-i", uuid, "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    baseline = int(subprocess.check_output(command, text=True).strip())
    metrics = dict(before_mib=baseline, sampled_peak_mib=baseline, interval_ms=100)
    with subprocess.Popen([*command, "--loop-ms=100"], stdout=subprocess.PIPE, text=True) as proc:
        def collect():
            for line in proc.stdout:
                if line.strip().isdigit():
                    metrics["sampled_peak_mib"] = max(metrics["sampled_peak_mib"], int(line))
        worker = Thread(target=collect)
        worker.start()
        try:
            yield metrics
        finally:
            proc.terminate()
            worker.join()
            proc.stdout.close()


def export(kind, metadata, rows):
    """Publish JSON and CSV together only after both have serialized successfully."""
    require_kaggle()
    if not rows:
        raise ValueError("No measurements to export.")
    parent = WORK / "sada-results"
    parent.mkdir(exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    target = parent / f"{kind}-{run_id}"
    payload = dict(schema=1, kind=kind, run_id=run_id, metadata=metadata, rows=rows)
    with TemporaryDirectory(dir=parent) as tmp:
        pending = Path(tmp) / "complete"
        pending.mkdir()
        (pending / f"{kind}.json").write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False,
                                                          indent=2), encoding="utf-8")
        columns = list(dict.fromkeys(k for row in rows for k in row))
        with (pending / f"{kind}.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False)
                                 if isinstance(v, (dict, list)) else v for k, v in row.items()})
        pending.rename(target)
    print(target)
    return target
