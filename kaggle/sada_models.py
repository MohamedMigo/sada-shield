"""Pinned Kaggle batch inference. Importing this module performs no I/O."""

import argparse
from collections import OrderedDict
import ctypes
import gc
import hashlib
import importlib.metadata as packages
import importlib.util
import io
import json
from pathlib import Path
import pickle
import shutil
import struct
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.request import Request, urlopen

from experiments.audio import prepare
from sada.modules.audio_common import decode_audio, measure_process
from sada_runtime import (DEEPFENSE, GIB, SCRATCH, export, gpu_memory, preflight, require_aradf_worker,
                          require_kaggle, whisper_pins)

REPOS = {"base": "Systran/faster-whisper-base", "small": "Systran/faster-whisper-small",
         "aradf": "ArabicSpeech/ArA-DF-Baseline"}
REVISIONS = {"base": "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66",
             "small": "536b0662742c02347bc0e980a01041f333bce120",
             "aradf": "31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37"}
WEIGHTS = {
    "base": {"model.bin": (145217532, "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9")},
    "small": {"model.bin": (483546902, "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671")},
    "aradf": {
        "best_model.pth": (3791399129, "a1c6d6aab852c61032c41b42646688689b656a8b9f0e200f2a587f08c0951a34"),
        "xlsr2_300m.pt": (3808868242, "b08927597f2c9eb2ebd7dcc3ac78ee4b5f6021cbac4b3a6c5a9deec445d80ed9"),
    },
}
ARADF_PREFIX_SHA256 = {
    "best_model.pth": "88c57fc6dccd21198a8a20d0aa36713fccc10902caa65b2319af04de1a1248da",
    "xlsr2_300m.pt": "6c2145ce7bc663f8de4781b1a484b1e2a70e4de6200011a3bf2d25a897fa74bc",
}


def url(model, name):
    return f"https://huggingface.co/{REPOS[model]}/resolve/{REVISIONS[model]}/{name}"


def manifest(model):
    endpoint = f"https://huggingface.co/api/models/{REPOS[model]}/revision/{REVISIONS[model]}?blobs=true"
    with urlopen(endpoint, timeout=30) as response:
        meta = json.loads(response.read(500_000))
    files = {item["rfilename"]: item for item in meta["siblings"]}
    if meta["sha"] != REVISIONS[model]:
        raise ValueError("Model revision changed.")
    for name, expected in WEIGHTS[model].items():
        if (files[name]["size"], files[name]["lfs"]["sha256"]) != expected:
            raise ValueError(f"Unexpected weight metadata: {model}/{name}")
    return files


class ShapeIndex(pickle.Unpickler):
    """Read the two pinned torch ZIP indices as shape tuples, without tensor storage or imports."""

    def persistent_load(self, storage):
        return None

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return lambda storage, offset, shape, *unused: tuple(shape)
        if module == "torch" and name in ("FloatStorage", "LongStorage"):
            return None
        raise ValueError(f"Unexpected checkpoint index global: {module}.{name}")


def inspect_header(model, name):
    size, _ = WEIGHTS[model][name]
    length, query = (1048576, "?header=1m") if model == "aradf" else (131072, "?preview=128k")
    request = Request(url(model, name) + query, headers={"Range": f"bytes=0-{length-1}"})
    with urlopen(request, timeout=45) as response:
        if response.status != 206 or response.headers["Content-Range"] != f"bytes 0-{length-1}/{size}":
            raise ValueError(f"Server did not honor the bounded checkpoint probe for {name}.")
        header = response.read(length)
    markers = {"best_model.pth": (b"PK\x03\x04", b"data.pkl", b"model_state", b"frontend"),
               "xlsr2_300m.pt": (b"PK\x03\x04", b"data.pkl", b"cfg", b"encoder"),
               "model.bin": (b"WhisperSpec\0", b"decoder/activation")}
    if len(header) != length or not all(marker in header for marker in markers[name]):
        raise ValueError(f"Unexpected checkpoint format: {name}")
    if model == "aradf":
        if hashlib.sha256(header).hexdigest() != ARADF_PREFIX_SHA256[name]:
            raise ValueError(f"Unexpected checkpoint index digest: {name}")
        # The first ZIP member is the uncompressed data.pkl. Skip the local file header.
        offset = 30 + sum(struct.unpack_from("<HH", header, 26))
        index = ShapeIndex(io.BytesIO(header[offset:])).load()
        return index["model_state" if name == "best_model.pth" else "model"]


def check_aradf_shapes(detector, xlsr):
    key = "encoder.layers.23.self_attn.k_proj.weight"
    if (xlsr[key], detector["frontend.model." + key], detector["losses.0.fc.weight"],
        detector["losses.0.fc.bias"]) != ((1024, 1024), (1024, 1024), (2, 160), (2,)):
        raise ValueError("Incompatible XLS-R width, transformer depth or classification head.")
    for name, shape in detector.items():
        if name.startswith("frontend.model."):
            source = name.removeprefix("frontend.model.")
            if source in xlsr and xlsr[source] != shape:
                raise ValueError(f"Incompatible frontend tensor: {source}")


def aradf_checkpoint_space(folder, *, require_space=False):
    """A partial transfer is staged beside its final file, then renamed on the same volume."""
    missing = 0
    for name, (size, _) in WEIGHTS["aradf"].items():
        path = folder / name
        if not path.exists():
            missing += size
        elif not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Unexpected cached checkpoint size or type: {path}.")
    required = missing + 2 * GIB
    free = shutil.disk_usage(folder).free
    result = dict(checkpoint_dir=str(folder), missing_weight_bytes=missing, headroom_bytes=2*GIB,
                  required_free_bytes=required, available_bytes=free, fits=free >= required)
    if require_space and free < required:
        raise RuntimeError(f"Insufficient checkpoint scratch space: {result}")
    return result


def file_hash(stream, size, is_weight, dest=None):
    digest = hashlib.sha256() if is_weight else hashlib.sha1(f"blob {size}\0".encode())
    count = 0
    while chunk := stream.read(min(2**20, size + 1 - count)):
        count += len(chunk)
        if count > size:
            raise ValueError("Asset exceeds pinned size.")
        digest.update(chunk)
        if dest is not None:
            dest.write(chunk)
    if count != size:
        raise ValueError("Incomplete asset transfer.")
    return digest.hexdigest()


def asset(model, info, folder, *, weights=False):
    require_kaggle()
    name, size = info["rfilename"], info["size"]
    if name in WEIGHTS[model]:
        if not weights:
            raise ValueError("Weight transfer requires the explicit benchmark step.")
        expected = WEIGHTS[model][name][1]
    else:
        if size > 4_000_000 or weights:
            raise ValueError("Unexpected auxiliary asset.")
        expected = info["blobId"]
    path = folder / name
    if path.is_file():
        with path.open("rb") as data:
            if file_hash(data, size, weights) == expected:
                return path
        raise ValueError(f"Cached asset failed integrity checking: {path}. Use a fresh session.")
    with NamedTemporaryFile(dir=folder, delete=False) as temp:
        pending = Path(temp.name)
    try:
        with urlopen(url(model, name) + "?download=true", timeout=120) as response, pending.open("wb") as out:
            if file_hash(response, size, weights, out) != expected:
                raise ValueError(f"Integrity check failed: {name}")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    return path


def publisher_module(folder):
    spec = importlib.util.spec_from_file_location("aradf_publisher", folder / "run_inference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_runtime(task):
    if task == "whisper":
        for name, expected in whisper_pins(sys.version_info[:2]).items():
            actual = packages.version(name)
            if actual != expected:
                raise RuntimeError(f"Whisper worker requires {name}=={expected}, found {actual}. "
                                   "Run the package installation cell.")
        for library in ("libcublas.so.12", "libcudnn.so.9", "libcudnn_ops.so.9"):
            ctypes.CDLL(library)
        import ctranslate2
        from faster_whisper import WhisperModel
        if ctranslate2.get_cuda_device_count() < 1 or "float16" not in ctranslate2.get_supported_compute_types("cuda", 0):
            raise RuntimeError("CTranslate2 cannot run float16 on the selected GPU.")
        print(f"Whisper GPU runtime ready on Python {sys.version.split()[0]} (CUDA 12, cuDNN 9, float16).")
    else:
        require_aradf_worker()
        import torch
        import torchaudio
        import torchvision
        from librosa import load as load_audio
        from omegaconf import OmegaConf
        from deepfense.models.modules.fairseq_local.loader import load_fairseq_model
        from deepfense import models
        from deepfense.utils import registry
        origin = json.loads(packages.distribution("deepfense").read_text("direct_url.json") or "{}")
        if origin.get("vcs_info", {}).get("commit_id") != DEEPFENSE:
            raise RuntimeError("Install the pinned DeepFense Git revision.")
        if ((torch.__version__, torchaudio.__version__, torchvision.__version__) !=
                ("2.8.0+cu126", "2.8.0+cu126", "0.23.0+cu126") or torch.version.cuda != "12.6"
                or not torch.cuda.is_available() or not torch.backends.cudnn.is_available()):
            raise RuntimeError("ArA-DF requires the configured CUDA 12.6 PyTorch wheel family.")
        for table, key in [(registry.DETECTOR_REGISTRY, "StandardDetector"),
                           (registry.FRONTEND_REGISTRY, "wav2vec2"), (registry.BACKEND_REGISTRY, "AASIST"),
                           (registry.LOSS_REGISTRY, "CrossEntropy")]:
            table.get(key)
        torch.empty(1, device="cuda").add_(1)
        torch.cuda.synchronize()
        print(f"ArA-DF worker ready: {sys.executable}, torch {torch.__version__}, "
              f"cuDNN {torch.backends.cudnn.version()}, GPU {torch.cuda.get_device_name(0)}.", flush=True)


def inspect_model(model):
    files = manifest(model)
    folder = SCRATCH / REVISIONS[model]
    folder.mkdir(exist_ok=True)
    if model == "aradf":
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(asset(model, files["config.yaml"], folder))
        asset(model, files["run_inference.py"], folder)
        pub = publisher_module(folder)
        m = cfg.model
        if (m.type, m.frontend.type, m.frontend.args.source, m.backend.type, m.backend.args.input_dim,
            m.loss[0].type, m.loss[0].n_classes, cfg.data.label_map.spoof, cfg.data.label_map.bonafide,
            cfg.data.sampling_rate, cfg.data.test.base_transform[0].max_len, pub.MAX_LEN) != (
                "StandardDetector", "wav2vec2", "fairseq", "AASIST", 1024, "CrossEntropy", 2, 0, 1,
                16000, 64600, 64600):
            raise ValueError("Publisher configuration is incompatible with this evaluation.")
    else:
        from tokenizers import Tokenizer
        for name in ("config.json", "tokenizer.json", "vocabulary.txt"):
            asset(model, files[name], folder)
        config = json.loads((folder / "config.json").read_text())
        token = Tokenizer.from_file(str(folder / "tokenizer.json")).token_to_id("<|ar|>")
        if token is None or token not in config["lang_ids"]:
            raise ValueError("Tokenizer/config do not support Arabic transcription.")
    indices = {name: inspect_header(model, name) for name in WEIGHTS[model]}
    if model == "aradf":
        check_aradf_shapes(indices["best_model.pth"], indices["xlsr2_300m.pt"])
    print("Verified", REPOS[model], REVISIONS[model], flush=True)
    return folder, files


def clips(task):
    prepare.ROOT = SCRATCH / "public-audio"
    prepare.samples(include_synthetic=(task == "aradf"))
    folder = prepare.ROOT / "samples"
    refs = json.loads((folder / "references.json").read_text(encoding="utf-8"))
    rows = []
    for index, (name, digest) in enumerate(prepare.HUMAN.items()):
        local = f"human-{index}.wav"
        rows.append((folder / local, dict(sample=name, sha256=digest, truth="bonafide", reference=refs[local])))
    if task == "aradf":
        for name, (_, _, digest) in prepare.SYNTH.items():
            rows.append((folder / (name + ".wav"), dict(sample=name + ".wav", sha256=digest, truth="spoof")))
    return rows


def whisper_rows(model, folder, inputs):
    from faster_whisper import WhisperModel
    start = perf_counter()
    network = WhisperModel(str(folder), device="cuda", device_index=0, compute_type="float16",
                           local_files_only=True)
    load_s = perf_counter() - start
    rows = []
    for path, sample in inputs:
        waveform = decode_audio(path)
        start = perf_counter()
        segments, _ = network.transcribe(waveform, language="ar", task="transcribe", beam_size=5,
                                         temperature=0.0, vad_filter=False, condition_on_previous_text=False)
        segments = [dict(start=s.start, end=s.end, text=s.text) for s in segments]
        elapsed = perf_counter() - start
        rows.append(dict(sample, model=model, revision=REVISIONS[model], load_s=load_s,
                         audio_s=len(waveform)/16000, inference_s=elapsed, segments=segments,
                         transcript="".join(s["text"] for s in segments).strip()))
    return rows


def aradf_rows(model, folder, inputs):
    import torch
    from omegaconf import OmegaConf
    pub = publisher_module(folder)
    cfg = OmegaConf.load(folder / "config.yaml")
    cfg.model.frontend.args.ckpt_path = str(folder / "xlsr2_300m.pt")
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    network = pub.build_detector(cfg.model.type, OmegaConf.to_container(cfg.model, resolve=True))
    checkpoint = torch.load(folder / "best_model.pth", map_location="cpu", weights_only=False)
    network.load_state_dict(checkpoint.get("model_state", checkpoint), strict=True)
    del checkpoint
    gc.collect()
    network.eval().to("cuda")
    torch.cuda.synchronize()
    load_s = perf_counter() - start
    rows = []
    with torch.inference_mode():
        for path, sample in inputs:
            raw = pub.load_audio(str(path), 16000)
            if not len(raw):
                raise ValueError(f"Empty decoded audio: {path.name}")
            batch = torch.from_numpy(pub.pad_or_trim(raw, pub.MAX_LEN)).unsqueeze(0).to("cuda")
            torch.cuda.synchronize()
            start = perf_counter()
            output = network(batch)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            score = float(pub.model_scores(output)[0])
            logits = output["logits"]
            if logits.shape != (1, 2) or not torch.isfinite(logits).all():
                raise ValueError("Unexpected detector output.")
            prediction = ["spoof", "bonafide"][int(logits.argmax(dim=1).item())]
            rows.append(dict(sample, model=model, revision=REVISIONS[model], audio_s=len(raw)/16000,
                             load_s=load_s, inference_s=elapsed, bonafide_score=score, predicted=prediction,
                             logits=logits[0].tolist(), peak_torch_allocated_bytes=torch.cuda.max_memory_allocated()))
    return rows


def main(task, action):
    from sada_source import SHA256
    hardware = preflight(task)
    check_runtime(task)
    models = ["base", "small"] if task == "whisper" else ["aradf"]
    plans = {model: inspect_model(model) for model in models}
    print(json.dumps(hardware), flush=True)
    if task == "aradf":
        print(json.dumps(aradf_checkpoint_space(plans["aradf"][0], require_space=action == "run")), flush=True)
    if action == "inspect":
        return
    if action != "run":
        raise ValueError("Explicit run action required.")
    inputs = clips(task)
    rows, memory = [], {}
    for model, (folder, files) in plans.items():
        for name in WEIGHTS[model]:
            if model == "aradf":
                aradf_checkpoint_space(folder, require_space=True)
            asset(model, files[name], folder, weights=True)
        with measure_process() as measured, gpu_memory(hardware["gpu_uuid"]) as vram:
            batch = (whisper_rows if task == "whisper" else aradf_rows)(model, folder, inputs)
        memory[model] = dict(measured, gpu=vram)
        rows.extend(batch)
        gc.collect()
    environment = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines()
    export(task, dict(hardware=hardware, source_sha256=SHA256, packages=environment,
                      process_memory=memory, fleurs=prepare.FLEURS, aslc_version=5,
                      model_revisions={m: REVISIONS[m] for m in models}), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["whisper", "aradf"])
    parser.add_argument("action", choices=["inspect", "run"])
    options = parser.parse_args()
    main(options.task, options.action)
