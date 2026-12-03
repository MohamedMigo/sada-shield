"""Offline NAVER AASIST-L fallback. Uses upstream architecture and trained weights."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from time import perf_counter

from sada.modules.audio_common import RATE, decode_audio, measure_process, run_cli

HASHES = {
    "AASIST.py": "9e0d3e80937dd0577beea7883098465a479da23a198ebc0d712abcc59b0bec50",
    "AASIST-L.conf": "9e2e2610b2260b421bf2083646dde4747a6a5cdd138015066d83bc61b6b214cf",
    "AASIST-L.pth": "814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a",
}


def score(audio: Path, model_dir: Path, device: str = "cpu"):
    import numpy as np
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this PyTorch installation.")
    torch.set_num_threads(4)
    with measure_process() as metrics:
        start = perf_counter()
        waveform = decode_audio(audio)
        metrics["decode_s"] = round(perf_counter() - start, 4)
        start = perf_counter()
        for name, digest in HASHES.items():
            if sha256((model_dir / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected AASIST-L file: {name}")
        spec = importlib.util.spec_from_file_location("naver_aasist", model_dir / "AASIST.py")
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        config = json.loads((model_dir / "AASIST-L.conf").read_text())["model_config"]
        model = upstream.Model(config)
        model.load_state_dict(torch.load(model_dir / "AASIST-L.pth", map_location="cpu", weights_only=True),
                              strict=True)
        model.to(device).eval()
        if device == "cuda":
            torch.cuda.synchronize()
        metrics["load_s"] = round(perf_counter() - start, 4)
        start = perf_counter()
        # Official evaluation takes the leading 64,600 samples and repeat-pads short inputs.
        window = np.resize(waveform, config["nb_samp"])
        with torch.inference_mode():
            _, logits = model(torch.from_numpy(window)[None].to(device))
            values = logits[0].cpu().tolist()
        metrics["inference_s"] = round(perf_counter() - start, 4)
    if len(values) != 2 or not np.isfinite(values).all():
        raise ValueError("Detector returned invalid logits.")
    return {"model": "NAVER AASIST-L", "device": device, "duration_s": len(waveform) / RATE,
            "observed_audio_s": min(len(waveform), len(window)) / RATE,
            "label": ["spoof", "bonafide"][int(np.argmax(values))], "spoof_logit": values[0],
            "bonafide_logit": values[1], "metrics": metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    raise SystemExit(run_cli(score, parser.parse_args()))
