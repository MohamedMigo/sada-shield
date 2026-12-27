"""Paired CPU diagnostic only. See docs/rawnetlite-license.txt and Phase 7 report."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn

from experiments.audio.prepare import SYNTH
from sada.audio.local_worker import WINDOW, load_detector
from sada.modules.audio_common import decode_audio
from .provision_phase7 import MODEL, ROOT, verify
from .signal_checks import PINS, telephone_channel


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(64, 64, 3, padding=1)
        self.conv2 = nn.Conv1d(64, 64, 3, padding=1)
        self.bn1, self.bn2 = nn.BatchNorm1d(64), nn.BatchNorm1d(64)

    def forward(self, x):
        residual = self.bn1(self.conv1(x)).relu()
        return (self.bn2(self.conv2(residual)) + x).relu()


class RawNetLite(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_pre = nn.Conv1d(1, 64, 3, padding=1)
        self.bn_pre = nn.BatchNorm1d(64)
        self.resblock1, self.resblock2, self.resblock3 = Block(), Block(), Block()
        self.pool = nn.AdaptiveAvgPool1d(64)
        self.gru = nn.GRU(64, 128, batch_first=True, bidirectional=True)
        self.fc1, self.fc2 = nn.Linear(256, 64), nn.Linear(64, 1)

    def forward(self, x):
        x = self.bn_pre(self.conv_pre(x)).relu()
        x = self.resblock3(self.resblock2(self.resblock1(x)))
        sequence, _ = self.gru(self.pool(x).transpose(1, 2))
        return self.fc2(self.fc1(sequence[:, -1]))


def load_candidate():
    _, _, name, size, pin = MODEL["rawnet"]
    file = ROOT / "rawnet" / name
    verify(file, size, pin)
    model = RawNetLite()
    model.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"), strict=True)
    model.eval()

    @torch.inference_mode()
    def detect(audio):
        peak = np.abs(audio).max()
        if len(audio) != WINDOW or not np.isfinite(peak) or peak <= 0:
            raise ValueError("Full, non-silent 16 kHz window required")
        logit = model(torch.from_numpy(audio[:48000] / peak)[None, None]).item()
        if not np.isfinite(logit):
            raise ValueError("Invalid RawNetLite output")
        return "spoof" if logit > 0 else "bonafide"

    return detect


def run():
    base = ROOT.parent / "phase-2a"
    aasist = load_detector(base / "aasist-l", "cpu")
    detectors = {"AASIST-L": lambda x: aasist(x)["label"], "RawNetLite": load_candidate()}
    clips = [(f"human-{i}", pin, "bonafide") for i, pin in enumerate(PINS)]
    clips += [(name, pin, "spoof") for name, (_, _, pin) in SYNTH.items()]
    results = []
    for name, pin, label in clips:
        source = base / "samples" / (name + ".wav")
        if sha256(source.read_bytes()).hexdigest() != pin:
            raise ValueError("Unverified sample")
        x = decode_audio(source)
        noise = np.random.default_rng(int(pin[:8], 16)).standard_normal(len(x))
        noisy = x + noise * (np.linalg.norm(x) / np.linalg.norm(noise)) * 10**(-12/20)
        noisy /= max(1, np.abs(noisy).max())
        for condition, signal in (("clean", x), ("telephone", telephone_channel(x)), ("noise12", noisy)):
            for i in range(len(x) // WINDOW):
                data = np.ascontiguousarray(signal[i*WINDOW:(i+1)*WINDOW], dtype=np.float32)
                row = dict(recording=name, window=i, reference=label, condition=condition)
                for key, detect in detectors.items():
                    start = perf_counter()
                    row[key] = detect(data)
                    row[key+"_s"] = perf_counter() - start
                results.append(row)
    print(json.dumps(results))


if __name__ == "__main__":
    run()
