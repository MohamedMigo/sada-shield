"""Offline entry point for a provisioned inference interpreter. Never fetch assets."""

from contextlib import redirect_stdout
from hashlib import sha256, sha1
from importlib.metadata import distribution
import json
from pathlib import Path
import sys
from time import perf_counter

MODELS = {
    "tiny": ("Systran/faster-whisper-tiny", "d90ca5fe260221311c53c58e660288d3deb8d356"),
    "small": ("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120"),
    "aasist": ("NAVER/AASIST-L", "a04c9863f63d44471dde8a6abcb3b082b07cd1d1"),
    "aradf": ("ArabicSpeech/ArA-DF-Baseline", "31c6c432bfcceaf54b3da9dbb07a9ad2e1ff6e37"),
}
FILES = {
    "tiny": {"model.bin": "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1",
             "config.json": "a73a28cdfe1c43ccc7202fa333d1f89c202477271407ae9a7f19afa52039cac8",
             "tokenizer.json": "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
             "vocabulary.txt": "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"},
    "small": {"model.bin": "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671",
              "config.json": "e5047537059bd8f182d9ca64c470201585015187",
              "tokenizer.json": "7818adb6de9fa3064d3ff81226fdd675be1f6344",
              "vocabulary.txt": "c9074644d9d1205686f16d411564729461324b75"},
    "aradf": {"best_model.pth": "a1c6d6aab852c61032c41b42646688689b656a8b9f0e200f2a587f08c0951a34",
              "xlsr2_300m.pt": "b08927597f2c9eb2ebd7dcc3ac78ee4b5f6021cbac4b3a6c5a9deec445d80ed9",
              "config.yaml": "982049824de575f7bdf24690fd67b81217071526",
              "run_inference.py": "411423b63702345ba63ca333b762fddab8f72504"},
}


def verify_files(kind, folder):
    for name, expected in FILES.get(kind, {}).items():
        path = folder/name
        # Small non-LFS files in the HF release index have Git blob object IDs.
        digest = sha256() if len(expected) == 64 else sha1(f"blob {path.stat().st_size}\0".encode())
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Model integrity check failed for {name}.")


def infer(kind, path, folder):
    started = perf_counter()
    verify_files(kind, folder)
    if kind == "tiny":
        from sada.modules.speech_recognition.transcribe import transcribe
        result = dict(language="ar", text=transcribe(path, folder)["text"])
    elif kind == "aasist":
        from sada.modules.audio_deepfake.score import score
        row = score(path, folder)
        result = dict(label=row["label"], observed_s=row["observed_audio_s"], bonafide_logit=row["bonafide_logit"],
                      spoof_logit=row["spoof_logit"])
    else:
        # Reuse the exact experiment inference functions with pre-mounted read-only assets.
        sys.path.insert(0, str(Path(__file__).resolve().parents[4]/"kaggle"))
        from sada_models import whisper_rows, aradf_rows, check_runtime
        inputs = [(path, {})]
        if kind == "small":
            check_runtime("whisper")
            row, = whisper_rows(kind, folder, inputs)
            result = dict(language="ar", text=row["transcript"])
        else:
            from sada_runtime import ARADF_PYTHON, DEEPFENSE
            import platform
            import torch
            import torchaudio
            import torchvision
            origin = json.loads(distribution("deepfense").read_text("direct_url.json") or "{}")
            if (platform.python_version() != ARADF_PYTHON or origin.get("vcs_info", {}).get("commit_id") != DEEPFENSE
                    or (torch.__version__, torchaudio.__version__, torchvision.__version__) !=
                    ("2.8.0+cu126", "2.8.0+cu126", "0.23.0+cu126") or torch.version.cuda != "12.6"
                    or not torch.cuda.is_available() or not torch.backends.cudnn.is_available()):
                raise RuntimeError("Incompatible ArA-DF interpreter, DeepFense or CUDA runtime.")
            row, = aradf_rows(kind, folder, inputs)
            result = dict(label=row["predicted"], observed_s=min(row["audio_s"], 64600/16000),
                          bonafide_logit=row["logits"][1], spoof_logit=row["logits"][0])
    name, revision = MODELS[kind]
    return dict(result, model=name, revision=revision, processing_s=perf_counter()-started)


if __name__ == "__main__":
    with redirect_stdout(sys.stderr):
        result = infer(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
    print(json.dumps(result, allow_nan=False))
