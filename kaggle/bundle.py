"""Build a deterministic code-only notebook input from an explicit allowlist."""

from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
API = HERE.parent / "apps/api"
MODULES = ("sada_runtime.py", "sada_models.py", "sada_metrics.py")
API_FILES = (
    "experiments/audio/prepare.py", "experiments/audio/evaluate.py",
    "sada/__init__.py", "sada/modules/__init__.py", "sada/modules/audio_common.py",
    "sada/modules/audio_deepfake/__init__.py", "sada/modules/audio_deepfake/score.py",
)


def build(destination):
    files = {name: (HERE / name).read_bytes() for name in MODULES}
    files.update({name: (API / name).read_bytes() for name in API_FILES})
    files.update({"experiments/__init__.py": b"", "experiments/audio/__init__.py": b""})
    files = {name: data.replace(b"\r\n", b"\n") for name, data in files.items()}
    fingerprint = sha256()
    for name, data in sorted(files.items()):
        fingerprint.update(name.encode() + b"\0" + sha256(data).digest())
    files["sada_source.py"] = f'SHA256 = "{fingerprint.hexdigest()}"\n'.encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w") as archive:
        for name, data in sorted(files.items()):
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    return fingerprint.hexdigest()


if __name__ == "__main__":
    dest = HERE / "dist/sada-audio-source.zip"
    print(build(dest), dest)
