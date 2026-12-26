"""Explicitly fetch pinned assets into ignored local storage. No download on inference."""

import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
from tempfile import NamedTemporaryFile
import zlib

from sada.modules.audio_deepfake.score import HASHES

ROOT = Path(__file__).resolve().parents[2] / "data/phase-2a"
WHISPER = "https://huggingface.co/Systran/faster-whisper-tiny/resolve/d90ca5fe260221311c53c58e660288d3deb8d356"
AASIST = "https://raw.githubusercontent.com/clovaai/aasist/a04c9863f63d44471dde8a6abcb3b082b07cd1d1"
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ar_eg"
ASLC = "https://data.mendeley.com/public-files/datasets/p384bgyzz3/files/ac79319b-04e4-4da1-bb1a-e32b9064bfa8/file_downloaded"

HUMAN = {
    "10019390257075855641.wav": "40d979a6239fc08951f387c671fb5fc46fffdc5df823ed1dbdb809bc75e26620",
    "10035416633083120372.wav": "318e95704f15e5050d5f3703172415c5e9d7f83495c3589590e8c4ca8b2628f6",
    "10080665469720750912.wav": "cca59df14be2fc8fd0f064dd7ad524878db5e976b03634db7833f0268e18a058",
}
# Compressed member payload offset and length in the specific ASLC v5 audio.zip.
SYNTH = {
    "CONV_0195": (132391, 385521, "d9be26871d804f9fb71d9cfe7eb0da79f8d87b1a2ca8434b796254f3f7f513d0"),
    "CONV_0331": (517998, 445228, "6b0666b6e99c5ecf36b74a38ea4b51648a57fe28d8a4f8fc91f5c9ee5770c064"),
    "CONV_0150": (963312, 971137, "d07e43c7ad8fa86d79033dbd622a48207ae76f2cefc9838e75dda09c8f035ad4"),
}


def fetch(url, limit, offset=None):
    if limit > 50_000_000:
        raise ValueError("Local downloads are limited to 50 MB. Use the Kaggle workflow for larger files.")
    cmd = ["curl", "--fail", "--silent", "--show-error", "--location", "--max-time", "180",
           "--max-filesize", str(limit)]
    if offset is not None:
        span = f"{offset}-{offset + limit - 1}"
        cmd.extend(["--range", span])
        url += "?range=" + span
    data = subprocess.check_output([*cmd, url])
    if len(data) > limit or (offset is not None and len(data) != limit):
        raise ValueError("Unexpected download length.")
    return data


def save_verified(path, data, digest):
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    pending = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def models(kind):
    if kind == "whisper":
        url, directory = WHISPER, ROOT / "whisper-tiny"
        files = {
            "model.bin": (75538270, "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"),
            "config.json": (2249, "a73a28cdfe1c43ccc7202fa333d1f89c202477271407ae9a7f19afa52039cac8"),
            "tokenizer.json": (2203239, "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
            "vocabulary.txt": (459861, "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
        }
    else:
        url, directory = AASIST, ROOT / "aasist-l"
        files = {
            "models/AASIST.py": (50000, HASHES["AASIST.py"]),
            "config/AASIST-L.conf": (999, HASHES["AASIST-L.conf"]),
            "models/weights/AASIST-L.pth": (426428, HASHES["AASIST-L.pth"]),
            "LICENSE": (1064, "da2e79b8592d166ef505224300968b80ebe1e4c217c43b94a5ec627d81cd4142"),
        }
    directory.mkdir(parents=True, exist_ok=True)
    for remote, (limit, digest) in files.items():
        path = directory / PurePosixPath(remote).name
        if path.is_file() and sha256(path.read_bytes()).hexdigest() == digest:
            continue
        save_verified(path, fetch(f"{url}/{remote}", limit), digest)


def samples(*, include_synthetic=True):
    directory = ROOT / "samples"
    directory.mkdir(parents=True, exist_ok=True)
    refs = {}
    tsv = fetch(FLEURS + "/test.tsv", 2_000_000).decode("utf-8")
    rows = {r[1]: r for r in csv.reader(io.StringIO(tsv), delimiter="\t")}
    prefix = fetch(FLEURS + "/audio/test.tar.gz", 2**21, offset=0)
    with tarfile.open(fileobj=io.BytesIO(prefix), mode="r|gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name).name
            if name not in HUMAN:
                continue
            filename = f"human-{list(HUMAN).index(name)}.wav"
            save_verified(directory / filename, archive.extractfile(member).read(), HUMAN[name])
            refs[filename] = rows[name][3]
            if len(refs) == len(HUMAN):
                break
    if len(refs) != len(HUMAN):
        raise ValueError("Missing expected human recordings.")
    if include_synthetic:
        for name, (start, length, digest) in SYNTH.items():
            data = zlib.decompress(fetch(ASLC, length, offset=start), -15)
            save_verified(directory / f"{name}.wav", data, digest)
    (directory / "references.json").write_text(json.dumps(refs, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=["whisper", "aasist", "samples"])
    args = parser.parse_args()
    if args.asset == "samples":
        samples()
    else:
        models(args.asset)
