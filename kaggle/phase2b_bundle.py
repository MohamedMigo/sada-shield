"""Build the reviewed Phase 2B code dataset, preserving the historical Phase 2A input."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import bundle

BASE = "456f8c66591fd4460a6aa2b73cbda66e9206dc843a26e853b580d82b75f2ac6d"


def build(destination):
    with TemporaryDirectory() as tmp:
        base = Path(tmp) / "base.zip"
        if bundle.build(base) != BASE:
            raise ValueError("Phase 2A source fingerprint changed.")
        with ZipFile(base) as archive:
            files = {k: archive.read(k) for k in archive.namelist()}
    for name in ("phase2b.py", "phase2b_worker.py", "phase2b_run.py", "phase2b_public.py",
                 "phase2b_custom.py", "phase2b_kit.py", "phase2b_tts.py"):
        files[name] = (bundle.HERE / name).read_bytes()
    for name in ("__init__.py", "model.py", "preprocessing.py"):
        path = "sada/modules/fraud_nlp/" + name
        files[path] = (bundle.API / path).read_bytes()
    files = {k: v.replace(b"\r\n", b"\n") for k, v in files.items()}
    h = sha256()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w") as archive:
        for name, data in sorted(files.items()):
            h.update(name.encode() + b"\0" + sha256(data).digest())
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    return h.hexdigest()


if __name__ == "__main__":
    target = bundle.HERE / "dist/sada-phase2b-source.zip"
    print(build(target), target)
