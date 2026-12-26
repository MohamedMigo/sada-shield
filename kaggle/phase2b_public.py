"""Bounded Kaggle-only acquisition for standalone, attributed diagnostic sets."""

import csv
import io
from hashlib import sha1, sha256
from pathlib import Path, PurePosixPath
import tarfile
from urllib.request import Request, urlopen
import zlib

from experiments.audio import prepare
import phase2b as ev
import sada_runtime as rt

FLEURS_REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
ASLC_DOI = "10.17632/p384bgyzz3.5"
TSV_BYTES = 324236
PREFIX = 8 * 1024**2


def bounded(url, size, *, offset=None, total=None):
    rt.require_kaggle()
    if not 0 < size <= PREFIX:
        raise ValueError("Request exceeds acquisition budget.")
    headers = {"Accept-Encoding": "identity"}
    if offset is not None:
        span = f"{offset}-{offset+size-1}"
        headers["Range"] = "bytes=" + span
        url += "?range=" + span
    with urlopen(Request(url, headers=headers), timeout=60) as response:
        if offset is not None:
            cr = response.headers.get("Content-Range", "").split("/")
            if (response.status != 206 or len(cr) != 2 or cr[0] != "bytes " + span
                    or not cr[1].isdigit() or int(cr[1]) <= offset+size-1
                    or (total is not None and int(cr[1]) != total)):
                raise ValueError("Server did not honor the pinned byte range.")
        data = response.read(size + 1)
    if len(data) != size:
        raise ValueError("Unexpected transfer length.")
    return data


def fleurs(folder):
    raw = bounded(prepare.FLEURS + "/test.tsv", TSV_BYTES)
    if sha1(f"blob {TSV_BYTES}\0".encode() + raw).hexdigest() != "2ba16a9f43f6fee262819f2bee5fd6662a748d98":
        raise ValueError("FLEURS reference table differs from the pinned Git blob.")
    refs = {r[1]: r[3] for r in csv.reader(io.StringIO(raw.decode()), delimiter="\t")}
    prefix = bounded(prepare.FLEURS + "/audio/test.tar.gz", PREFIX, offset=0, total=243532527)
    rows = []
    with tarfile.open(fileobj=io.BytesIO(prefix), mode="r|gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name).name
            if not member.isfile() or name not in refs or name in prepare.HUMAN:
                continue
            if not 0 < member.size <= 2_000_000:
                continue
            data = archive.extractfile(member).read(member.size)
            checksum = sha256(data).hexdigest()
            if checksum in prepare.HUMAN.values() or any(r["sha256"] == checksum for r in rows):
                continue
            if (len(data) != member.size or data[:4] != b"RIFF" or data[8:12] != b"WAVE" or not refs[name].strip()
                    or not name.isascii() or not name.removesuffix(".wav").isdigit()):
                raise ValueError("Incomplete FLEURS sample.")
            ev.atomic_write(folder / name, data)
            rows.append(dict(path=name, id=name, sha256=checksum, reference=refs[name], authenticity="bonafide"))
            if len(rows) == 8:
                return dict(source="google/fleurs", revision=FLEURS_REV, split="ar_eg/test",
                            license="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/",
                            credit="Conneau et al., Google FLEURS", url=prepare.FLEURS, changes="subset; original audio",
                            purpose="standalone ASR", selection="first eight eligible TAR members after Phase 2A exclusions",
                            archive_prefix_sha256=sha256(prefix).hexdigest(), rows=rows)
    raise ValueError("The fixed prefix did not contain eight eligible clips.")


def aslc(folder):
    rows = []
    for name, (offset, size, checksum) in sorted(prepare.SYNTH.items()):
        compressed = bounded(prepare.ASLC, size, offset=offset)
        inflater = zlib.decompressobj(-15)
        data = inflater.decompress(compressed, 8_000_001)
        if len(data) > 8_000_000 or not inflater.eof or sha256(data).hexdigest() != checksum:
            raise ValueError(f"Changed ASLC member {name}.")
        ev.atomic_write(folder / (name + ".wav"), data)
        rows.append(dict(id=name, path=name+".wav", sha256=checksum, authenticity="spoof",
                         generator="OpenAI TTS", fraud="not_scam", compressed_start=offset, compressed_bytes=size))
    return dict(source="ASLC-448", revision=ASLC_DOI, split="publisher audio/not_scam", license="CC BY 4.0",
                credit="Mohammed Tawfik", url="https://doi.org/" + ASLC_DOI, changes="subset; original audio",
                methodology="https://doi.org/10.7717/peerj-cs.3985", license_url="https://creativecommons.org/licenses/by/4.0/",
                purpose="standalone synthetic diagnostic; repeat of Phase 2A; excluded from fraud evaluation", rows=rows)


def acquire(choice, source_hash, previous=None):
    rt.require_kaggle()
    options = {"fleurs": fleurs, "aslc": aslc}
    if choice not in options:
        raise ValueError("Only the two rights-cleared standalone sources are supported.")
    key = ev.fingerprint([source_hash, choice, FLEURS_REV if choice == "fleurs" else ASLC_DOI])
    folder = rt.WORK / "sada-results/standalone" / choice / key
    if previous:
        previous = Path(previous).resolve()
        if not previous.is_relative_to(rt.INPUT.resolve()) or not previous.is_dir():
            raise ValueError("Choose the saved standalone output directory under Kaggle Input.")
    for base in [folder, previous]:
        if base is None or not (base / "provenance.json").is_file():
            continue
        record = ev.read_stage(base, None, "provenance", key)["data"]
        for row in record["rows"]:
            name = row["path"]
            if (Path(name).name != name or not name.endswith(".wav") or not (base/name).is_file()
                    or (base/name).stat().st_size > 8_000_000 or ev.digest(base/name) != row["sha256"]):
                raise ValueError("Corrupt standalone sample.")
            if base != folder:
                ev.atomic_write(folder/name, (base/name).read_bytes())
        break
    else:
        record = options[choice](folder)
    ev.save_stage(folder / "provenance.json", key, record)
    ev.export_table(folder / "samples.csv", record["rows"])
    text = "".join(f"{ev.digest(folder/name)}  {name}\n" for name in ("provenance.json", "samples.csv"))
    ev.atomic_write(folder / "SHA256SUMS", text.encode())
    print(folder)
    return folder
