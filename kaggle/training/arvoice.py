"""Bounded, training-only acquisition of matched MSA scripts for human review."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from sada_runtime import require_kaggle, SCRATCH, WORK
from sada.modules.fraud_nlp.preprocessing import normalize_arabic
from .data import digest, dump, write_lines
from .stages import fingerprint, stage

REV = "98ade23b24851329f0a528dac4edc0f453f71121"
REPO = "https://huggingface.co/datasets/MBZUAI/ArVoice"
URL = f"{REPO}/resolve/{REV}/"
# Original tracks only. HF LFS SHA-256, bytes, speaker, engine family.
SHARDS = {
    "Human_3/train-00001-of-00002.parquet": (
        "4b5770db1c63f94a7eda9e6dcba52bd1509bb2345abd7cf50a8bb100a11a4ee5", 278486292, "male_asc", None),
    "Synthetic/train-00003-of-00033.parquet": (
        "1c9a62aeea044ca86c4eda380aad13064943902d20bcc1a0adba9ea825bee678", 359193790, "ar-XA-Standard-A", "google-standard"),
    "Synthetic/train-00024-of-00033.parquet": (
        "df880f2deb961d4e35fcb778fd039ea9ad8015a2583b09c252da54ca377c1f44", 393808112, "ar-XA-Wavenet-B", "google-wavenet"),
}
SOURCE = "mbzuai-arvoice-asc"
PER_ENGINE = 32
SELECTION = "ffc353f4a0f859a549611961ed74e195c307ff3e0b7c00da27d7d7d1e597effd"
HOSTED_SOURCE = "88f397cfd60ba09f699dd978da13a7612eb56f71621881eb6829a1dac552e5f4"
HOSTED_RECEIPT = "4cd9ebc7aad1decb7d579f9660d127ed951b1ac0db60f3629d275fe08011bde1"
CREDIT = dict(license="CC BY 4.0", rights_ref=f"{REPO}/blob/{REV}/README.md",
              attribution="Toyin, Marew, Alblooshi, Magdy and Aldarmaki, ArVoice, Interspeech 2025. "
              "https://www.isca-archive.org/interspeech_2025/toyin25_interspeech.html. "
              "Nawar Halabi, Arabic Speech Corpus, https://en.arabicspeechcorpus.com/ (CC BY 4.0).",
              revision=REV, license_url="https://creativecommons.org/licenses/by/4.0/",
              provenance="ArVoice public ASC and stock TTS, matched by filename and transcript. "
                         "Selected original tracks only. No professional DUA recordings.")


def metadata(parquet):
    return parquet.read(columns=["speaker_id", "transcription", "original_wav.path"],
                        use_threads=False).to_pylist()


def select(tables, per_engine=PER_ENGINE):
    if set(tables) != set(SHARDS) or not 1 <= per_engine <= PER_ENGINE:
        raise ValueError("Expected the three pinned training shards and a bounded pair count.")
    tracks = []
    for name, (_, _, speaker, generator) in SHARDS.items():
        index = {}
        for i, row in enumerate(tables[name]):
            if row["speaker_id"] != speaker:
                continue
            original = row["original_wav"]["path"]
            script = original.removeprefix(speaker + "+") if generator else original
            if not script.startswith("ARA_NORM__") or not script.endswith(".wav"):
                continue
            if script in index:
                raise ValueError("Duplicate ArVoice track within one voice.")
            index[script] = (name, i, original, row["transcription"])
        tracks.append(index)
    scripts = set.intersection(*(set(index) for index in tracks))
    matched = sorted((s for s in scripts if len({idx[s][3] for idx in tracks}) == 1),
                     key=lambda s: sha256((REV + s).encode()).digest())
    rows, seen = [], set()
    for script in matched:
        text = tracks[0][script][3]
        normalized = normalize_arabic(text)
        if len(normalized.split()) < 4 or normalized in seen:
            continue
        # One genuine and one synthetic rendition per distinct prompt.
        for index in (tracks[0], tracks[1 + len(seen) % 2]):
            name, i, original, _ = index[script]
            checksum, _, speaker, generator = SHARDS[name]
            ident = f"arvoice-{speaker}-{i:04d}"
            family = "asc:" + sha256(normalized.encode()).hexdigest()
            rows.append(dict(id=ident, source=SOURCE, split="train", dialect="MSA", speaker=speaker,
                text=text, family=family, semantic_group=family, parent_id="asc:" + script,
                origin_ref=f"{REPO}/blob/{REV}/{name}#row={i}", shard=name, row=i,
                shard_sha256=checksum, original_filename=original, generator=generator,
                generator_revision="", voice_basis="licensed_stock_voice" if generator else None,
                label="spoof" if generator else "bonafide", decision="", annotator="", qa_reviewer=""))
        seen.add(normalized)
        if len(seen) == 2 * per_engine:
            break
    if len(seen) != 2 * per_engine:
        raise ValueError("Insufficient distinct matching ASC prompts.")
    return rows, dict(revision=REV, inspected_rows=sum(map(len, tables.values())),
                      matched_three_way_scripts=len(matched), selected_pairs=len(seen),
                      selected_tracks=dict(Counter(r["speaker"] for r in rows)),
                      selection_sha256=fingerprint(rows), admitted=0)


def check_hosted(receipt, selection, rows):
    """Verify the operator's original run independently of the current source hash."""
    key = fingerprint([HOSTED_SOURCE, SHARDS, PER_ENGINE])
    files = receipt["files"]
    if (receipt["key"] != key or receipt["sha256"] != HOSTED_RECEIPT
            or fingerprint([key, files]) != HOSTED_RECEIPT):
        raise ValueError("Unexpected hosted ArVoice receipt.")
    metadata = [{k:v for k,v in r.items() if k not in ("path","sha256")} for r in rows]
    if (selection["revision"] != REV or selection["selection_sha256"] != SELECTION
            or fingerprint(metadata) != SELECTION or selection["review_sha256"] != files["review.jsonl"]
            or selection["admitted"] != 0 or Counter(r["speaker"] for r in rows) != selection["selected_tracks"]
            or len(rows) != 2 * selection["selected_pairs"] or len(set(r["sha256"] for r in rows)) != len(rows)
            or {r["path"]:r["sha256"] for r in rows} != {n:h for n,h in files.items() if n.startswith("audio/")}):
        raise ValueError("Hosted ArVoice manifest or provenance mismatch.")


def hosted_rows(folder, current_source=None):
    from .data import lines
    from .stages import verified
    if any(p.is_symlink() for p in folder.rglob("*")):
        raise ValueError("Unexpected link in the saved acquisition.")
    receipt = json.loads((folder/"receipt.json").read_bytes())
    rows = lines(folder/"review.jsonl")
    original_key = fingerprint([HOSTED_SOURCE, SHARDS, PER_ENGINE])
    if receipt["key"] not in (original_key, fingerprint([current_source, SHARDS, PER_ENGINE])):
        raise ValueError("Unrecognized acquisition run.")
    # A rerun with the fixed source has a new key. Require identical contents.
    original = dict(receipt, key=original_key, sha256=fingerprint([original_key, receipt["files"]]))
    check_hosted(original, json.loads((folder/"selection.json").read_bytes()), rows)
    verified(folder, receipt["key"])
    return rows


def download(name):
    require_kaggle()
    checksum, size, _, _ = SHARDS[name]
    cache = SCRATCH / "arvoice" / REV
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / checksum
    if path.exists():
        if path.is_file() and path.stat().st_size == size and digest(path) == checksum:
            return path
        raise ValueError("Cached ArVoice shard failed integrity verification.")
    with NamedTemporaryFile(dir=cache, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with urlopen(URL + name, timeout=120) as response, tmp.open("wb") as out:
            remaining = size
            while remaining:
                chunk = response.read(min(2**20, remaining))
                if not chunk:
                    raise ValueError("Incomplete ArVoice shard.")
                remaining -= len(chunk)
                out.write(chunk)
            if response.read(1):
                raise ValueError("ArVoice shard exceeds pinned byte limit.")
        if digest(tmp) != checksum:
            raise ValueError("ArVoice LFS digest mismatch.")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def materialize(tables, files, out):
    rows, summary = select(tables)
    if summary["selection_sha256"] != SELECTION:
        raise ValueError("ArVoice selection differs from the audited metadata.")
    (out / "audio").mkdir()
    for name, parquet in files.items():
        pending = {r["row"]: r for r in rows if r["shard"] == name}
        offset = 0
        for batch in parquet.iter_batches(batch_size=4, columns=["original_wav"], use_threads=False):
            for j in range(batch.num_rows):
                row = pending.pop(offset + j, None)
                if row is None:
                    continue
                item = batch.column(0)[j].as_py()
                raw = item["bytes"]
                if (item["path"] != row["original_filename"] or not raw or len(raw) > 32 * 2**20
                        or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE"):
                    raise ValueError("Unexpected ArVoice original audio.")
                row.update(path="audio/" + row["id"] + ".wav", sha256=sha256(raw).hexdigest())
                (out / row["path"]).write_bytes(raw)
            offset += batch.num_rows
            if not pending:
                break
        if pending:
            raise ValueError("Missing selected ArVoice tracks.")
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate original audio in the selected tracks.")
    write_lines(out / "review.jsonl", rows)
    dump(out / "grants.template.json", {SOURCE: dict(CREDIT, training_ok=False, kaggle_ok=False, evaluation_ok=False)})
    dump(out / "selection.json", dict(summary, review_sha256=digest(out / "review.jsonl"), source=CREDIT))


def acquire(source, expected, previous, confirm):
    from .source_bundle import validate_source
    from .runtime import mounted
    require_kaggle()
    validate_source(source, expected)
    if confirm is not True:
        raise ValueError("Enable ACQUIRE_ARVOICE to fetch 1,031,488,194 bytes of public training shards.")
    roots = [WORK / "sada-training", *(mounted(p) for p in previous)]

    def collect(out):
        import pyarrow.parquet as pq
        SCRATCH.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(SCRATCH).free < 2 * 2**30 or shutil.disk_usage(out).free < 2**30:
            raise ValueError("Reserve 2 GiB scratch and 1 GiB working space for acquisition.")
        files = {name: pq.ParquetFile(download(name)) for name in SHARDS}
        materialize({name: metadata(f) for name, f in files.items()}, files, out)

    return stage(roots, "acquire_audio", fingerprint([expected, SHARDS, PER_ENGINE]), collect)[0]
