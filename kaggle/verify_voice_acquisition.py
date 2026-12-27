"""Verify the private, metadata-only Kaggle ArVoice closeout against its measured code."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import training_bundle
from training import arvoice
from training.data import digest
from training.stages import fingerprint

ARCHIVE = "c221dfcfe1ae24baeaf575deb1524706a210610a7960217a916c4ea76d14abbb"
FILES = {"receipt.json", "review.jsonl", "selection.json", "grants.template.json"}


def verify(path, source):
    if path.stat().st_size != 27494 or digest(path) != ARCHIVE:
        raise ValueError("Unexpected acquisition archive.")
    if digest(source) != arvoice.HOSTED_SOURCE:
        raise ValueError("Use the original hosted acquisition source.")
    with ZipFile(path) as z:
        if len(z.infolist()) != len(FILES) or set(z.namelist()) != FILES:
            raise ValueError("Unexpected acquisition archive inventory.")
        raw = {name:z.read(name) for name in FILES}
    receipt = json.loads(raw["receipt.json"])
    if any(sha256(raw[n]).hexdigest() != receipt["files"][n] for n in FILES - {"receipt.json"}):
        raise ValueError("Acquisition metadata changed.")
    selection = json.loads(raw["selection.json"])
    rows = [json.loads(line) for line in raw["review.jsonl"].splitlines()]
    arvoice.check_hosted(receipt, selection, rows)
    grants = json.loads(raw["grants.template.json"])[arvoice.SOURCE]
    if any(grants[k] is not False for k in ("training_ok", "evaluation_ok", "kaggle_ok")):
        raise ValueError("Unexpected grant in the template.")
    return dict(archive_sha256=ARCHIVE, source_sha256=arvoice.HOSTED_SOURCE, receipt=receipt["sha256"],
                stage_key=receipt["key"], metadata_verified=3, audio_digests_listed=len(rows),
                audio_bytes_verified_locally=0, selection=selection,
                runtime_note="Operator reported injecting pathlib.Path into training.arvoice during the hosted run.")


if __name__ == "__main__":
    root = training_bundle.HERE
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--source", type=Path, default=root/"dist/source-archive"/arvoice.HOSTED_SOURCE/"sada-training-source.zip")
    args = parser.parse_args()
    report = verify(args.archive, args.source)
    folder = root/"dist/voice-v2/evidence"/ARCHIVE
    folder.mkdir(exist_ok=True, parents=True)
    copy = folder/"sada-voice-acquisition-evidence.zip"
    if not copy.exists():
        copy.write_bytes(args.archive.read_bytes())
    if digest(copy) != ARCHIVE:
        raise ValueError("Existing evidence archive differs.")
    target = root.parent/"docs/evidence/arvoice-hosted.json"
    target.write_bytes((json.dumps(report, ensure_ascii=False, indent=2)+"\n").encode())
    print(target, report["receipt"], report["audio_digests_listed"])
