"""Opt-in only. Report the pinned size offline before any explicit provision."""
import argparse
import os
from hashlib import sha256
import json
from zipfile import ZipFile, BadZipFile
from pathlib import Path
import re
import shutil
import ssl
import subprocess
from tempfile import TemporaryDirectory

import httpx
from sada.audio.infer import MODELS, verify_files
from sada.config import API_ROOT
from sada.modules.fraud_nlp import camel_infer

SMALL = {"config.json":2370, "tokenizer.json":2203239, "vocabulary.txt":459861, "model.bin":483546902}
EXPORT = "sada-legacy-aslc/legacy_export/563fc459e76612331c14ec60f1b1282df99881b418024c3a18cb11214e9561b5/model"
# The private notebook locator stays on the operator's machine, outside Git.
NOTEBOOK = os.environ.get("SADA_CAMEL_NOTEBOOK", "")


def whisper(folder):
    folder.mkdir()
    model,rev = MODELS["small"]
    with httpx.Client(verify=ssl.create_default_context(),follow_redirects=True,timeout=60) as client:
        for name, size in SMALL.items():
            with client.stream("GET",f"https://huggingface.co/{model}/resolve/{rev}/{name}") as reply:
                reply.raise_for_status()
                if reply.url.scheme != "https":
                    raise ValueError("Untrusted transport")
                count=0
                with (folder/name).open("xb") as target:
                    for block in reply.iter_bytes(1024*1024):
                        count+=len(block)
                        if count>size:
                            raise ValueError("Unexpected size")
                        target.write(block)
                if count!=size:
                    raise ValueError("Incomplete file")


EVIDENCE="56d3048739175724f6b7997fc195519659861dda6763d3a8095c6c8d4b9694dc"
WEIGHT_BYTES=436355056


def restore_support(folder, evidence=None):
    """Restore the five original non-weight files from the immutable legacy receipt."""
    if evidence is None:
        evidence=API_ROOT.parents[1]/"kaggle/dist/legacy-evidence"/EVIDENCE/"sada-fraud-training-evidence.zip"
    if not evidence.is_file() or evidence.stat().st_size!=334556 or sha256(evidence.read_bytes()).hexdigest()!=EVIDENCE:
        raise ValueError("Missing or modified legacy evidence ZIP")
    with ZipFile(evidence) as bundle:
        receipt=json.loads(bundle.read("receipt.json"))
        if receipt["key"]!=EXPORT.split("/")[-2]:
            raise ValueError("Wrong legacy export")
        for name,pin in camel_infer.FILES.items():
            member="model/"+name
            if receipt["files"].get(member)!=pin:
                raise ValueError("Legacy receipt mismatch")
            if name=="model.safetensors":
                continue
            data=bundle.read(member)
            if sha256(data).hexdigest()!=pin:
                raise ValueError("Support file mismatch")
            with (folder/name).open("xb") as destination:
                destination.write(data)


def provision(kind, approved=False, source=None, version=None, weight=None):
    expected = sum(SMALL.values()) if kind=="small" else 437438914
    target = API_ROOT/"data/live"/("whisper-small" if kind=="small" else "camel")
    print(kind, expected, "bytes",target)
    if not approved:
        print("Preview only. An explicit download approval is required.")
        return
    if target.exists():
        raise ValueError("Destination exists. Refusing to overwrite.")
    target.parent.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(target.parent).free < expected+512*2**20:
        raise ValueError("Insufficient scratch space.")
    with TemporaryDirectory(dir=target.parent) as tmp:
        folder=Path(tmp)/"model"
        if weight is not None:
            if (kind!="camel" or source is not None or version is not None or weight.is_symlink()
                    or not weight.is_file() or weight.stat().st_size!=WEIGHT_BYTES):
                raise ValueError("Select only the original 436355056-byte model.safetensors")
            folder.mkdir()
            restore_support(folder)
            shutil.copyfile(weight,folder/"model.safetensors")
        elif source:
            names = SMALL if kind=="small" else camel_infer.FILES
            folder.mkdir()
            for name in names:
                original=Path(source)/name
                if original.is_symlink() or not original.is_file():
                    raise ValueError("Missing original model file")
                shutil.copyfile(original,folder/name)
        elif kind=="small":
            whisper(folder)
        else:
            cli=shutil.which("kaggle")
            if not cli:
                raise ValueError("Authenticated official Kaggle CLI unavailable. Use --from-dir with the private export.")
            pattern = "^"+re.escape(EXPORT)+"/(?:"+"|".join(map(re.escape,camel_infer.FILES))+")$"
            if version is not None and version < 1:
                raise ValueError("Use a positive saved version number")
            locator = API_ROOT/"data/camel-import/kaggle-notebook.txt"
            notebook = NOTEBOOK or (locator.read_text(encoding="utf-8").strip() if locator.is_file() else "")
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*/[a-zA-Z0-9][a-zA-Z0-9_-]*", notebook):
                raise ValueError("Set SADA_CAMEL_NOTEBOOK to the authorized owner/slug or use --from-dir.")
            ref = notebook if not version else f"{notebook}/{version}"
            cmd=[cli,"kernels","output",ref,"-p",tmp,"--file-pattern",pattern]
            subprocess.run(cmd,check=True)
            folder=Path(tmp)/EXPORT
        if kind=="small":
            verify_files("small",folder)
        else:
            camel_infer.verify(folder)
        if sum(p.stat().st_size for p in folder.iterdir()) != expected:
            raise ValueError("Unexpected package size.")
        folder.rename(target)
        print("Verified and installed",target)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("kind",choices=["small","camel"])
    parser.add_argument("--approved",action="store_true")
    parser.add_argument("--from-dir",type=Path)
    parser.add_argument("--version",type=int)
    parser.add_argument("--from-weight",type=Path)
    args=parser.parse_args()
    try:
        provision(args.kind,args.approved,args.from_dir,args.version,args.from_weight)
    except ValueError as error:
        raise SystemExit(str(error))
    except (OSError,BadZipFile,subprocess.CalledProcessError,httpx.HTTPError) as error:
        raise SystemExit(f"Provision failed ({type(error).__name__}). Check authorization, space and artifact pins.")
