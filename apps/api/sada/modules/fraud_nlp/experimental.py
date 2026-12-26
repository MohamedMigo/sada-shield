"""Opt-in comparison only. A worker failure never changes the default decision."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess

import httpx

from sada.config import API_ROOT
from sada.audio.providers import Unavailable, worker_connection
from .experimental_contract import ExperimentalResult


def checked(raw, text):
    result = ExperimentalResult.model_validate_json(raw)
    if result.execution != "live" or result.text_sha256 != sha256(text.encode()).hexdigest():
        raise ValueError("Worker transcript mismatch.")
    return result


def process(config, text):
    python = API_ROOT / (config.get("SADA_CAMEL_PYTHON") or "")
    folder = API_ROOT / (config.get("SADA_CAMEL_MODEL_DIR") or "")
    if not python.is_file() or not (folder/"model.safetensors").is_file():
        raise Unavailable("CAMeLBERT checkpoint unavailable.")
    proc = subprocess.run([str(python), "-I", str(Path(__file__).with_name("camel_infer.py")), str(folder)],
                          input=text.encode(), capture_output=True, timeout=90, check=True,
                          env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"))
    return checked(proc.stdout, text)


def compare(config, text, transport=None):
    if config.get("SADA_CAMEL_PROVIDER") == "batch":
        from sada.batch import read_result
        try:
            raw = read_result(config,"camel","camel",sha256(text.encode()).hexdigest())
            return checked(raw,text).model_copy(update={"execution":"kaggle_batch"})
        except (OSError,ValueError) as exc:
            raise Unavailable("No verified batch comparison.") from exc
    if config.get("SADA_CAMEL_PROVIDER") != "remote":
        raise Unavailable("Experimental comparison is disabled.")
    url, token = worker_connection(config)
    with httpx.Client(transport=transport, timeout=httpx.Timeout(100, connect=8), trust_env=False,
                      follow_redirects=False) as client:
        with client.stream("POST", url+"/worker/v1/camel", json={"text":text},
                           headers={"Authorization":"Bearer "+token}) as response:
            response.raise_for_status()
            body = bytearray()
            for part in response.iter_bytes(8192):
                body.extend(part)
                if len(body)>8192:
                    raise ValueError("Invalid classifier response.")
            return checked(bytes(body), text)
