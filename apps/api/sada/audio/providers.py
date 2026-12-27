import os
from pathlib import Path
import subprocess
from typing import Protocol
from urllib.parse import urlsplit

import httpx
from dotenv import dotenv_values

from sada.config import API_ROOT
from .contracts import SpeechResult, VoiceResult
from .infer import MODELS

KINDS = {"asr": ("tiny", "small", SpeechResult), "authenticity": ("aasist", "aradf", VoiceResult)}


class Unavailable(RuntimeError):
    """Configuration, capacity or model assets are unavailable."""


class Provider(Protocol):
    def infer(self, path: Path, digest: str) -> SpeechResult | VoiceResult: ...


class Disabled:
    def __init__(self, reason="This inference provider is unconfigured."):
        self.reason = reason

    def infer(self, path, digest):
        raise Unavailable(self.reason)


def settings():
    return {**dotenv_values(API_ROOT / ".env"), **os.environ}


def verified(payload, model, schema):
    result = schema.model_validate_json(payload)
    if (result.model, result.revision) != MODELS[model] or result.execution != "live":
        raise ValueError("Unexpected inference model revision.")
    return result


class ProcessProvider:
    def __init__(self, stage, config, gpu=False):
        local, remote, self.schema = KINDS[stage]
        self.model = remote if gpu else local
        prefix = f"SADA_{stage.upper()}_"
        self.python = config.get(prefix + "PYTHON")
        self.folder = config.get(prefix + "MODEL_DIR")

    def infer(self, path, digest):
        if not self.python or not self.folder:
            raise Unavailable("Configure the model directory and interpreter.")
        python, folder = API_ROOT / self.python, API_ROOT / self.folder
        if not python.is_file() or not folder.is_dir():
            raise Unavailable("The configured interpreter or model directory is unavailable.")
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run([str(python), "-m", "sada.audio.infer", self.model, str(path), str(folder)],
                              capture_output=True, cwd=API_ROOT, env=env, timeout=600)
        if proc.returncode:
            raise RuntimeError("The inference process failed. Check worker dependencies and pinned assets.")
        return verified(proc.stdout, self.model, self.schema)


def worker_connection(config):
    origin = (config.get("SADA_WORKER_URL") or "").rstrip("/")
    token = config.get("SADA_WORKER_TOKEN")
    url = urlsplit(origin)
    loopback = url.scheme == "http" and url.hostname in {"localhost", "127.0.0.1", "::1"}
    if (not token or not url.hostname or url.username or url.password or url.query or url.fragment
            or not (url.scheme == "https" or loopback)):
        raise Unavailable("Configure an authenticated HTTPS inference worker.")
    return origin, token


class Remote:
    def __init__(self, stage, config, transport=None):
        _, self.model, self.schema = KINDS[stage]
        self.stage, self.transport = stage, transport
        self.config = config

    def infer(self, path, digest):
        url, token = worker_connection(self.config)
        headers = {"Authorization": f"Bearer {token}", "X-Audio-SHA256": digest,
                   "Content-Type": "audio/wav" if path.suffix == ".wav" else "audio/mpeg"}
        with httpx.Client(timeout=httpx.Timeout(620, connect=10), transport=self.transport,
                          follow_redirects=False, trust_env=False) as client, path.open("rb") as content:
            with client.stream("POST", url + "/worker/v1/" + self.stage, headers=headers,
                               content=content) as reply:
                if reply.status_code in (401, 403, 429, 503):
                    raise Unavailable("Worker authorization, capacity or model is unavailable.")
                reply.raise_for_status()
                if reply.headers.get("X-Audio-SHA256") != digest:
                    raise ValueError("Worker input fingerprint mismatch.")
                body = bytearray()
                for chunk in reply.iter_bytes(65536):
                    body.extend(chunk)
                    if len(body) > 1_000_000:
                        raise ValueError("Worker response exceeds the limit.")
                return verified(bytes(body), self.model, self.schema)


class Batch:
    def __init__(self, stage, config):
        self.stage, self.config = stage, config
        _, self.model, self.schema = KINDS[stage]

    def infer(self, path, digest):
        from sada.batch import read_result
        try:
            raw = read_result(self.config, self.stage, self.model, digest)
            result = verified(raw, self.model, self.schema)
            return result.model_copy(update={"execution":"kaggle_batch"})
        except (OSError,ValueError) as exc:
            raise Unavailable("No verified Kaggle batch result for this exact recording.") from exc


def configured(stage, config):
    mode = config.get(f"SADA_{stage.upper()}_PROVIDER") or "disabled"
    if mode == "remote":
        return Remote(stage, config)
    if mode == "local":
        return ProcessProvider(stage, config)
    if mode == "batch":
        return Batch(stage, config)
    if mode != "disabled":
        return Disabled(f"Invalid provider mode for {stage}. Choose disabled, local, batch or remote.")
    return Disabled()
