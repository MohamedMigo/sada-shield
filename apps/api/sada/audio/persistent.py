"""Local-only inference. Workers stay warm across windows, never across idle expiry."""
from hashlib import sha256
import json
import os
import subprocess
from threading import RLock, Timer
from time import monotonic

from pydantic import BaseModel, ConfigDict, Field

from sada.config import API_ROOT
from sada.modules.fraud_nlp import camel_infer, experimental
from .contracts import SpeechResult, VoiceResult
from .infer import MODELS, FILES
from .providers import Unavailable, verified


class InsufficientSpeech(Exception):
    pass


class ModelState(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    model: str
    revision: str
    device: str
    available: bool
    ready: bool = False
    load_s: float | None = Field(default=None, ge=0)
    warmup_s: float | None = Field(default=None, ge=0)
    rss_bytes: int | None = Field(default=None, ge=0)
    vram_bytes: int | None = Field(default=None, ge=0)
    device_free_bytes: int | None = Field(default=None, ge=0)
    device_used_bytes: int | None = Field(default=None, ge=0)
    fallback: str | None = None
    last_s: float | None = Field(default=None, ge=0)
    error: str | None = None


CUDA_ROOT = API_ROOT / "data/live/cuda12"


def gpu_available():
    if not (CUDA_ROOT / "verified.txt").is_file():
        return False
    try:
        free = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=3, stderr=subprocess.DEVNULL, text=True)
        return int(free.strip()) >= 1600
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


class Worker:
    def __init__(self, kind, python, folder, device, beam=5):
        self.kind, self.python, self.folder, self.device = kind, python, folder, device
        self.auto = device == "auto" and kind in {"tiny", "small"}
        self.fallback = None
        self.beam = beam
        self.proc = None
        self.lock = RLock()
        self.last = 0
        self.info = {}
        self.error = None
        self.last_text_result = None

    def state(self):
        model, rev = MODELS.get(self.kind, (camel_infer.MODEL, camel_infer.REVISION))
        files = FILES.get(self.kind, ("AASIST.py","AASIST-L.pth","AASIST-L.conf") if self.kind == "aasist"
                          else camel_infer.FILES)
        proc = self.proc
        present = self.python.is_file() and all((self.folder / name).is_file() for name in files)
        return ModelState(model=model, revision=rev, device=self.device, available=present,
                          ready=bool(proc and proc.poll() is None and self.info.get("warmup_s") is not None),
                          error=self.error, fallback=self.fallback, **self.info)

    def close(self):
        with self.lock:
            p, self.proc = self.proc, None
            if p:
                try:
                    p.stdin.close()
                except OSError:
                    pass
                try:
                    p.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
                p.stdout.close()
            self.info = {}
            self.last_text_result = None

    def expire(self):
        if self.lock.acquire(blocking=False):
            try:
                if monotonic() - self.last > 120:
                    self.close()
            finally:
                self.lock.release()

    def exchange(self, payload=None):
        p = self.proc
        watchdog = Timer(80, p.kill)
        watchdog.daemon = True
        watchdog.start()
        try:
            if payload is not None:
                p.stdin.write((json.dumps(payload)+"\n").encode())
                p.stdin.flush()
            line = p.stdout.readline(256*1024)
            data = json.loads(line)
            if data.get("error") == "insufficient_speech":
                raise InsufficientSpeech()
            if data.get("error") or not line.endswith(b"\n"):
                raise ValueError("Worker failed")
            return data
        finally:
            watchdog.cancel()

    def start(self):
        if self.proc and self.proc.poll() is None:
            return
        self.close()
        if self.auto:
            self.device = "cuda" if gpu_available() else "cpu"
            self.fallback = None if self.device == "cuda" else "CUDA runtime unavailable or less than 1600 MiB free. Using CPU."
        if self.device not in {"cpu","cuda"} or not self.state().available:
            raise ValueError("No verified interpreter and assets")
        env = {k:v for k,v in os.environ.items() if not k.startswith(("SADA_", "KAGGLE_", "HF_TOKEN"))}
        env.update(SADA_WORKER_BEAM=str(self.beam), PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="4")
        if self.device == "cuda" and os.name == "nt" and (CUDA_ROOT / "verified.txt").is_file():
            env["PATH"] = os.pathsep.join([str(p) for p in sorted((CUDA_ROOT / "nvidia").glob("*/bin"))]
                                         + [env.get("PATH", "")])
        self.proc = subprocess.Popen(
            [str(self.python), "-u", "-m", "sada.audio.local_worker", self.kind, str(self.folder), self.device],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=API_ROOT, env=env)
        startup = self.exchange()
        if startup.get("ready") is not True:
            raise ValueError("Warmup failed")
        self.info = {k:startup[k] for k in ("load_s","warmup_s","rss_bytes","vram_bytes")}
        self.telemetry(startup)
        self.error = None

    def telemetry(self, packet):
        for key in ("device_used_bytes", "device_free_bytes"):
            if key in packet:
                self.info[key] = packet[key]

    def invoke(self, value=None, *, context=None, cutoff=None):
        with self.lock:
            try:
                self.start()
                if value is None:
                    return self.state()
                if self.kind=="camel" and self.last_text_result is not None:
                    if self.last_text_result.text_sha256==sha256(value.encode()).hexdigest():
                        return self.last_text_result.model_copy(update={"execution":"local_cache"}),None
                payload={"text":value} if self.kind=="camel" else {"path":str(value)}
                if context and self.kind=="small":
                    payload["context"]=context
                if cutoff is not None:
                    payload["cutoff"]=cutoff
                row=self.exchange(payload)
                raw = json.dumps(row["result"], allow_nan=False).encode()
                if self.kind == "camel":
                    result = experimental.checked(raw, value)
                    self.last_text_result = result
                else:
                    result = verified(raw, self.kind, VoiceResult if self.kind == "aasist" else SpeechResult)
                    if not 0 < row["speech_s"] <= 15:
                        raise ValueError("Bad VAD evidence")
                self.telemetry(row)
                self.info.update(last_s=result.processing_s, rss_bytes=row["rss_bytes"], vram_bytes=row["vram_bytes"])
                return result, row.get("speech_s")
            except InsufficientSpeech:
                raise
            except (ValueError, OSError, KeyError, TypeError, AttributeError, subprocess.SubprocessError) as exc:
                self.close()
                if self.auto and self.device == "cuda":
                    # Retry once, then keep this worker on CPU for its lifetime.
                    self.device = "cpu"
                    self.auto = False
                    self.fallback = "CUDA execution failed. Retried on CPU."
                    return self.invoke(value, context=context, cutoff=cutoff)
                self.error = "Worker unavailable. Check local files, runtime and device."
                raise Unavailable(self.error) from exc
            finally:
                self.last = monotonic()


def workers(config):
    root = API_ROOT / "data/phase-2a"
    python = root / ("venv/Scripts/python.exe" if os.name == "nt" else "venv/bin/python")
    def path(key, fallback):
        return API_ROOT / (config.get("SADA_LIVE_"+key) or fallback)
    asr = config.get("SADA_LIVE_WHISPER") or "tiny"
    if asr not in {"tiny", "small"}:
        raise ValueError("SADA_LIVE_WHISPER must be tiny or small")
    beam=int(config.get("SADA_LIVE_BEAM") or ("1" if asr=="small" else "5"))
    if beam not in (1,3,5):
        raise ValueError("SADA_LIVE_BEAM must be 1, 3 or 5")
    folders = {"tiny":root / "whisper-tiny","small":API_ROOT / "data/live/whisper-small"}
    return {
        "asr":Worker(asr, path("ASR_PYTHON",python),path("ASR_MODEL_DIR",folders[asr]),
                     config.get("SADA_LIVE_ASR_DEVICE") or "cpu",beam),
        "voice":Worker("aasist", path("VOICE_PYTHON",python),path("VOICE_MODEL_DIR",root / "aasist-l"),
                       config.get("SADA_LIVE_VOICE_DEVICE") or "cpu"),
        "camel":Worker("camel", path("CAMEL_PYTHON",python),path("CAMEL_MODEL_DIR","data/live/camel"),
                       config.get("SADA_LIVE_CAMEL_DEVICE") or "cpu"),
    }
