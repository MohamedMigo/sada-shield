"""One optional, offline CPU generator sharing the live inference slot."""
import asyncio
import hmac
import secrets
import json
import os
import subprocess
from time import monotonic
from typing import Literal

from fastapi import HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from sada.config import API_ROOT
from scripts.provision_phase7 import MODEL, ROOT
from .dialogue import valid_prefix
from .grounding import grounded_slots

from .persistent import ModelState


# An ephemeral receipt keeps transcript, scores and session credentials out
# of assistant requests even after the browser discards a finished session.
_RECEIPT_KEY = secrets.token_bytes(32)


def issue_finding(reading):
    kind = ("secret" if reading.active_secret else "payment" if reading.active_payment
            else reading.category)
    message = f"{kind}.{int(monotonic())+600}"
    return message + "." + hmac.digest(_RECEIPT_KEY, message.encode(), "sha256").hex()


def verify_finding(ref):
    if not ref or not ref.isascii():
        return None
    parts = ref.split(".")
    if len(parts) != 3 or not parts[1].isdigit():
        return None
    message = ".".join(parts[:2])
    signature = hmac.digest(_RECEIPT_KEY, message.encode(), "sha256").hex()
    if hmac.compare_digest(signature, parts[2]) and int(parts[1]) > monotonic():
        return parts[0]
    return None


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=500)
    followup: str = Field(default="", max_length=200)


class Ask(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=500)
    topic: Literal["summary","safety","language","code","voice","help"]
    observed: bool
    finding_ref: str | None = Field(default=None, max_length=128)
    history: list[Turn] = Field(default_factory=list, max_length=3)


class Fragment(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    delta: str | None = Field(default=None, min_length=1, max_length=128)
    done: bool = False
    tokens: int | None = Field(default=None, ge=1, le=112)
    first_s: float | None = Field(default=None, ge=0)
    elapsed_s: float | None = Field(default=None, gt=0)
    tokens_per_s: float | None = Field(default=None, gt=0)
    rss_bytes: int | None = Field(default=None, gt=0)
    error: str | None = None


class NDJSON(StreamingResponse):
    media_type = "application/x-ndjson"


class Generator:
    def __init__(self, enabled):
        self.python = API_ROOT / "data/phase-2a/venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        self.enabled, self.proc, self.error = enabled, None, None
        self.last, self.info = 0, {}

    def state(self):
        name, revision, file, size, _ = MODEL["qwen"]
        path = ROOT / "qwen" / file
        available = (self.enabled and self.python.is_file() and path.is_file() and path.stat().st_size == size
                     and (ROOT / "qwen-runtime/llama_cpp/__init__.py").is_file())
        return ModelState(model=name, revision=revision, available=available, device="cpu",
                          ready=bool(self.proc and self.proc.poll() is None and self.info),
                          error=self.error, **self.info)

    def close(self):
        proc, self.proc, self.info = self.proc, None, {}
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
            proc.stdin.close()
            proc.stdout.close()

    def expire(self):
        if monotonic()-self.last > 120:
            self.close()

    async def read(self):
        line = await asyncio.wait_for(asyncio.to_thread(self.proc.stdout.readline, 4096), timeout=35)
        if not line.endswith(b"\n"):
            raise ValueError("Worker stopped")
        return json.loads(line)

    async def start(self):
        if self.proc is not None and self.proc.poll() is None and self.info:
            return
        self.close()
        env = {k:v for k,v in os.environ.items() if not k.startswith(("SADA_", "KAGGLE_", "HF_TOKEN"))}
        env.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="4", PYTHONIOENCODING="utf-8")
        self.proc = subprocess.Popen([str(self.python), "-u", "-m", "scripts.qwen_worker"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, cwd=API_ROOT, env=env)
        packet = await self.read()
        if packet.get("ready") is not True:
            raise ValueError("Model unavailable")
        self.info = dict(load_s=packet["load_s"], rss_bytes=packet["rss_bytes"])
        self.error = None

    async def stream(self, request, slot):
        if slot.locked():
            yield '{"error":"busy"}\n'
            return
        async with slot:
            complete = False
            try:
                await self.start()
                finding = verify_finding(request.finding_ref)
                parts, accumulated = grounded_slots(request.topic, request.observed, finding), ""
                packet = request.model_dump(exclude={"finding_ref"})
                raw = json.dumps(dict(packet, finding=finding), ensure_ascii=False).encode() + b"\n"
                def send():
                    self.proc.stdin.write(raw)
                    self.proc.stdin.flush()
                await asyncio.wait_for(asyncio.to_thread(send), timeout=5)
                for _ in range(113):
                    event = Fragment.model_validate(await self.read())
                    if event.delta and not event.done:
                        accumulated += event.delta
                        if not valid_prefix(parts, accumulated):
                            raise ValueError("Unsafe generation")
                    elif (event.done and not event.delta and event.tokens and event.elapsed_s
                          and event.first_s is not None and event.tokens_per_s and event.rss_bytes
                          and valid_prefix(parts, accumulated, True)):
                        complete = True
                        self.info.update(last_s=event.elapsed_s, rss_bytes=event.rss_bytes)
                    else:
                        raise ValueError("Incomplete response")
                    yield event.model_dump_json(exclude_none=True) + "\n"
                    if complete:
                        return
                raise ValueError("Response too long")
            except (OSError, TimeoutError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):
                self.error = "Local generation failed. Using rules only."
                yield '{"error":"unavailable"}\n'
            finally:
                self.last = monotonic()
                if not complete:
                    # Cancelled streams cannot leave fragments for a subsequent user.
                    self.close()


def add_assistant(router, live):
    @router.post("/assistant", response_class=NDJSON, response_model=Fragment,
                 description="One JSON object per line. Bounded Arabic follow-up only. No risk scores.")
    async def assistant(request: Ask):
        if not live.generator.state().available:
            raise HTTPException(503, "Qwen unavailable. Use the rule-based explanation.")
        if live.slot.locked():
            raise HTTPException(429, "Local engine busy.")
        return NDJSON(live.generator.stream(request, live.slot),
                      headers={"Cache-Control":"no-store", "X-Accel-Buffering":"no"})
