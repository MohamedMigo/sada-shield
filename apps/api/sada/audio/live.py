"""In-memory, ordered live sessions. Only the current WAV is temporarily staged."""
import asyncio
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import sha256
from hmac import compare_digest
import io
import math
import struct
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter
from typing import Literal
from uuid import uuid4
import wave

from fastapi import APIRouter, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field

from sada.modules.fraud_nlp.experimental_contract import ExperimentalResult
from sada.modules.fraud_nlp.model import MODEL_ID, ModelUnavailable, load_model, predict_text
from sada.modules.fraud_nlp.preprocessing import contains_arabic, normalize_arabic
from sada.modules.fraud_nlp.context import ContextEvidence, evidence
from sada.modules.fraud_nlp.context_nlp import Advisory, analyze_context, decide, lexical, live_cue
from .assistant import Generator, add_assistant, issue_finding
from .contracts import SpeechResult, TextResult, VoiceResult
from .persistent import InsufficientSpeech, ModelState, workers
from .providers import Unavailable
from .routes import bearer
from .windows_input import DefaultInput, default_input

RATE, SAMPLES, LIMIT, TTL = 16000, 64600, 75, 600
WAV = {"requestBody":{"required":True,"content":{"audio/wav":{"schema":{"type":"string","format":"binary"}}}}}


def repeated_output(text):
    """Decline obvious decoding loops, preserving ordinary short repetitions."""
    tokens=normalize_arabic(text).split()
    for width in range(1, min(5,len(tokens)//4)+1):
        for start in range(len(tokens)-width*4+1):
            block=tokens[start:start+width]
            if tokens[start:start+4*width]==block*4:
                return True
    return False


class Started(BaseModel):
    id: str
    token: str


class Readiness(BaseModel):
    asr: ModelState
    voice: ModelState
    assistant: ModelState | None = None
    camel: ModelState | None = None
    fraud: str | None
    window_samples: int = SAMPLES
    max_steps: int = LIMIT


class InputLevels(BaseModel):
    samples: int
    nonzero: int
    peak: float
    rms: float


def input_levels(raw):
    # Measure exactly the received little-endian PCM payload, before any VAD or ASR.
    peak = energy = nonzero = 0
    samples = (len(raw) - 44) // 2
    for (x,) in struct.iter_unpack("<h", memoryview(raw)[44:]):
        peak = max(peak, abs(x))
        energy += x*x
        nonzero += int(x != 0)
    return InputLevels(samples=samples, nonzero=nonzero, peak=peak/32768,
                       rms=math.sqrt(energy/samples)/32768)


class LiveWindow(BaseModel):
    advisory: Advisory | None = None
    finding_ref: str | None = None
    context: ContextEvidence | None = None
    input_levels: InputLevels | None = None
    index: int
    start_s: float
    end_s: float
    activity: Literal["speech","no_speech","insufficient","unknown"]
    speech_s: float | None = None
    asr: SpeechResult | None = None
    voice: VoiceResult | None = None
    fraud: TextResult | None = None
    comparison: ExperimentalResult | None = None
    notes: list[str] = Field(default_factory=list)
    processing_s: float = 0


class Snapshot(BaseModel):
    id: str
    final: bool
    transcript: str
    windows: list[LiveWindow]
    utterances: list[LiveWindow] = Field(default_factory=list)
    samples: int


@dataclass
class Session:
    token: bytes
    state: Snapshot
    expires: float = field(default_factory=lambda:monotonic()+TTL)
    digests: list[str] = field(default_factory=list)
    busy: bool = False
    adaptive: bool | None = None
    captions: list[bytes] = field(default_factory=list)
    decoding: bool = False
    scoring: bool = False


async def clip(request, limit):
    if request.headers.get("content-type","").split(";")[0].strip() != "audio/wav":
        raise HTTPException(415,"Send mono PCM16 WAV at 16 kHz.")
    raw = bytearray()
    async for block in request.stream():
        if len(raw)+len(block) > 44+limit*2:
            raise HTTPException(413,"Recording exceeds the live window limit.")
        raw.extend(block)
    try:
        with wave.open(io.BytesIO(raw),"rb") as audio:
            size = audio.getnframes()
            if (not 0 < size <= limit or audio.getframerate()!=RATE or audio.getnchannels()!=1
                    or audio.getsampwidth()!=2 or audio.getcomptype()!="NONE"
                    or len(raw)!=44+2*size or len(audio.readframes(size))!=2*size):
                raise ValueError()
    except (wave.Error, ValueError, EOFError, OSError) as exc:
        raise HTTPException(422,"Use a bounded 44-byte-header PCM16 WAV at 16 kHz.") from exc
    return raw, size


class Live:
    def __init__(self, config, path):
        self.local_input = config.get("SADA_DEMO_INPUT_STATUS") == "1"
        self.engines = workers(config)
        self.generator = Generator(config.get("SADA_LIVE_QWEN") == "1")
        self.camel = config.get("SADA_LIVE_CAMEL") == "1"
        self.prompt = config.get("SADA_LIVE_CONTEXT")=="1"
        self.model_path = path
        self.baseline = lru_cache(maxsize=1)(lambda:load_model(path))
        self.sessions = {}
        self.slot = asyncio.Lock()

    def readiness(self):
        return Readiness(assistant=self.generator.state() if self.generator.enabled else None,
                         asr=self.engines["asr"].state(),voice=self.engines["voice"].state(),
                         camel=self.engines["camel"].state() if self.camel else None,
                         fraud=MODEL_ID if self.model_path.is_file() else None)

    def purge(self):
        self.sessions = {k:s for k,s in self.sessions.items() if s.busy or s.decoding or s.scoring or s.expires>monotonic()}

    async def release(self, shutdown=False):
        self.purge()
        if shutdown:
            self.sessions.clear()
        if shutdown or not self.slot.locked():
            self.generator.close() if shutdown else self.generator.expire()
        for worker in self.engines.values():
            await asyncio.to_thread(worker.close if shutdown else worker.expire)

    def access(self, key, auth, parallel=False):
        token = bearer(auth)
        self.purge()
        session = self.sessions.get(key)
        if not session or not compare_digest(session.token,sha256(token.encode()).digest()):
            raise HTTPException(404,"Live session expired or unavailable.")
        if not parallel and (session.busy or session.decoding or session.scoring):
            raise HTTPException(409,"A previous window is still being processed.")
        return session

    def score(self, item, text):
        if len(text)>8000 or not contains_arabic(normalize_arabic(text)):
            item.context = evidence(text)
            item.notes.append("Fraud abstained. Arabic text within 8,000 characters is required.")
            return
        pipeline = None
        try:
            pipeline = self.baseline()
            start = perf_counter()
            result = predict_text(pipeline, text)
            item.fraud = TextResult(**result, transcript_revision=item.index+1, processing_s=perf_counter()-start)
        except ModelUnavailable:
            item.notes.append("Fraud classifier unavailable.")
        except ValueError:
            item.notes.append("Fraud abstained. No recognized text features.")
        if self.camel:
            try:
                item.comparison,_ = self.engines["camel"].invoke(text)
            except (Unavailable, InsufficientSpeech):
                item.notes.append("Experimental local classifier unavailable.")

        stats = lexical(pipeline, text, item.fraud, item.fraud.processing_s if item.fraud else None) if pipeline else None
        item.advisory = decide(analyze_context(text), stats, item.comparison.label if item.comparison else None)
        item.finding_ref = issue_finding(item.advisory.reading)
        item.context = live_cue(item.advisory, len(text) - len(item.asr.text) if item.asr else 0)

    def process(self, state, raw, size):
        then = perf_counter()
        item = LiveWindow(index=len(state.windows), start_s=state.samples/RATE, end_s=(state.samples+size)/RATE,
                          activity="unknown")
        text = state.transcript
        item.input_levels = input_levels(raw)
        if size < RATE//2:
            item.activity = "insufficient"
            item.notes.append("Less than half a second. No models scored this tail.")
        elif not item.input_levels.nonzero:
            item.activity = "no_speech"
            item.notes.append("Digital silence received. Check the selected input, hardware mute and Windows input level. No models ran.")
        else:
            with TemporaryDirectory(prefix="sada-live-") as tmp:
                path = Path(tmp)/"chunk.wav"
                path.write_bytes(raw)
                try:
                    # Only the last usable turn of this session can condition decoding.
                    # A pause, short tail, silence or failed result breaks the prompt chain.
                    previous=state.windows[-1] if state.windows else None
                    hint=None
                    if (self.prompt and previous and previous.asr and not previous.notes
                            and round((previous.end_s-previous.start_s)*RATE)==SAMPLES):
                        hint=" ".join(previous.asr.text.split()[-16:])[-160:] or None
                    item.asr, item.speech_s = self.engines["asr"].invoke(path,context=hint)
                    item.activity = "speech"
                    if repeated_output(item.asr.text):
                        item.asr=None
                        item.notes.append("Transcription abstained on repeated output. This window adds no text or fraud decision.")
                    elif item.asr.text.strip():
                        text = (text + " " + item.asr.text.strip()).strip()
                        self.score(item,text)
                    else:
                        item.notes.append("Speech detected without a usable transcript.")
                except InsufficientSpeech:
                    item.activity = "no_speech"
                    if item.input_levels.rms < 0.001:
                        item.notes.append("Very quiet signal received. Increase microphone volume or move closer. No sustained speech detected.")
                    else:
                        item.notes.append("Audio received but no sustained speech detected. Try a longer phrase or toggle microphone processing.")
                except Unavailable:
                    item.notes.append("Live transcription unavailable.")
                if size < SAMPLES:
                    item.notes.append("Voice abstained. A full 4.0375-second window is required.")
                elif item.activity != "no_speech":
                    try:
                        item.voice, observed = self.engines["voice"].invoke(path)
                        item.activity, item.speech_s = "speech", observed
                    except InsufficientSpeech:
                        item.notes.append("Voice abstained. Insufficient speech.")
                    except Unavailable:
                        item.notes.append("Voice detector unavailable.")
        item.processing_s = perf_counter()-then
        return item, text

    def question(self, raw):
        with TemporaryDirectory(prefix="sada-question-") as tmp:
            path = Path(tmp)/"question.wav"
            path.write_bytes(raw)
            result,_ = self.engines["asr"].invoke(path)
            if not result.text.strip() or repeated_output(result.text):
                raise InsufficientSpeech()
            return result


def live_router(live):
    router = APIRouter(prefix="/api/v1/live",tags=["live"])

    from .streaming import register_streaming
    register_streaming(router,live)
    add_assistant(router, live)

    @router.post("/warm")
    async def warm(response: Response, model: Literal["asr","voice","camel"] | None = None) -> Readiness:
        response.headers["Cache-Control"] = "no-store"
        if live.slot.locked():
            raise HTTPException(429, "Local engine busy.")
        async with live.slot:
            for stage, engine in live.engines.items():
                if model is not None and stage != model:
                    continue
                if stage == "camel" and not live.camel:
                    continue
                try:
                    await asyncio.to_thread(engine.invoke)
                except Unavailable:
                    continue
        return live.readiness()

    @router.get("/default-input")
    async def input_state(response: Response) -> DefaultInput:
        """Local demo only. Windows default capture endpoint, independent of browser selection."""
        response.headers["Cache-Control"] = "no-store"
        return await asyncio.to_thread(default_input) if live.local_input else DefaultInput()

    @router.get("/status")
    async def status(response: Response) -> Readiness:
        response.headers["Cache-Control"] = "no-store"
        return live.readiness()

    @router.post("/sessions",status_code=201)
    async def start(response: Response) -> Started:
        live.purge()
        if len(live.sessions)>=6:
            raise HTTPException(429,"Close an existing session or wait for expiry.")
        if not live.engines["asr"].state().available:
            raise HTTPException(503,"Local ASR assets unavailable. Recording was not started.")
        key, token = uuid4().hex, secrets.token_urlsafe(32)
        state = Snapshot(id=key,final=False,transcript="",windows=[],samples=0)
        live.sessions[key] = Session(sha256(token.encode()).digest(),state)
        response.headers["Cache-Control"] = "no-store"
        return Started(id=key,token=token)

    @router.post("/sessions/{key}/chunks",openapi_extra=WAV)
    async def add(key: str, index: int, request: Request, response: Response, voice_only: bool = False,
                  authorization: str | None = Header(None)) -> Snapshot:
        response.headers["Cache-Control"] = "no-store"
        session = live.access(key,authorization,parallel=voice_only)
        if session.busy:
            raise HTTPException(409,"A previous window is still being processed.")
        if session.adaptive is not None and session.adaptive!=voice_only:
            raise HTTPException(409,"Cannot change session mode.")
        session.adaptive=voice_only
        session.busy = True
        try:
            state = session.state
            if state.final or index < 0 or index>len(state.windows):
                raise HTTPException(409,"Final session or out-of-order window.")
            raw,size = await clip(request,SAMPLES)
            digest = sha256(raw).hexdigest()
            if index < len(session.digests):
                if digest == session.digests[index]:
                    return state
                raise HTTPException(409,"A different window already occupies this position.")
            if index >= LIMIT:
                raise HTTPException(413,"Session window limit reached.")
            if voice_only:
                from .streaming import voice_window
                item = await asyncio.to_thread(voice_window,live,state,raw,size)
            else:
                if live.slot.locked():
                    raise HTTPException(429,"Local engine busy. Retry this window.")
                async with live.slot:
                    item,text = await asyncio.to_thread(live.process,state,raw,size)
                state.transcript = text
            state.samples += size
            state.windows.append(item)
            session.digests.append(digest)
            session.expires = monotonic()+TTL
            return state
        finally:
            session.busy = False

    @router.post("/sessions/{key}/finish")
    async def finish(key: str, response: Response, authorization: str | None = Header(None)) -> Snapshot:
        response.headers["Cache-Control"] = "no-store"
        session = live.access(key,authorization)
        session.state.final = True
        return session.state

    @router.delete("/sessions/{key}", status_code=204)
    async def forget(key: str, authorization: str | None = Header(None)):
        live.access(key,authorization)
        del live.sessions[key]
        return Response(status_code=204)

    @router.post("/question",openapi_extra=WAV)
    async def question(request: Request, response: Response) -> SpeechResult:
        response.headers["Cache-Control"] = "no-store"
        raw,size = await clip(request,15*RATE)
        if size < RATE//2 or not any(raw[44:]):
            raise HTTPException(422,"Record a spoken question.")
        if live.slot.locked():
            raise HTTPException(429,"Local engine busy.")
        async with live.slot:
            try:
                return await asyncio.to_thread(live.question,raw)
            except InsufficientSpeech as exc:
                raise HTTPException(422,"No sustained speech in this question.") from exc
            except Unavailable as exc:
                raise HTTPException(503,"Local ASR unavailable.") from exc

    return router
