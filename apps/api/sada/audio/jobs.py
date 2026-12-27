import asyncio
from contextlib import AsyncExitStack, closing, contextmanager
from functools import lru_cache
from hashlib import sha256
from hmac import compare_digest
import secrets
import sqlite3
import subprocess
from time import perf_counter, time
from uuid import uuid4

from fastapi import HTTPException
import httpx

from sada.modules.fraud_nlp.context_nlp import analyze_context, decide, lexical
from sada.modules.fraud_nlp.model import ModelUnavailable, load_model, predict_text
from sada.modules.fraud_nlp.preprocessing import contains_arabic, normalize_arabic
from .contracts import Accepted, Analysis, SpeechResult, Stage, TextResult, VoiceResult
from .demo import AUDIO
from .providers import Unavailable
from .uploads import receive_audio


def serialized(job):
    return job.model_dump_json(exclude={"completed_stages"})


def fail_pending(job, reason):
    for stage in (job.asr, job.fraud, job.authenticity):
        if stage.status in ("running", "queued"):
            stage.status, stage.detail = "failed", reason


class JobStore:
    """One API process owns job transitions. No await between reading and writing a transition."""

    def __init__(self, path):
        self.path, self.initialized = path, False

    @contextmanager
    def db(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            connection = sqlite3.connect(self.path, timeout=2)
        except (OSError, sqlite3.Error) as exc:
            raise sqlite3.OperationalError("Job storage unavailable") from exc
        with closing(connection) as conn, conn:
            conn.execute("PRAGMA secure_delete=ON")
            if not self.initialized:
                conn.execute("CREATE TABLE IF NOT EXISTS audio_jobs "
                             "(id TEXT PRIMARY KEY, token TEXT, expires REAL, data TEXT)")
                conn.execute("DELETE FROM audio_jobs WHERE expires <= ?", (time(),))
                for key, data in conn.execute("SELECT id, data FROM audio_jobs"):
                    job = Analysis.model_validate_json(data)
                    if job.completed_stages < 3:
                        fail_pending(job, "API restarted during analysis.")
                        conn.execute("UPDATE audio_jobs SET data=? WHERE id=?", (serialized(job), key))
                conn.commit()
                self.initialized = True
            yield conn

    def add(self, job, token):
        with self.db() as db:
            db.execute("DELETE FROM audio_jobs WHERE expires <= ?", (time(),))
            db.execute("INSERT INTO audio_jobs VALUES (?,?,?,?)",
                       (job.id, sha256(token.encode()).hexdigest(), time()+3600, serialized(job)))

    def get(self, key, token=None):
        with self.db() as db:
            row = db.execute("SELECT token,data FROM audio_jobs WHERE id=? AND expires>?", (key, time())).fetchone()
        if not row or (token is not None and not compare_digest(row[0], sha256(token.encode()).hexdigest())):
            raise HTTPException(404, "Analysis missing or expired.")
        return Analysis.model_validate_json(row[1])

    def save(self, job):
        with self.db() as db:
            db.execute("UPDATE audio_jobs SET data=?, expires=? WHERE id=?", (serialized(job), time()+3600, job.id))

    def purge(self):
        with self.db() as db:
            db.execute("DELETE FROM audio_jobs WHERE expires<=?", (time(),))


class AudioJobs:
    def __init__(self, path, model_path, providers, demo=None):
        self.demo = demo
        self.store, self.providers = JobStore(path), providers
        self.model = lru_cache(maxsize=1)(lambda: load_model(model_path))
        self.active = 0
        self.tasks = {}

    def spawn(self, key, coroutine):
        task = asyncio.create_task(coroutine)
        self.tasks[task] = key
        task.add_done_callback(self.finished)

    def finished(self, task):
        self.tasks.pop(task, None)
        if not task.cancelled():
            task.exception()  # Status reads reconcile interrupted writes once storage recovers.

    def status(self, key, token):
        job = self.store.get(key, token)
        if job.completed_stages < 3 and key not in self.tasks.values():
            fail_pending(job, "Analysis was interrupted. Retry the recording or submit a transcript.")
            self.store.save(job)
        return job

    async def drain(self):
        while self.tasks:
            await asyncio.gather(*tuple(self.tasks), return_exceptions=True)

    async def submit(self, request, profile="configured"):
        if profile != "configured" and self.demo is None:
            raise HTTPException(503, "Demo profiles are disabled on this server.")
        if self.demo and profile == "configured":
            profile = "live_local"
        if self.active >= 4:
            raise HTTPException(429, "Audio analysis is busy. Retry shortly.")
        self.active += 1
        try:
            async with AsyncExitStack() as stack:
                path, digest, seconds = await stack.enter_async_context(receive_audio(request))
                if profile == "advanced_demo":
                    if digest != AUDIO:
                        raise HTTPException(422, "Advanced Demo only accepts the original FLEURS WAV. Choose Live Local for other recordings.")
                    try:
                        self.demo.verify()
                    except Unavailable as exc:
                        raise HTTPException(503, "Advanced Demo evidence is missing or failed verification.") from exc
                job = Analysis(id=uuid4().hex, duration_s=seconds, audio_sha256=digest, profile=profile)
                token = secrets.token_urlsafe(32)
                self.store.add(job, token)
                self.spawn(job.id, self.process(job.id, path, digest, stack.pop_all()))
                return Accepted(job=job, access_token=token)
        except BaseException:
            self.active -= 1
            raise

    async def process(self, key, path, digest, cleanup):
        try:
            async with cleanup:
                # Keep the input until both independent readers finish, including on a storage error.
                await asyncio.gather(*(self.audio_stage(stage, key, path, digest) for stage in self.providers),
                                     return_exceptions=True)
        finally:
            self.active -= 1

    async def audio_stage(self, name, key, path, digest):
        job = self.store.get(key)
        getattr(job, name).status = "running"
        self.store.save(job)
        schema = SpeechResult if name == "asr" else VoiceResult
        kind = Stage[schema]
        try:
            providers = self.demo.providers if job.profile == "advanced_demo" else self.providers
            result = schema.model_validate(await asyncio.to_thread(providers[name].infer, path, digest))
            outcome = kind(status="succeeded", result=result)
            if name == "asr" and not result.text.strip():
                outcome = kind(status="needs_review", detail="No speech was transcribed.")
        except Unavailable as exc:
            outcome = kind(status="unavailable", detail=str(exc))
        except (subprocess.TimeoutExpired, httpx.TimeoutException):
            outcome = kind(status="failed", detail="The inference provider timed out.")
        except httpx.ConnectError:
            outcome = kind(status="unavailable", detail="The inference worker is unreachable.")
        except Exception:
            outcome = kind(status="failed", detail="The provider failed to return a verified result.")
        job = self.store.get(key)
        setattr(job, name, outcome)
        transcribed = name == "asr" and job.transcript_revision == 0 and outcome.status == "succeeded"
        if transcribed:
            job.transcript, job.transcript_revision, job.transcript_source = outcome.result.text, 1, "machine"
        elif name == "asr" and job.transcript_revision == 0:
            job.fraud = Stage[TextResult](status="unavailable", detail="An Arabic transcript is required.")
        self.store.save(job)
        if transcribed:
            await self.classify(key, 1, job.transcript)

    async def classify(self, key, revision, text):
        job = self.store.get(key)
        if job.transcript_revision != revision:
            return
        job.fraud = Stage[TextResult](status="running")
        self.store.save(job)
        started = perf_counter()
        try:
            if len(text) > 8000 or not contains_arabic(normalize_arabic(text)):
                raise ValueError("Enter Arabic text up to 8,000 characters for the fraud baseline.")
            prediction = await asyncio.to_thread(lambda: predict_text(self.model(), text))
            result = TextResult(**prediction, transcript_revision=revision, processing_s=perf_counter()-started)
            outcome = Stage[TextResult](status="succeeded", result=result)
        except ModelUnavailable:
            outcome = Stage[TextResult](status="unavailable", detail="Trained fraud baseline unavailable.")
        except ValueError as exc:
            outcome = Stage[TextResult](status="needs_review", detail=str(exc))
        except Exception:
            outcome = Stage[TextResult](status="failed", detail="Fraud inference failed.")
        reading = await asyncio.to_thread(analyze_context, text) if len(text) <= 8000 else None
        job = self.store.get(key)
        if job.transcript_revision == revision:
            if job.profile == "advanced_demo" and self.demo and job.audio_sha256 == AUDIO:
                # Compare only this revision. The baseline and detector survive missing evidence.
                try:
                    job.comparison = self.demo.comparison(text)
                except Unavailable:
                    job.comparison = None
            if reading:
                row = outcome.result
                stats = lexical(self.model(), text, row, row.processing_s) if row else None
                job.advisory = decide(reading, stats, job.comparison.label if job.comparison else None)
            job.fraud = outcome
            self.store.save(job)

    def correct(self, key, token, edit):
        job = self.status(key, token)
        if edit.base_revision != job.transcript_revision:
            raise HTTPException(409, "Transcript revision changed. Refresh the analysis and review your edit.")
        if len(self.tasks) >= 12:
            raise HTTPException(429, "Analysis is busy. Retry shortly.")
        if not contains_arabic(normalize_arabic(edit.text)):
            raise HTTPException(400, "Enter a transcript containing Arabic words.")
        job.transcript_revision += 1
        job.transcript, job.transcript_source = edit.text, "analyst"
        job.comparison = None
        job.advisory = None
        job.fraud = Stage[TextResult]()
        self.store.save(job)
        self.spawn(key, self.classify(key, job.transcript_revision, edit.text))
        return job
