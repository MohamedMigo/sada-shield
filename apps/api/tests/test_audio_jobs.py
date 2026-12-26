"""Generated tones and deterministic provider doubles exercise orchestration only."""
from hashlib import sha256
import io
from pathlib import Path
import sqlite3
import tempfile
import threading
from time import monotonic, sleep
import unittest
from unittest.mock import patch
import wave

import av
from fastapi.testclient import TestClient
import httpx
import numpy as np

from sada.audio.contracts import Analysis, SpeechResult, VoiceResult
from sada.audio.infer import MODELS
from sada.audio.jobs import JobStore
from sada.audio.providers import Disabled, Remote, Unavailable, configured
from sada.audio.worker import create_worker
from sada.main import create_app
from sada.modules.fraud_nlp.model import new_pipeline, predict_text, save_model

ENDPOINT = "/api/v1/audio/analyses"


def tone(seconds=.25, rate=16000, silent=False):
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        count = int(rate * seconds)
        data = np.zeros(count) if silent else np.sin(np.arange(count) * .1) * 3000
        wav.writeframes(data.astype("<i2").tobytes())
    return out.getvalue()


class FixtureProvider:
    def __init__(self, value, barrier=None):
        self.value, self.barrier, self.paths = value, barrier, []

    def infer(self, path, digest):
        assert sha256(path.read_bytes()).hexdigest() == digest
        self.paths.append(path)
        if self.barrier:
            self.barrier.wait(timeout=5)
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


def speech():
    model, revision = MODELS["small"]
    return SpeechResult(model=model, revision=revision, processing_s=.1, text="موعد", language="ar")


def voice():
    model, revision = MODELS["aradf"]
    return VoiceResult(model=model, revision=revision, processing_s=.1, label="bonafide",
                       observed_s=.25, spoof_logit=-1, bonafide_logit=1)


class JobTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db, self.model = (Path(folder.name) / name for name in ("jobs.sqlite", "model.joblib"))

    def start(self, asr=None, detector=None):
        client = TestClient(create_app(self.db, self.model, providers={
            "asr": asr or Disabled(), "authenticity": detector or Disabled()}))
        client.__enter__()
        self.addCleanup(client.__exit__, None, None, None)
        return client

    def submit(self, client, data=None, mime="audio/wav"):
        reply = client.post(ENDPOINT, content=data if data is not None else tone(), headers={"Content-Type": mime})
        self.assertEqual(reply.status_code, 202, reply.text)
        data = reply.json()
        return ENDPOINT + "/" + data["job"]["id"], {"Authorization": "Bearer " + data["access_token"]}

    def finished(self, client, path, headers):
        end = monotonic()+6
        while monotonic() < end:
            job = client.get(path, headers=headers).json()
            if job["completed_stages"] == 3:
                return job
            sleep(.02)
        self.fail("Job timed out")

    def test_demo_is_opt_in_and_no_loose_sample_lookup(self):
        from sada.audio.demo import Demo

        with TestClient(create_app(self.db, self.model)) as client:
            self.assertFalse(any(client.get("/api/v1/audio/profiles").json().values()))
            self.assertEqual(client.get("/api/v1/audio/sample").status_code, 404)
            self.assertEqual(client.post(ENDPOINT + "?profile=advanced_demo", content=tone()).status_code, 503)
            self.assertEqual(client.post(ENDPOINT + "?profile=other", content=tone()).status_code, 422)

        demo = Demo(self.db.parent)
        demo.sample_path.parent.mkdir(parents=True)
        demo.sample_path.write_bytes(bytes(522298))
        with TestClient(create_app(self.db, self.model, demo=demo)) as client:
            self.assertFalse(client.get("/api/v1/audio/profiles").json()["advanced_demo"])
            self.assertEqual(client.get("/api/v1/audio/sample").status_code, 404)

    def test_advanced_rejects_other_audio_and_does_not_run_local_inference(self):
        from sada.audio.demo import Demo

        asr = FixtureProvider(speech())
        with TestClient(create_app(self.db, self.model, demo=Demo(self.db.parent),
                                   providers={"asr": asr, "authenticity": Disabled()})) as client:
            result = client.post(ENDPOINT + "?profile=advanced_demo", content=tone(),
                                 headers={"Content-Type": "audio/wav"})
            self.assertEqual(result.status_code, 422)
            self.assertNotIn("access_token", result.json())
            self.assertFalse(asr.paths)

    def test_advanced_revision_is_bound_to_audio_and_exact_text(self):
        from sada.audio.demo import Demo
        from sada.modules.fraud_nlp.experimental import ExperimentalResult
        from sada.modules.fraud_nlp.camel_infer import MODEL, THRESHOLD, REVISION

        # In-memory wire fixtures only. Real saved files are checked in the browser suite.
        data = tone()
        digest = sha256(data).hexdigest()
        demo = Demo(self.db.parent)
        detector = FixtureProvider(voice().model_copy(update={"execution": "kaggle_batch"}))
        demo.providers = {"asr": FixtureProvider(speech().model_copy(update={"execution": "kaggle_batch"})),
                          "authenticity": detector}
        comparison = ExperimentalResult(execution="kaggle_batch", text_sha256=sha256("موعد".encode()).hexdigest(),
                                        model=MODEL, revision=REVISION, threshold=THRESHOLD,
                                        score=.2, label="not_scam", processing_s=.1)
        with (patch("sada.audio.jobs.AUDIO", digest), patch.object(demo, "verify"),
              patch("sada.audio.demo.TEXT", comparison.text_sha256),
              patch("sada.audio.demo.compare", return_value=comparison) as check,
              TestClient(create_app(self.db, self.model, demo=demo)) as client):
            response = client.post(ENDPOINT + "?profile=advanced_demo", content=data,
                                   headers={"Content-Type": "audio/wav"}).json()
            path = ENDPOINT + "/" + response["job"]["id"]
            headers = {"Authorization": "Bearer " + response["access_token"]}
            initial = self.finished(client, path, headers)
            self.assertEqual(initial["comparison"]["execution"], "kaggle_batch")
            update = client.put(path + "/transcript", headers=headers,
                                json={"text": "موعد ", "base_revision": 1})
            self.assertIsNone(update.json()["comparison"])
            edited = self.finished(client, path, headers)
            self.assertIsNone(edited["comparison"])
            self.assertEqual(edited["authenticity"], initial["authenticity"])
            self.assertEqual(edited["transcript_revision"], 2)
            self.assertEqual(len(detector.paths), 1)
            check.assert_called_once()

    def test_parallel_branches_correct_and_reanalyze_only_text(self):
        barrier = threading.Barrier(2)
        detector = FixtureProvider(voice(), barrier)
        client = self.start(FixtureProvider(speech(), barrier), detector)
        save_model(self.model, new_pipeline().fit(["موعد", "تنبيه"], ["not_scam", "scam"]), {})
        path, headers = self.submit(client)
        job = self.finished(client, path, headers)
        self.assertEqual([job[k]["status"] for k in ("asr", "authenticity", "fraud")], ["succeeded"]*3)
        self.assertEqual(job["fraud"]["result"]["label"], "not_scam")
        deadline = monotonic()+2
        while detector.paths[0].exists() and monotonic() < deadline:
            sleep(.01)
        self.assertFalse(detector.paths[0].exists())
        edit = {"text": "تنبيه", "base_revision": 1}
        self.assertEqual(client.put(path+"/transcript", json=edit, headers=headers).status_code, 202)
        changed = self.finished(client, path, headers)
        self.assertEqual(changed["fraud"]["result"]["label"], "scam")
        self.assertEqual(changed["fraud"]["result"]["transcript_revision"], 2)
        self.assertEqual(changed["authenticity"], job["authenticity"])
        self.assertEqual(len(detector.paths), 1)
        self.assertEqual(client.put(path+"/transcript", json=edit, headers=headers).status_code, 409)
        self.assertEqual(client.get(path).status_code, 401)
        self.assertEqual(client.get(path, headers={"Authorization": "Bearer wrong"}).status_code, 404)
        self.assertEqual(client.put(path+"/transcript", json=edit).status_code, 401)
        self.assertEqual(client.get(path, headers=headers).headers["Cache-Control"], "no-store")

    def test_manual_transcript_survives_late_asr(self):
        gate = threading.Barrier(2)
        asr = FixtureProvider(speech(), gate)
        client = self.start(asr, FixtureProvider(RuntimeError("sensitive diagnostic")))
        path, headers = self.submit(client)
        result = client.put(path+"/transcript", json={"text": "تنبيه", "base_revision": 0}, headers=headers)
        self.assertEqual(result.status_code, 202)
        gate.wait(timeout=5)
        job = self.finished(client, path, headers)
        self.assertEqual(job["asr"]["result"]["text"], "موعد")
        self.assertEqual((job["transcript"], job["transcript_source"]), ("تنبيه", "analyst"))
        self.assertEqual(job["fraud"]["status"], "unavailable")
        self.assertIsNone(job["authenticity"]["result"])
        self.assertNotIn("sensitive", job["authenticity"]["detail"])

    def test_old_fraud_result_cannot_overwrite_an_edited_revision(self):
        entered, release = threading.Event(), threading.Event()
        def delayed_predict(model, text):
            if text == "موعد":
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("Test worker timed out.")
            return predict_text(model, text)

        save_model(self.model, new_pipeline().fit(["موعد", "تنبيه"], ["not_scam", "scam"]), {})
        app = create_app(self.db, self.model, providers={"asr": FixtureProvider(speech()), "authenticity": Disabled()})
        with patch("sada.audio.jobs.predict_text", delayed_predict), TestClient(app) as client:
            path, headers = self.submit(client)
            try:
                self.assertTrue(entered.wait(5))
                client.put(path+"/transcript", headers=headers, json={"text": "تنبيه", "base_revision": 1}).raise_for_status()
                self.assertEqual(self.finished(client, path, headers)["fraud"]["result"]["label"], "scam")
            finally:
                release.set()
        result = JobStore(self.db).get(path.rsplit("/", 1)[1]).fraud.result
        self.assertEqual((result.transcript_revision, result.label), (2, "scam"))

    def test_unavailable_and_unsupported_transcript(self):
        client = self.start()
        path, headers = self.submit(client)
        job = self.finished(client, path, headers)
        self.assertTrue(all(job[s]["status"] == "unavailable" for s in ("asr", "fraud", "authenticity")))
        for text, expected in [("english", 400), ("", 422), ("ع"*8001, 422)]:
            self.assertEqual(client.put(path+"/transcript", headers=headers,
                                        json={"text": text, "base_revision": 0}).status_code, expected)
        save_model(self.model, new_pipeline().fit(["موعد", "تنبيه"], ["not_scam", "scam"]), {})
        client.put(path+"/transcript", headers=headers, json={"text": "مجهول", "base_revision": 0}).raise_for_status()
        self.assertEqual(self.finished(client, path, headers)["fraud"]["status"], "needs_review")

    def test_reject_bad_inputs_and_decode_real_mp3(self):
        client = self.start()
        for mime, data, expected in [("text/plain", tone(), 415), ("audio/mpeg", tone(), 422),
                                     ("audio/wav", b"RIFFxxxxWAVE", 422), ("audio/wav", tone(silent=True), 422),
                                     ("audio/wav", tone(301, 8000), 422), ("audio/wav", b"x"*(8*1024**2+1), 413)]:
            self.assertEqual(client.post(ENDPOINT, headers={"Content-Type": mime}, content=data).status_code, expected)
        out = io.BytesIO()
        with av.open(io.BytesIO(tone())) as source, av.open(out, "w", format="mp3") as target:
            stream = target.add_stream("libmp3lame", rate=16000)
            for frame in source.decode(audio=0):
                for packet in stream.encode(frame):
                    target.mux(packet)
            for packet in stream.encode():
                target.mux(packet)
        path, headers = self.submit(client, out.getvalue(), "audio/mpeg")
        self.assertGreater(self.finished(client, path, headers)["duration_s"], 0)

    def test_interrupted_job_on_restart_and_expiry(self):
        store = JobStore(self.db)
        job = Analysis(id="fixture", duration_s=.25, audio_sha256="a"*64)
        store.add(job, "fixture-secret")
        restarted = JobStore(self.db)
        self.assertEqual(restarted.get(job.id).asr.status, "failed")
        with restarted.db() as db:
            db.execute("UPDATE audio_jobs SET expires=0")
        restarted.purge()
        with restarted.db() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM audio_jobs").fetchone()[0], 0)

    def test_storage_error_is_explicit(self):
        self.db.mkdir()
        client = self.start()
        reply = client.post(ENDPOINT, headers={"Content-Type": "audio/wav"}, content=tone())
        self.assertEqual(reply.status_code, 503)
        self.assertEqual(reply.json(), {"detail": "Analysis storage is unavailable."})

    def test_interrupted_stage_write_is_reconciled_without_losing_voice(self):
        original = JobStore.save
        def interrupt_asr(store, job):
            if job.asr.status == "succeeded":
                raise sqlite3.OperationalError("fixture interrupted write")
            return original(store, job)
        client = self.start(FixtureProvider(speech()), FixtureProvider(voice()))
        with patch.object(JobStore, "save", interrupt_asr):
            path, headers = self.submit(client)
            job = self.finished(client, path, headers)
        self.assertEqual(job["asr"]["status"], "failed")
        self.assertEqual(job["fraud"]["status"], "failed")
        self.assertEqual(job["authenticity"]["status"], "succeeded")

    def test_timed_out_provider_and_invalid_config_leave_api_operational(self):
        unavailable = configured("asr", {"SADA_ASR_PROVIDER": "unknown"})
        client = self.start(unavailable, FixtureProvider(httpx.ReadTimeout("test timeout")))
        path, headers = self.submit(client)
        job = self.finished(client, path, headers)
        self.assertEqual(job["asr"]["status"], "unavailable")
        self.assertEqual(job["authenticity"]["status"], "failed")
        self.assertIsNone(job["authenticity"]["result"])
        self.assertEqual(client.get("/api/v1/health").status_code, 200)


class WorkerTests(unittest.TestCase):
    def test_contract_end_to_end_over_mock_transport(self):
        config = {"SADA_WORKER_TOKEN": "test-only", "SADA_WORKER_URL": "https://worker.test"}
        data = tone()
        digest = sha256(data).hexdigest()
        providers = {"asr": FixtureProvider(speech()), "authenticity": FixtureProvider(voice())}
        with TestClient(create_worker(config, providers)) as server, tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fixture.wav"
            path.write_bytes(data)
            def forward(req):
                reply = server.post(req.url.path, headers=dict(req.headers), content=req.read())
                return httpx.Response(reply.status_code, headers=reply.headers, content=reply.content)
            for stage, expected in [("asr", speech()), ("authenticity", voice())]:
                remote = Remote(stage, config, httpx.MockTransport(forward))
                self.assertEqual(remote.infer(path, digest), expected)
            self.assertEqual(server.post("/worker/v1/asr", content=data).status_code, 401)
            with self.assertRaises(httpx.HTTPStatusError):
                remote.infer(path, "wrong")
            incorrect = Remote("asr", dict(config, SADA_WORKER_TOKEN="wrong"), httpx.MockTransport(forward))
            with self.assertRaises(Unavailable):
                incorrect.infer(path, digest)

    def test_reject_mismatched_revision_hash_and_unsafe_transport(self):
        config = {"SADA_WORKER_TOKEN": "test-only", "SADA_WORKER_URL": "https://worker.test"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"fixture.wav"
            path.write_bytes(tone())
            for fingerprint, revision in [("wrong", MODELS["small"][1]), ("ok", "unknown")]:
                row = {**speech().model_dump(), "revision": revision}
                transport = httpx.MockTransport(lambda r: httpx.Response(200, json=row, headers={"X-Audio-SHA256": fingerprint}))
                with self.assertRaises(ValueError):
                    Remote("asr", config, transport).infer(path, "ok")
            with self.assertRaises(Unavailable):
                Remote("asr", dict(config, SADA_WORKER_URL="http://public.test")).infer(path, "ok")

    def test_reject_inconsistent_decision_and_nonfinite_evidence(self):
        for change in ({"label": "spoof"}, {"observed_s": 10}, {"bonafide_logit": float("inf")}):
            with self.assertRaises(ValueError):
                VoiceResult.model_validate({**voice().model_dump(), **change})
