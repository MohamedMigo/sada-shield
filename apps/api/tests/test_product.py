"""Fixture-only checks. Historical inference and production weights are not needed in CI."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx

from sada import batch
from sada.audio.infer import MODELS
from sada.audio.providers import Unavailable, configured
from sada.audio.worker import create_worker
from sada.main import create_app
from sada.modules.fraud_nlp import camel_infer as camel, experimental

TEXT = "موعد الطبيب"
HASH = sha256(TEXT.encode()).hexdigest()


def sample():
    return dict(model=camel.MODEL,revision=camel.REVISION,label="not_scam",score=.8,
                threshold=camel.THRESHOLD,processing_s=.2,text_sha256=HASH)


class ProductTests(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.config = dict(SADA_WORKER_URL="https://worker.test", SADA_WORKER_TOKEN="fixture-only",
                           SADA_CAMEL_PROVIDER="remote")

    def pin(self,stage,model,result):
        path = self.folder/(stage+".json")
        path.write_text(json.dumps(dict(schema="sada-batch-v1",source=batch.SOURCE,model=model,
                                        input_sha256=HASH,result=result)),encoding="utf8")
        key = "SADA_"+stage.upper()
        self.config.update({key+"_PROVIDER":"batch",key+"_BATCH":str(path),
                            key+"_BATCH_SHA256":sha256(path.read_bytes()).hexdigest()})
        return path

    def test_comparison_disabled_and_worker_unavailable(self):
        with patch("sada.main.settings", return_value={}), TestClient(create_app(self.folder/"db")) as client:
            path="/api/v1/fraud/experimental"
            self.assertEqual(client.post(path,json={"text":"English"}).status_code,400)
            reply=client.post(path,json={"text":TEXT})
            self.assertEqual(reply.status_code,503)
            self.assertNotIn("score",reply.json())
            self.assertEqual(client.get("/api/v1/health").status_code,200)
        with TestClient(create_worker(self.config)) as worker:
            self.assertEqual(worker.post("/worker/v1/camel",json={"text":TEXT}).status_code,401)
            response=worker.post("/worker/v1/camel",json={"text":TEXT},headers={"Authorization":"Bearer fixture-only"})
            self.assertEqual(response.status_code,503)

    def test_authenticated_worker_binding_and_protocol(self):
        with TestClient(create_worker(self.config)) as worker, patch.object(
                experimental,"process",return_value=experimental.ExperimentalResult(**sample())) as process:
            def forward(req):
                result=worker.post(req.url.path,headers=dict(req.headers),content=req.read())
                return httpx.Response(result.status_code,content=result.content)
            value=experimental.compare(self.config,TEXT,httpx.MockTransport(forward))
            self.assertEqual(value.execution,"live")
            self.assertEqual(value.label,"not_scam")
            process.assert_called_once_with(self.config,TEXT)
            with self.assertRaises(ValueError):
                experimental.compare(self.config,TEXT+" غدا",httpx.MockTransport(forward))
            with self.assertRaises(Unavailable):
                experimental.compare(dict(self.config,SADA_WORKER_URL="http://worker.test"),TEXT)

    def test_reject_unverified_models_labels_and_thresholds(self):
        for change in (dict(revision="test"),dict(threshold=.5),dict(label="scam"),
                       dict(score=float("inf")),dict(text_sha256="b"*64),dict(execution="kaggle_batch")):
            with self.assertRaises(ValueError):
                experimental.checked(json.dumps({**sample(),**change}),TEXT)
        with self.assertRaises(ValueError):
            camel.verify(self.folder)
        for name in camel.FILES:
            (self.folder/name).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            camel.verify(self.folder)

    def test_operator_pinned_comparison_and_exact_transcript_only(self):
        path=self.pin("camel","camel",sample())
        with patch("sada.main.settings", return_value=self.config), TestClient(create_app(self.folder/"db")) as api:
            route="/api/v1/fraud/experimental"
            response=api.post(route,json={"text":TEXT})
            self.assertEqual(response.json()["execution"],"kaggle_batch")
            self.assertEqual(response.headers["cache-control"],"no-store")
            self.assertEqual(api.post(route,json={"text":TEXT+" غدا"}).status_code,503)
            path.write_bytes(path.read_bytes()+b" ")
            self.assertEqual(api.post(route,json={"text":TEXT}).status_code,503)

    def test_audio_batch_revision_content_and_input_are_checked(self):
        for kind,model,result in (
            ("asr","small",dict(text=TEXT,language="ar")),
            ("authenticity","aradf",dict(label="spoof",observed_s=1.,spoof_logit=1.,bonafide_logit=-1.))):
            result.update(model=MODELS[model][0],revision=MODELS[model][1],processing_s=.4)
            path=self.pin(kind,model,result)
            provider=configured(kind,self.config)
            self.assertEqual(provider.infer(None,HASH).execution,"kaggle_batch")
            with self.assertRaises(Unavailable):
                provider.infer(None,"0"*64)
            path.write_bytes(path.read_bytes()+b" ")
            with self.assertRaises(Unavailable):
                provider.infer(None,HASH)
            self.pin(kind,model,dict(result,revision="bad"))
            with self.assertRaises(Unavailable):
                provider.infer(None,HASH)
