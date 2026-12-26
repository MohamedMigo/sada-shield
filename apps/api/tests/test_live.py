"""Synthetic transport fixtures only. No local inference assets or mic required."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch
import wave

from fastapi.testclient import TestClient

from sada.audio.contracts import SpeechResult, VoiceResult
from sada.audio.live import SAMPLES
from sada.audio.persistent import InsufficientSpeech, ModelState
from sada.audio.providers import Unavailable
from sada.main import create_app


def audio(count=SAMPLES, value=1, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf,"wb") as out:
        out.setparams((1,2,rate,0,"NONE","NONE"))
        out.writeframes(bytes([value,0])*count)
    return buf.getvalue()


class LiveTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.asr, self.voice = Mock(), Mock()
        for engine in [self.asr,self.voice]:
            engine.state.return_value = ModelState(model="fixture",revision="test",device="cpu",available=True)
        meta = dict(model="fixture",revision="test",processing_s=.1)
        self.asr.invoke.return_value = (SpeechResult(**meta,language="ar",text="تجربة"),.4)
        self.voice.invoke.return_value = (VoiceResult(**meta,bonafide_logit=1.,spoof_logit=0.,
                                            observed_s=4.0375,label="bonafide"),.4)
        with patch("sada.audio.live.workers",return_value={"asr":self.asr,"voice":self.voice}), patch("sada.main.settings",return_value={}):
            self.app = create_app(self.root/"db",self.root/"missing")
        self.client = self.enterContext(TestClient(self.app))
        self.base = "/api/v1/live/"
        self.url = self.base+"sessions"
        key = self.client.post(self.url).json()
        self.path = self.url+"/"+key["id"]
        self.headers = {"Authorization":"Bearer "+key["token"],"Content-Type":"audio/wav"}

    def send(self, raw, index=0):
        return self.client.post(self.path+"/chunks?index="+str(index),content=raw,headers=self.headers)

    def test_ownership_and_lifecycle(self):
        url = self.path+"/finish"
        self.assertEqual(self.client.post(url).status_code,401)
        self.assertEqual(self.client.post(url,headers={"Authorization":"Bearer wrong"}).status_code,404)
        self.assertTrue(self.client.post(url,headers=self.headers).json()["final"])
        self.assertEqual(self.send(audio()).status_code,409)
        self.assertEqual(self.client.delete(self.path,headers=self.headers).status_code,204)
        self.assertEqual(self.client.post(url,headers=self.headers).status_code,404)

    def test_order_retry_and_accumulation(self):
        self.assertEqual(self.send(audio(),1).status_code,409)
        first = self.send(audio()).json()
        self.assertFalse(first["final"])
        self.assertEqual(first,self.send(audio()).json())
        self.assertEqual(self.send(audio(value=3)).status_code,409)
        self.asr.invoke.assert_called_once()
        self.assertFalse(self.asr.invoke.call_args.args[0].exists())
        second = self.send(audio(16000),1).json()
        self.assertEqual(second["transcript"],"تجربة تجربة")
        self.assertEqual(second["windows"][1]["start_s"],4.0375)
        self.assertIsNone(second["windows"][1]["voice"])
        self.assertEqual(second["windows"][0]["voice"]["label"],"bonafide")
        self.assertIsNone(second["windows"][0]["fraud"])
        self.voice.invoke.assert_called_once()

    def test_abstentions_and_invalid(self):
        for bad,code in [(b"bad",422),(audio(rate=8000),422),(audio(SAMPLES+1),413)]:
            self.assertEqual(self.send(bad).status_code,code)
        for n,raw in enumerate([audio(200),audio(value=0)]):
            w = self.send(raw,n).json()["windows"][-1]
            self.assertTrue(w["notes"])
            self.assertFalse(any(w[k] for k in ("asr","voice","fraud")))
        self.asr.invoke.assert_not_called()
        self.asr.invoke.side_effect = InsufficientSpeech()
        self.assertEqual(self.send(audio(),2).json()["windows"][-1]["activity"],"no_speech")
        self.voice.invoke.assert_not_called()

    def test_three_second_tail_reaches_asr_and_does_not_end_session(self):
        state = self.send(audio(48000, 128)).json()
        w = state["windows"][0]
        self.assertEqual(w["input_levels"], dict(samples=48000, nonzero=48000,
                                                   peak=128/32768, rms=128/32768))
        self.assertFalse(state["final"])
        self.assertTrue(state["transcript"])
        self.asr.invoke.assert_called_once()
        self.voice.invoke.assert_not_called()
        self.assertTrue(self.client.post(self.path+"/finish", headers=self.headers).json()["final"])

    def test_zero_and_low_signal_have_distinct_diagnostics(self):
        zero = self.send(audio(value=0)).json()
        self.assertFalse(zero["final"])
        self.assertEqual(zero["windows"][0]["input_levels"]["nonzero"], 0)
        self.assertIn("Digital silence", zero["windows"][0]["notes"][0])
        self.asr.invoke.assert_not_called()
        self.asr.invoke.side_effect = InsufficientSpeech()
        quiet = self.send(audio(),1).json()["windows"][-1]
        self.assertIn("Very quiet", quiet["notes"][0])
        self.assertGreater(quiet["input_levels"]["rms"], 0)
        self.assertIsNone(quiet["fraud"])

    def test_capture_endpoint_state_is_private_by_default(self):
        with patch("sada.audio.live.default_input") as read:
            response = self.client.get(self.base+"default-input")
            self.assertEqual(response.json(), {"muted":None,"volume_percent":None})
            self.assertEqual(response.headers["cache-control"], "no-store")
            read.assert_not_called()

    def test_warm_progress_by_worker(self):
        self.assertEqual(self.client.post(self.base+"warm?model=asr").status_code, 200)
        self.asr.invoke.assert_called_once_with()
        self.voice.invoke.assert_not_called()
        self.assertEqual(self.client.post(self.base+"warm?model=invalid").status_code, 422)

    def test_independent_errors(self):
        self.asr.invoke.side_effect = Unavailable()
        w = self.send(audio()).json()["windows"][0]
        self.assertIsNone(w["asr"])
        self.assertTrue(w["voice"])
        self.assertIn("unavailable",w["notes"][0])
        self.asr.state.return_value.available = False
        self.assertIsNone(self.client.get(self.base+"status").json()["fraud"])
        self.assertEqual(self.client.post(self.url).status_code,503)

    def test_questions_have_no_analysis_side_effect(self):
        def ask(raw):
            return self.client.post(self.base+"question",content=raw,headers={"Content-Type":"audio/wav"})
        self.assertEqual(ask(audio()).json()["text"],"تجربة")
        self.assertEqual(ask(audio(240001)).status_code,413)
        self.assertEqual(ask(audio(value=0)).status_code,422)
        self.asr.invoke.side_effect = Unavailable()
        self.assertEqual(ask(audio()).status_code,503)
        self.assertEqual(self.client.post(self.path+"/finish",headers=self.headers).json()["windows"],[])
        self.voice.invoke.assert_not_called()

    def test_local_camel_new_text_cache_and_no_batch_fallback(self):
        from hashlib import sha256
        from sada.audio.persistent import Worker
        from sada.modules.fraud_nlp import camel_infer
        from sada.modules.fraud_nlp.experimental_contract import ExperimentalResult
        import json
        # Transport fixtures only, with a real contract and SHA-256 identity.
        child=Worker("camel",self.root,self.root,"cpu")
        def exchange(payload):
            if not payload["text"].strip():
                raise ValueError()
            fixture=ExperimentalResult(
                label="not_scam",score=0.2,threshold=camel_infer.THRESHOLD,
                text_sha256=sha256(payload["text"].encode()).hexdigest(),model=camel_infer.MODEL,
                revision=camel_infer.REVISION,processing_s=0.1)
            return dict(result=json.loads(fixture.model_dump_json()),rss_bytes=100,vram_bytes=None)
        with (patch.object(child,"start"),patch.object(child,"exchange",side_effect=exchange) as query,
              patch("sada.main.settings",return_value={"SADA_LIVE_CAMEL":"1"}),
              patch("sada.audio.live.workers",return_value={"camel":child,"asr":self.asr,"voice":self.voice}),
              patch("sada.modules.fraud_nlp.routes.compare") as batch,
              TestClient(create_app(self.root/"other",self.root/"missing")) as client):
            def request(text):
                return client.post("/api/v1/fraud/experimental",json={"text":text})
            self.assertEqual(request("تجربة جديدة").json()["execution"],"live")
            self.assertEqual(request("تجربة جديدة").json()["execution"],"local_cache")
            self.assertEqual(request("تجربة مختلفة").json()["execution"],"live")
            self.assertEqual(query.call_count,2)
            query.side_effect=ValueError("No model")
            self.assertEqual(request("نص آخر").status_code,503)
            batch.assert_not_called()
            self.assertIsNone(child.last_text_result)

    def test_repetition_abstains_without_changing_voice(self):
        from sada.audio.live import repeated_output
        self.assertFalse(repeated_output("ألو ألو أنا معاك"))
        self.asr.invoke.return_value[0].text="كلام مكرر "*5
        state=self.send(audio()).json()
        w=state["windows"][0]
        self.assertEqual(state["transcript"],"")
        self.assertIsNone(w["fraud"])
        self.assertIsNone(w["asr"])
        self.assertTrue(w["voice"])
        self.assertIn("abstained",w["notes"][0])

    def test_caption_revision_and_context(self):
        def caption(i, start, cut, final, raw=audio(16000)):
            return self.client.post(self.path+"/captions",
                params=dict(index=i, start=start, cutoff=cut, finalize=final),
                headers=self.headers, content=raw)

        def context(i):
            return self.client.post(self.path+"/context", params=dict(index=i), headers=self.headers)

        self.assertEqual(self.client.post(self.path+"/context?index=0").status_code, 401)
        self.assertEqual(context(0).status_code, 409)
        self.assertEqual(caption(1,0,0,False).status_code, 409)
        self.assertEqual(caption(0,0,0,False,audio(9*16000+1)).status_code, 413)
        self.assertFalse(caption(0,0,0,False).json()["finalized"])
        self.assertEqual(context(0).status_code, 409)
        self.asr.invoke.return_value[0].text="ابعتلي رمز التحقق"
        first=caption(0,0,0,True)
        self.assertTrue(first.json()["finalized"])
        self.assertEqual(first.json(),caption(0,0,0,True).json())
        self.assertEqual(caption(0,0,0,True,audio(16000,2)).status_code,409)
        self.assertEqual(self.asr.invoke.call_count,2)
        result=context(0).json()
        self.assertTrue(result["context"]["alert"])
        self.assertTrue(result["context"]["sensitive"])
        self.assertEqual(result,context(0).json())
        self.assertIsNone(result["fraud"])
        self.assertEqual(caption(1,6400,0,True).status_code,409)
        self.assertEqual(caption(1,6400,9600,True).json()["turn"]["start_s"],1)
        self.assertEqual(self.asr.invoke.call_args.kwargs["cutoff"],9600)
        self.assertEqual(self.send(audio()).status_code,409)
        summary=self.client.post(self.path+"/finish",headers=self.headers).json()
        self.assertEqual(len(summary["utterances"]),2)
        self.assertEqual(summary["transcript"],"ابعتلي رمز التحقق ابعتلي رمز التحقق")
        self.assertEqual(caption(2,22400,0,True).status_code,409)
        self.voice.invoke.assert_not_called()

    def test_full_detector_independent_of_caption_abstention(self):
        for i,n in enumerate([SAMPLES, SAMPLES-1]):
            item=self.client.post(self.path+"/chunks?voice_only=true&index="+str(i),
                                  content=audio(n),headers=self.headers).json()["windows"][i]
            self.assertEqual(bool(item["voice"]),i==0)
            self.assertIsNone(item["asr"])
        self.voice.invoke.assert_called_once()
        self.asr.invoke.assert_not_called()
        url=self.path+"/captions?start=0&cutoff=0&index=0&finalize=true"
        r=self.client.post(url,content=audio(8000,0),headers=self.headers)
        self.assertIsNone(r.json()["turn"]["asr"])
        self.asr.invoke.assert_not_called()
        self.assertEqual(self.client.post(self.path+"/context?index=0",headers=self.headers).status_code,409)
        self.asr.invoke.side_effect=Unavailable()
        failed=self.client.post(url.replace("index=0","index=1").replace("start=0","start=8000"),
                                content=audio(8000),headers=self.headers).json()["turn"]
        self.assertIn("unavailable",failed["notes"][0])

    def test_temporal_overlap_and_context_cues(self):
        from types import SimpleNamespace as Obj
        from sada.audio.local_worker import after_overlap
        from sada.modules.fraud_nlp.context import evidence
        segment=Obj(words=[Obj(word=w,start=i*.4,end=(i+1)*.4)
                           for i,w in enumerate(["قديم"," ألو"," ألو"])])
        self.assertEqual(after_overlap([segment],9600),"ألو ألو")
        for text,category in [("خدمة العملاء ومواعيد الفرع","service"),("الحساب","uncertain"),
                ("اوعا تبعتلي الكود","warning"),("قال لي ابعتلي الكود","discussion"),
                ("ابعتلي الكود","request"),("بلاش تحويل. ابعتلي الكود","request")]:
            value=evidence(text)
            self.assertEqual(value.category,category,text)
            self.assertEqual(value.alert,category=="request")


class DemoStartupTest(TestCase):
    def test_launcher_waits_for_warmup_and_preserves_health(self):
        from unittest.mock import AsyncMock
        from scripts.demo import warm_demo
        seen = []

        async def boot(live):
            live.camel = True
            live.generator.enabled = True
            with patch.object(live.generator, "start", new_callable=AsyncMock) as assistant, \
                    patch.object(live.engines["asr"], "invoke", side_effect=Unavailable("missing")), \
                    patch.object(live.engines["voice"], "invoke") as voice, \
                    patch.object(live.engines["camel"], "invoke") as camel:
                await warm_demo(live)
                assistant.assert_awaited_once()
                voice.assert_called_once_with()
                camel.assert_called_once_with()
                seen.append(live.generator.last)

        with TemporaryDirectory() as tmp:
            app = create_app(Path(tmp)/"check.sqlite", Path(tmp)/"missing.joblib", startup_warmup=boot)
            with TestClient(app) as client:
                self.assertEqual(len(seen),1)
                self.assertGreater(seen[0],0)
                self.assertEqual(client.get("/api/v1/health").status_code,200)

    def test_failed_generator_warmup_leaves_rule_mode_available(self):
        import asyncio
        from unittest.mock import AsyncMock
        from scripts.demo import warm_demo
        live = Mock(slot=asyncio.Lock(), engines={})
        live.generator.start = AsyncMock(side_effect=ValueError("fixture"))
        asyncio.run(warm_demo(live))
        live.generator.close.assert_called_once_with()
        self.assertIn("rules only", live.generator.error)
