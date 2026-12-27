"""CPU-only protocol tests. Stub outputs never enter an application runtime."""
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from sada.audio.contracts import SpeechResult
from sada.audio import local_worker as worker


class WorkerTests(TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.audio = self.folder / "sample.wav"
        self.audio.write_bytes(b"fixture: decoding is stubbed in this suite")

    def test_selection_is_explicit_and_pinned(self):
        for kind, device in (("aradf", "cpu"), ("tiny", "auto"), ("unrecognized", "cuda")):
            with self.assertRaises(ValueError):
                worker.Engine(kind, self.folder, device)
        for kind in ("small", "tiny"):
            (self.folder / "model.bin").write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                worker.load_whisper(kind, self.folder, "cpu")
        (self.folder / "AASIST.py").write_bytes(b"raise Exception()")
        with self.assertRaises(ValueError):
            worker.load_detector(self.folder, "cpu")
        with self.assertRaises(ValueError):
            worker.load_classifier(self.folder, "cpu")

    def test_gate_uses_only_the_observed_detector_window(self):
        recorded = np.arange(worker.WINDOW + 4000, dtype=np.float32)
        vad = Mock(return_value=[dict(start=100, end=16100)])
        with patch.object(worker, "decode_audio", return_value=recorded):
            observed, speech_s = worker.audio_input(self.audio, "aasist", vad)
        self.assertEqual(speech_s, 1.0)
        np.testing.assert_array_equal(vad.call_args.args[0], recorded[:worker.WINDOW])
        np.testing.assert_array_equal(observed, recorded[:worker.WINDOW])

    def test_no_padding_or_silence_predictions(self):
        vad = Mock(return_value=[])
        with patch.object(worker, "decode_audio", return_value=np.ones(worker.WINDOW - 1)):
            with self.assertRaises(worker.InsufficientSpeech):
                worker.audio_input(self.audio, "aasist", vad)
            vad.assert_not_called()
            with self.assertRaises(worker.InsufficientSpeech):
                worker.audio_input(self.audio, "tiny", vad)
        with patch.object(worker, "decode_audio", side_effect=ValueError("Audio contains only digital silence.")):
            with self.assertRaises(worker.InsufficientSpeech):
                worker.audio_input(self.audio, "small", vad)

    def test_one_loaded_model_multiple_live_inputs_and_private_warmup(self):
        vad = Mock(side_effect=[[], [dict(start=0, end=8000)], [], [dict(start=0, end=16000)]])
        predict = Mock(side_effect=[{"text": "warmup"},
                                    {"language": "ar", "text": "تجربة"},
                                    {"language": "ar", "text": "اختبار"}])
        request = (json.dumps({"path": str(self.audio)}) + "\n").encode()
        output = StringIO()
        with (patch.object(worker, "load_vad", return_value=vad),
              patch.object(worker, "load_whisper", return_value=predict) as load,
              patch.object(worker, "decode_audio", return_value=np.ones(16000))):
            engine = worker.Engine("tiny", self.folder, "cpu")
            self.assertEqual(worker.serve(engine, BytesIO(request * 3), output), 0)
        load.assert_called_once()
        self.assertEqual(predict.call_count, 3)
        ready, first, skipped, second = map(json.loads, output.getvalue().splitlines())
        self.assertTrue(ready["ready"])
        self.assertNotIn("result", ready)
        self.assertIsNone(ready["vram_bytes"])
        self.assertGreaterEqual(ready["warmup_s"], 0)
        self.assertEqual(skipped, {"error": "insufficient_speech"})
        for item, text, duration in [(first, "تجربة", .5), (second, "اختبار", 1)]:
            speech = SpeechResult.model_validate(item["result"])
            self.assertEqual(speech.execution, "live")
            self.assertEqual(speech.text, text)
            self.assertEqual(item["speech_s"], duration)

    def test_text_is_preserved_in_memory_and_never_logged(self):
        # This fixture returns only the input identity, no synthetic classification.
        classifier = Mock(side_effect=lambda text, **_: {"text_sha256": sha256(text.encode()).hexdigest()})
        with patch.object(worker, "load_classifier", return_value=classifier) as load:
            engine = worker.Engine("camel", self.folder, "cpu")
            out = StringIO()
            text = "  مراجعة  "
            payload = (json.dumps({"text": text}, ensure_ascii=False) + "\n").encode()
            worker.serve(engine, BytesIO(b"not-json\n" + payload), out)
            ready, error, response = map(json.loads, out.getvalue().splitlines())
            self.assertTrue(ready["ready"])
            self.assertEqual(error, {"error": "invalid_request"})
            self.assertEqual(response["result"]["text_sha256"], sha256(text.encode()).hexdigest())
            load.assert_called_once()
            for bad in [{"text": ""}, {"text": "ا"*8001}, {"path": "secret"}, {"text": text, "extra": 1}]:
                with self.assertRaises(ValueError):
                    engine.run(bad)

    def test_engine_errors_are_bounded_and_private(self):
        engine = Mock()
        engine.ready.return_value = {"ready": True}
        engine.run.side_effect = RuntimeError("private text")
        out = StringIO()
        self.assertEqual(worker.serve(engine, BytesIO(b"{}\n" + b"x"*worker.MAX_LINE + b"\n"), out), 1)
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(lines, [{"ready": True}, {"error": "inference_failed"}, {"error": "invalid_request"}])
        engine.ready.side_effect = RuntimeError("secret")
        out = StringIO()
        self.assertEqual(worker.serve(engine, BytesIO(), out), 1)
        self.assertEqual(json.loads(out.getvalue()), {"error": "warmup_failed"})

    def test_context_is_bounded_and_scoped(self):
        handler=Mock(return_value={"language":"ar","text":"اختبار"})
        with (patch.object(worker,"load_vad"),patch.object(worker,"load_whisper",return_value=handler),
              patch.object(worker,"audio_input",return_value=(np.ones(8000),.5))):
            engine=worker.Engine("small",self.folder,"cpu")
            payload={"path":str(self.audio),"context":"كلام سابق"}
            engine.run(payload)
            self.assertEqual(handler.call_args.kwargs["context"],payload["context"])
            engine.run({"path":str(self.audio)})
            self.assertFalse(handler.call_args.kwargs)
            with self.assertRaises(ValueError):
                engine.run({**payload,"context":"ا"*161})
            engine.kind="tiny"
            with self.assertRaises(ValueError):
                engine.run(payload)
