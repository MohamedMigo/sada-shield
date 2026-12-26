"""Offline screening and natural-window checks with temporary generated test signals."""
from hashlib import sha256
import json
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import numpy as np

import training_bundle
import verify_voice_screening as closeout
from training import data, models, runtime, screening as sc, stages, voice_qc as qc


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()

    def fixture(self, rate, seconds, channels=1):
        name = self.folder/"test.wav"
        signal = (np.sin(np.arange(int(seconds*rate))*0.012)*9000).astype("<i2")
        with wave.open(str(name),"wb") as wav:
            wav.setparams((channels,2,rate,0,"NONE",""))
            wav.writeframes(np.repeat(signal,channels).tobytes())
        return dict(path=name.name,sha256=data.digest(name))

    def test_qc_and_model_read_identical_natural_mono_windows(self):
        for rate, duration, channels in [(16000,1,1),(24000,1.5,2),(24000,5,1),(16000,20,1)]:
            row = self.fixture(rate,duration,channels)
            x = models.audio_window(row,self.folder,64000)
            self.assertEqual(len(x),min(64000,int(duration*16000)))
            self.assertEqual(x.ndim,1)
            self.assertEqual(x.dtype,np.float32)
            digest = sha256(np.rint(np.clip(x,-1,1)*32767).astype("<i2").tobytes()).hexdigest()
            self.assertEqual(qc.measure(self.folder/row["path"],row["sha256"])["window_sha256"],digest)
            with self.assertRaises(ValueError):
                models.audio_window(dict(row,sha256="0"*64),self.folder,64000)

    def test_out_of_range_or_truncated_audio_fails_before_training(self):
        for seconds in (.8,20.5):
            row = self.fixture(16000,seconds)
            with self.assertRaisesRegex(ValueError,"out-of-range"):
                models.audio_window(row,self.folder,64000)
        path = self.folder/row["path"]
        path.write_bytes(path.read_bytes()[:-1024])
        with self.assertRaisesRegex(ValueError,"Truncated"):
            qc.measure(path,data.digest(path))

    def test_historical_short_window_hash_stays_separate_from_model_input(self):
        row = self.fixture(16000,1)
        signal = models.audio_window(row,self.folder,64000)
        stats = qc.measure(self.folder/row["path"],row["sha256"])
        self.assertEqual(len(signal),16000)
        self.assertNotEqual(stats["window_sha256"],stats["historical_window_sha256"])
        self.assertEqual(stats["historical_window_sha256"],
                         sha256(np.rint(signal*32767).astype("<i2").tobytes()*4).hexdigest())

    def test_mates_excluded_once_without_reassigning_or_shortening_rows(self):
        row = dict(parent_id="a",label="bonafide",split="test",family="s",semantic_group="s",
                   text="اختبار",flags=[],duration_s=5)
        stock = dict(row,label="spoof")
        for flags, duration, status in [(["duration"],.9,"exclude_pair"),([],1.5,"short_control_only"),
                                         ([],5,"full_window_candidate")]:
            mate = dict(stock,flags=flags,duration_s=duration)
            pairs = sc.matched_pairs([mate,row])
            self.assertEqual(sc.classify(pairs[0]),status)
            self.assertEqual(row["duration_s"],5)
        for rows in ([row],[row,row],[row,dict(stock,text="آخر")],[row,dict(stock,split="train")]):
            with self.assertRaises(ValueError):
                sc.matched_pairs(rows)

    def test_original_rows_cannot_be_orphaned(self):
        a = dict(id="ll-a",source="ll-one",parent_id="pair",label="bonafide")
        b = dict(a,id="ll-b",source="stock-test",label="spoof")
        original = self.folder/"review.jsonl"
        data.write_lines(original,[a,b])
        with patch.object(qc,"CONTROLS",data.digest(original)):
            qc.preserve_labels(self.folder,[a,b])
            with self.assertRaisesRegex(ValueError,"complete original"):
                qc.preserve_labels(self.folder,[a])

    def test_public_receipt_summary_and_private_tamper_rejection(self):
        report = json.loads((training_bundle.HERE.parent/"docs/evidence/voice-screening.json").read_bytes())
        self.assertEqual(report["archive_sha256"],closeout.ARCHIVE)
        self.assertEqual(report["source_sha256"],sc.SOURCE)
        self.assertEqual(report["stage_key"],sc.KEY)
        self.assertEqual(report["receipt"],sc.RECEIPT)
        self.assertEqual(report["original"]["review_sha256"],sc.REVIEW)
        self.assertEqual(report["original"]["admitted"],0)
        self.assertEqual(report["clean_pairs"],79)
        self.assertEqual(report["excluded_pairs"],17)
        self.assertEqual([report["partitions"][s]["clean_pairs"] for s in sc.SPLITS],[60,15,4])
        self.assertEqual(sum(r["count"] for r in report["exceptions"]),20)
        bad = self.folder/"bad.zip"
        bad.write_bytes(bytes(71233))
        with self.assertRaisesRegex(ValueError,"original screening"):
            closeout.original(bad)
        path = closeout.BASE/"evidence"/closeout.ARCHIVE/"sada-voice-screening-evidence.zip"
        if path.exists():
            raw = closeout.original(path)
            rows, summary = sc.metadata(raw)
            self.assertEqual(sc.distributions(rows),report["partitions"])
            self.assertEqual(summary,report["original"])
            for name in sc.FILES - {"receipt.json"}:
                with self.assertRaisesRegex(ValueError,"damaged"):
                    sc.metadata({**raw,name:raw[name]+b" "})

    def test_screen_is_diagnostic_only_and_needs_complete_media(self):
        data.dump(self.folder/"receipt.json",dict(files={"missing.wav":"bad"},key=sc.KEY,sha256=sc.RECEIPT))
        with (patch.object(runtime,"require_kaggle"), patch.object(runtime,"validate_source"),
              patch.object(runtime,"INPUT",self.folder), patch.object(runtime,"worker") as worker,
              patch.object(runtime,"release_id") as lock):
            with self.assertRaisesRegex(ValueError,"damaged"):
                runtime.audit_audio("source","expected",self.folder)
            with patch.object(sc,"audit_saved",return_value=self.folder) as audit:
                self.assertEqual(runtime.audit_audio("source","expected",self.folder),self.folder)
                audit.assert_called_once_with(self.folder,"expected")
            worker.assert_not_called()
            lock.assert_not_called()

    def test_complete_screen_rechecks_bytes_even_when_resuming_diagnostic(self):
        source = self.folder/"saved"
        source.mkdir()
        for name in sc.FILES - {"receipt.json"}:
            (source/name).write_bytes(b"fixture")
        recording = source/"test.wav"
        recording.write_bytes(b"fixture audio placeholder")
        files = stages.inventory(source)
        receipt = stages.fingerprint([sc.KEY,files])
        data.dump(source/"receipt.json",dict(key=sc.KEY,files=files,sha256=receipt))
        with (patch("sada_runtime.WORK",self.folder/"work"), patch.object(sc,"RECEIPT",receipt),
              patch.object(sc,"metadata",return_value=([],dict(admitted=0))),
              patch.object(sc,"verify_media",return_value=[]) as verify,
              patch.object(sc,"distributions",return_value={}), redirect_stdout(io.StringIO())):
            output = sc.audit_saved(source,"fixture")
            self.assertEqual(json.loads((output/"screen-audit.json").read_bytes())["training"],"NO-GO")
            self.assertFalse((output/"audio.jsonl").exists())
            self.assertEqual(output,sc.audit_saved(source,"fixture"))
            verify.assert_called_once()
            recording.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"damaged"):
                sc.audit_saved(source,"fixture")
