"""No private assets or inference. Construct PCM fixtures only inside temporary folders."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave
import numpy as np

import training_bundle
import verify_voice_acquisition
import voice_review
from training import arvoice, data, stages, voice_qc


class VoiceQualityTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.signal=np.rint(7000*np.sin(np.arange(16000)*.13)).astype("<i2")

    def fixture(self,name,signal,rate=16000):
        path=self.root/(name+".wav")
        with wave.open(str(path),"wb") as s:
            s.setparams((1,2,rate,0,"NONE",""))
            s.writeframes(signal.tobytes())
        return dict(id=name,split="validation",label="bonafide",speaker="voice",text="اختبار",path=path.name,
                    sha256=data.digest(path),source="fixture",generator=None,generator_revision="",parent_id="p")

    def test_signal_flags_silence_duration_clipping_rate_and_integrity(self):
        quiet=self.signal.copy()
        quiet[:12000]=0
        clipped=self.signal.copy()
        clipped[:200]=32767
        rows=[self.fixture("normal",self.signal),self.fixture("short",self.signal[:7200]),
              self.fixture("quiet",quiet),self.fixture("clipped",clipped),self.fixture("narrow",self.signal,8000)]
        results=voice_qc.inspect_rows(self.root,rows)
        self.assertEqual([r["flags"] for r in results],[[],["duration"],["silence"],["clipping"],["low_rate"]])
        for row in (dict(rows[0],sha256="0"*64),dict(rows[0],path="../anything.wav"),
                    self.fixture("silent",self.signal*0),self.fixture("wrong",self.signal,4000)):
            with self.assertRaises(ValueError):
                voice_qc.inspect_rows(self.root,[row])

    def test_duplicate_first_window_and_errors_are_prioritized_never_approved(self):
        x=np.tile(self.signal,5)
        y=x.copy()
        y[-1]=111
        rows=[self.fixture("x",x),self.fixture("y",y),self.fixture("silent",self.signal*0)]
        data.write_lines(self.root/"review.jsonl",rows)
        result=voice_qc.triage(self.root,rows)
        self.assertEqual(result["flags"],{"duplicate":2,"invalid_audio":1})
        self.assertEqual(result["admitted"],0)
        self.assertEqual(voice_review.approved(self.root),[])
        self.assertFalse((self.root/"audio.jsonl").exists())

    def test_bindings_reject_label_and_speaker_changes(self):
        row=dict(self.fixture("ll-one",self.signal),decision="",annotator="",qa_reviewer="")
        p=self.root/"review.jsonl"
        data.write_lines(p,[row])
        with patch.object(voice_qc,"CONTROLS",data.digest(p)):
            voice_qc.preserve_labels(self.root,[dict(row,decision="reject")])
            for update in (dict(speaker="other"),dict(label="spoof"),dict(split="train")):
                with self.assertRaisesRegex(ValueError,"provenance"):
                    voice_qc.preserve_labels(self.root,[dict(row,**update)])

    def test_review_requires_distinct_humans_and_complete_pairs(self):
        rows=[self.fixture("real",self.signal),
              dict(self.fixture("stock",-self.signal),label="spoof",generator="engine",generator_revision="v")]
        data.write_lines(self.root/"review.jsonl",rows)
        voice_qc.triage(self.root,rows)
        path=self.root/"review.csv"
        with path.open(encoding="utf-8-sig",newline="") as stream:
            entries=list(csv.DictReader(stream))
        def write():
            with path.open("w",encoding="utf8",newline="") as stream:
                w=csv.DictWriter(stream,fieldnames=list(entries[0]))
                w.writeheader()
                w.writerows(entries)
        entries[0].update(decision="approve",annotator="fixture-a",qa_reviewer="FIXTURE-A")
        write()
        with self.assertRaisesRegex(ValueError,"Unresolved"):
            voice_review.approved(self.root)
        entries[0]["qa_reviewer"]="fixture-b"
        write()
        self.assertFalse(voice_review.approved(self.root))
        entries[1].update(decision="approve",annotator="fixture-a",qa_reviewer="fixture-b")
        write()
        self.assertEqual(len(voice_review.approved(self.root)),2)

    def test_hosted_evidence_summary_and_corrupt_archives(self):
        report=json.loads((training_bundle.HERE.parent/"docs/evidence/arvoice-hosted.json").read_bytes())
        self.assertEqual(report["source_sha256"],arvoice.HOSTED_SOURCE)
        self.assertEqual(report["selection"]["review_sha256"],voice_qc.ORIGINAL)
        self.assertEqual(report["receipt"],arvoice.HOSTED_RECEIPT)
        self.assertEqual(report["stage_key"],stages.fingerprint([arvoice.HOSTED_SOURCE,arvoice.SHARDS,arvoice.PER_ENGINE]))
        bad=self.root/"bad.zip"
        bad.write_bytes(bytes(27494))
        with self.assertRaises(ValueError):
            verify_voice_acquisition.verify(bad,bad)
        with self.assertRaises(ValueError):
            arvoice.check_hosted(dict(files={},key=report["stage_key"],sha256=arvoice.HOSTED_RECEIPT),{},[])

    def test_saved_audio_bytes_are_rechecked(self):
        row=self.fixture("recording",self.signal)
        data.write_lines(self.root/"review.jsonl",[row])
        data.dump(self.root/"selection.json",{})
        files=stages.inventory(self.root)
        key=stages.fingerprint([arvoice.HOSTED_SOURCE,arvoice.SHARDS,arvoice.PER_ENGINE])
        data.dump(self.root/"receipt.json",dict(files=files,key=key,sha256=stages.fingerprint([key,files])))
        with patch.object(arvoice,"check_hosted"):
            self.assertEqual(arvoice.hosted_rows(self.root),[row])
            (self.root/row["path"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"damaged"):
                arvoice.hosted_rows(self.root)
