"""Offline tests. Dummy receipts and bytes exist only in the temporary test folder."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from kaggle import phase8_asr as bench


class Phase8Test(unittest.TestCase):
    def test_preview_and_weight_pins(self):
        output=subprocess.check_output([sys.executable,bench.__file__],text=True)
        self.assertIn("Preview only",output)
        for model in bench.MODELS.values():
            self.assertEqual(len(model["revision"]),40)
            self.assertEqual(sum(f[1] for f in model["files"]),model["bytes"])
            for _,size,pin in model["files"]:
                if size>50000000:
                    self.assertEqual(len(pin),64)

    def test_normalization_and_phrase_boundaries(self):
        result=bench.metrics("رَمْز التحقق؟","ورمز التحقق",["رمز التحقق"])
        self.assertEqual(result["phrase_hits"],0)
        self.assertEqual(result["char_errors"],1)
        self.assertEqual(result["words"],2)
        with self.assertRaises(ValueError):
            bench.metrics("نص","نص",["غائب"])

    def test_audit_integrity(self):
        root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        path=root/"manifest.json"
        (root/"test.wav").write_bytes(b"test")
        (root/"receipts").mkdir()
        row=dict(origin="read",channel="native",split="test",speakers=["fixture-s"],
                 family="fixture",recording="fixture-r",reviewers=["fixture-a","fixture-b"],
                 wav="test.wav",sha256=bench.digest(root/"test.wav"),reference="تجربة",critical=[])
        for kind in ("review","overlap","rights"):
            packet=json.dumps(dict(kind=kind,recording_sha256=row["sha256"],approved=True,
                private_kaggle_evaluation=True,allow_noise_and_phone=True,
                text_sha256=sha256(row["reference"].encode()).hexdigest(),reviewers=row["reviewers"],
                revisions=[m["revision"] for m in bench.MODELS.values()],excluded_training_overlap=True)).encode()
            row[kind]=sha256(packet).hexdigest()
            (root/"receipts"/(row[kind]+".json")).write_bytes(packet)

        def check(*rows):
            path.write_text(json.dumps(rows),encoding="utf8")
            return bench.reviewed(path,bench.digest(path))

        self.assertEqual(check(row),[row])
        with self.assertRaises(ValueError):
            bench.reviewed(path,"0"*64)
        with self.assertRaises(ValueError):
            check(row,row)
        for changed in [dict(split="validation"),dict(reference="مختلف"),dict(reviewers=["X","x"]),
                        dict(wav="../test.wav"),dict(rights="a"*64),dict(critical=["غائب"])]:
            with self.assertRaises(ValueError):
                check(dict(row,**changed))
        denied=json.dumps(dict(kind="rights",recording_sha256=row["sha256"],approved=True)).encode()
        key=sha256(denied).hexdigest()
        (root/"receipts"/(key+".json")).write_bytes(denied)
        with self.assertRaisesRegex(ValueError,"cloud processing"):
            check(dict(row,rights=key))
        (root/"test.wav").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            check(row)
