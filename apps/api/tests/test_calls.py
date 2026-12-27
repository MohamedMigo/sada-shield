from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from scripts import evaluate_calls as ev
from scripts import provision_live


class DiagnosticTests(TestCase):
    def test_metrics_exclude_unresolved_and_report_abstentions(self):
        rows=[dict(expected=e,decision=d,score=s) for e,d,s in [
            (1,1,.7),(0,1,.6),(0,0,.1),(None,0,.3),(1,None,None)]]
        r=ev.metrics(rows)
        self.assertEqual(r["coverage"],.75)
        self.assertEqual(r["confusion"],[[1,1],[0,1]])
        self.assertEqual(r["precision"],.5)
        self.assertEqual(r["fpr"],.5)
        self.assertEqual(r["unresolved"],1)
        self.assertEqual(r["pr_auc_ap"],1)
        self.assertIsNone(ev.metrics(rows[-2:])["recall"])

    def test_manifest_locks_and_overlaps(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"receipts").mkdir()
            rights,review=[ev.digest(b) for b in [b"fixture rights",b"fixture review"]]
            a=ev.Case(id="id",source="fixture",origin="defensive simulation",category="everyday",
                recording="r",speakers=["A"],family="bus",rights_receipt=rights,review_receipt=review,
                split="test",reference="تجربة العينة الأولى",channel="telephone")
            with self.assertRaises(ValueError):
                ev.validate([a],root,[])
            (root/"receipts"/rights).write_bytes(b"fixture rights")
            (root/"receipts"/review).write_bytes(b"fixture review")
            b=a.model_copy(update=dict(id="2",recording="r2",split="validation",speakers=["B"],family="book",reference="متى يبدأ مهرجان الكتاب"))
            ev.validate([a,b],root,[])
            for edit in (dict(speakers=["a"]),dict(family="bus"),dict(recording="r"),dict(reference=a.reference)):
                with self.assertRaises(ValueError):
                    ev.validate([a,b.model_copy(update=edit)],root,[])
            with self.assertRaises(ValueError):
                ev.validate([a],root,[a.reference])

    def test_preview_never_downloads(self):
        with patch.object(provision_live,"whisper") as w, patch.object(provision_live.subprocess,"run") as call:
            provision_live.provision("small")
            provision_live.provision("camel")
            w.assert_not_called()
            call.assert_not_called()

    @patch.object(provision_live, "NOTEBOOK", "fixture-owner/fixture-release")
    def test_cli_pins_version_and_rejects_missing_export(self):
        with TemporaryDirectory() as tmp, patch.object(provision_live,"API_ROOT",Path(tmp)), \
                patch.object(provision_live.shutil,"which",return_value="kaggle"), \
                patch.object(provision_live.subprocess,"run") as run:
            with self.assertRaises(OSError):
                provision_live.provision("camel",True,version=8)
            self.assertIn(provision_live.NOTEBOOK+"/8",run.call_args.args[0])
            self.assertFalse((Path(tmp)/"data/live/camel").exists())

    def test_no_automatic_admission_or_tampered_eval(self):
        with self.assertRaises(ValueError):
            ev.publisher_inputs(b'{"doi":"10.5281/zenodo.20429763","license":"cc-by-4.0","rows":[]}',[])

    def test_wrong_legacy_zip_rejected(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            f=root/"wrong.zip"
            f.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                provision_live.restore_support(root,f)

    def test_telephone_channel_preserves_length(self):
        import numpy as np
        from scripts.benchmark_live import telephone_channel
        signal=np.linspace(-.4,.5,16001)
        y=telephone_channel(signal)
        self.assertEqual(len(y),len(signal))
        self.assertLessEqual(np.max(np.abs(y)),1.)
        np.testing.assert_equal(y,telephone_channel(signal))
