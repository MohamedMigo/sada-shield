"""Synthetic fixtures only. No remote calls, audio corpus, credentials or GPU required."""
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import training_bundle
import verify_legacy_evidence as evidence
from training import arvoice, data, runtime, stages, voice_reference as references


class VoiceV2Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.tables = {}
        for name, (_, _, speaker, engine) in arvoice.SHARDS.items():
            prefix = (speaker + "+") if engine else ""
            self.tables[name] = [
                dict(speaker_id=speaker, original_wav={"path": prefix + f"ARA_NORM__{i}.wav"},
                     transcription="جملة قصيرة لاختبار تطابق النصوص " + word)
                for i, word in enumerate(("قطار", "زهرة", "مفتاح", "باب"))]

    def test_matched_training_only_no_assumed_grants_or_reviews(self):
        rows, audit = arvoice.select(self.tables, 2)
        self.assertEqual(audit["selected_pairs"], 4)
        self.assertEqual(audit["admitted"], 0)
        self.assertEqual([r["generator"] for r in rows[1::2]], ["google-standard", "google-wavenet"]*2)
        for human, stock in zip(rows[::2], rows[1::2]):
            self.assertEqual(human["text"], stock["text"])
            self.assertEqual(human["parent_id"], stock["parent_id"])
            self.assertEqual([human["label"], stock["label"]], ["bonafide", "spoof"])
        for row in rows:
            self.assertEqual(row["split"], "train")
            self.assertFalse(any(row[f] for f in ("annotator", "qa_reviewer", "decision", "generator_revision")))
        self.assertEqual(arvoice.select(self.tables, 2), (rows, audit))

    def test_unmatched_and_repeated_metadata_are_rejected(self):
        first = next(iter(self.tables.values()))
        first[0]["transcription"] = "مختلف"
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            arvoice.select(self.tables, 2)
        first.append(first[0])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            arvoice.select(self.tables, 2)

    def test_fresh_download_publishes_verified_bytes_and_reuses_cache(self):
        body = b"bounded parquet fixture"
        key = sha256(body).hexdigest()
        with (patch.object(arvoice, "require_kaggle"), patch.object(arvoice, "SCRATCH", self.root),
              patch.dict(arvoice.SHARDS, {"sample": (key, len(body), "fixture", None)}),
              patch.object(arvoice, "urlopen", return_value=BytesIO(body)) as request):
            target = arvoice.download("sample")
            self.assertEqual(target, self.root/"arvoice"/arvoice.REV/key)
            self.assertEqual(target.read_bytes(), body)
            self.assertEqual(arvoice.download("sample"), target)
            request.assert_called_once_with(arvoice.URL+"sample", timeout=120)

    def test_failed_download_never_publishes_a_partial_or_wrong_shard(self):
        with (patch.object(arvoice, "require_kaggle"), patch.object(arvoice, "SCRATCH", self.root),
              patch.dict(arvoice.SHARDS, {"sample": (sha256(b"ABC").hexdigest(), 3, "fixture", None)})):
            for body in [b"A", b"XYZ", b"ABCD"]:
                with patch.object(arvoice, "urlopen", return_value=BytesIO(body)), self.assertRaises(ValueError):
                    arvoice.download("sample")
                self.assertFalse(list((self.root/"arvoice"/arvoice.REV).iterdir()))

    def test_acquisition_opt_in_and_bad_cache(self):
        with (patch.object(arvoice, "require_kaggle"), patch("training.source_bundle.validate_source"),
              patch.object(arvoice, "SCRATCH", self.root), patch.object(arvoice, "urlopen") as network):
            with self.assertRaisesRegex(ValueError, "ACQUIRE_ARVOICE"):
                arvoice.acquire("source", "hash", [], False)
            name = next(iter(arvoice.SHARDS))
            cache = self.root/"arvoice"/arvoice.REV/arvoice.SHARDS[name][0]
            cache.parent.mkdir(parents=True)
            cache.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "integrity"):
                arvoice.download(name)
            network.assert_not_called()

    def test_audit_never_admits_an_empty_packet_or_provisions_a_worker(self):
        for name in stages.FILES["deepfake"]:
            (self.root/name).write_bytes(b"{}" if name=="grants.json" else b"")
        with (patch.object(runtime,"require_kaggle"), patch.object(runtime,"validate_source"),
              patch.object(runtime,"INPUT",self.root.resolve()), patch.object(stages,"historical_audio",return_value=set()),
              patch("training.quality.RESERVED",data.digest(self.root/"reserved.jsonl")),
              patch.object(runtime,"worker") as worker):
            with self.assertRaisesRegex(ValueError,"Both authenticities"):
                runtime.audit_audio("source","expected",self.root)
            worker.assert_not_called()

    def test_audited_selection_matches_report_and_candidate_review_defaults(self):
        report = json.loads((training_bundle.HERE.parent/"docs/evidence/arvoice-selection.json").read_bytes())
        self.assertEqual(report["selection_sha256"],arvoice.SELECTION)
        self.assertEqual(report["selected_pairs"],2*arvoice.PER_ENGINE)
        self.assertEqual(report["admitted"],0)
        self.assertEqual(sum(v[1] for v in arvoice.SHARDS.values()),1_031_488_194)

    def test_voice_stage_dependencies_frozen_test_and_cache(self):
        for name in stages.FILES["deepfake"]:
            (self.root/name).write_bytes(b"fixture")
        lock = stages.release_id("deepfake", self.root)
        calls = []

        def fixture(mode, task, folder, out, source_hash, release, prepared=None, trained=None, baseline=None, features=None):
            calls.append(mode)
            if mode == "train_deepfake":
                self.assertEqual((features/"operation").read_text(), "extract_audio")
            if mode in stages.COMPARISONS:
                self.assertEqual((baseline/"operation").read_text(), "evaluate")
            (out/"operation").write_text(mode)

        def run(mode, allow=False):
            return stages.run(mode, "deepfake", self.root, lock, "source", [self.root/"stages"],
                              open_test=allow, executor=fixture)

        run("prepare_audio")
        with self.assertRaisesRegex(ValueError, "extract_audio"):
            run("train_deepfake")
        features = run("extract_audio")
        run("extract_audio")
        run("train_deepfake")
        with self.assertRaisesRegex(ValueError, "threshold"):
            run("evaluate")
        with self.assertRaisesRegex(ValueError, "independent evaluation"):
            run("compare_aasist", True)
        run("evaluate", True)
        for stage in stages.COMPARISONS:
            with self.assertRaisesRegex(ValueError, "Explicitly"):
                run(stage)
            run(stage, True)
        self.assertEqual(calls, ["prepare_audio", "extract_audio", "train_deepfake", "evaluate", *stages.COMPARISONS])
        (features/"operation").write_text("changed")
        with self.assertRaisesRegex(ValueError, "damaged"):
            run("train_deepfake")
        (self.root/"audio.jsonl").write_text("edited")
        with self.assertRaisesRegex(ValueError, "release"):
            run("evaluate", True)

    def test_comparisons_match_ids_and_preserve_upstream_direction(self):
        rows, predictions = [], []
        for i, label in enumerate(("bonafide", "spoof")):
            file = self.root/f"{i}.wav"
            file.write_bytes(bytes([i]))
            rows.append(dict(id=i, path=file.name, sha256=data.digest(file), label=label, split="test"))
            predictions.append(dict(id=i, score=float(i), truth=label))
        data.write_lines(self.root/"test.jsonl", rows)
        data.dump(self.root/"provenance.json", dict(checks=dict(test_manifest=stages.fingerprint(rows))))
        data.dump(self.root/"evaluation.json", dict(task="deepfake", candidate={}))
        data.dump(self.root/"predictions.json", predictions)
        outputs = [dict(id=0, logits=[-1, 4], inference_s=0), dict(id=1, logits=[3, 1], inference_s=0)]
        with (patch.object(references.rt,"require_kaggle"), patch.object(references,"aasist",
              return_value=("fixture", outputs)) as detector):
            out = self.root/"compare"
            out.mkdir()
            references.compare("compare_aasist",self.root,self.root,self.root,out)
            stats = json.loads((out/"comparison.json").read_bytes())
            self.assertEqual(stats["reference"]["confusion_matrix"], [[1,0],[0,1]])
            outputs.reverse()
            with self.assertRaisesRegex(ValueError, "Misaligned"):
                references.compare("compare_aasist",self.root,self.root,self.root,out)
            data.dump(self.root/"predictions.json",predictions[::-1])
            with self.assertRaisesRegex(ValueError, "same frozen"):
                references.compare("compare_aasist",self.root,self.root,self.root,out)
            self.assertEqual(detector.call_count, 2)

    def test_existing_detector_bootstrap_and_notebook_opt_in(self):
        import inspect
        nb = json.loads((training_bundle.HERE/"SADA_Shield_All_in_One_Kaggle.ipynb").read_bytes())
        cell = next("".join(c["source"]) for c in nb["cells"] if "def seed_detector_pip(" in "".join(c["source"]))
        self.assertEqual(inspect.getsource(references.seed_detector_pip).strip(), cell.split("def ready_worker")[0].strip())
        nb = json.loads((training_bundle.HERE/"SADA_Shield_Model_Training.ipynb").read_bytes())
        scope = {}
        exec("".join(nb["cells"][1]["source"]),scope)
        self.assertFalse(scope["ACQUIRE_ARVOICE"])
        self.assertTrue(set(stages.STAGES) | {"acquire_audio"} <= set(scope["MODES"]))

    def test_legacy_receipt_summary_and_changed_archive(self):
        report = json.loads((training_bundle.HERE.parent/"docs/evidence/camelbert-aslc448.json").read_bytes())
        self.assertEqual(report["evidence_sha256"], evidence.ARCHIVE)
        self.assertEqual(report["configuration"]["source_zip_sha256"], evidence.SOURCE)
        self.assertFalse(report["weights_verified_locally"])
        fake = self.root/"bad.zip"
        fake.write_bytes(bytes(334556))
        with self.assertRaisesRegex(ValueError, "Unexpected evidence"):
            evidence.evidence(fake)
