"""Small, synthetic test fixtures for the evaluation protocol. No model or network access."""

import copy
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import bundle
import phase2b_bundle

sys.path.insert(0, str(bundle.API))
import phase2b as ev
import phase2b_run as runner
import phase2b_worker as worker


def cohort(folder):
    rows = []
    texts = (("سؤال عن الرصيد", "موعد فتح الفرع"), ("وصلت رسالة", "طلب تحويل مبلغ"),
             ("كشف الحساب", "رسوم البطاقة"), ("مكالمة مشبوهة", "رفضت الطلب"))
    for i, transcript in enumerate(texts):
        split = "test" if i >= 2 else "validation"
        for voice in ("human", "engine1", "engine2"):
            for condition in ("clean", "phone", "noisy_phone"):
                for turn, ref in enumerate(transcript, 1):
                    uid = f"{i}-{voice}-{condition}-{turn}"
                    clip = folder / (uid + ".wav")
                    clip.write_bytes(uid.encode())
                    rows.append(dict(id=uid, path=clip.name, sha256=ev.digest(clip), split=split, turn=turn,
                                     speaker=f"{split}-{voice}-{turn}", family=str(i), conversation=str(i),
                                     rendition=voice, dialect="arz", condition=condition, recipe=condition,
                                     authenticity="bonafide" if voice == "human" else "spoof",
                                     generator=None if voice == "human" else voice, fraud="scam" if i % 2 else "not_scam",
                                     scenario="simulation" if i % 2 else "banking", reference=ref, keywords=[ref.split()[0]],
                                     public_cloud_ok=True, license="fixture", rights_ref="unit test", source="unit test"))
    return rows


def write_manifest(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


class EvaluationTests(unittest.TestCase):
    def test_manifest_integrity_and_split_controls(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = cohort(root)
            path = write_manifest(root / "manifest.jsonl", rows)
            self.assertEqual(ev.manifest(path), rows)
            for field, value in (("speaker", rows[-2]["speaker"]), ("family", rows[-1]["family"]),
                                 ("public_cloud_ok", False), ("sha256", "wrong"), ("keywords", ["missing"]),
                                 ("path", "../private.wav"), ("dialect", "unknown")):
                with self.subTest(field=field):
                    bad = copy.deepcopy(rows)
                    bad[0][field] = value
                    with self.assertRaises(ValueError):
                        ev.manifest(write_manifest(path, bad))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                ev.manifest(write_manifest(path, rows[1:]))
            bad = copy.deepcopy(rows)
            for r in bad:
                if r["conversation"] == "2":
                    ref = rows[r["turn"]-1]["reference"]
                    r.update(reference=ref, keywords=[ref.split()[0]])
            with self.assertRaisesRegex(ValueError, "Near-duplicate"):
                ev.manifest(write_manifest(path, bad))

    def test_arabic_asr_keyword_counts_and_undefined_denominators(self):
        r = dict(reference="رَصيد، كشف حساب كشف حساب", transcript="رصيد كشف حساب", keywords=["كشف حساب"])
        m = ev.asr_metrics([r])
        self.assertEqual((m["word_edits"], m["reference_words"], m["keyword_recall"]), (2, 5, .5))
        self.assertEqual(m["cer"], len("كشفحساب") / len("رصيدكشفحسابكشفحساب"))
        self.assertIsNone(ev.asr_metrics([dict(r, keywords=[])])["keyword_recall"])

    def test_polarity_tied_auc_interpolation_and_threshold_lock(self):
        pairs = [(1, True), (1, False)]
        self.assertEqual(ev.choose_threshold(pairs), 1)
        result = ev.binary_metrics(pairs, 1)
        self.assertEqual((result["roc_auc"], result["eer"], result["tp"], result["fp"]), (.5, .5, 1, 1))
        self.assertEqual(ev.binary_metrics([(0, False), (1, True)], .5)["eer"], 0)
        self.assertIsNone(ev.binary_metrics([], .5)["recall"])
        with self.assertRaises(ValueError):
            ev.binary_metrics([(float("nan"), False)], .5)
        with self.assertRaisesRegex(ValueError, "both"):
            ev.choose_threshold([(1, True)])
        with self.assertRaisesRegex(ValueError, "validation"):
            ev.calibrate("validation", [dict(split="test")], [])
        self.assertEqual(ev.pairs_for([dict(bonafide_score=-3, authenticity="spoof")], "authenticity"), [(3, True)])

    def test_fraud_worker_orders_turns_preserves_abstentions_and_rejects_unknown_artifact(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [dict(r, transcript="") for r in cohort(root)[:2]]
            model = root / "fixture"
            model.write_bytes(b"test-only")
            api = Mock()
            api.predict_text.side_effect = [dict(scam_probability=.2), ValueError("no terms recognized")]
            with patch.dict(sys.modules, {"sada.modules.fraud_nlp.model": api}), \
                    patch("sada.modules.audio_common.measure_process", return_value=nullcontext({})):
                with self.assertRaisesRegex(ValueError, "digest"):
                    worker.conversation_scores(model, "different", rows)
                api.load_model.assert_not_called()
                result = worker.conversation_scores(model, ev.digest(model), list(reversed(rows)))
            self.assertEqual(api.predict_text.call_args_list[0].args[1], "\n".join(r["reference"] for r in rows))
            self.assertEqual([(r["text_source"], r["scam_probability"]) for r in result["rows"]],
                             [("reference", .2), ("asr", None)])

    def test_notebook_pins_reproducible_source_and_worker_bootstrap(self):
        notebook = json.loads((bundle.HERE / "Phase_2B_Egyptian_Audio_Evaluation.ipynb").read_bytes())
        original = json.loads((bundle.HERE / "SADA_Shield_All_in_One_Kaggle.ipynb").read_bytes())
        scope = {}
        for c in notebook["cells"]:
            if c["cell_type"] == "code":
                exec("".join(c["source"]), scope)
        seed = "".join(original["cells"][7]["source"]).split("def producer(")[0].strip()
        self.assertTrue(any("".join(c["source"]) == seed for c in notebook["cells"]))
        with TemporaryDirectory() as tmp:
            z = Path(tmp) / "sada-phase2b-source.zip"
            self.assertEqual(phase2b_bundle.build(z), scope["EXPECTED_SOURCE"])
            self.assertEqual(scope["verified_bundle"](z.parent), z.resolve())
            subprocess.run([sys.executable, "-S", "-c", "import sys;sys.path.insert(0,sys.argv[1]);"
                            "import phase2b,phase2b_worker,phase2b_run;import sada.modules.fraud_nlp.preprocessing",
                            str(z)], cwd=tmp, check=True)
            with ZipFile(z, "a") as archive:
                archive.writestr("extra.py", "")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                scope["verified_bundle"](z.parent)

    def test_validation_then_held_out_test_and_resume_offline(self):
        from collections import defaultdict
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = cohort(root)
            manifest = write_manifest(root / "manifest.jsonl", rows)
            artifact = root / "trusted-fixture"
            artifact.write_bytes(b"unit-test-only")
            args = (root / "code.zip", "test-code", lambda task: None, manifest, artifact, ev.digest(artifact))
            calls = []

            def fake_worker(command, env, check):
                task, split, _, out = command[-4:]
                calls.append((split, task))
                selected = [r for r in rows if r["split"] == split]
                if task == "fraud":
                    groups = defaultdict(list)
                    for r in selected:
                        groups[r["conversation"], r["rendition"], r["condition"]].append(r)
                    result = [dict(g[0], text_source=source, inference_s=.01,
                                   scam_probability=None if source == "reference" else float(g[0]["fraud"] == "scam"))
                              for g in groups.values() for source in ("reference", "asr")]
                else:
                    result = [dict(r, transcript=r["reference"], audio_s=1, inference_s=.1,
                                   bonafide_score=float(r["authenticity"] == "bonafide")) for r in selected]
                ev.save_stage(Path(out) / f"{split}-{task}.json", env["SADA_STAGE_KEY"], dict(rows=result, memory={}))

            with patch.object(runner.rt, "INPUT", root), patch.object(runner.rt, "WORK", root / "out"), \
                    patch.object(runner.rt, "require_kaggle"), patch.object(runner.rt, "session_resources"), \
                    patch.object(runner, "bounded"), patch.object(runner, "overlap_audit", return_value={"test": True}), \
                    patch.object(runner.rt, "environment", return_value=("worker", {})), \
                    patch.object(runner, "nlp_worker", return_value=("worker", {})), \
                    patch.object(runner.subprocess, "run", side_effect=fake_worker):
                runner.run("check_inputs", *args)
                with self.assertRaisesRegex(ValueError, "validation"):
                    runner.run("test", *args)
                self.assertEqual(calls, [])
                runner.run("validation", *args)
                output = next((root / "out/sada-results/phase-2b").iterdir())
                locked = (output / "thresholds.json").read_bytes()
                self.assertEqual([s for s, _ in calls], ["validation"]*3)
                # New Kaggle session restores completed validation stages from read-only Input.
                with patch.object(runner.rt, "WORK", root / "second"):
                    runner.run("test", *args, previous=output)
                    runner.run("test", *args, previous=output)
                self.assertEqual([s for s, _ in calls], ["validation"]*3 + ["test"]*3)
                target = next((root / "second/sada-results/phase-2b").iterdir())
                self.assertEqual((target / "thresholds.json").read_bytes(), locked)
                summary = json.loads((target / "test-evaluation.json").read_bytes())["data"]["metrics"]
                row = next(r for r in summary if r["text_source"] == "reference" and r["group"] == "all")
                self.assertEqual((row["coverage"], row["f1"]), (0, None))
                corrupted = json.loads((target / "test-whisper.json").read_bytes())
                corrupted["data"]["rows"].pop()
                (target / "test-whisper.json").write_text(json.dumps(corrupted))
                with patch.object(runner.rt, "WORK", root / "second"), self.assertRaisesRegex(ValueError, "damaged"):
                    runner.run("test", *args)
