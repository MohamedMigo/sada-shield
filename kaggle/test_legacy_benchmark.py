"""Offline legacy-stage fixtures. These outputs never contribute benchmark measurements."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import training_bundle
from training import data, legacy, legacy_data, legacy_worker
from training.stages import fingerprint


class LegacyBenchmarkTests(unittest.TestCase):
    def test_frozen_membership_and_tampered_inputs(self):
        ids=legacy_data.split_ids()
        self.assertEqual([len(ids[k]) for k in ("train","validation","test")],[267,90,91])
        self.assertEqual(len(set().union(*ids.values())),448)
        self.assertEqual(set(ids["train"]),data.ASLC_TRAIN)
        self.assertEqual(fingerprint(ids),legacy_data.SPLIT_HASH)
        with self.assertRaisesRegex(ValueError,"original labels"):
            legacy_data.verify_rows([dict(id=ids["test"][0],text="fixture",label="scam",split="train")],"train")
        with TemporaryDirectory() as t:
            file=Path(t)/"wrong.joblib"
            file.write_bytes(b"invalid fixture")
            with self.assertRaisesRegex(ValueError,"before deserialization"):
                legacy_data.original_pipeline(file)
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                legacy_data.workbook_parts(file)

    def test_warm_latency_metrics_and_abstentions(self):
        rows=[dict(id=str(i),label=label) for i,label in enumerate(("scam","scam","not_scam","not_scam"))]
        decisions=[("scam",.9),("not_scam",.3),("not_scam",.2),(None,None)]
        outputs=[dict(id=r["id"],label=p,score=s,ms=i+1) for i,(r,(p,s)) in enumerate(zip(rows,decisions))]
        result=legacy_data.summarize(rows,outputs)
        self.assertEqual((result["confusion_matrix"],result["coverage"],result["accuracy"]),([[1,0],[1,1]],.75,2/3))
        self.assertAlmostEqual(result["macro_f1"],2/3)
        self.assertEqual((result["precision"],result["recall"],result["pr_auc"]),(1,.5,1))
        self.assertEqual(result["latency_ms"]["p95"],4)
        with self.assertRaisesRegex(ValueError,"paired"):
            legacy_data.summarize(rows,outputs[::-1])
        calls=[]
        def predict(row):
            calls.append(row["id"])
            return "scam",.5
        measured=legacy_data.measure(rows,predict,{"id":"warmup"})
        self.assertEqual(calls,["warmup","0","1","2","3"])
        self.assertEqual(len(measured),4)
        with self.assertRaisesRegex(ValueError,"training labels"):
            legacy_worker.training_label(dict(split="test",label="scam"))

    def test_resumed_stage_chain_threshold_gate_and_export(self):
        with TemporaryDirectory() as tmp:
            parent=Path(tmp)
            first,second=parent/"first",parent/"second"
            calls=[]
            def fake_prepare(workbook,out):
                data.dump(out/"audit.json",{"fixture":True})
                data.dump(out/"split-ids.json",legacy_data.split_ids())
                (out/"train.jsonl").write_text("")
            def execute(args,out):
                calls.append((args["action"],args.get("epoch")))
                if args["action"]=="epoch":
                    self.assertFalse((Path(args["prepared"])/"test.jsonl").exists())
                    self.assertNotIn("test",args)
                    self.assertNotIn("baseline",args)
                    if args["previous"]:
                        self.assertTrue((Path(args["previous"])/"resume.pt").is_file())
                    folder=out/"model"
                    folder.mkdir()
                    (folder/"fixture.txt").write_text("test-only")
                    data.dump(out/"epoch.json",dict(epoch=args["epoch"],recipe=legacy_worker.RECIPE))
                    if args["epoch"]<3:
                        (out/"resume.pt").write_text("test-only")
                    else:
                        data.dump(out/"threshold.json",dict(positive="scam",split="validation",threshold=.5,
                                  ids=legacy_data.split_ids()["validation"]))
                        data.dump(out/"validation-predictions.json",[])
                else:
                    self.assertEqual(data.lines(Path(args["test"])),[{"id":"fixture-test"}])
                    results=dict.fromkeys(("accuracy","precision","recall","macro_f1","pr_auc","coverage"),None)
                    data.dump(out/"evaluation.json",dict(candidate=results,baseline=results))
                    data.dump(out/"predictions.json",[])
            def run(mode,roots,until=3,opened=False):
                return legacy.run(mode,roots,None,None,"test-code",until,opened,execute)
            with patch.object(legacy,"prepare",side_effect=fake_prepare),patch.object(legacy,"workbook_parts",
                      return_value=({"test":[{"id":"fixture-test"}]},{})) as read_workbook:
                with self.assertRaisesRegex(ValueError,"held-out"):
                    run("legacy_train",[first],opened=True)
                run("legacy_prepare",[first])
                run("legacy_train",[first],1)
                with self.assertRaisesRegex(ValueError,"explicitly open"):
                    run("legacy_evaluate",[first])
                with self.assertRaisesRegex(ValueError,"legacy_epoch_2"):
                    run("legacy_evaluate",[first],opened=True)
                run("legacy_train",[second,first])
                read_workbook.assert_not_called()
                with self.assertRaisesRegex(ValueError,"legacy_evaluate"):
                    run("legacy_export",[second,first])
                run("legacy_evaluate",[second,first],opened=True)
                run("legacy_evaluate",[second,first],opened=True)
                read_workbook.assert_called_once()
                output=run("legacy_export",[second,first])
                self.assertEqual(calls,[("epoch",1),("epoch",2),("epoch",3),("evaluate",None)])
                self.assertTrue((output/"model/fixture.txt").is_file())
                self.assertTrue((output/"MODEL_CARD.md").is_file())
                self.assertFalse((output/"resume.pt").exists())
                self.assertEqual(len(json.loads((output/"training-history.json").read_bytes())),3)
                artifact=next(first.glob("legacy_epoch_1/*/resume.pt"))
                artifact.write_text("changed")
                with self.assertRaisesRegex(ValueError,"damaged"):
                    run("legacy_train",[second,first])

    def test_foreign_or_test_threshold_is_refused(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            data.dump(folder/"epoch.json",dict(epoch=3,recipe=legacy_worker.RECIPE))
            for ids in (legacy_data.split_ids()["test"],[],legacy_data.split_ids()["validation"][::-1]):
                data.dump(folder/"threshold.json",dict(split="validation",positive="scam",ids=ids,threshold=.5))
                with self.assertRaisesRegex(ValueError,"validation-only"):
                    legacy_worker.locked_threshold(folder)
