"""Offline research pipeline tests. All annotations, rights and predictions here are fixtures."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import wave
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import training_bundle as bundle
from training import data, models, quality, stages
from training.drafts import drafts


class TrainingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def reviewed_fixture(self):
        samples = [dict(id=str(i), text=t, category=c, family="family"+str(i), origin="human_authored_simulation",
                        split=s, source="fixture" if s=="train" else "independent", dialect="arz",author_group=f"author-{i}")
                   for i,(s,c,t) in enumerate((
                       ("train","banking_legitimate","مدخل الفرع واسع"),("train","ordinary","أوراق الشجر خضراء"),
                       ("train","fraud","ادعاء خيالي"),("validation","ordinary","تأجل حفل المدرسة"),
                       ("validation","fraud","خصم مختلق"),("test","ordinary","فطيرة ساخنة"),
                       ("test","fraud","اقتطاع مزعوم")))]
        data.write_lines(self.root/"candidates.jsonl", samples[:3])
        data.write_lines(self.root/"independent.jsonl", samples[3:])
        data.write_lines(self.root/"reserved.jsonl", [])
        data.write_lines(self.root/"additional_frozen.jsonl", [])
        data.dump(self.root/"provenance.json",{})
        for name in stages.GATE_FILES:
            (self.root/name).write_text("",encoding="utf-8")
        (self.root/"aslc_families.csv").write_text("id,publisher_category,family,reviewer\n")
        data.dump(self.root/"grants.json",{"fixture": self.fake_grant(),"independent":self.fake_grant()})
        reviews = [dict(id=r["id"],text_sha256=data.text_hash(r),decision="approve",
                        label="scam" if r["category"]=="fraud" else "not_scam",semantic_group="concept"+r["id"],
                        annotator="fixture-a",qa_reviewer="fixture-b") for r in samples]
        self.reviews(reviews)
        return samples,reviews

    def reviews(self,rows):
        with (self.root/"reviews.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    @staticmethod
    def fake_grant():
        return dict(license="test only",rights_ref="fixture",attribution="fixture",revision="test",
                    provenance="generated test",training_ok=True,evaluation_ok=True,kaggle_ok=True)

    def test_draft_inventory_and_substantive_groups(self):
        rows = list(drafts())
        self.assertEqual(len({data.normalize_arabic(r["text"]) for r in rows}),5000)
        self.assertEqual(len({r["core_id"] for r in rows}),60)
        self.assertEqual(sum(r["review_first"] for r in rows),60)
        self.assertEqual(sum(r["category"]=="banking_legitimate" for r in rows),1250)
        self.assertTrue(all(r["origin"]=="synthetic_template" and r["split"]=="train" for r in rows))
        self.assertEqual(rows,list(drafts()))

    def test_review_database_to_frozen_kaggle_release(self):
        import review_store
        import review_tools
        from training import release

        rows, decisions = self.reviewed_fixture()
        (self.root/"reviews.csv").write_text("id,decision\n",encoding="utf-8")
        review_store.initialize(self.root)
        for row, decision in zip(rows,decisions):
            for role,person in (("annotator","fixture-a"),("reviewer","fixture-b")):
                with review_store.database(self.root) as db:
                    review_store.record(db,row["id"],1,role,person,"approve",label=decision["label"],
                                        group=decision["semantic_group"])
        empty_hash = data.digest(self.root/"history.jsonl")
        with (patch.object(release,"generated",return_value=[]),patch.object(release,"HISTORY_ROWS",0),
              patch.object(release,"HISTORY_SHA256",empty_hash),patch.object(release,"MASSIVE_REFERENCE",empty_hash)):
            out = self.root/"private-release"
            review_tools.export(self.root,out,True)
            manifest = json.loads((out/"test-freeze.json").read_bytes())
            self.assertEqual([e["id"] for e in manifest["entries"]],["5","6"])
            lock = data.digest(out/"test-freeze.json")
            self.assertEqual(len(release.freeze_checks(out,lock)),7)

    def test_review_requires_current_hash_distinct_humans_and_rights(self):
        rows,reviews = self.reviewed_fixture()
        self.assertEqual(len(data.reviewed_rows(self.root)),len(rows))
        for field,value in [("text_sha256","old"),("qa_reviewer","fixture-a"),("semantic_group",""),("label","unknown")]:
            self.reviews([dict(reviews[0],**{field:value}),*reviews[1:]])
            with self.assertRaises(ValueError):
                data.reviewed_rows(self.root)
        self.reviews(reviews)
        data.dump(self.root/"grants.json",{"fixture":dict(self.fake_grant(),evaluation_ok=False)})
        with self.assertRaisesRegex(ValueError,"rights"):
            data.reviewed_rows(self.root)

    def test_normalized_family_author_and_semantic_exclusions(self):
        rows,_ = self.reviewed_fixture()
        for change in ({"text":rows[0]["text"]+"!"},{"family":rows[0]["family"]},{"author_group":rows[0]["author_group"]}):
            with self.assertRaises(ValueError):
                quality.lexical_checks([*rows[:-1],dict(rows[-1],**change)],[])
        with self.assertRaisesRegex(ValueError,"Frozen"):
            quality.lexical_checks(rows,[dict(id="old",text=rows[0]["text"],family="reserved")])
        vectors = np.eye(len(rows))
        self.assertGreater(quality.scan_neighbors(rows,vectors,.88,"semantic")["pairs"],0)
        vectors[-1] = vectors[0]
        with self.assertRaisesRegex(ValueError,"semantic overlap"):
            quality.scan_neighbors(rows,vectors,.88,"semantic")

    def test_template_editor_cannot_cross_into_independent_evaluation(self):
        rows, reviews = self.reviewed_fixture()
        rewrite = dict(rows[0], id="sim-bank-edit-001", family="bank-edit", source="sada-sim-v1",
                       origin="human_edited_template", author_group="")
        data.write_lines(self.root/"candidates.jsonl", [rewrite, *rows[1:3]])
        self.reviews([dict(reviews[0], id=rewrite["id"]), *reviews[1:]])
        with self.assertRaisesRegex(ValueError, "author_group"):
            data.reviewed_rows(self.root)
        rewrite["author_group"] = rows[-1]["author_group"]
        data.write_lines(self.root/"candidates.jsonl", [rewrite, *rows[1:3]])
        with self.assertRaisesRegex(ValueError, "author_group"):
            quality.lexical_checks(data.reviewed_rows(self.root), [])

    def test_template_variants_do_not_multiply_training_votes(self):
        rows,_ = self.reviewed_fixture()
        variants = list(drafts())
        same = [dict(r,label="scam",semantic_group=r["family"]) for r in (variants[0],variants[3])]
        with patch.object(quality,"RESERVED",data.digest(self.root/"reserved.jsonl")), \
                patch.object(quality,"reviewed_rows",return_value=rows+same), \
                patch.object(quality,"semantic_vectors",side_effect=lambda r:np.eye(len(r))):
            result,audit=quality.text_release(self.root)
            self.assertEqual(len(result),len(rows)+1)
            self.assertEqual(audit["redundant_template_variants_removed"],1)

    def test_no_stage_published_on_failure_and_verified_resume(self):
        roots = [self.root/"work"]
        def fail(out):
            data.dump(out/"partial.json",{})
            raise RuntimeError("fixture interruption")
        with self.assertRaises(RuntimeError):
            stages.stage(roots,"test","key",fail)
        self.assertFalse((roots[0]/"test/key").exists())
        path,stamp=stages.stage(roots,"test","key",lambda p:data.dump(p/"real.json",{"ok":True}))
        self.assertEqual(stages.stage([self.root/"new",*roots],"test","key",fail),(path,stamp))
        (path/"real.json").write_text("changed")
        with self.assertRaisesRegex(ValueError,"damaged"):
            stages.stage(roots,"test","key",fail)

    def test_train_val_test_boundary_and_export_dependencies(self):
        rows,_ = self.reviewed_fixture()
        lock = stages.release_id("fraud",self.root)
        roots = [self.root/"work"]
        def fixture(mode,task,folder,out,source,lock,prepared=None,trained=None,baseline=None):
            if mode=="prepare_text":
                for split in quality.SPLITS:
                    data.write_lines(out/(split+".jsonl"),[r for r in rows if r["split"]==split])
                data.dump(out/"provenance.json",{})
            elif mode=="train_fraud":
                train,val = models.partitions(prepared)
                self.assertFalse({r["id"] for r in train+val} & {"5","6"})
                (out/"model").mkdir()
                (out/"model/fixture.txt").write_text("test only")
                data.dump(out/"environment.json",{})
                data.dump(out/"threshold.json",{"split":"validation"})
            else:
                data.dump(out/"evaluation.json",{"test_rows":2,"candidate":{"f1":None}})
                data.dump(out/"predictions.json",[])
        def run(mode,allow=False):
            return stages.run(mode,"fraud",self.root,lock,"source",roots,open_test=allow,executor=fixture)
        with self.assertRaisesRegex(ValueError,"prepare_text"):
            run("train_fraud")
        run("prepare_text")
        run("train_fraud")
        with self.assertRaisesRegex(ValueError,"threshold"):
            run("evaluate")
        with self.assertRaisesRegex(ValueError,"independent evaluation"):
            run("export")
        run("evaluate",True)
        self.assertTrue((run("export")/"MODEL_CARD.md").exists())
        data.write_lines(self.root/"independent.jsonl",[])
        with self.assertRaisesRegex(ValueError,"release"):
            run("export")

    def test_validation_only_threshold(self):
        rows=[dict(id="a",split="validation",label="not_scam"),dict(id="b",split="validation",label="scam")]
        models.freeze_threshold(rows,[.1,.8],"scam",self.root)
        self.assertEqual(json.loads((self.root/"threshold.json").read_bytes())["threshold"],.8)
        with self.assertRaises(ValueError):
            models.freeze_threshold([dict(rows[0],split="test"),rows[1]],[.1,.8],"scam",self.root)

    def test_local_worker_guard_precedes_hub_import_or_download(self):
        with patch.dict("os.environ", {"KAGGLE_KERNEL_RUN_TYPE": ""}):
            for operation in (models.seed,models.audio_encoder,lambda:quality.semantic_vectors([])):
                with self.assertRaisesRegex(RuntimeError,"Kaggle"):
                    operation()

    def test_legacy_membership_and_frozen_families(self):
        from hashlib import sha256
        ids = sorted(data.ASLC_TRAIN)
        self.assertEqual(len(ids),267)
        self.assertEqual(sha256(("\n".join(ids)+"\n").encode()).hexdigest(),
                         "11032a58e9a4b6c60d0f6cea7d959bb37ac33e2318e4b000ffdd3fa34a7b70d0")
        old=[dict(id=f"CONV_{i:04}",text=f"fixture {i}",family="old") for i in range(1,449)]
        accepted = [dict(old[i],id="aslc:"+old[i]["id"],source="aslc-v5-train")
                    for i in range(448) if old[i]["id"]==ids[0]]
        with (self.root/"aslc_families.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=["id","family","reviewer"])
            w.writeheader()
            w.writerows(dict(id=r["id"],family="reviewed-"+r["id"],reviewer="fixture") for r in old)
        frozen,legacy=quality.protected_partitions(self.root,accepted,old)
        self.assertEqual((len(frozen),len(legacy)),(181,267))
        with self.assertRaises(ValueError):
            quality.protected_partitions(self.root,[dict(accepted[0],id="aslc:"+frozen[0]["id"])],old)

    def test_paired_test_ids_and_baseline_abstentions(self):
        rows,_=self.reviewed_fixture()
        rows=[dict(r,label="scam" if r["category"]=="fraud" else "not_scam") for r in rows if r["split"]=="test"]
        base=[None,{"label":"scam","scam_probability":.7}]
        report,measurements=models.score_report("fraud",rows,[.2,.8],base,"scam",.5)
        self.assertEqual([r["id"] for r in measurements],[r["id"] for r in rows])
        self.assertEqual((report["test_rows"],report["baseline_abstentions"],report["candidate_on_common"]["scored"]),(2,1,1))
        self.assertEqual(report["candidate_coverage"],1.)
        self.assertEqual(report["baseline_coverage"],.5)
        self.assertIsNone(report["baseline"]["pr_auc"])
        self.assertAlmostEqual(models.pr_metrics([(.8,False),(.7,True),(.6,True)])["pr_auc"],5/12)
        self.assertAlmostEqual(models.pr_metrics([(.8,False),(.7,True),(.6,True)])["average_precision"],7/12)
        self.assertEqual(models.pr_metrics([(.5,True),(.5,False)])["pr_auc"],.75)
        with self.assertRaises(ValueError):
            models.score_report("fraud",rows,[.2,.8],base[:1],"scam",.5)

    def test_audio_rights_grouping_content_and_generator_checks(self):
        data.dump(self.root/"grants.json",{"fixture":self.fake_grant()})
        for name in ("reserved","additional_frozen"):
            data.write_lines(self.root/(name+".jsonl"),[])
        rows=[]
        arabic=["زهرة","مطبخ","صباح","حائط","مخزن","حقل","ثلج"]
        for i,(s,g) in enumerate([("train",None),("train","a"),("train","b"),("validation",None),
                                  ("validation","d"),("test",None),("test","c")]):
            f=self.root/(str(i)+".wav")
            with wave.open(str(f),"wb") as wav:
                wav.setparams((1,2,16000,0,"NONE",""))
                wav.writeframes(bytes([0,15+i,0,240-i])*8000)
            rows.append(dict(id=str(i),speaker="voice"+str(i),family=str(i),semantic_group=str(i),parent_id=str(i),source="fixture",
                origin_ref=str(i),sha256=data.digest(f),path=f.name,text=arabic[i],dialect="arz",split=s,
                label="spoof" if g else "bonafide",generator=g,generator_revision="fixture",
                voice_basis="licensed_stock_voice" if g else None,annotator="a",qa_reviewer="b",decision="approve"))
        with patch.object(quality,"RESERVED",data.digest(self.root/"reserved.jsonl")):
            data.write_lines(self.root/"audio.jsonl",rows)
            self.assertEqual(len(quality.audio_release(self.root,set())[0]),7)
            data.write_lines(self.root/"audio.jsonl", rows[:4]+[dict(rows[4],generator=" A ")]+rows[5:])
            with self.assertRaisesRegex(ValueError,"validation engines"):
                quality.audio_release(self.root,set())
            extra = self.root/"extra.wav"
            with wave.open(str(extra),"wb") as wav:
                wav.setparams((1,2,16000,0,"NONE",""))
                wav.writeframes(bytes([0,24,0,231])*8000)
            seen_engine = dict(rows[-1],id="extra",path=extra.name,sha256=data.digest(extra),generator=" A ",
                               speaker="extra",family="extra",semantic_group="extra",parent_id="extra",
                               origin_ref="extra",text="قمر")
            data.write_lines(self.root/"audio.jsonl",[*rows,seen_engine])
            with self.assertRaisesRegex(ValueError,"test engine"):
                quality.audio_release(self.root,set())
            data.write_lines(self.root/"audio.jsonl",rows)
            with self.assertRaises(ValueError):
                quality.audio_release(self.root,{rows[0]["sha256"]})
            for change in ({"speaker":"voice0"},{"parent_id":"0"},{"generator":"b"},{"voice_basis":"unknown"},
                           {"path":"../recording.wav"},{"text":rows[0]["text"]}):
                data.write_lines(self.root/"audio.jsonl",rows[:-1]+[dict(rows[-1],**change)])
                with self.assertRaises(ValueError):
                    quality.audio_release(self.root,set())

    def test_code_only_notebook_preview_and_hash(self):
        z=self.root/"source.zip"
        expected=bundle.build(z)
        with ZipFile(z) as archive:
            self.assertTrue(all(n.endswith(".py") for n in archive.namelist()))
            self.assertEqual(len(archive.namelist()),len(set(archive.namelist())))
        self.assertEqual(bundle.build(z),expected)
        nb=json.loads((bundle.HERE/"SADA_Shield_Model_Training.ipynb").read_bytes())
        scope={}
        for c in nb["cells"]:
            if c["cell_type"]=="code":
                self.assertFalse(c["outputs"])
                exec("".join(c["source"]),scope)
        self.assertEqual(scope["EXPECTED_SOURCE"],expected)
        self.assertEqual(scope["MODE"],"preview")
        self.assertFalse(scope["INSTALL_WORKER"] or scope["OPEN_HELD_OUT_TEST"])
