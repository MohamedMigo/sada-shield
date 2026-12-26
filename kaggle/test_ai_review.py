"""Synthetic fixtures for AI review and release isolation. No model calls or human ledger writes in production."""
from contextlib import closing
import csv
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import ai_review as ai
import ai_review_reports as reports
import review_store
from training import ai_jobs, data


class AIReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.packet = Path(self.temp.name)/"packet"
        self.packet.mkdir()
        self.rows = [dict(id=f"fixture-{i}",text=f"حوار تجريبي {word}",origin="synthetic_template",source="sada-sim-v2",
                          family="group"+str(i),core_id="group"+str(i),category="ordinary",dialect="arz",split="train",
                          proposed_label="not_scam") for i,word in enumerate(("الأول","الثاني","الثالث"))]
        data.write_lines(self.packet/"candidates.jsonl",self.rows)
        for name in ("independent.jsonl","additional_frozen.jsonl","reserved.jsonl"):
            data.write_lines(self.packet/name,[])
        data.review_sheet(self.packet,self.packet/"reviews.csv")
        for name in ("provenance.json","quality-warnings.json"):
            data.dump(self.packet/name,{})
        data.dump(self.packet/"grants.json",{"sada-sim-v2":dict(training_ok=True,kaggle_ok=True,
                  rights_ref="fixture",license="fixture",attribution="fixture",revision="fixture",provenance="fixture")})
        data.dump(self.packet/"diversity-audit.json",dict(candidates_sha256=data.digest(self.packet/"candidates.jsonl")))
        review_store.initialize(self.packet)
        self.enterContext(patch.object(ai,"RESERVED",data.digest(self.packet/"reserved.jsonl")))
        self.db=self.enterContext(closing(ai.connection(self.packet)))
        self.vote=dict(label="not_scam",quality=4,confidence="high",action="keep",flags=[],
                       rationale="Fixture-only interaction for the test ledger.",evidence="حوار")
        self.enterContext(patch.object(reports,"screen",return_value=({},None)))

    def test_resume_and_conflicting_overwrite(self):
        first=ai.batch(self.rows,self.db,"A",1)[0]
        with self.db:
            ai.save(self.db,first,"A","fixture model",self.vote)
            ai.save(self.db,first,"A","fixture model",self.vote)
        self.assertEqual(len(ai.batch(self.rows,self.db,"A",10)),2)
        self.assertEqual(ai.batch(self.rows,self.db,"B",1)[0],first)
        with self.assertRaisesRegex(ValueError,"Conflicting"),self.db:
            ai.save(self.db,first,"A","other",self.vote)

    def test_invalid_quote_score_and_publisher_rewrite(self):
        for vote in (dict(self.vote,evidence="غياب"),dict(self.vote,quality=True),
                     dict(self.vote,action="revise",revision="نص بديل")):
            with self.assertRaises(ValueError):
                ai.validate(dict(self.rows[0],source="aslc-v5-train"),vote)

    def test_private_blind_shards_cover_pending_once(self):
        with self.db:
            ai.save(self.db,self.rows[0],"B","fixture",self.vote)
        index=ai.export_batches(self.packet,self.rows,self.db,"B",1)
        self.assertEqual(index,ai.export_batches(self.packet,self.rows,self.db,"B",1))
        receipt=json.loads(index.read_bytes())
        self.assertEqual((receipt["pending"],len(receipt["shards"])),(2,2))
        tokens=set()
        for shard in receipt["shards"]:
            path=index.parent/shard["file"]
            self.assertEqual(shard["sha256"],data.digest(path))
            row=data.lines(path)[0]
            self.assertEqual(set(row),{"token","protocol","text","review_pass"})
            tokens.add(row["token"])
        self.assertEqual(tokens,{ai.token(r) for r in self.rows[1:]})
        path.write_text("altered")
        with self.assertRaisesRegex(ValueError,"receipt"):
            ai.export_batches(self.packet,self.rows,self.db,"B",1)

    def test_changed_sheet_and_changed_input_fingerprint(self):
        with (self.packet/"reviews.csv").open("a",encoding="utf8") as f:
            f.write("unknown,invalid,changed\n")
        with self.assertRaisesRegex(ValueError,"mismatch"):
            ai.source_rows(self.packet)
        with self.assertRaisesRegex(ValueError,"Version"):
            ai.connection(self.packet)

    def test_agreement_only_weak_export_human_ledger_untouched(self):
        before=data.digest(self.packet/"local-review.sqlite3")
        with self.db:
            for which in ("A","B"):
                ai.save(self.db,self.rows[0],which,"same-fixture-model",self.vote)
            ai.save(self.db,self.rows[1],"A","fixture",self.vote)
            ai.save(self.db,self.rows[1],"B","other-fixture",dict(self.vote,label="discussion"))
        report=reports.publish(self.packet,self.rows,self.db,2)
        folder=Path(report["snapshot"])
        self.assertEqual([r["id"] for r in ai.lines(folder/"weak-train.jsonl")],[self.rows[0]["id"]])
        self.assertEqual(ai.lines(folder/"human-confirmed.jsonl"),[])
        self.assertEqual(report["coverage"],{"agreed":1,"disagreement":1,"pending":1})
        self.assertEqual(report["primary_classes"],{"not_scam":2})
        with (folder/"audit-blind.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(csv.DictReader(f).fieldnames,["id","text","text_sha256"])
        self.assertEqual(report["snapshot"],reports.publish(self.packet,self.rows,self.db,2)["snapshot"])
        self.assertEqual(before,data.digest(self.packet/"local-review.sqlite3"))
        with patch.object(ai_jobs,"RESERVED",data.digest(self.packet/"reserved.jsonl")),self.assertRaisesRegex(ValueError,"both binary"):
            ai_jobs.weak_rows(self.packet,folder,folder.name)
        data.write_lines(self.packet/"additional_frozen.jsonl",[{"id":"locked"}])
        with self.assertRaisesRegex(ValueError,"references differ"):
            ai_jobs.weak_rows(self.packet,folder,folder.name)
        (folder/"weak-train.jsonl").write_text("tampered")
        with self.assertRaisesRegex(ValueError,"checksum"):
            ai_jobs.weak_rows(self.packet,folder,folder.name)

    def test_rejection_edit_and_frozen_text_veto(self):
        with self.db:
            for row in self.rows:
                for which in ("A","B"):
                    ai.save(self.db,row,which,"fixture",self.vote)
        for role,who in (("annotator","fixture-a"),("reviewer","fixture-b")):
            with review_store.database(self.packet) as conn:
                review_store.record(conn,self.rows[0]["id"],1,role,who,"reject",label="not_scam")
        with review_store.database(self.packet) as conn:
            review_store.record(conn,self.rows[1]["id"],1,"annotator","fixture-c","edit",text="حوار مختلف")
            review_store.insert_item(conn,dict(self.rows[2],id="held",source="test-author",split="test"),{})
        report=reports.publish(self.packet,self.rows,self.db,3)
        self.assertEqual(report["weak_rows"],0)
        rows=ai.lines(Path(report["snapshot"])/"ai-results.jsonl")
        self.assertIn("protected_reference_overlap",rows[2]["exclusions"])
        self.assertEqual(rows[0]["human_status"],"rejected")
        self.assertTrue(rows[1]["original_edited"])

    def test_minimal_weak_input_accepts_only_matching_two_class_evidence(self):
        with self.db:
            for row,label in zip(self.rows,("scam","not_scam")):
                for which in ("A","B"):
                    ai.save(self.db,row,which,which+" fixture",dict(self.vote,label=label))
        folder=Path(reports.publish(self.packet,self.rows,self.db,2)["snapshot"])
        small=self.packet/"weak-input"
        small.mkdir()
        for name in ("manifest.json","summary.json","weak-train.jsonl","independent-exclusions.jsonl","provenance.json"):
            (small/name).write_bytes((folder/name).read_bytes())
        with (patch.object(ai_jobs,"RESERVED",data.digest(self.packet/"reserved.jsonl")),
              patch("training.diversity.generated",return_value=self.rows)):
            got=ai_jobs.weak_rows(self.packet,small,folder.name)
        self.assertEqual({r["label"] for r in got},{"scam","not_scam"})
        data.dump(self.packet/"grants.json",{})
        held=reports.publish(self.packet,self.rows,self.db,2)
        self.assertEqual(held["weak_rows"],0)
