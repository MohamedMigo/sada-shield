"""Review regression tests. All votes and authored material are temporary fixtures."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import review_store as store
import review_tools as cli
import review_metrics as metrics
from training import data, diversity, release


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.packet = self.root/"packet"
        self.packet.mkdir()
        self.row = next(diversity.expanded())
        self.uid = self.row["id"]
        data.write_lines(self.packet/"candidates.jsonl",[self.row])
        data.write_lines(self.packet/"independent.jsonl",[])
        (self.packet/"reviews.csv").write_text("id,decision\n")
        store.initialize(self.packet)

    def vote(self, role, who, label="scam", action="approve", rev=1, text=None):
        with store.database(self.packet) as db:
            store.record(db,self.uid,rev,role,who,action,label=label,group="fixture",text=text)

    def test_two_people_disagree_reconcile_and_export(self):
        with self.assertRaises(ValueError):
            self.vote("reviewer","b")
        self.vote("annotator","Alice")
        with self.assertRaises(ValueError):
            self.vote("reviewer"," ALICE ")
        self.vote("reviewer","b","not_scam")
        with store.database(self.packet) as db:
            self.assertEqual(store.progress(db),{"disagreement":1})
        cli.export(self.packet,self.root/"first",False)
        self.assertEqual(data.lines(self.root/"first/approved.jsonl"),[])
        self.vote("annotator","alice","not_scam")
        cli.export(self.packet,self.root/"agreed",False)
        self.assertEqual(data.lines(self.root/"agreed/approved.jsonl")[0]["label"],"not_scam")
        self.assertIn("not_scam",(self.root/"agreed/approved.csv").read_text(encoding="utf-8-sig"))
        with self.assertRaises(ValueError):
            self.vote("reviewer","third")

    def test_edits_invalidate_votes_and_preserve_history(self):
        self.vote("annotator","a")
        self.vote("reviewer","b")
        with store.database(self.packet) as db:
            store.save_draft(db,self.uid,1,"annotator","a","مسودة خاصة")
            self.assertIsNone(store.read_draft(db,self.uid,1,"annotator","b"))
        self.vote("annotator","a",action="edit",text="موضوع مختلف في حكاية تجريبية")
        with self.assertRaises(ValueError):
            self.vote("reviewer","b")
        self.vote("annotator","b",rev=2)
        with self.assertRaises(ValueError):
            self.vote("reviewer","a",rev=2)
        self.vote("reviewer","c",rev=2)
        with store.database(self.packet) as db:
            rows,reviews,evidence = store.snapshot(db)
            self.assertEqual(rows[0]["editors"],["a"])
            self.assertEqual(evidence[0]["sha256"],reviews[0]["text_sha256"])
            self.assertEqual(db.execute("SELECT count(*) FROM events").fetchone()[0],5)

    def test_skip_uncertain_and_rejected_excluded(self):
        self.vote("annotator","a",action="skip")
        with store.database(self.packet) as db:
            self.assertIsNone(store.next_item(db,"annotator","a","new","train"))
            self.assertIsNotNone(store.next_item(db,"annotator","b","new","train"))
        self.vote("annotator","b","uncertain")
        self.vote("reviewer","c","uncertain")
        with store.database(self.packet) as db:
            self.assertEqual(store.progress(db),{"uncertain":1})
        self.vote("annotator","b","uncertain","reject")
        self.vote("reviewer","c","uncertain","reject")
        with store.database(self.packet) as db:
            self.assertEqual(store.progress(db),{"rejected":1})
            self.assertEqual(store.approved_records(db,"train"),[])

    def test_catalog_and_duplicate_measures(self):
        rows = list(diversity.expanded())
        self.assertEqual((len(rows),len({r["family"] for r in rows})),(972,81))
        self.assertEqual(len({(r["event"],r["outcome"]) for r in rows}),972)
        self.assertEqual(len({data.normalize_arabic(r["event"]) for r in rows}),324)
        self.assertEqual(len({data.normalize_arabic(r["outcome"]) for r in rows}),243)
        report,warnings = diversity.audit([rows[0],dict(rows[0],id="copy"),*rows[3:8]])
        self.assertEqual(report["normalized_unique"],6)
        self.assertIn("copy",warnings)

    def test_context_label_is_reviewable_and_excluded_from_binary_exports(self):
        with store.database(self.packet) as db:
            self.assertEqual(metrics.summarize(db,self.packet)["agreement"]["paired"],0)
        for role,person in zip(store.ROLES,("fixture-a","fixture-b")):
            self.vote(role,person,"discussion")
        with store.database(self.packet) as db:
            self.assertEqual(store.progress(db),{"context_only":1})
            m = metrics.summarize(db,self.packet)
            self.assertEqual((m["complete"],m["agreement"]["matched"]),(1,1))
            self.assertEqual(metrics.approved_files(db,"train")[0],0)
            self.assertEqual(store.snapshot(db)[2],[])

    def test_queue_filters_and_first_decision_agreement(self):
        self.vote("annotator","a","scam")
        self.vote("reviewer","b","not_scam")
        with store.database(self.packet) as db:
            self.assertEqual(store.queue_ids(db,"reviewer","b","reconcile","train",family=self.row["family"]),[self.uid])
            self.assertEqual(store.queue_ids(db,"reviewer","a","reconcile","train"),[])
            self.assertEqual(store.queue_ids(db,"reviewer","b","reconcile","train",duplicates=True),[])
        self.vote("reviewer","b","scam")
        with store.database(self.packet) as db:
            self.assertEqual(metrics.summarize(db,self.packet)["agreement"],{"matched":0,"paired":1})

    def test_quality_report_rejects_unmatched_audit_and_counts_live_duplicates(self):
        data.dump(self.packet/"diversity-audit.json",{"candidates_sha256":"stale","combined":{"designed_pairs":123}})
        with store.database(self.packet) as db:
            store.insert_item(db,dict(self.row,id="copy"),{})
            m = metrics.summarize(db,self.packet)
            self.assertEqual(m["exact_duplicate_extras"],1)
            self.assertIsNone(m["generated_input_audit"])
            self.assertEqual(m["approved_by_split"]["train"],{})
            self.assertTrue(metrics.blockers(m))
            self.assertEqual(metrics.personal_history(db,"nobody","reviewer"),[])

    def test_independent_author_intake_atomic_and_idempotent(self):
        row=dict(id="author-1",text="حوار تجريبي عن العيش",family="fixture",author_group="team",source="fixture-eval",
                 origin="human_authored_simulation",dialect="arz",category="ordinary",split="test")
        source=self.root/"intake.csv"
        cli.write_csv(source,[row],list(row))
        cli.import_independent(self.packet,source)
        cli.import_independent(self.packet,source)
        bad=self.root/"bad.csv"
        cli.write_csv(bad,[dict(row,id="another"),dict(row,text="تغيير")],list(row))
        with self.assertRaises(ValueError):
            cli.import_independent(self.packet,bad)
        with store.database(self.packet) as db:
            self.assertEqual(store.progress(db),{"pending":2})

    def test_freeze_revalidates_votes_register_and_pinned_manifest(self):
        row=dict(self.row,id="held",split="test",author_group="team",label="not_scam",semantic_group="group")
        h=data.text_hash(row)
        votes=[dict(role=r,identity=p,decision="approve",label="not_scam",group="group",sha256=h)
               for r,p in zip(store.ROLES,("one","two"))]
        proof=dict(id="held",sha256=h,votes=votes)
        data.write_lines(self.packet/"review-evidence.jsonl",[proof])
        (self.packet/"reviews.csv").write_text("id,annotator,qa_reviewer\nheld,one,two\n")
        data.dump(self.packet/"test-freeze.json",release.test_manifest([row]))
        for name in ("massive-reference","history"):
            data.write_lines(self.packet/(name+".jsonl"),[dict(id="protected")])
        history_hash=data.digest(self.packet/"history.jsonl")
        expected=data.digest(self.packet/"test-freeze.json")
        with (patch.object(release,"reviewed_rows",return_value=[row]),patch.object(release,"HISTORY_ROWS",1),
              patch.object(release,"HISTORY_SHA256",history_hash),patch.object(release,"MASSIVE_REFERENCE",history_hash)):
            self.assertEqual(release.freeze_checks(self.packet,expected),[row])
            with self.assertRaisesRegex(ValueError,"custodian"):
                release.freeze_checks(self.packet,"different")
            (self.packet/"history.jsonl").write_bytes(b"")
            with self.assertRaisesRegex(ValueError,"history"):
                release.freeze_checks(self.packet,expected)
            votes[1]["label"]="scam"
            data.write_lines(self.packet/"review-evidence.jsonl",[proof])
            with self.assertRaisesRegex(ValueError,"conflicting"):
                release.verified_rows(self.packet)

    def test_leakage_against_unapproved_and_previous_editor(self):
        held=dict(self.row,id="independent",source="ind",family="new-family",split="test",author_group="z")
        for name in ("massive-reference","reserved","additional_frozen","history"):
            data.write_lines(self.packet/(name+".jsonl"),[])
        with self.assertRaisesRegex(ValueError,"Frozen"):
            release.reference_audit(self.packet,[held],False)
        data.write_lines(self.packet/"history.jsonl",[dict(id="old",family="old",text="قديم",editors=["z"])])
        with self.assertRaisesRegex(ValueError,"author_group"):
            release.reference_audit(self.packet,[dict(held,text="حكاية تانية")],False)

    def test_empty_packet_freeze_fails_atomically(self):
        for name in ("reserved.jsonl","additional_frozen.jsonl","massive-reference.jsonl","history.jsonl",
                     "grants.json","provenance.json","aslc_families.csv"):
            (self.packet/name).write_text("{}" if name.endswith(".json") else "")
        dest=self.root/"frozen"
        with self.assertRaisesRegex(ValueError,"Both reviewed"):
            cli.export(self.packet,dest,True)
        self.assertFalse(dest.exists())
