"""Offline regression tests. Reference texts, votes and model responses here are fixtures."""
import json
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import ai_review as ai
import reviewer_diagnostic as diag
import pilot_votes
import review_store
from training import ai_jobs,data
from test_training import TrainingTests as _Fixture

# Share only the fixture factory. unittest discovery must not collect its test class twice.
reviewed_fixture=_Fixture.reviewed_fixture
reviews=_Fixture.reviews
grant_fixture=_Fixture.fake_grant
del _Fixture


class AdmissionTests(unittest.TestCase):
    reviewed_fixture=reviewed_fixture
    reviews=reviews
    fake_grant=staticmethod(grant_fixture)

    def test_diagnostic_parser_preserves_all_classes_and_missing_counts(self):
        cases=[]
        got={}
        for i,label in enumerate(ai.LABELS):
            row=dict(id=str(i),reference=label,text="مثال فحص")
            cases.append(row)
            result=dict(label=label,evidence="مثال",flags=[],confidence="medium",action="audit",
                        quality=3,rationale="Synthetic parser fixture.")
            got[row["id"]]=diag.parse("original",row["text"],dict(done=True,done_reason="stop",message=dict(content=json.dumps(result))))
        self.assertEqual(diag.metrics(cases,got)["accuracy"],1)
        del got["1"]
        report=diag.metrics(cases,got)
        self.assertEqual((report["coverage"],report["matrix"][1][-1]),(.75,1))
        with self.assertRaises(ValueError):
            diag.parse("decision","مثال",dict(done=True,done_reason="stop",message=dict(content='{"label":"fraud"}')))

    def test_schema_ablation_only_alters_decoder_and_never_sends_key(self):
        text="هل الشباك مفتوح؟"
        constrained=diag.request("schema_in_prompt",text)
        generic=diag.request("json_only",text)
        self.assertEqual(constrained.pop("format"),ai.SCHEMA)
        self.assertEqual(generic.pop("format"),"json")
        self.assertEqual(constrained,generic)
        self.assertEqual(json.loads(constrained["messages"][1]["content"]),text)
        with patch.object(ai,"api",return_value={"models":[{"name":diag.MODEL,"digest":diag.MODEL_HASH}]}):
            with self.assertRaisesRegex(ValueError,"failed"):
                ai.ollama([],None,"B",100,diag.MODEL)

    def test_large_blind_shard_stops_before_worker(self):
        with TemporaryDirectory() as tmp:
            f=Path(tmp)/"sample.jsonl"
            data.write_lines(f,[{"review_pass":"B"}]*17)
            with (patch.object(ai_jobs,"require_kaggle"), patch.object(ai_jobs,"validate_source",return_value=f),
                  patch.object(ai_jobs,"mounted",side_effect=Path), patch.object(ai_jobs,"worker") as worker):
                with self.assertRaisesRegex(ValueError,"on hold"):
                    ai_jobs.launch("review_ai",f,data.digest(f),None,None,data.digest(f),f,[],True)
                worker.assert_not_called()

    def test_authored_ai_text_requires_training_rights_and_is_excluded_from_independent(self):
        with TemporaryDirectory() as tmp:
            self.root=Path(tmp)
            rows,_=self.reviewed_fixture()
            rows[2]["origin"]="ai_authored_simulation"
            data.write_lines(self.root/"candidates.jsonl",rows[:3])
            self.assertEqual(len(data.reviewed_rows(self.root)),7)
            saved=json.loads((self.root/"grants.json").read_bytes())
            data.dump(self.root/"grants.json",{k:v for k,v in saved.items() if k!=rows[2]["source"]})
            with self.assertRaisesRegex(ValueError,"rights"):
                data.reviewed_rows(self.root)
            data.dump(self.root/"grants.json",saved)
            rows[-1]["origin"]="ai_authored_simulation"
            data.write_lines(self.root/"independent.jsonl",rows[3:])
            with self.assertRaisesRegex(ValueError,"human-authored"):
                data.reviewed_rows(self.root)

    def test_blind_forms_hide_proposals_and_preserve_independent_idempotent_votes(self):
        with TemporaryDirectory() as tmp:
            self.root=Path(tmp)
            self.reviewed_fixture()
            (self.root/"reviews.csv").write_text("id,decision\n")
            review_store.initialize(self.root)
            form=self.root/"blind.csv"
            pilot_votes.form(self.root,form)
            with form.open(encoding="utf-8-sig",newline="") as f:
                reader=csv.DictReader(f)
                self.assertEqual(tuple(reader.fieldnames),pilot_votes.FIELDS)
                first=next(reader)
            self.assertEqual(pilot_votes.apply_form(self.root,form,"annotator","fixture-a"),0)
            first.update(decision="approve",label="scam",semantic_group="test-group")
            with form.open("w",encoding="utf-8-sig",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=pilot_votes.FIELDS)
                writer.writeheader()
                writer.writerow(first)
            self.assertEqual(pilot_votes.apply_form(self.root,form,"annotator","fixture-a"),1)
            self.assertEqual(pilot_votes.apply_form(self.root,form,"annotator","fixture-a"),0)
            with self.assertRaisesRegex(ValueError,"distinct"):
                pilot_votes.apply_form(self.root,form,"reviewer","fixture-a")
            self.assertEqual(pilot_votes.apply_form(self.root,form,"reviewer","fixture-b"),1)
