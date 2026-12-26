"""Streamlit integration tests use isolated packets and explicit fixture decisions."""
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import review_metrics as metrics
import review_store as store
from training import data, diversity


@unittest.skipUnless(importlib.util.find_spec("streamlit"), "requires optional local review environment")
class ReviewAppTests(unittest.TestCase):
    def setUp(self):
        from streamlit.testing.v1 import AppTest
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.packet = Path(temp.name)
        self.enterContext(patch.dict(os.environ,{"SADA_REVIEW_PACKET":temp.name}))
        self.row = next(diversity.expanded())
        data.write_lines(self.packet/"candidates.jsonl",[self.row])
        data.write_lines(self.packet/"independent.jsonl",[])
        (self.packet/"reviews.csv").write_text("id,decision\n")
        store.initialize(self.packet)
        self.app = lambda: AppTest.from_file(str(Path(__file__).with_name("review_app.py")),default_timeout=45).run()

    def session(self,person,role):
        session = self.app()
        session.text_input(key="reviewer_id").set_value(person)
        session.selectbox(key="review_role").set_value(role)
        session.button(key="nav_forum").click().run()
        self.assertFalse(session.exception)
        return session, f"{person}/{role}/{self.row['id']}/1"

    def vote(self,person,role,label):
        session,key = self.session(person,role)
        self.assertIsNone(session.radio(key=key+"/label").value)
        self.assertTrue(session.button(key=key+"/approve").disabled)
        if role=="reviewer":
            self.assertFalse(any("private-fixture-note" in str(el.value) for el in session.get("dataframe")))
            self.assertFalse(any("private-fixture-note" in el.value for el in session.text_area))
            self.assertTrue(next(w for w in session.selectbox if w.label=="Classification").disabled)
        session.radio(key=key+"/label").set_value(label)
        if role=="annotator":
            session.checkbox(key=key+"/q0").check()
            session.text_area(key=key+"/notes").set_value("private-fixture-note")
        session.run()
        session.button(key=key+"/approve").click().run()
        self.assertFalse(session.exception)
        self.assertFalse(session.error)
        return session

    def test_ai_sections_hide_candidate_evidence_from_blind_review(self):
        from ai_review_console import snapshot
        self.assertIsNone(snapshot(self.packet))
        session=self.app()
        session.button(key="nav_fact_check").click().run()
        self.assertFalse(session.exception)
        self.assertTrue(any("private snapshot" in item.value for item in session.info))
        row=dict(id=self.row["id"],text=self.row["text"],passes={},composition=None)
        summary=dict(candidates=1,passes={},coverage={},composed_rows=0,primary_classes={"not_scam":1},
                     audit_compared=0,expand_audit=False,weak_rows=0,weak_classes={})
        with patch("ai_review_console.load",return_value=(summary,[row],[{"id":row["id"]}])):
            session.run()
            self.assertTrue(any("coordinator session" in item.value for item in session.info))
            self.assertFalse(any(w.label=="Candidate ID" for w in session.selectbox))
            next(w for w in session.selectbox if w.label=="AI review section").set_value("Human Audit Queue").run()
            self.assertFalse(session.exception)
            self.assertTrue(any("review blindly" in item.value for item in session.info))
        with patch.dict(os.environ,{"SADA_AI_COORDINATOR":"1"}):
            session.button(key="nav_forum").click().run()
            self.assertFalse(session.exception)
            self.assertTrue(any("read-only" in item.value for item in session.info))

    def test_two_sessions_save_blind_votes_and_export(self):
        first = self.vote("fixture-a","annotator","not_scam")
        self.assertIn("Awaiting independent review.",first.success[0].value)
        session = self.vote("fixture-b","reviewer","not_scam")
        session.button(key="nav_file_download").click().run()
        self.assertFalse(session.exception)
        self.assertEqual(len(session.get("download_button")),4)
        with store.database(self.packet) as db:
            self.assertEqual(store.progress(db),{"approved":1})
            self.assertEqual(metrics.personal_history(db,"fixture-a","annotator")[0]["notes"],"private-fixture-note")
            self.assertNotIn("private-fixture-note",str(metrics.personal_history(db,"fixture-b","reviewer")))
            self.assertEqual(metrics.approved_files(db,"train")[0],1)

    def test_edit_reopens_revision_and_skip_feedback(self):
        session,key = self.session("fixture-a","annotator")
        session.text_area(key="edit_ar/"+key).set_value("حوار تجريبي مختلف\nإجابة تانية").run()
        session.button(key=key+"/edit").click().run()
        self.assertFalse(session.exception)
        self.assertIn("Transcript updated.",session.success[0].value)
        key = key[:-1]+"2"
        self.assertIsNone(session.radio(key=key+"/label").value)
        session.button(key=key+"/skip").click().run()
        self.assertEqual(session.success[0].value,"Sample skipped.")
        self.assertEqual(session.info[0].value,"No matching conversations found.")

    def test_disagreements_and_analytics(self):
        self.vote("fixture-a","annotator","scam")
        session = self.vote("fixture-b","reviewer","discussion")
        self.assertIn("Review disagreement detected.",session.warning[0].value)
        session.button(key="nav_difference").click().run()
        self.assertFalse(session.exception)
        self.assertIsNotNone(session.radio(key=f"fixture-b/reviewer/{self.row['id']}/1/label"))
        session.button(key="nav_bar_chart").click().run()
        self.assertFalse(session.exception)
        with store.database(self.packet) as db:
            m = metrics.summarize(db,self.packet)
            self.assertEqual(m["agreement"],{"paired":1,"matched":0})
            self.assertEqual(m["statuses"],{"disagreement":1})

    def test_transcript_markup_escapes_untrusted_content_without_losing_text(self):
        from html.parser import HTMLParser
        import review_ui as ui
        captured = []
        class Turns(HTMLParser):
            inside = False
            def handle_starttag(self, tag, attrs):
                if tag=="div" and dict(attrs).get("class")=="s-ar":
                    self.inside = True
                    self.assert_dir = dict(attrs)["dir"]
            def handle_endtag(self, tag):
                if tag=="div":
                    self.inside = False
            def handle_data(self, data):
                if self.inside:
                    captured.append(data)
        original = "  سؤال <img src=x>\n\nجواب & توضيح  "
        with patch.object(ui,"html") as render:
            ui.transcript(original)
        markup = render.call_args.args[0]
        self.assertNotIn("<img",markup)
        parser = Turns()
        parser.feed(markup)
        self.assertEqual(parser.assert_dir,"rtl")
        self.assertEqual("".join(captured),original)
