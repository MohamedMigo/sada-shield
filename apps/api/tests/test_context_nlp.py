"""Development cases only. Never optimize on the frozen diagnostic rows."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from fastapi.testclient import TestClient

from sada.audio.dialogue import valid_prefix
from sada.audio.grounding import grounded_slots
from sada.main import create_app
from sada.modules.fraud_nlp.context_nlp import Lexical, analyze_context, decide, live_cue


class ScopeTests(TestCase):
    def test_diacritics_boundaries_and_unicode_offsets(self):
        text = "👋 أَرْسِل لي رَمْز التأكيد!"
        reading = analyze_context(text)
        self.assertTrue(reading.active_secret)
        for s in reading.spans:
            self.assertEqual(text[s.start:s.end], s.text)
        self.assertIn("رَمْز التأكيد", [s.text for s in reading.spans])
        for t in ["ابعتلي كود المشروع", "ابعتلي باركود", "ابعتلي كود الخصم"]:
            self.assertFalse(analyze_context(t).active_secret)

    def test_scoped_negation(self):
        for text in ("متبعتش الرقم السري", "اوعى تبعتلي الكود", "لا تشارك كلمة السر مع أحد",
                     "مش هنطلب منك كود التحقق", "لن يطلب منك البنك الرمز"):
            self.assertEqual(analyze_context(text).category, "FRAUD_WARNING", text)
        for text in ("لا تقلق اديني الباسورد", "مش عايز الفلوس عايز كود التفعيل",
                     "لا ترسل الرقم السري لكن ابعتلي الكود", "ما تقولش لحد وابعتلي الكود"):
            self.assertEqual(decide(analyze_context(text)).status, "High Risk", text)

    def test_scopes_are_local(self):
        for text, category in [
            ("لو حد قال لك ابعتلي كود التحقق دلوقتي اقفل المكالمة", "FRAUD_WARNING"),
            ("قالي «حول المبلغ فورا» لكن ابعتلي الباسورد", "MIXED_CONTEXT"),
            ("قال لي ابعتلي الكود، وانا رفضت", "FRAUD_REPORT"),
            ("لو سمحت ابعتلي الرمز", "DIRECT_SUSPICIOUS_REQUEST"),
            ("«ابعتلي الرمز»", "UNCERTAIN"), ("لو حد قال لك ابعتلي الرمز", "UNCERTAIN"),
            ("مصاريف تحويل الفلوس كام في الفرع", "LEGITIMATE_INFORMATION"),
            ("هنتقابل زمايلنا في مكتبة الجامعة بعد المحاضرة", "ORDINARY_CONVERSATION"),
            ("أنا من البنك ابعتلي", "UNCERTAIN")]:
            self.assertEqual(analyze_context(text).category, category, text)

    def test_disagreement_and_weak_support(self):
        sample = Lexical(tokens=6, known=2, weak=True, label="scam", baseline_s=None,
                         generic_support=["في", "بعد"])
        for text, status in [("الكلام", "Review Required"),
                             ("لا تقلق اديني الباسورد", "High Risk"),
                             ("هنتقابل بعد المحاضرة", "No Clear Fraud Indicators")]:
            answer = decide(analyze_context(text), sample, "not_scam")
            self.assertEqual(answer.agreement, "disagree")
            self.assertEqual(answer.status, status)
        self.assertEqual(decide(analyze_context("مواعيد الفرع"), sample, "scam").status, "Review Required")

    def test_pressure_alone_and_pressure_with_object(self):
        self.assertEqual(decide(analyze_context("بسرعة")).status, "Review Required")
        self.assertEqual(decide(analyze_context("حول الفلوس حالا")).status, "Suspicious")

    def test_accumulation_and_new_spoken_alerts(self):
        first = "ابعتلي"
        final = first + " رمز التحقق"
        self.assertFalse(live_cue(decide(analyze_context(first)), 0).alert)
        self.assertTrue(live_cue(decide(analyze_context(final)), len(first)).alert)
        self.assertFalse(live_cue(decide(analyze_context(final+". تمام")), len(final)).alert)
        self.assertFalse(live_cue(decide(analyze_context("قالي " + final)), 5).alert)

    def test_no_weights_is_explicit_and_client_cannot_supply_unverified_labels(self):
        with TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp)/"db",Path(tmp)/"missing")) as client:
            route = "/api/v1/fraud/assessment"
            row = {"text":"زقزقوز"}
            answer = client.post(route,json=row)
            self.assertEqual(answer.headers["cache-control"],"no-store")
            self.assertIsNone(answer.json()["lexical"])
            self.assertEqual(answer.json()["status"],"Review Required")
            self.assertEqual(client.post(route,json=dict(row,camel="scam")).status_code,422)
            self.assertEqual(client.post(route,json={"text":"123"}).status_code,400)

    def test_assistant_receipt_binds_verified_category_only(self):
        from sada.audio.assistant import issue_finding, verify_finding
        ref = issue_finding(analyze_context("هات الرقم السري"))
        self.assertEqual(verify_finding(ref), "secret")
        self.assertNotIn("السري", ref)
        self.assertIsNone(verify_finding(ref.replace("secret","FRAUD_WARNING")))
        self.assertIsNone(verify_finding("unauthenticated"))

    def test_no_fabricated_findings_in_qwen(self):
        parts = grounded_slots("summary",True,"secret")
        text = "".join(group[0] for group in parts)
        self.assertTrue(valid_prefix(parts,text,True))
        self.assertFalse(valid_prefix(grounded_slots("summary",True,"FRAUD_WARNING"),text,True))
        self.assertFalse(valid_prefix(parts,text+" 90%",True))
