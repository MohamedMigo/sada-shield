import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import httpx
import joblib
from openpyxl import Workbook

from sada.main import create_app
from sada.modules.fraud_nlp.dataset import Example, duplicate_groups, load_aslc448, split_examples, validate_rows
from sada.modules.fraud_nlp.model import load_model, new_pipeline, save_model
from sada.modules.fraud_nlp.preprocessing import normalize_arabic
from sada.modules.fraud_nlp.train import evaluate, train

HEADER = ("conversation_id", "full_conversation", "label", "label_binary", "category")
WORDS = "شجرة دفتر قلم نافذة مقعد ضوء نهر جبل عطر لون طائر حديقة سوق بحر وردة حقيبة قمر سحاب مكتبة ربيع".split()


def fixture_rows():
    # Unique Arabic words make it possible to detect held-out vocabulary in the fitted artifact.
    return [
        Example(str(i), f"{'تنبيه' if i % 2 else 'موعد'} {word}", "scam" if i % 2 else "not_scam")
        for i, word in enumerate(WORDS)
    ]


class DataTests(unittest.TestCase):
    def test_normalization_is_shared_and_idempotent(self):
        raw = "المتصل: إِلـى مَوْعِد ١٢!\nالمستقبل: أهلاً"
        result = normalize_arabic(raw)
        self.assertEqual(result, "الي موعد num اهلا")
        self.assertEqual(normalize_arabic(result), result)

    def test_schema_validation_fails_closed(self):
        valid = ("A", "موعد الطبيب", "not_scam", 0, "secret_metadata")
        for row in [
            ("A", "نص آخر", "scam", 1, ""), ("B", "Latin only", "scam", 1, ""),
            ("B", "نص", "spam", 1, ""), ("B", "نص", "scam", 0, ""),
            ("", "نص", "scam", 1, ""), ("B",), ("B", None, "scam", 1, ""),
        ]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                validate_rows(iter([HEADER, valid, row]))
        with self.assertRaises(ValueError):
            validate_rows(iter([("conversation_id", "category")]))
        with self.assertRaises(ValueError):
            validate_rows(iter([HEADER, valid]))

    def test_exact_and_near_duplicates_stay_together(self):
        base = "اجتماع الفريق سيكون صباح الجمعة في المكتب الرئيسي لمراجعة طلبات العمل الجديدة"
        rows = fixture_rows() + [
            Example("A", base, "not_scam"), Example("B", base + "!", "not_scam"),
            Example("C", base + " اليوم", "not_scam"),
        ]
        parts, audit = split_examples(rows)
        self.assertEqual(split_examples(list(reversed(rows))), (parts, audit))
        self.assertEqual(audit["exact_duplicates_removed"], 1)
        self.assertTrue(any({"A", "C"} <= {r.id for r in part} for part in parts.values()))
        for part in parts.values():
            self.assertEqual({r.label for r in part}, {"scam", "not_scam"})
        with self.assertRaisesRegex(ValueError, "conflicting"):
            duplicate_groups(rows + [Example("D", base, "scam")])
        with self.assertRaisesRegex(ValueError, "independent groups"):
            split_examples(fixture_rows()[:4])

    def test_workbook_to_artifact_uses_only_training_vocabulary(self):
        with tempfile.TemporaryDirectory() as folder:
            workbook = Path(folder) / "fixture.xlsx"
            artifact = Path(folder) / "test.joblib"
            book = Workbook()
            sheet = book.active
            sheet.title = "Sheet1"
            sheet.append(HEADER)
            rows = fixture_rows()
            for r in rows:
                sheet.append((r.id, r.text, r.label, int(r.label == "scam"), "metadata_only"))
            book.save(workbook)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_aslc448(workbook)
            digest = sha256(workbook.read_bytes()).hexdigest()
            # Allow only this ephemeral fixture through the source-integrity check in this test.
            with patch("sada.modules.fraud_nlp.dataset.WORKBOOK_SHA256", digest):
                report = train(workbook, artifact)
            self.assertEqual(report["dataset_sha256"], digest)
            model = load_model(artifact)
            ids = joblib.load(artifact)["report"]["split_ids"]
            all_ids = ids["train"] + ids["validation"] + ids["test"]
            self.assertCountEqual(all_ids, [row.id for row in rows])
            vocabulary = model["tfidf"].vocabulary_
            for i in ids["validation"] + ids["test"]:
                self.assertNotIn(normalize_arabic(WORDS[int(i)]), vocabulary)
            self.assertTrue({"metadata", "only"}.isdisjoint(vocabulary))
            for name in ["validation", "test"]:
                metrics = report[name]
                self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), len(ids[name]))
                self.assertEqual(metrics["abstained"], 0)
                self.assertEqual(metrics["evaluated"], len(ids[name]))

    def test_evaluation_records_abstentions_without_inventing_metrics(self):
        model = new_pipeline().fit(["موعد", "تنبيه"], ["not_scam", "scam"])
        result = evaluate(model, [Example("1", "مجهول", "scam")])
        self.assertEqual(result["abstained"], 1)
        self.assertIsNone(result["f1"])
        self.assertEqual(result["confusion_matrix"], [[0, 0], [0, 0]])


class InferenceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "model.joblib"
        self.client = httpx.AsyncClient(base_url="http://test", transport=httpx.ASGITransport(
            app=create_app(Path(folder.name) / "local.db", self.path)
        ))
        self.addAsyncCleanup(self.client.aclose)

    async def post(self, text):
        return await self.client.post("/api/v1/fraud/predict", json={"text": text})

    async def test_missing_corrupt_and_then_fitted_model(self):
        text = "تنبيه"
        self.assertEqual((await self.post(text)).status_code, 503)
        self.path.write_bytes(b"invalid artifact")
        self.assertEqual((await self.post(text)).status_code, 503)
        self.assertEqual((await self.client.get("/api/v1/health")).status_code, 200)
        rows = fixture_rows()
        model = new_pipeline().fit([r.text for r in rows], [r.label for r in rows])
        save_model(self.path, model, {})
        for text in ["تنبيه", "موعد"]:
            result = await self.post(text)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.headers["cache-control"], "no-store")
            self.assertEqual(result.json()["label"], model.predict([text])[0])
            self.assertAlmostEqual(result.json()["scam_probability"], model.predict_proba([text])[0, 1])
            self.assertEqual(result.json()["supporting_terms"], [text])
        self.assertEqual((await self.post("مجهول")).status_code, 400)

    async def test_explorer_matches_prediction_and_reconstructs_decision(self):
        model = new_pipeline().fit(["موعد غدا", "تنبيه عاجل"], ["not_scam", "scam"])
        save_model(self.path, model, {})
        text = "المتصل: تَنْبيه عاجل عاجل ١٢٣ موعد"
        result = await self.client.post("/api/v1/fraud/explain", json={"text": text})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.headers["cache-control"], "no-store")
        obj = result.json()
        self.assertEqual(obj["prediction"], (await self.post(text)).json())
        self.assertEqual(obj["original"], text)
        self.assertEqual(obj["normalized"], "تنبيه عاجل عاجل num موعد")
        self.assertEqual(obj["tokens"], obj["unigrams"])
        self.assertEqual(obj["bigrams"], ["تنبيه عاجل", "عاجل عاجل", "عاجل num", "num موعد"])
        self.assertEqual(obj["threshold"], .5)
        x = model["tfidf"].transform([text])
        self.assertEqual(obj["dimensions"], x.shape[1])
        self.assertEqual(len(obj["active"]), x.nnz)
        self.assertAlmostEqual(obj["intercept"] + sum(t["contribution"] for t in obj["active"]),
                               obj["decision"])
        for term in obj["active"]:
            self.assertAlmostEqual(term["tfidf"], x[0, term["index"]])
            self.assertAlmostEqual(term["tfidf"] * term["coefficient"], term["contribution"])
        self.assertEqual(next(t["count"] for t in obj["active"] if t["term"]=="عاجل"), 2)
        unknown = (await self.client.post("/api/v1/fraud/explain",json={"text":"زقزقوز"})).json()
        self.assertEqual(unknown["status"],"abstained")
        self.assertIsNone(unknown["decision"])
        self.assertIsNone(unknown["prediction"])

    async def test_explorer_unavailable_and_invalid(self):
        for text, code in [("موعد",503), ("English",400), ("",422), ("ا"*8001,422)]:
            r = await self.client.post("/api/v1/fraud/explain", json={"text": text})
            self.assertEqual(r.status_code, code)
            self.assertNotIn("prediction",r.json())

    async def test_invalid_inputs_do_not_return_scores(self):
        for text, status in [("", 422), ("   ", 400), ("12345", 400), ("English", 400), ("ن" * 8001, 422)]:
            response = await self.post(text)
            self.assertEqual(response.status_code, status)
            self.assertNotIn("scam_probability", response.json())
