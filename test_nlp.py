"""Run with python -m unittest -v test_nlp from this folder."""
import json
import threading
import unittest
import urllib.request as http
from urllib.error import HTTPError

import nlp
import demo


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = nlp.load_data(False)
        cls.models = [nlp.fit(cls.train, n) for n in (1, 2)]

    def test_normalization(self):
        self.assertEqual(nlp.normalize(nlp.EXAMPLE), "ابعتلي كود التحقق دلوقتي")
        self.assertEqual(nlp.normalize("المستقبل: مـا تِدّيش ١٢٣"), "ما تديش num")

    def test_leakage_guard(self):
        nlp.check_split(self.train, self.test)
        with self.assertRaises(ValueError):
            nlp.check_split(self.train, self.test + [self.train[0]])

    def test_unseen_terms(self):
        for m in self.models:
            self.assertNotIn("بلغت", m["tfidf"].vocabulary_)
            self.assertEqual(nlp.explain(m, "زقزقوز")["label"], "abstain")

    def test_dimensions_and_prediction(self):
        r = nlp.explain(self.models[1], nlp.EXAMPLE)
        self.assertEqual((r["shape"],r["nonzero"]), ([1,319],7))
        self.assertAlmostEqual(r["scam_score"], 0.591568, places=4)
        self.assertIn("كود التحقق", r["tfidf"])

    def test_ablation(self):
        texts, y = zip(*self.test)
        for m in self.models:
            self.assertTrue(all(m["tfidf"].transform(texts).getnnz(axis=1)))
            matrix = nlp.confusion_matrix(y,m.predict(texts),labels=nlp.LABELS)
            self.assertEqual(matrix.tolist(), [[6,2],[0,8]])

    def test_teaching_trace(self):
        from math import exp
        r = nlp.explain(self.models[1], nlp.EXAMPLE)
        self.assertEqual(r["word_counts"]["كود"], 1)
        self.assertEqual(len(r["adjacent_pairs"]), 3)
        self.assertEqual(r["unseen_words"], [])
        self.assertAlmostEqual(1/(1+exp(-r["logit"])), r["scam_score"], places=5)
        self.assertIn("بلغت", nlp.explain(self.models[1], nlp.TEST[13][0])["unseen_words"])

    def test_website_unavailable_never_falls_back(self):
        from unittest.mock import patch
        with patch("http.client.HTTPConnection") as conn:
            conn.return_value.request.side_effect = ConnectionRefusedError()
            response = nlp.site_result(nlp.EXAMPLE)
            self.assertNotIn("label", response)
            self.assertIn("3000", response["message"])
            conn.return_value.close.assert_called_once()

    def test_site_invalid_or_interrupted_response_is_not_a_prediction(self):
        from http.client import IncompleteRead
        from unittest.mock import patch
        with patch("http.client.HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps(dict(label="scam", scam_probability=.6,
                                                        model_id="fixture", supporting_terms=[9])).encode()
            self.assertNotIn("label", nlp.site_result(nlp.EXAMPLE))
            response.read.side_effect = IncompleteRead(b"")
            self.assertNotIn("label", nlp.site_result(nlp.EXAMPLE))

    def test_training_pairs(self):
        tokens = ["ابعتلي", "كود", "التحقق"]
        example = nlp.context_examples(tokens)
        self.assertEqual(example["CBOW"], [["ابعتلي", "التحقق"], "كود"])
        self.assertEqual(example["skip_gram"], [["كود", "ابعتلي"], ["كود", "التحقق"]])
        self.assertIsNone(nlp.context_examples(tokens[:2]))

    def test_cosine(self):
        vec = self.models[1]["tfidf"]
        a, b = nlp.EXAMPLE, nlp.TEST[12][0]
        self.assertEqual(nlp.lexical_similarity(vec, a, a), 1)
        self.assertIsNone(nlp.lexical_similarity(vec, "زقزقوز", a))
        self.assertAlmostEqual(nlp.lexical_similarity(vec, a, b),
                               float((vec.transform([a]) @ vec.transform([b]).T)[0, 0]), places=5)

    def test_teaching_attention(self):
        import numpy as np
        out = nlp.attention_example()
        weights = np.array(out["weights"])
        self.assertEqual(weights.shape, (3, 3))
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=2e-6)
        np.testing.assert_allclose(weights @ out["inputs"], out["output"], atol=2e-6)
        self.assertGreater(weights[1,1], weights[1,0])

    def test_context_is_separate(self):
        m = self.models[1]
        before = nlp.explain(m, nlp.EXAMPLE)
        r = nlp.context_trace(m, nlp.EXAMPLE, nlp.TEST[12][0])
        self.assertEqual(before, nlp.explain(m, nlp.EXAMPLE))
        self.assertEqual(r["second"]["label"], "scam")
        self.assertAlmostEqual(r["tfidf_cosine"], 0.776099, places=5)
        self.assertIn("CBOW", r["context_pairs"])
        self.assertEqual(len(r["attention_example"]["tokens"]), 3)

    def test_notebook_context_cells_compile_in_order(self):
        book = json.loads((nlp.ROOT / "nlp.ipynb").read_bytes())
        cells = [c for c in book["cells"] if c["cell_type"] == "code"]
        self.assertEqual([c["id"] for c in cells],
                         ["step-2", "step-4", "step-6", "step-8", "context-demo"])
        for cell in cells:
            source = "".join(cell["source"])
            compile(source, cell["id"], "exec")
        self.assertIn("context_trace(model, text, challenge)", source)

    def test_local_view(self):
        with demo.HTTPServer(("127.0.0.1",0),demo.LocalView) as server:
            server.models, server.dataset = self.models, b"test data"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = "http://127.0.0.1:%s/" % server.server_port
            headers = {"Host":"127.0.0.1:8765"}
            try:
                with http.urlopen(http.Request(url,headers=headers), timeout=4) as response:
                    self.assertIn(b"test data", response.read())
                headers.update({"Content-Type":"application/json","Origin":"http://127.0.0.1:8765"})
                for text in [nlp.EXAMPLE,"هشوفك في الجامعة بعد المحاضرة","زقزقوز"]:
                    data = json.dumps({"text":text}).encode()
                    with http.urlopen(http.Request(url+"score",data,headers),timeout=4) as response:
                        self.assertEqual(json.load(response), [nlp.explain(m,text) for m in self.models])
                headers["Origin"] = "https://example.org"
                with self.assertRaises(HTTPError) as ctx:
                    http.urlopen(http.Request(url+"score",data,headers),timeout=4)
                self.assertEqual(ctx.exception.code,403)
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
