"""Replay the historical benchmark with the pinned original files. No fit or model writes."""
from hashlib import sha256
import sys

import joblib

import nlp


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    api = nlp.ROOT / "apps/api"
    sys.path.insert(0, str(api))
    from sada.modules.fraud_nlp.dataset import load_aslc448, split_examples, WORKBOOK_SHA256
    from sada.modules.fraud_nlp.preprocessing import normalize_arabic
    from sada.modules.fraud_nlp.model import load_model
    from sada.modules.fraud_nlp.explorer import explain_text
    from sada.modules.fraud_nlp.train import evaluate
    from scripts.demo import BASELINE

    path = api / "data/models/fraud-baseline.joblib"
    book = api / "data/aslc448/arabic_scam_dataset_complete.xlsx"
    if not path.is_file() or not book.is_file():
        raise SystemExit("Original artifacts required. See README-NLP.md for paths. No fallback.")
    require(sha256(path.read_bytes()).hexdigest() == BASELINE, "Untrusted model")
    rows = load_aslc448(book)
    parts, audit = split_examples(rows)
    model = load_model(path)
    report = joblib.load(path)["report"]
    require(report["dataset_sha256"] == WORKBOOK_SHA256 and report["split"] == audit,
            "Different dataset or partition procedure")
    require({name: [r.id for r in group] for name, group in parts.items()} == report["split_ids"],
            "Historical split IDs differ")
    train, test = nlp.load_data(True)
    nlp.check_split(train, test)
    for group, pairs in (("train", train), ("test", test)):
        require([(r.text, r.label) for r in parts[group]] == pairs, "Classroom loader mismatch")
    analyzer = nlp.vectorizer(2).build_analyzer()
    for r in rows:
        require(nlp.normalize(r.text) == normalize_arabic(r.text), "Different normalization")
        a, b = nlp.explain(model, r.text), explain_text(model, r.text)
        require(a["tokens"] == b.tokens and analyzer(r.text) == b.unigrams + b.bigrams,
                "Different analyzer output")
        require(a["shape"] == [1, b.dimensions] and a["tfidf"] == {t.term: round(t.tfidf, 5) for t in b.active},
                "Different TF-IDF vector")
        if b.prediction is None:
            require(a["label"] == "abstain", "Different abstention")
            continue
        require(a["label"] == b.prediction.label and
                a["scam_score"] == round(b.prediction.scam_probability, 6), "Different prediction")
        weights = {t.term: round(t.contribution, 6) for t in b.active}
        require(all(weights[k] == v for k,v in a["contributions"].items()) and
                abs(sum(t.contribution for t in b.active) + b.intercept - b.decision) < 1e-9,
                "Linear contributions do not reconstruct the original decision")
    print("Verified", len(rows), "rows. Vocabulary", len(model["tfidf"].vocabulary_))
    for group in ("validation", "test"):
        stats = evaluate(model, parts[group])
        require(stats == report[group], "Saved evaluation does not reproduce")
        print(group, stats)
    return model


if __name__ == "__main__":
    verify()
