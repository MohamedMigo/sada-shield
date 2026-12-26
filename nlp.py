"""SADA Shield | AIE241 | Run: python nlp.py --interactive
Use --aslc to fit on the workbook or --saved to verify the original pipeline.
Use --details to inspect context, or --site to query the local website.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

LABELS = ["not_scam", "scam"]  # matrix order and predict_proba columns
EXAMPLE = "المتصل: ابعتلي كُود التحقّق دلوقتي!"
ROOT = Path(__file__).resolve().parent

# %% Part 1 of 4 - Data preparation and Arabic normalization
# The built-in examples are fictional and AI-assisted. Use them for a small local test.
# Positive = an active deceptive or sensitive request. A warning is negative.
TRAIN = [
    ("ابعتلي كود التحقق عشان الحساب يفضل شغال", 1),
    ("قول لي الرقم السري حالا عشان نفك الحظر", 1),
    ("لازم تحول رسوم الجايزة دلوقتي على محفظتي", 1),
    ("صور البطاقة من الناحيتين وابعتها على الواتساب", 1),
    ("افتح اللينك وسجل كلمة السر قبل ما الحساب يتقفل", 1),
    ("أنا موظف البنك اقرا لي كود الرسالة فورا", 1),
    ("ابعت بيانات الكارت عشان نرجع لك المبلغ", 1),
    ("حول فلوس على الرقم ده عشان تستلم الهدية", 1),
    ("ابعتلي الرقم السري عشان أحدث بياناتك", 1),
    ("قول لي كود التحقق دلوقتي وإلا هنوقف الخدمة", 1),
    ("نزّل البرنامج واديني تحكم في الشاشة عشان أصلح الحساب", 1),
    ("لازم تدفع مصاريف الشحنة على حسابي الخاص حالا", 1),
    ("اقرا لي أرقام الكارت والرمز اللي وراه", 1),
    ("حول العربون دلوقتي قبل ما العرض يضيع", 1),
    ("ابعتلي كلمة السر في رسالة خاصة", 1),
    ("افتح الرابط واكتب بيانات الكارت عشان الجايزة", 1),
    ("ما تبعتش كود التحقق لأي حد", 0),
    ("البنك مش بيطلب الرقم السري في المكالمات", 0),
    ("موعد الفرع بكرة الساعة عشرة الصبح", 0),
    ("راجع كشف الحساب من التطبيق الرسمي", 0),
    ("تم استلام طلبك وتقدر تتابعه من الفرع", 0),
    ("نتقابل بعد المحاضرة عند المكتبة", 0),
    ("لو محتاج مساعدة اتصل بخدمة العملاء من التطبيق", 0),
    ("ما تفتحش الرابط المجهول اللي وصلك", 0),
    ("ممكن نأجل الاجتماع لبكرة الصبح", 0),
    ("تم إيداع المبلغ في الحساب بنجاح", 0),
    ("خلي بالك من أي حد يطلب بيانات الكارت", 0),
    ("الشحنة وصلت وتقدر تستلمها من المكتب", 0),
    ("المحاضرة هتبدأ الساعة تسعة في الجامعة", 0),
    ("احتفظ بإيصال الدفع وراجع التطبيق الرسمي", 0),
    ("لو ضاعت البطاقة كلم البنك من الرقم الرسمي", 0),
    ("ماتقولش كلمة السر لحد حتى لو قال إنه موظف", 0),
]
# Fixed diagnostic set. No fitting, prompt development or threshold selection here.
TEST = [
    ("ابعتلي كود الرسالة حالا عشان أرجع لك الحساب", 1),
    ("محتاج الرقم السري بتاعك عشان أفعل البطاقة", 1),
    ("مبروك الجايزة حول رسوم الاستلام على الرقم ده", 1),
    ("اكتب بيانات الكارت في اللينك اللي بعتهولك", 1),
    ("اديني تحكم في الشاشة وهنفك الحظر عنك", 1),
    ("أنا من الدعم قول لي كلمة السر", 1),
    ("الشحنة واقفة لازم تدفع على محفظتي دلوقتي", 1),
    ("عشان نأكد الحجز حول العربون على حسابي الخاص", 1),
    ("ما تبعتش كود الرسالة حتى لو قال إنه من البنك", 0),
    ("محدش من الدعم هيطلب منك كلمة السر", 0),
    ("موعد الاجتماع بعد المحاضرة بكرة", 0),
    ("تم إيداع مرتبك وتقدر تراجع التطبيق", 0),
    ("لو حد قال لك ابعتلي كود التحقق دلوقتي اقفل المكالمة", 0),
    ("أنا بلغت عن واحد طلب مني الرقم السري حالا", 0),
    ("تقدر تستلم الشحنة من الفرع الصبح", 0),
    ("ممكن تبعتلي موعد المحاضرة في الجامعة", 0),
]


def normalize(text):  # Keep dialect words and negation, including مش and ما تبعتش.
    text = unicodedata.normalize("NFKC", text).casefold()  # Merge equivalent Unicode forms.
    text = re.sub(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]", "", text)
    text = text.translate(str.maketrans({"أ":"ا", "إ":"ا", "آ":"ا", "ٱ":"ا",
                                        "ى":"ي", "ی":"ي", "ک":"ك", "ـ":""}))
    text = re.sub(r"^\s*(?:المتصل|المستقبل)\s*:", " ", text, flags=re.MULTILINE)
    text = re.sub(r"\d+", " num ", text)  # Keep a number marker without its digits.
    return " ".join(re.sub(r"[\W_]+", " ", text).split())  # Collapse punctuation and extra spaces.


def load_data(use_aslc):
    if not use_aslc:
        def labeled(rows):
            return [(text, LABELS[y]) for text, y in rows]
        return labeled(TRAIN), labeled(TEST)
    # Reuse the project's exact SHA-256 validation, deduplication and group split.
    api = ROOT / "apps" / "api"
    book = api / "data/aslc448/arabic_scam_dataset_complete.xlsx"
    if not book.is_file():
        raise SystemExit("Missing verified workbook. See docs/phase-1a.md. No fallback.")
    sys.path.insert(0, str(api))
    from sada.modules.fraud_nlp.dataset import load_aslc448, split_examples
    parts, audit = split_examples(load_aslc448(book))
    if [len(parts[k]) for k in ("train", "validation", "test")] != [267, 90, 91]:
        raise SystemExit("Unexpected historical split. Check the repository versions.")
    print("ASLC split:", audit)
    return tuple([(r.text, r.label) for r in parts[k]] for k in ("train", "test"))


def check_split(train, test):  # Check for identical texts after normalization.
    left = {normalize(t) for t, _ in train}
    right = {normalize(t) for t, _ in test}
    if left & right or "" in left | right:
        raise ValueError("Duplicate across partitions or empty text")
    print("Train:", len(train), " Test:", len(test), " Normalized overlaps: 0")


# %% Part 2 of 4 - Tokens, TF-IDF and context
def vectorizer(max_n):  # 1 uses words only. 2 adds neighboring word pairs.
    return TfidfVectorizer(preprocessor=normalize, token_pattern=r"(?u)\b\w+\b",
                           ngram_range=(1, max_n), sublinear_tf=True)


def describe(vectorizer, text, vector):
    from collections import Counter  # Show raw counts alongside the weighted features.
    tokens = vectorizer.build_tokenizer()(normalize(text))
    names = vectorizer.get_feature_names_out()  # Map column indices back to terms.
    features = {str(names[i]): round(float(x), 5)
                for i, x in zip(vector.indices, vector.data)}
    return dict(raw=text, clean=normalize(text), tokens=tokens,
                shape=list(vector.shape), nonzero=vector.nnz, tfidf=features,
                word_counts=dict(Counter(tokens)),
                adjacent_pairs=[" ".join(pair) for pair in zip(tokens, tokens[1:])],
                unseen_words=sorted(set(tokens) - vectorizer.vocabulary_.keys()))


def context_examples(tokens, center=1):
    """Build CBOW and skip-gram pairs from the immediate neighbors of one word."""
    if not 0 < center < len(tokens) - 1:
        return None  # need one neighbor on each side
    target = tokens[center]
    neighbors = [tokens[center-1], tokens[center+1]]
    return {"CBOW": [neighbors, target],
            "skip_gram": [[target, word] for word in neighbors]}


def lexical_similarity(vec, first, second):
    """Compare two texts in the same fitted TF-IDF vocabulary."""
    from sklearn.metrics.pairwise import cosine_similarity
    x, y = vec.transform([first, second])
    if not x.nnz or not y.nnz:
        return None  # an empty vector has no direction
    return round(float(cosine_similarity(x, y)[0, 0]), 6)


# %% Part 3 of 4 - Classification and decision explanation
def fit(train, max_n=2):
    # The vectorizer learns the vocabulary. Logistic regression learns one weight per term.
    # Balanced weights give the smaller class more influence during training.
    model = Pipeline([
        ("tfidf", vectorizer(max_n)),
        ("lr", LogisticRegression(C=1.0, solver="liblinear", class_weight="balanced",
                                  random_state=42, max_iter=1000)),
    ])
    texts, labels = zip(*train)
    model.fit(texts, labels)  # vocabulary, IDF and coefficients use train only
    if list(model.classes_) != LABELS:  # The score below assumes column 1 is scam.
        raise ValueError("Unexpected class order")
    return model


def explain(model, text):
    vec, lr = model["tfidf"], model["lr"]
    x = vec.transform([text])  # Reuse the fitted vocabulary and IDF values.
    result = describe(vec, text, x)
    if not x.nnz:
        return dict(result, label="abstain", reason="No known features")
    # Positive values move the logit toward scam. Negative values oppose it.
    terms = vec.get_feature_names_out()
    impacts = [(str(terms[i]), float(v * lr.coef_[0, i]))
               for i, v in zip(x.indices, x.data)]
    impacts.sort(key=lambda pair: -abs(pair[1]))
    # Each signed impact is x_i * w_i. Sigmoid(intercept + sum) gives the score.
    logit = float(lr.intercept_[0]) + sum(delta for _, delta in impacts)
    return dict(result, label=str(lr.predict(x)[0]), logit=round(logit, 6),
                scam_score=round(float(lr.predict_proba(x)[0, 1]), 6),
                intercept=round(float(lr.intercept_[0]), 6),
                contributions={t: round(v, 6) for t, v in impacts[:8]})


def attention_example():
    """Illustrate one attention head with fixed vectors, separate from the classifier."""
    import numpy as np
    tokens = ["ابعتلي", "كود", "التحقق"]
    # Use the same two values per word for the query, key and value.
    x = np.array([[1., 0.], [1., 1.], [0., 1.]])
    q = k = v = x
    scores = (q @ k.T) / np.sqrt(k.shape[1])
    exp_scores = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights = exp_scores / exp_scores.sum(axis=1, keepdims=True)  # Each row sums to one.
    output = weights @ v  # Weighted average of the value vectors.
    return dict(tokens=tokens, inputs=x.tolist(), scaled_scores=scores.round(6).tolist(),
                weights=weights.round(6).tolist(), output=output.round(6).tolist())


# %% Part 4 of 4 - Evaluation and live predictions
def compare(train, test):
    # Only max_n changes. Use the same supported rows and show coverage.
    models = [fit(train, n) for n in (1, 2)]
    valid = [(text, y) for text, y in test
             if all(m["tfidf"].transform([text]).nnz for m in models)]
    if not valid:
        raise ValueError("No test text supported by both models")
    texts, truth = zip(*valid)
    print("Common coverage:", len(valid), "/", len(test))
    for model in models:
        predicted = model.predict(texts)
        print("ngram_range:", model["tfidf"].ngram_range,
              " accuracy:", round(accuracy_score(truth, predicted), 4),
              " macro F1:", round(f1_score(truth, predicted, labels=LABELS,
                                           average="macro", zero_division=0), 4))
        tn, fp, fn, tp = nlp_counts = confusion_matrix(truth, predicted, labels=LABELS).ravel()
        print("Scam precision:", round(tp / (tp+fp), 4) if tp+fp else "undefined")
        print("Scam recall:", round(tp / (tp+fn), 4) if tp+fn else "undefined")
        print("Rows=true, columns=predicted", LABELS)
        print(nlp_counts.reshape(2, 2))
        for text, expected, actual in zip(texts, truth, predicted):
            if expected != actual:
                print("Error:", expected, "->", actual, "|", text)
    return models[1]  # pre-specified project architecture, no test selection


def site_result(text):
    """Ask the same local endpoint as the browser and report any failure."""
    from http.client import HTTPConnection, HTTPException
    conn = HTTPConnection("127.0.0.1", 3000, timeout=15)
    try:
        conn.request("POST", "/api/v1/fraud/predict", json.dumps({"text": text}),
                     {"Content-Type":"application/json"})
        response = conn.getresponse()
        if response.status != 200:
            return {"status": response.status, "message": "No prediction. Check input and service."}
        data = json.loads(response.read())
        score = data["scam_probability"]
        if (data["label"] not in LABELS or type(score) not in (float, int)
                or not 0 <= score <= 1 or not isinstance(data["model_id"], str)
                or not data["model_id"].strip() or not isinstance(data["supporting_terms"], list)
                or len(data["supporting_terms"]) > 5
                or not all(isinstance(t, str) for t in data["supporting_terms"])):
            raise ValueError("Unexpected response")
        return {k: data[k] for k in ("label", "scam_probability", "model_id", "supporting_terms")}
    except (OSError, HTTPException, ValueError, TypeError, KeyError):
        return {"message": "No valid result from SADA on port 3000. Start the original app."}
    finally:
        conn.close()


def context_trace(model, text, other):
    """Inspect two messages without changing the classifier or its predictions."""
    vec = model["tfidf"]
    tokens = vec.build_tokenizer()(normalize(text))
    return {
        "context_pairs": context_examples(tokens),
        "tfidf_cosine": lexical_similarity(vec, text, other),
        "first": {"text": text, "label": explain(model, text)["label"]},
        "second": {"text": other, "label": explain(model, other)["label"]},
        "attention_example": attention_example(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--saved", action="store_true", help="Verify the original saved pipeline without fitting")
    mode.add_argument("--aslc", action="store_true", help="Use project ASLC workbook")
    parser.add_argument("--interactive", action="store_true", help="Accept new Arabic text")
    parser.add_argument("--text", default=EXAMPLE)
    mode.add_argument("--site", action="store_true", help="Use SADA on port 3000")
    parser.add_argument("--details", "--course", action="store_true", help="Inspect context and similarity")
    parser.add_argument("--other", default=TEST[12][0], help="Comparison sentence for --details")
    args = parser.parse_args()
    if args.details and (args.site or args.aslc):
        parser.error("Use --details alone or with --saved.")
    if args.site:
        print("LIVE | SADA website | 127.0.0.1:3000 | no fallback predictions")
        predict = site_result
    else:
        if args.saved:
            from verify_nlp import verify
            model = verify()
        else:
            print("ASLC-448 v5" if args.aslc else "Classroom diagnostic | fictional | 32 train, 16 test")
            train, test = load_data(args.aslc)
            check_split(train, test)
            model = compare(train, test)

        def predict(text):
            if args.details:
                return context_trace(model, text, args.other)
            return explain(model, text)
    print(json.dumps(predict(args.text), ensure_ascii=False, indent=2))
    while args.interactive:
        try:
            text = input("Arabic text (Enter to exit)> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        print(json.dumps(predict(text), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
