"""SADA Shield | AIE241 | Run: python nlp.py --interactive
Use --aslc in the project root for the verified workbook and original split.
Default = small authored classroom experiment. No downloads or model writes.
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

# %% 1. DATA + NORMALIZATION | إيه اللي بندخله للموديل وإيه اللي بنشيله؟
# Fictional, AI-authored examples. Never treat this as field evaluation.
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


def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]", "", text)
    text = text.translate(str.maketrans({"أ":"ا", "إ":"ا", "آ":"ا", "ٱ":"ا",
                                        "ى":"ي", "ی":"ي", "ک":"ك", "ـ":""}))
    text = re.sub(r"^\s*(?:المتصل|المستقبل)\s*:", " ", text, flags=re.MULTILINE)
    text = re.sub(r"\d+", " num ", text)
    return " ".join(re.sub(r"[\W_]+", " ", text).split())  # keep negation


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


def check_split(train, test):
    left = {normalize(t) for t, _ in train}
    right = {normalize(t) for t, _ in test}
    if left & right or "" in left | right:
        raise ValueError("Duplicate across partitions or empty text")
    print("Train:", len(train), " Test:", len(test), " Normalized overlaps: 0")


# %% 2. REPRESENTATION | بنحوّل الكلام لأرقام إزاي؟
def vectorizer(max_n):
    return TfidfVectorizer(preprocessor=normalize, token_pattern=r"(?u)\b\w+\b",
                           ngram_range=(1, max_n), sublinear_tf=True)


def describe(vectorizer, text, vector):
    # Each nonzero column corresponds to a known unigram or bigram.
    tokens = vectorizer.build_tokenizer()(normalize(text))
    names = vectorizer.get_feature_names_out()
    features = {str(names[i]): round(float(x), 5)
                for i, x in zip(vector.indices, vector.data)}
    return dict(raw=text, clean=normalize(text), tokens=tokens,
                shape=list(vector.shape), nonzero=vector.nnz, tfidf=features)


# %% 3. CLASSIFICATION | ليه الموديل اختار النتيجة دي؟
def fit(train, max_n=2):
    model = Pipeline([
        ("tfidf", vectorizer(max_n)),
        ("lr", LogisticRegression(C=1.0, solver="liblinear", class_weight="balanced",
                                  random_state=42, max_iter=1000)),
    ])
    texts, labels = zip(*train)
    model.fit(texts, labels)  # vocabulary, IDF and coefficients use train only
    if list(model.classes_) != LABELS:
        raise ValueError("Unexpected class order")
    return model


def explain(model, text):
    vec, lr = model["tfidf"], model["lr"]
    x = vec.transform([text])
    result = describe(vec, text, x)
    if not x.nnz:
        return dict(result, label="abstain", reason="No known features")
    # Positive values move the logit toward scam. Negative values oppose it.
    terms = vec.get_feature_names_out()
    impacts = [(str(terms[i]), float(v * lr.coef_[0, i]))
               for i, v in zip(x.indices, x.data)]
    impacts.sort(key=lambda pair: -abs(pair[1]))
    return dict(result, label=str(lr.predict(x)[0]),
                scam_score=round(float(lr.predict_proba(x)[0, 1]), 6),
                intercept=round(float(lr.intercept_[0]), 6),
                contributions={t: round(v, 6) for t, v in impacts[:8]})


# %% 4. EVALUATION + LIVE INPUT | هنقارن بعدل ونعرض الأخطاء إزاي؟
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
        print("Rows=true, columns=predicted", LABELS)
        print(confusion_matrix(truth, predicted, labels=LABELS))
        for text, expected, actual in zip(texts, truth, predicted):
            if expected != actual:
                print("Error:", expected, "->", actual, "|", text)
    return models[1]  # pre-specified project architecture, no test selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aslc", action="store_true", help="Use project ASLC workbook")
    parser.add_argument("--interactive", action="store_true", help="Accept new Arabic text")
    parser.add_argument("--text", default=EXAMPLE)
    args = parser.parse_args()
    print("ASLC-448 v5" if args.aslc else "Classroom diagnostic | fictional | 32 train, 16 test")
    train, test = load_data(args.aslc)
    check_split(train, test)
    model = compare(train, test)
    print(json.dumps(explain(model, args.text), ensure_ascii=False, indent=2))
    while args.interactive:
        try:
            text = input("Arabic text (Enter to exit)> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            break
        print(json.dumps(explain(model, text), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
