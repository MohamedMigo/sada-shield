"""Fit, persist and serve a single versioned scikit-learn pipeline."""

import os
import tempfile
from pathlib import Path

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .preprocessing import normalize_arabic

MODEL_ID = "aslc448-v5-tfidf-lr-v1"


class ModelUnavailable(Exception):
    pass


def new_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=normalize_arabic, ngram_range=(1, 2), sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )),
        ("lr", LogisticRegression(
            solver="liblinear", class_weight="balanced", C=1.0, random_state=42, max_iter=1000,
        )),
    ])


def save_model(path: Path, pipeline: Pipeline, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_id": MODEL_ID, "sklearn": sklearn.__version__, "pipeline": pipeline, "report": report}
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        pending = Path(file.name)
    try:
        joblib.dump(payload, pending, compress=3)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def load_model(path: Path) -> Pipeline:
    # joblib artifacts are executable Python serialization. Only the operator controls this path.
    try:
        payload = joblib.load(path)
        if payload["model_id"] != MODEL_ID or payload["sklearn"] != sklearn.__version__:
            raise ValueError("Incompatible model version")
        pipeline = payload["pipeline"]
        check_is_fitted(pipeline["tfidf"])
        check_is_fitted(pipeline["lr"])
        if list(pipeline.classes_) != ["not_scam", "scam"]:
            raise ValueError("Unexpected model classes")
        if pipeline["lr"].n_features_in_ != len(pipeline["tfidf"].vocabulary_):
            raise ValueError("Inconsistent feature dimensions")
    except Exception as error:
        raise ModelUnavailable("Trained fraud baseline unavailable.") from error
    return pipeline


def predict_text(pipeline: Pipeline, text: str) -> dict:
    vectorizer = pipeline["tfidf"]
    classifier = pipeline["lr"]
    vector = vectorizer.transform([text])
    if vector.nnz == 0:
        raise ValueError("The transcript contains no terms recognized by this baseline.")
    probability = float(classifier.predict_proba(vector)[0, 1])
    label = str(classifier.predict(vector)[0])
    # Binary sklearn coefficients point toward classes_[1]; reverse the sign for classes_[0].
    direction = 1 if label == "scam" else -1
    contributions = direction * vector.data * classifier.coef_[0, vector.indices]
    terms = vectorizer.get_feature_names_out()
    ranked = sorted(zip(contributions, vector.indices), key=lambda pair: (-pair[0], pair[1]))
    evidence = [str(terms[index]) for weight, index in ranked if weight > 0][:5]
    return {"label": label, "scam_probability": probability, "supporting_terms": evidence, "model_id": MODEL_ID}
