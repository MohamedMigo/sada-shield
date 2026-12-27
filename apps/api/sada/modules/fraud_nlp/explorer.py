"""Read-only inspection of the very same fitted pipeline used by /predict."""
from collections import Counter
from time import perf_counter
from typing import Literal

from pydantic import BaseModel, ConfigDict
from sklearn.pipeline import Pipeline

from sada.schemas import FraudPrediction
from .context_nlp import Advisory, analyze_context, decide, lexical
from .model import MODEL_ID, predict_text


class Term(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    index: int
    term: str
    count: int
    idf: float
    tfidf: float
    coefficient: float
    contribution: float


class Explanation(BaseModel):
    advisory: Advisory | None = None
    model_config = ConfigDict(allow_inf_nan=False)
    model_id: str
    original: str
    normalized: str
    tokens: list[str]
    unigrams: list[str]
    bigrams: list[str]
    dimensions: int
    active: list[Term]
    intercept: float
    decision: float | None
    threshold: float
    status: Literal["classified", "abstained"]
    prediction: FraudPrediction | None


def explain_text(pipeline: Pipeline, text: str) -> Explanation:
    vec, lr = pipeline["tfidf"], pipeline["lr"]
    normalized = vec.build_preprocessor()(text)
    tokens = vec.build_tokenizer()(normalized)
    terms = vec.build_analyzer()(text)
    counts = Counter(terms)
    x = vec.transform([text])
    names = vec.get_feature_names_out()
    idf = vec.idf_
    active = []
    for i, value in zip(x.indices, x.data):
        name = str(names[i])
        weight = float(lr.coef_[0, i])
        active.append(Term(index=int(i), term=name, count=counts[name], idf=float(idf[i]),
                           tfidf=float(value), coefficient=weight, contribution=float(value * weight)))
    active.sort(key=lambda item: (-abs(item.contribution), item.index))
    # A zero vector has no linguistic evidence. Preserve the application's abstention.
    start = perf_counter()
    prediction = FraudPrediction(**predict_text(pipeline, text)) if active else None
    details = lexical(pipeline, text, prediction, perf_counter()-start if active else None)
    return Explanation(
        advisory=decide(analyze_context(text), details),
        model_id=MODEL_ID, original=text, normalized=normalized, tokens=tokens,
        unigrams=[s for s in terms if " " not in s], bigrams=[s for s in terms if " " in s],
        dimensions=x.shape[1], active=active, intercept=float(lr.intercept_[0]),
        decision=float(lr.decision_function(x)[0]) if active else None, threshold=0.5,
        status="classified" if active else "abstained",
        prediction=prediction,
    )
