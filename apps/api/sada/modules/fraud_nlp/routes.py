import asyncio
from time import perf_counter
from functools import lru_cache
from pathlib import Path
import httpx

from fastapi import APIRouter, HTTPException, Response, Header

from sada.schemas import ApiError, FraudPrediction, FraudText
from .context_nlp import Advisory, analyze_context, assess, decide, lexical
from .explorer import Explanation, explain_text
from .model import ModelUnavailable, load_model, predict_text
from .preprocessing import contains_arabic, normalize_arabic
from .experimental import ExperimentalResult, compare
from sada.audio.providers import Unavailable


class AssessedPrediction(FraudPrediction):
    advisory: Advisory | None = None


class Compared(ExperimentalResult):
    advisory: Advisory


def fraud_router(model_path: Path, config=None, *, local_camel=None, slot=None) -> APIRouter:
    router = APIRouter(prefix="/api/v1/fraud", tags=["fraud"])

    @lru_cache(maxsize=1)
    def fitted_model():
        return load_model(model_path)

    @router.post(
        "/predict", operation_id="predictFraud", response_model=AssessedPrediction, response_model_exclude_none=True,
        responses={400: {"model": ApiError, "description": "Unsupported transcript"},
                   503: {"model": ApiError, "description": "Trained baseline unavailable"}},
    )
    def predict(payload: FraudText, response: Response, x_sada_context: bool = Header(False)):
        response.headers["Vary"] = "X-SADA-Context"
        if not contains_arabic(normalize_arabic(payload.text)):
            raise HTTPException(400, "Enter a transcript containing Arabic words.")
        try:
            pipeline = fitted_model()
            start = perf_counter()
            result = predict_text(pipeline, payload.text)
            elapsed = perf_counter() - start
        except ModelUnavailable as error:
            raise HTTPException(503, str(error)) from error
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        response.headers["Cache-Control"] = "no-store"
        prediction = AssessedPrediction(**result)
        if x_sada_context:
            details = lexical(pipeline, payload.text, prediction, elapsed)
            prediction.advisory = decide(analyze_context(payload.text), details)
        return prediction

    @router.post("/explain", operation_id="explainFraud", response_model=Explanation,
                 responses={400: {"model": ApiError}, 503: {"model": ApiError}})
    def explain(payload: FraudText, response: Response) -> Explanation:
        headers = {"Cache-Control": "no-store"}
        if not contains_arabic(normalize_arabic(payload.text)):
            raise HTTPException(400, "Enter a transcript containing Arabic words.", headers=headers)
        response.headers["Cache-Control"] = "no-store"
        try:
            return explain_text(fitted_model(), payload.text)
        except ModelUnavailable as error:
            raise HTTPException(503, str(error), headers=headers) from error

    @router.post("/assessment", operation_id="assessContext", response_model=Advisory,
                 responses={400: {"model": ApiError}})
    def assessment(payload: FraudText, response: Response):
        response.headers["Cache-Control"] = "no-store"
        if not contains_arabic(normalize_arabic(payload.text)):
            raise HTTPException(400, "Enter a transcript containing Arabic words.")
        return assess(payload.text, fitted_model)

    @router.post("/experimental", operation_id="compareCamel", response_model=Compared,
                 responses={400: {"model": ApiError}, 429: {"model": ApiError}, 503: {"model": ApiError}})
    async def experimental(payload: FraudText, response: Response):
        if not contains_arabic(normalize_arabic(payload.text)):
            raise HTTPException(400, "Enter a transcript containing Arabic words.")
        response.headers["Cache-Control"] = "no-store"
        try:
            if local_camel is not None:
                # Never fall back to a batch match on local model failure.
                gate = slot or asyncio.Lock()
                if gate.locked():
                    raise HTTPException(429, "Local engine busy. Retry after the current window.")
                async with gate:
                    result = (await asyncio.to_thread(local_camel.invoke, payload.text))[0]
            else:
                result = await asyncio.to_thread(compare, config or {}, payload.text)
            advisory = await asyncio.to_thread(assess, payload.text, fitted_model, result)
            return Compared(**result.model_dump(), advisory=advisory)
        except (Unavailable, httpx.HTTPError, ValueError) as exc:
            raise HTTPException(503, "No verified CAMeLBERT result. Check the optional private worker.",
                                headers={"Cache-Control":"no-store"}) from exc

    return router
