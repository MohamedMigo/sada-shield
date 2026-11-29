from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response

from sada.schemas import ApiError, FraudPrediction, FraudText
from .model import ModelUnavailable, load_model, predict_text
from .preprocessing import contains_arabic, normalize_arabic


def fraud_router(model_path: Path) -> APIRouter:
    router = APIRouter(prefix="/api/v1/fraud", tags=["fraud"])

    @lru_cache(maxsize=1)
    def fitted_model():
        return load_model(model_path)

    @router.post(
        "/predict", operation_id="predictFraud", response_model=FraudPrediction,
        responses={400: {"model": ApiError, "description": "Unsupported transcript"},
                   503: {"model": ApiError, "description": "Trained baseline unavailable"}},
    )
    def predict(payload: FraudText, response: Response) -> FraudPrediction:
        if not contains_arabic(normalize_arabic(payload.text)):
            raise HTTPException(400, "Enter a transcript containing Arabic words.")
        try:
            result = predict_text(fitted_model(), payload.text)
        except ModelUnavailable as error:
            raise HTTPException(503, str(error)) from error
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        response.headers["Cache-Control"] = "no-store"
        return FraudPrediction.model_validate(result)

    return router
