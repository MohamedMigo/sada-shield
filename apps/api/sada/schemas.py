from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthBase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service: Literal["sada-api"]


class Healthy(HealthBase):
    status: Literal["healthy"]
    database: Literal["reachable"]


class Degraded(HealthBase):
    status: Literal["degraded"]
    database: Literal["unavailable"]


class FraudText(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=8000)


class FraudPrediction(BaseModel):
    label: Literal["scam", "not_scam"]
    scam_probability: float = Field(ge=0, le=1)
    supporting_terms: list[str] = Field(max_length=5)
    model_id: str


class ApiError(BaseModel):
    detail: str
