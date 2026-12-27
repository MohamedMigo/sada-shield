from typing import Generic, Literal, TypeVar

from sada.modules.fraud_nlp.context_nlp import Advisory
from pydantic import BaseModel, ConfigDict, Field, computed_field, model_validator

from sada.schemas import FraudPrediction, FraudText
from sada.modules.fraud_nlp.experimental_contract import ExperimentalResult

Profile = Literal["configured", "live_local", "advanced_demo"]

Status = Literal["queued", "running", "succeeded", "needs_review", "unavailable", "failed"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Measurement(StrictModel):
    execution: Literal["live","kaggle_batch"] = "live"
    model: str = Field(min_length=1, max_length=120)
    revision: str = Field(min_length=1, max_length=120)
    processing_s: float = Field(ge=0)


class SpeechResult(Measurement):
    text: str = Field(max_length=80_000)
    language: Literal["ar"]


class VoiceResult(Measurement):
    label: Literal["spoof", "bonafide"]
    bonafide_logit: float
    spoof_logit: float
    observed_s: float = Field(gt=0, le=4.0375)

    @model_validator(mode="after")
    def check_decision(self):
        expected = "bonafide" if self.bonafide_logit > self.spoof_logit else "spoof"
        if self.label != expected:
            raise ValueError("Detector decision differs from its class logits.")
        return self


class TextResult(FraudPrediction):
    transcript_revision: int
    processing_s: float = Field(ge=0)


T = TypeVar("T")


class Stage(StrictModel, Generic[T]):
    status: Status = "queued"
    detail: str | None = None
    result: T | None = None


class Analysis(StrictModel):
    advisory: Advisory | None = None
    id: str
    duration_s: float
    audio_sha256: str
    profile: Profile = "configured"
    comparison: ExperimentalResult | None = None
    asr: Stage[SpeechResult] = Field(default_factory=Stage[SpeechResult])
    authenticity: Stage[VoiceResult] = Field(default_factory=Stage[VoiceResult])
    fraud: Stage[TextResult] = Field(default_factory=Stage[TextResult])
    transcript: str = ""
    transcript_revision: int = 0
    transcript_source: Literal["machine", "analyst"] | None = None

    @computed_field
    @property
    def completed_stages(self) -> int:
        return sum(s.status not in {"queued", "running"} for s in (self.asr, self.authenticity, self.fraud))


class Accepted(StrictModel):
    job: Analysis
    access_token: str


class Correction(FraudText):
    base_revision: int = Field(ge=0)
