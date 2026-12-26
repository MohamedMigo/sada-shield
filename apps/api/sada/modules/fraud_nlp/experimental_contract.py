"""The pinned optional classifier contract, shared by audio jobs and text analysis."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .camel_infer import MODEL, REVISION, THRESHOLD


class ExperimentalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    execution: Literal["live","kaggle_batch","local_cache"] = "live"
    model: str
    revision: str
    label: Literal["scam","not_scam"]
    score: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    processing_s: float = Field(ge=0)
    text_sha256: str = Field(pattern="^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def verified(self):
        if ((self.model,self.revision,self.threshold) != (MODEL,REVISION,THRESHOLD)
                or self.label != ("scam" if self.score >= THRESHOLD else "not_scam")):
            raise ValueError("Invalid experimental revision, threshold or decision.")
        return self
