from typing import Literal

from pydantic import BaseModel, ConfigDict


class HealthBase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service: Literal["sada-api"]


class Healthy(HealthBase):
    status: Literal["healthy"]
    database: Literal["reachable"]


class Degraded(HealthBase):
    status: Literal["degraded"]
    database: Literal["unavailable"]
