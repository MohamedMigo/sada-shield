import os
from pathlib import Path

from dotenv import dotenv_values

API_ROOT = Path(__file__).resolve().parents[1]


def _configured_path(key: str, default: str) -> Path:
    local = dotenv_values(API_ROOT / ".env")
    value = os.environ.get(key, local.get(key))
    return API_ROOT / (value or default)


def database_path() -> Path:
    return _configured_path("SADA_DATABASE_PATH", "data/sada.sqlite3")


def fraud_model_path() -> Path:
    return _configured_path("SADA_FRAUD_MODEL_PATH", "data/models/fraud-baseline.joblib")
