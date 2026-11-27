import os
from pathlib import Path

from dotenv import dotenv_values

API_ROOT = Path(__file__).resolve().parents[1]


def database_path() -> Path:
    local = dotenv_values(API_ROOT / ".env")
    value = os.environ.get("SADA_DATABASE_PATH", local.get("SADA_DATABASE_PATH"))
    return API_ROOT / (value or "data/sada.sqlite3")
