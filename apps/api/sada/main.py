import sqlite3
from contextlib import closing
from pathlib import Path

from fastapi import FastAPI, Response, status
from fastapi.responses import JSONResponse

from .config import database_path, fraud_model_path
from .modules.fraud_nlp.routes import fraud_router
from .schemas import Degraded, Healthy


def create_app(db_path: Path | None = None, model_path: Path | None = None) -> FastAPI:
    app = FastAPI(
        title="SADA Shield API",
        version="0.1.0",
        description="Local service health and Arabic transcript fraud classification.",
    )
    path = db_path if db_path is not None else database_path()
    app.include_router(fraud_router(model_path or fraud_model_path()))

    @app.get(
        "/api/v1/health",
        operation_id="getHealth",
        response_model=Healthy,
        responses={503: {"model": Degraded, "description": "SQLite unavailable"}},
        tags=["system"],
    )
    def get_health(response: Response) -> Healthy | JSONResponse:
        """Check whether the configured SQLite database can be opened and read."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(path, timeout=1.0)) as connection:
                connection.execute("SELECT count(*) FROM sqlite_schema").fetchone()
        except (OSError, sqlite3.Error):
            degraded = Degraded(service="sada-api", status="degraded", database="unavailable")
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content=degraded.model_dump(),
                headers={"Cache-Control": "no-store"},
            )
        response.headers["Cache-Control"] = "no-store"
        return Healthy(service="sada-api", status="healthy", database="reachable")

    return app


app = create_app()
