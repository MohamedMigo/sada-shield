import asyncio
import sqlite3
from contextlib import asynccontextmanager, closing, suppress
from pathlib import Path

from fastapi import FastAPI, Response, status
from fastapi.responses import JSONResponse

from .audio.jobs import AudioJobs
from .audio.live import Live, live_router
from .audio.providers import KINDS, configured, settings
from .audio.routes import audio_router
from .config import database_path, fraud_model_path
from .audio.demo import Demo, demo_router
from .modules.fraud_nlp.routes import fraud_router
from .schemas import Degraded, Healthy


def create_app(db_path: Path | None = None, model_path: Path | None = None, *, providers=None, demo=None, startup_warmup=None) -> FastAPI:
    path = db_path if db_path is not None else database_path()
    model_path = model_path or fraud_model_path()
    config = settings()
    live = Live(config, model_path)
    jobs = AudioJobs(path, model_path, providers or {stage: configured(stage, config) for stage in KINDS}, demo)

    async def expire():
        while True:
            await asyncio.sleep(60)
            with suppress(OSError, sqlite3.Error):
                jobs.store.purge()
            await live.release()

    @asynccontextmanager
    async def lifespan(app):
        timer = asyncio.create_task(expire())
        try:
            if startup_warmup is not None:
                await startup_warmup(live)
            yield
        finally:
            timer.cancel()
            with suppress(asyncio.CancelledError):
                await timer
            await jobs.drain()
            await live.release(shutdown=True)

    app = FastAPI(
        title="SADA Shield API",
        version="0.1.0",
        description="Service health, Arabic transcript fraud classification and audio analysis jobs.",
        lifespan=lifespan,
    )
    # Uploaded Advanced Demo recordings retain their exact-identity batch path.
    # Opted-in text comparison and microphone analysis share one verified worker.
    app.include_router(fraud_router(model_path, demo.config if demo else config,
                                    slot=live.slot, local_camel=live.engines["camel"] if live.camel else None))
    app.include_router(demo_router(demo))
    app.include_router(audio_router(jobs))
    app.include_router(live_router(live))

    @app.exception_handler(sqlite3.Error)
    async def job_storage_unavailable(request, exc):
        return JSONResponse(status_code=503, content={"detail": "Analysis storage is unavailable."},
                            headers={"Cache-Control": "no-store"})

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
