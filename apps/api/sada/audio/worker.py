import asyncio
from hmac import compare_digest

from fastapi import FastAPI, Header, HTTPException, Request, Response

from .contracts import SpeechResult, VoiceResult
from .providers import ProcessProvider, Unavailable, settings
from .uploads import BINARY_BODY, receive_audio
from sada.schemas import FraudText
from sada.modules.fraud_nlp import experimental


def create_worker(config=None, providers=None):
    config = settings() if config is None else config
    providers = providers or {stage: ProcessProvider(stage, config, gpu=True) for stage in ("asr", "authenticity")}
    app = FastAPI(title="SADA private inference worker", version="1")
    slots = {stage: asyncio.Lock() for stage in providers}

    def authenticate(authorization):
        token = config.get("SADA_WORKER_TOKEN")
        if not token or not compare_digest((authorization or "").encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "Worker authentication required.")

    camel_slot = asyncio.Lock()

    @app.post("/worker/v1/camel", response_model=experimental.ExperimentalResult)
    async def camel(payload: FraudText, response: Response, authorization: str | None = Header(None)):
        authenticate(authorization)
        if camel_slot.locked():
            raise HTTPException(429, "Classifier is busy.")
        async with camel_slot:
            response.headers["Cache-Control"] = "no-store"
            try:
                return await asyncio.to_thread(experimental.process, config, payload.text)
            except Unavailable as exc:
                raise HTTPException(503, "Experimental classifier unavailable.") from exc
            except Exception as exc:
                raise HTTPException(502, "Classifier verification or inference failed.") from exc

    async def run(stage, request, response, authorization):
        authenticate(authorization)
        if slots[stage].locked():
            raise HTTPException(429, "Worker is busy.")
        async with slots[stage], receive_audio(request) as (path, digest, _):
            if digest != request.headers.get("X-Audio-SHA256"):
                raise HTTPException(422, "Input fingerprint mismatch.")
            try:
                result = await asyncio.to_thread(providers[stage].infer, path, digest)
            except Unavailable as exc:
                raise HTTPException(503, str(exc)) from exc
            except Exception as exc:
                raise HTTPException(502, "Inference failed.") from exc
            response.headers.update({"X-Audio-SHA256": digest, "Cache-Control": "no-store"})
            return result

    @app.post("/worker/v1/asr", response_model=SpeechResult, openapi_extra=BINARY_BODY)
    async def asr(request: Request, response: Response, authorization: str | None = Header(None)):
        return await run("asr", request, response, authorization)

    @app.post("/worker/v1/authenticity", response_model=VoiceResult, openapi_extra=BINARY_BODY)
    async def authenticity(request: Request, response: Response, authorization: str | None = Header(None)):
        return await run("authenticity", request, response, authorization)

    return app


app = create_worker()
