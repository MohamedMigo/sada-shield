from fastapi import APIRouter, Header, HTTPException, Request, Response

from sada.schemas import ApiError
from .contracts import Accepted, Analysis, Correction, Profile
from .uploads import BINARY_BODY


def bearer(value):
    if not value or not value.startswith("Bearer ") or not value[7:]:
        raise HTTPException(401, "Analysis access token required.")
    return value[7:]


def audio_router(jobs):
    router = APIRouter(prefix="/api/v1/audio/analyses", tags=["audio"],
                       responses={503: {"model": ApiError, "description": "Job storage unavailable"}})
    access_errors = {401: {"model": ApiError, "description": "Analysis token required"},
                     404: {"model": ApiError, "description": "Job inaccessible or expired"}}

    @router.post("", operation_id="submitAudio", status_code=202, response_model=Accepted, openapi_extra=BINARY_BODY,
                 responses={413: {"model": ApiError}, 415: {"model": ApiError}, 422: {"model": ApiError},
                            429: {"model": ApiError}})
    async def submit(request: Request, response: Response, profile: Profile = 'configured'):
        response.headers["Cache-Control"] = "no-store"
        return await jobs.submit(request, profile)

    @router.get("/{job_id}", operation_id="getAudioAnalysis", response_model=Analysis, responses=access_errors)
    async def get(job_id: str, response: Response, authorization: str | None = Header(None)):
        response.headers["Cache-Control"] = "no-store"
        return jobs.status(job_id, bearer(authorization))

    @router.put("/{job_id}/transcript", operation_id="correctTranscript", status_code=202, response_model=Analysis,
                responses={**access_errors, 400: {"model": ApiError}, 409: {"model": ApiError}, 429: {"model": ApiError}})
    async def correct(job_id: str, edit: Correction, response: Response, authorization: str | None = Header(None)):
        response.headers["Cache-Control"] = "no-store"
        return jobs.correct(job_id, bearer(authorization), edit)

    return router
