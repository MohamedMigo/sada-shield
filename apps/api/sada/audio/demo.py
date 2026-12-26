"""Single public FLEURS sample and operator-pinned private product results."""
from hashlib import sha256

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel

from sada.modules.fraud_nlp.experimental import compare
from .providers import Batch, Unavailable

AUDIO = "40d979a6239fc08951f387c671fb5fc46fffdc5df823ed1dbdb809bc75e26620"
TEXT = "366f84fddd72fc11c5aaaacd36b312c0b6d03444c80db045e54e0dda1e697f81"
PINS = {
    "asr": ("small", AUDIO, "0b9c07c352a0212758875ae3f290a2a543426f8539bdc48e874222adb438546f"),
    "authenticity": ("aradf", AUDIO, "81e046cd40534f1ab82908aa222e9b637ada484a7d1ba8d23ea2eb0950079276"),
    "camel": ("camel", TEXT, "ceef2f0ac7c692586e748529885f4d7492e0f44011ae8209be41a2916610c8f6"),
}


class Availability(BaseModel):
    live_local: bool
    advanced_demo: bool
    sample: bool


class Demo:
    def __init__(self, data):
        self.sample_path = data / "phase-2a/samples/human-0.wav"
        self.config = {}
        for stage, (name, identity, pin) in PINS.items():
            prefix = "SADA_" + stage.upper()
            self.config[prefix + "_PROVIDER"] = "batch"
            self.config[prefix + "_BATCH"] = str(data / f"sada-{name}-{identity}.json")
            self.config[prefix + "_BATCH_SHA256"] = pin
        self.providers = {stage: Batch(stage, self.config) for stage in ("asr", "authenticity")}

    def sample(self):
        try:
            if self.sample_path.is_symlink() or self.sample_path.stat().st_size != 522298:
                raise ValueError()
            raw = self.sample_path.read_bytes()
            if sha256(raw).hexdigest() != AUDIO:
                raise ValueError()
            return raw
        except (OSError, ValueError) as exc:
            raise Unavailable("Verified FLEURS sample unavailable.") from exc

    def comparison(self, text):
        if sha256(text.encode()).hexdigest() != TEXT:
            return None
        return compare(self.config, text)

    def verify(self):
        speech = self.providers["asr"].infer(None, AUDIO)
        self.providers["authenticity"].infer(None, AUDIO)
        if self.comparison(speech.text) is None:
            raise Unavailable("The saved transcript does not match the comparison input.")


def demo_router(demo):
    router = APIRouter(prefix="/api/v1/audio", tags=["audio"])

    @router.get("/profiles", operation_id="getAudioProfiles")
    def profiles(response: Response) -> Availability:
        response.headers["Cache-Control"] = "no-store"
        state = Availability(live_local=demo is not None, advanced_demo=False, sample=False)
        if demo:
            try:
                demo.sample()
                state.sample = True
            except Unavailable:
                pass
            try:
                demo.verify()
                state.advanced_demo = True
            except Unavailable:
                pass
        return state

    @router.get("/sample", operation_id="getDemoSample", response_class=Response,
                responses={200: {"content": {"audio/wav": {"schema": {"type": "string", "format": "binary"}}}},
                           404: {"description": "Demo disabled or verified recording missing"}})
    def sample():
        if demo:
            try:
                return Response(demo.sample(), media_type="audio/wav", headers={"Cache-Control": "no-store"})
            except Unavailable:
                pass
        raise HTTPException(404, "Verified FLEURS sample unavailable.")

    return router
