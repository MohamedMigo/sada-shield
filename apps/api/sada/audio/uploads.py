import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import HTTPException, Request

from sada.modules.audio_common import RATE, decode_audio

MAX_BYTES = 8 * 1024**2
MIME = {"audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav", "audio/mpeg": ".mp3"}
BINARY_BODY = {"requestBody": {"required": True, "content": {
    m: {"schema": {"type": "string", "format": "binary"}} for m in ("audio/wav", "audio/mpeg")
}}}


def duration(path):
    with path.open("rb") as f:
        header = f.read(12)
    if path.suffix == ".wav":
        valid = header[:4] in (b"RIFF", b"RF64") and header[8:12] == b"WAVE"
    else:
        valid = header.startswith(b"ID3") or (len(header) >= 2 and header[0] == 255 and header[1] & 224 == 224)
    if not valid:
        raise ValueError("Audio header mismatch.")
    return len(decode_audio(path))/RATE


@asynccontextmanager
async def receive_audio(request: Request):
    mime = request.headers.get("content-type", "").split(";")[0].lower()
    if mime not in MIME:
        raise HTTPException(415, "Send a WAV or MP3 file as the request body.")
    length = request.headers.get("content-length")
    if length and (not length.isascii() or not length.isdigit() or len(length) > 12 or int(length) > MAX_BYTES):
        raise HTTPException(413, "Audio exceeds the 8 MiB upload limit.")
    with TemporaryDirectory(prefix="sada-upload-") as tmp:
        path = Path(tmp) / ("source" + MIME[mime])
        size, digest = 0, sha256()
        with path.open("xb") as f:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "Audio exceeds the 8 MiB upload limit.")
                digest.update(chunk)
                f.write(chunk)
        try:
            seconds = await asyncio.to_thread(duration, path)
        except (ValueError, OSError, EOFError) as exc:
            raise HTTPException(422, "Invalid audio. Supply a decodable, non-silent WAV or MP3 up to five minutes.") from exc
        yield path, digest.hexdigest(), seconds
