"""Local audio input and per-process measurements for the optional Phase 2A tools."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

RATE = 16_000
MAX_SECONDS = 300


def decode_audio(path: Path):
    """Decode one bounded WAV/MP3 to contiguous, mono 16 kHz float32 samples."""
    import av
    import numpy as np

    formats = {".wav": "wav", ".mp3": "mp3"}
    expected = formats.get(path.suffix.lower())
    if expected is None or not path.is_file():
        raise ValueError("Provide an existing local WAV or MP3 file.")
    if not 0 < path.stat().st_size <= 64 * 1024**2:
        raise ValueError("Audio must be nonempty and at most 64 MiB.")
    chunks = []
    count = 0
    with path.open("rb") as source, av.open(source) as container:
        if container.format.name != expected or not container.streams.audio:
            raise ValueError("Audio container does not match its WAV/MP3 extension.")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=RATE)
        decoded = False
        for frame in container.decode(stream):
            decoded = True
            frame.pts = None
            for mono in resampler.resample(frame):
                count += mono.samples
                if count > MAX_SECONDS * RATE:
                    raise ValueError(f"Audio exceeds {MAX_SECONDS} seconds.")
                chunks.append(mono.to_ndarray().reshape(-1))
        if decoded:
            chunks.extend(frame.to_ndarray().reshape(-1) for frame in resampler.resample(None))
    if not chunks:
        raise ValueError("No decodable audio samples.")
    waveform = np.concatenate(chunks)
    if waveform.size > MAX_SECONDS * RATE or not np.isfinite(waveform).all():
        raise ValueError("Decoded audio exceeds the duration limit or contains non-finite samples.")
    if not np.any(waveform):
        raise ValueError("Audio contains only digital silence.")
    return waveform


@contextmanager
def measure_process():
    """Sample total resident memory during decode, model load and inference."""
    import psutil

    proc = psutil.Process()
    start_rss = peak = proc.memory_info().rss
    stop = Event()

    def sample():
        nonlocal peak
        while not stop.wait(0.01):
            peak = max(peak, proc.memory_info().rss)

    worker = Thread(target=sample, daemon=True)
    metrics = {}
    start = perf_counter()
    worker.start()
    try:
        yield metrics
    finally:
        stop.set()
        worker.join()
        peak = max(peak, proc.memory_info().rss)
        metrics.update(total_s=round(perf_counter() - start, 4), start_rss_mib=round(start_rss / 2**20, 2),
                       peak_rss_mib=round(peak / 2**20, 2))


def run_cli(operation, args):
    try:
        result = operation(**vars(args))
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        print(f"Audio experiment failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2))
    return 0
