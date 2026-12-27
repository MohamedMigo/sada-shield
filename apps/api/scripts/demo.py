"""Serve both demo profiles on loopback. No network inference or model downloads."""
from hashlib import sha256
import os
from pathlib import Path
import sys
import subprocess

from sada.audio.infer import verify_files
from sada.config import API_ROOT
from sada.modules.audio_deepfake.score import HASHES

BASELINE = "ce8a7162dd6fcad07219720fbff61ebc3440308188c8e05bcedb0037e67622c0"


def environment():
    assets = API_ROOT/"data/phase-2a"
    python = assets/("venv/Scripts/python.exe" if os.name == "nt" else "venv/bin/python")
    baseline = API_ROOT/"data/models/fraud-baseline.joblib"
    if not python.is_file() or not baseline.is_file() or sha256(baseline.read_bytes()).hexdigest()!=BASELINE:
        raise ValueError("Supply the original fraud baseline and Phase 2A CPU interpreter.")
    verify_files("tiny",assets/"whisper-tiny")
    for name,digest in HASHES.items():
        if sha256((assets/"aasist-l"/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("Unexpected AASIST-L asset.")
    return dict(SADA_ASR_PROVIDER="local",SADA_AUTHENTICITY_PROVIDER="local",SADA_CAMEL_PROVIDER="disabled",
                SADA_FRAUD_MODEL_PATH=str(baseline), SADA_ASR_PYTHON=str(python),
                SADA_AUTHENTICITY_PYTHON=str(python),SADA_ASR_MODEL_DIR=str(assets/"whisper-tiny"),
                SADA_AUTHENTICITY_MODEL_DIR=str(assets/"aasist-l"))


async def warm_demo(live):
    """Wait for the local workers before opening the classroom. Never submit test text."""
    import asyncio
    from time import monotonic
    from sada.audio.providers import Unavailable

    async with live.slot:
        for name, engine in live.engines.items():
            if name == "camel" and not live.camel:
                continue
            print("Loading", name, flush=True)
            try:
                await asyncio.to_thread(engine.invoke)
            except Unavailable:
                print(name, "unavailable. Check the Live model settings.", flush=True)
                continue
            state = engine.state()
            print(state.model, state.device, "ready" if state.ready else "unavailable", flush=True)
        if live.generator.enabled:
            print("Loading Qwen", flush=True)
            try:
                await live.generator.start()
                live.generator.last = monotonic()
                print("Qwen ready on CPU", flush=True)
            except (OSError, TimeoutError, ValueError, KeyError, TypeError, AttributeError, subprocess.SubprocessError):
                live.generator.close()
                live.generator.error = "Local generation failed. Using rules only."
                print(live.generator.error, flush=True)


def serve_demo(app):
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=int(os.environ.get("SADA_DEMO_API_PORT","8000")), workers=1, access_log=False))
    event = os.environ.pop("SADA_DEMO_STOP_EVENT", None)
    if event and os.name == "nt":
        import ctypes
        from ctypes import wintypes
        from threading import Thread
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenEventW.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
        kernel.OpenEventW.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenEventW(0x00100000, False, event)  # SYNCHRONIZE only
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())

        def watch():
            try:
                if kernel.WaitForSingleObject(handle, 0xFFFFFFFF) == 0:
                    server.should_exit = True
            finally:
                kernel.CloseHandle(handle)
        Thread(target=watch, name="demo-stop", daemon=True).start()
    if "--open" in sys.argv:
        from threading import Thread
        def open_when_ready():
            import time
            import webbrowser
            for _ in range(600):
                if server.should_exit:
                    return
                if server.started:
                    port = int(os.environ.get("SADA_DEMO_WEB_PORT", "3000"))
                    webbrowser.open(f"http://127.0.0.1:{port}/nlp")
                    return
                time.sleep(0.25)
        Thread(target=open_when_ready, daemon=True).start()
    server.run()


if __name__=="__main__":
    try:
        os.environ.update(environment())
    except (ValueError,OSError) as exc:
        sys.exit(f"Offline demo unavailable. {exc}")
    from sada.audio.providers import settings
    os.environ.setdefault("SADA_DEMO_INPUT_STATUS", "1")
    config=settings()
    if not config.get("SADA_LIVE_WHISPER") and (API_ROOT/"data/live/whisper-small").is_dir():
        os.environ["SADA_LIVE_WHISPER"]="small"
    if not config.get("SADA_LIVE_CAMEL") and (API_ROOT/"data/live/camel").is_dir():
        os.environ["SADA_LIVE_CAMEL"]="1"
    if not config.get("SADA_LIVE_ASR_DEVICE") and (API_ROOT/"data/live/cuda12/verified.txt").is_file():
        os.environ["SADA_LIVE_ASR_DEVICE"]="auto"
    if not config.get("SADA_LIVE_QWEN") and (API_ROOT/"data/live/qwen-runtime").is_dir():
        os.environ["SADA_LIVE_QWEN"]="1"
    from sada.audio.demo import Demo
    from sada.audio.providers import Unavailable
    from sada.main import create_app
    demo = Demo(API_ROOT / "data")
    print("Live microphone ASR", settings().get("SADA_LIVE_WHISPER") or "tiny",
          "| Local CAMeLBERT", "enabled" if settings().get("SADA_LIVE_CAMEL")=="1" else "off")
    print("Live Local uploads use TF-IDF, Whisper Tiny and AASIST-L.")
    try:
        demo.verify()
        demo.sample()
        print("Advanced Demo verified all three saved Kaggle results and the exact public WAV.")
    except Unavailable as exc:
        print(f"Demo check failed: {exc}", file=sys.stderr)
        if "--check" in sys.argv:
            sys.exit(1)
    if "--check" not in sys.argv:
        serve_demo(create_app(demo=demo, startup_warmup=warm_demo if "--warm" in sys.argv else None))
