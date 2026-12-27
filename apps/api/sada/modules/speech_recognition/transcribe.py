"""Offline multilingual Whisper tiny experiment. No API or model downloads."""

import argparse
from pathlib import Path
import sys
from time import perf_counter

from sada.modules.audio_common import RATE, decode_audio, measure_process, run_cli


def transcribe(audio: Path, model_dir: Path, device: str = "cpu"):
    from faster_whisper import WhisperModel

    if not all((model_dir / f).is_file() for f in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")):
        raise ValueError("Provide the prepared local Whisper tiny directory, including its tokenizer.")
    if device == "cuda":
        import ctranslate2
        if not ctranslate2.get_cuda_device_count():
            raise RuntimeError("CTranslate2 found no CUDA device.")
        if sys.platform == "win32":
            # CT2 can terminate the process inside cuDNN instead of raising a Python exception.
            import ctypes
            for library in ("cublas64_12.dll", "cudnn_ops64_9.dll"):
                try:
                    ctypes.WinDLL(library, winmode=0)
                except OSError as error:
                    raise RuntimeError(f"CUDA requires {library} on the DLL search path; use --device cpu.") from error
    compute = "int8" if device == "cpu" else "float16"
    with measure_process() as metrics:
        start = perf_counter()
        waveform = decode_audio(audio)
        metrics["decode_s"] = round(perf_counter() - start, 4)
        start = perf_counter()
        model = WhisperModel(str(model_dir.resolve()), device=device, compute_type=compute,
                             cpu_threads=4, local_files_only=True)
        metrics["load_s"] = round(perf_counter() - start, 4)
        start = perf_counter()
        segments, _ = model.transcribe(waveform, language="ar", task="transcribe", beam_size=5,
                                       vad_filter=False, condition_on_previous_text=False)
        segments = [{"start_s": s.start, "end_s": s.end, "text": s.text.strip()} for s in segments]
        metrics["inference_s"] = round(perf_counter() - start, 4)
    return {"model_dir": str(model_dir), "language": "ar", "device": device, "compute_type": compute,
            "duration_s": len(waveform) / RATE, "segments": segments,
            "text": " ".join(seg["text"] for seg in segments).strip(), "metrics": metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    raise SystemExit(run_cli(transcribe, parser.parse_args()))
