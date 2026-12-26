"""One persistent, offline model per child process, with a bounded JSON-lines interface.

Run from apps/api via python -u -m sada.audio.local_worker KIND FOLDER cpu|cuda.
Only the parent creates input paths. The child has no network or model fallback.
"""
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from types import ModuleType

from sada.audio.infer import MODELS, verify_files
from sada.modules.audio_common import RATE, decode_audio
from sada.modules.fraud_nlp import camel_infer

WINDOW = 64600
# Silero VAD v6 bundled with the installed faster-whisper 1.2.1 wheel.
VAD_SHA256 = "4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2"
MAX_LINE = 128 * 1024


class InsufficientSpeech(ValueError):
    """No usable speech in the actual observed window."""


def memory(device):
    """Separate process metrics from device-wide memory on Windows WDDM."""
    rss = vram = None
    try:
        import psutil
        rss = psutil.Process().memory_info().rss
    except (ImportError, OSError):
        pass
    if device == "cuda":
        if sys.platform == "win32":
            try:
                import ctypes as c
                size, free = c.c_size_t(), c.c_size_t()
                runtime = c.WinDLL("cudart64_12.dll", winmode=0)
                if runtime.cudaMemGetInfo(c.byref(free), c.byref(size)) == 0:
                    return dict(rss_bytes=rss, vram_bytes=None, device_free_bytes=free.value,
                                device_used_bytes=size.value-free.value)
            except (OSError, AttributeError):
                pass
        try:
            output = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                timeout=2, stderr=subprocess.DEVNULL, text=True)
            for line in output.splitlines():
                pid, amount = line.split(",")
                if pid.strip() == str(os.getpid()):
                    vram = int(amount) * 2**20
                    break
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return {"rss_bytes": rss, "vram_bytes": vram}


def load_vad():
    from faster_whisper.utils import get_assets_path
    from faster_whisper.vad import get_speech_timestamps, get_vad_model, VadOptions

    path = Path(get_assets_path()) / "silero_vad_v6.onnx"
    if sha256(path.read_bytes()).hexdigest() != VAD_SHA256:
        raise ValueError("Unexpected VAD asset.")
    get_vad_model()  # The library keeps this session in its own cache.
    options = VadOptions(threshold=0.5, min_speech_duration_ms=250, min_silence_duration_ms=500, speech_pad_ms=0)
    return lambda audio: get_speech_timestamps(audio, options, sampling_rate=RATE)


def load_whisper(kind, folder, device):
    verify_files(kind, folder)
    from faster_whisper import WhisperModel
    import ctranslate2

    compute = "int8" if device == "cpu" else "float16"
    if device == "cuda":
        if ctranslate2.get_cuda_device_count() < 1:
            raise RuntimeError("CUDA device unavailable.")
        if sys.platform == "win32":
            # Do not enter native GPU inference when the required DLLs are absent.
            import ctypes
            for library in ("cublas64_12.dll", "cudnn_ops64_9.dll"):
                ctypes.WinDLL(library, winmode=0)
    if compute not in ctranslate2.get_supported_compute_types(device):
        raise RuntimeError("Requested compute type unavailable.")
    model = WhisperModel(str(folder.resolve()), device=device, compute_type=compute,
                         cpu_threads=4, local_files_only=True)

    beam = int(os.environ.get("SADA_WORKER_BEAM", "5"))
    if beam not in (1, 3, 5):
        raise ValueError("Unsupported beam size")

    def recognize(audio, warmup=False, context=None, cutoff=0):
        segments, _ = model.transcribe(
            audio, language="ar", task="transcribe", beam_size=beam, temperature=0.0,
            initial_prompt=context, word_timestamps=bool(cutoff),
            condition_on_previous_text=False, vad_filter=False,
            # A single short decode at zero temperature can loop until the model's
            # 448-token limit. Cap work by actual audio and suppress looping subwords.
            no_repeat_ngram_size=4 if kind=="small" else 0,
            max_new_tokens=1 if warmup else (int(16+16*len(audio)/RATE) if kind=="small" else None))
        if cutoff:
            return {"language":"ar","text":after_overlap(segments,cutoff)}
        return {"language": "ar", "text": "".join(segment.text for segment in segments).strip()}

    return recognize


def after_overlap(segments, cutoff):
    # Timestamp midpoint assigns a boundary word to one interval. Do not
    # drop genuine repeated words with different times.
    return "".join(word.word for segment in segments for word in (segment.words or [])
                   if (word.start+word.end)*RATE/2 >= cutoff).strip()


def load_torch(device):
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this interpreter.")
    torch.set_num_threads(4)
    return torch


def load_detector(folder, device):
    from sada.modules.audio_deepfake.score import HASHES

    # Execute only the bytes that were hashed, never an unverified cached .pyc.
    assets = {}
    for name, digest in HASHES.items():
        data = (folder / name).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("Unexpected AASIST-L asset.")
        assets[name] = data
    import io
    import numpy as np
    torch = load_torch(device)
    upstream = ModuleType("naver_aasist")
    exec(compile(assets["AASIST.py"], "AASIST.py", "exec"), upstream.__dict__)
    config = json.loads(assets["AASIST-L.conf"])["model_config"]
    if config["nb_samp"] != WINDOW:
        raise ValueError("Incompatible AASIST-L window.")
    model = upstream.Model(config)
    state = torch.load(io.BytesIO(assets["AASIST-L.pth"]), map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    def detect(audio, warmup=False):
        if len(audio) != WINDOW:
            raise InsufficientSpeech()
        with torch.inference_mode():
            _, logits = model(torch.from_numpy(audio)[None].to(device))
            values = logits[0].cpu().tolist()
        if len(values) != 2 or not np.isfinite(values).all():
            raise ValueError("Invalid detector output.")
        return dict(label="bonafide" if values[1] > values[0] else "spoof",
                    observed_s=len(audio) / RATE, spoof_logit=values[0], bonafide_logit=values[1])

    return detect


def load_classifier(folder, device):
    camel_infer.verify(folder)
    load_torch(device)
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    options = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(folder, **options)
    model = AutoModelForSequenceClassification.from_pretrained(folder, use_safetensors=True, **options)
    if model.config.id2label != {0: "not_scam", 1: "scam"} or not tokenizer.is_fast:
        raise ValueError("Unexpected label order or tokenizer.")
    model.to(device).eval()

    def classify(text, warmup=False):
        score = camel_infer.classify(model, tokenizer, text)
        return dict(text_sha256=sha256(text.encode()).hexdigest(), threshold=camel_infer.THRESHOLD,
                    label="scam" if score >= camel_infer.THRESHOLD else "not_scam", score=score)

    return classify


def audio_input(path, kind, vad, cutoff=None):
    if not path.is_absolute() or not path.is_file() or path.stat().st_size > 8 * 2**20:
        raise ValueError("Invalid local audio input.")
    try:
        audio = decode_audio(path)
    except ValueError as exc:
        if "digital silence" in str(exc):
            raise InsufficientSpeech() from exc
        raise
    if kind == "aasist":
        # Gate exactly the audio the detector will consume. No repeat-padding.
        if len(audio) < WINDOW:
            raise InsufficientSpeech()
        audio = audio[:WINDOW]
    spans = vad(audio)
    speech_samples = sum(max(0, span["end"]-max(span["start"],cutoff or 0)) for span in spans)
    if speech_samples < RATE // 4:
        raise InsufficientSpeech()
    if kind != "aasist" and cutoff is None:
        # Preserve 160 ms of natural boundary context, without overlapping spans.
        import numpy as np
        margin = RATE * 160 // 1000
        audio = np.concatenate([audio[max(0, s["start"]-margin):s["end"]+margin] for s in spans])
    return audio, speech_samples / RATE


class Engine:
    def __init__(self, kind, folder, device):
        if device not in ("cpu", "cuda") or kind not in ("tiny", "small", "aasist", "camel"):
            raise ValueError("Unknown model or device.")
        if not folder.is_absolute() or not folder.is_dir():
            raise ValueError("Invalid model directory.")
        self.kind, self.device = kind, device
        started = perf_counter()
        if kind == "camel":
            self.identity = camel_infer.MODEL, camel_infer.REVISION
            self.predict = load_classifier(folder, device)
        else:
            self.identity = MODELS[kind]
            self.vad = load_vad()
            self.predict = (load_detector(folder, device) if kind == "aasist"
                            else load_whisper(kind, folder, device))
        self.load_s = perf_counter() - started

    def ready(self):
        # Prime model kernels privately. No warmup prediction enters the output stream.
        started = perf_counter()
        if self.kind == "camel":
            self.predict("", warmup=True)
        else:
            import numpy as np
            zeros = np.zeros(WINDOW if self.kind == "aasist" else RATE, dtype=np.float32)
            self.vad(zeros)
            self.predict(zeros, warmup=True)
        return dict(ready=True, load_s=self.load_s, warmup_s=perf_counter() - started,
                    **memory(self.device))

    def run(self, request):
        key = "text" if self.kind == "camel" else "path"
        context = None
        cutoff = None
        if isinstance(request,dict) and self.kind in ("small","tiny") and "cutoff" in request:
            request=request.copy()
            cutoff=request.pop("cutoff")
            if type(cutoff) is not int or not 0<=cutoff<=RATE:
                raise ValueError("Invalid overlap")
        if isinstance(request,dict) and self.kind=="small" and "context" in request:
            request = request.copy()
            context=request.pop("context")
            if not isinstance(context,str) or not context.strip() or len(context)>160:
                raise ValueError("Invalid context")
        if not isinstance(request, dict) or set(request) != {key} or not isinstance(request[key], str):
            raise ValueError("Invalid request.")
        value = request[key]
        packet = {}
        if self.kind == "camel":
            if not value.strip() or len(value) > 8000:
                raise ValueError("Invalid text length.")
        else:
            value, packet["speech_s"] = audio_input(Path(value), self.kind, self.vad, cutoff)
        started = perf_counter()
        args = {"context":context} if context else {}
        if cutoff:
            args["cutoff"] = cutoff
        result = self.predict(value, **args)
        elapsed = perf_counter() - started
        name, revision = self.identity
        result.update(model=name, revision=revision, processing_s=elapsed, execution="live")
        return dict(result=result, **packet, **memory(self.device))


def serve(engine, source, sink):
    def emit(packet):
        sink.write(json.dumps(packet, allow_nan=False, ensure_ascii=True) + "\n")
        sink.flush()

    try:
        emit(engine.ready())
    except Exception:
        emit({"error": "warmup_failed"})
        return 1
    while line := source.readline(MAX_LINE + 1):
        if len(line) > MAX_LINE or not line.endswith(b"\n"):
            emit({"error": "invalid_request"})
            return 1
        try:
            emit(engine.run(json.loads(line.decode("utf-8"))))
        except InsufficientSpeech:
            emit({"error": "insufficient_speech"})
        except (TypeError, ValueError, OSError, RecursionError):
            emit({"error": "invalid_request"})
        except Exception:
            emit({"error": "inference_failed"})
    return 0


def main():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    sink = sys.stdout
    with redirect_stdout(sys.stderr):
        try:
            kind, folder, device = sys.argv[1:]
            engine = Engine(kind, Path(folder), device)
        except Exception:
            print('{"error":"model_unavailable"}', file=sink, flush=True)
            return 1
        return serve(engine, sys.stdin.buffer, sink)


if __name__ == "__main__":
    raise SystemExit(main())
