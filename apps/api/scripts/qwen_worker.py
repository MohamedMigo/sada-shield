"""Offline CPU worker. Only complete UTF-8 model fragments leave this process."""
import codecs
from contextlib import redirect_stdout
import json
import sys
from time import perf_counter

from scripts.provision_phase7 import MODEL, ROOT, verify
from sada.audio.dialogue import grammar, prompt, valid_prefix
from sada.audio.grounding import grounded_slots


def serve(out):
    started = perf_counter()
    _, _, name, size, pin = MODEL["qwen"]
    path = ROOT / "qwen" / name
    verify(path, size, pin)
    sys.path.insert(0, str(ROOT / "qwen-runtime"))
    import llama_cpp
    import psutil
    if llama_cpp.__version__ != "0.3.2":
        raise ValueError("Unexpected runtime")
    model = llama_cpp.Llama(model_path=str(path), n_ctx=1536, n_threads=4, n_batch=128,
                            n_gpu_layers=0, verbose=False, seed=407)
    proc = psutil.Process()

    def emit(**packet):
        print(json.dumps(packet, allow_nan=False), file=out, flush=True)
    emit(ready=True, load_s=perf_counter()-started, rss_bytes=proc.memory_info().rss)
    while line := sys.stdin.buffer.readline(32768):
        if not line.endswith(b"\n"):
            return
        record = json.loads(line)
        start = perf_counter()
        parts = grounded_slots(record["topic"], record["observed"], record.get("finding"))
        rule = llama_cpp.LlamaGrammar.from_string(grammar(parts), verbose=False)
        tokens = model.tokenize(prompt(record).encode(), add_bos=False, special=True)
        if len(tokens) > 1408:
            raise ValueError("Prompt exceeds context")
        decoder = codecs.getincrementaldecoder("utf8")()
        text, first, count = "", None, 0
        model.reset()
        for token in model.generate(tokens, temp=0.55, top_p=0.92, grammar=rule, reset=True):
            if token == model.token_eos() or count >= 112:
                break
            count += 1
            if first is None:
                first = perf_counter()-start
            piece = decoder.decode(model.detokenize([token]))
            if piece:
                text += piece
                if not valid_prefix(parts, text):
                    raise ValueError("Unexpected text")
                emit(delta=piece)
                if valid_prefix(parts, text, True):
                    break
        if not valid_prefix(parts, text, True):
            raise ValueError("Incomplete text")
        elapsed = perf_counter()-start
        emit(done=True, tokens=count, first_s=first, elapsed_s=elapsed,
             tokens_per_s=count/elapsed, rss_bytes=proc.memory_info().rss)


if __name__ == "__main__":
    target = sys.stdout
    with redirect_stdout(sys.stderr):
        serve(target)
