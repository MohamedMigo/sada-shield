"""Run cold-process CPU smoke benchmarks serially and emit measured JSON."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata

from .prepare import ROOT, SYNTH


def words(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    # Strip combining marks and tatweel. Replace punctuation with spaces.
    return "".join(
        " " if unicodedata.category(c).startswith("P") else c for c in normalized
        if unicodedata.category(c) != "Mn" and c != "ـ"
    ).split()


def edit_distance(ref, hyp):
    previous = list(range(len(hyp) + 1))
    for i, word in enumerate(ref, 1):
        current = [i]
        for j, guess in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j-1] + (word != guess)))
        previous = current
    return previous[-1]


def invoke(module, audio, model):
    args = [sys.executable, "-m", "sada.modules." + module, str(audio),
            "--model-dir", str(ROOT / model)]
    return json.loads(subprocess.check_output(args))


def main():
    import av

    samples = ROOT / "samples"
    refs = json.loads((samples / "references.json").read_text(encoding="utf-8"))
    asr, detector = {}, {}
    errors = total = 0
    for name, reference in sorted(refs.items()):
        result = invoke("speech_recognition.transcribe", samples / name, "whisper-tiny")
        ref = words(reference)
        distance = edit_distance(ref, words(result["text"]))
        asr[name] = dict(result, edits=distance, reference_words=len(ref))
        errors += distance
        total += len(ref)
    for name in [*sorted(refs), *(k + ".wav" for k in SYNTH)]:
        result = invoke("audio_deepfake.score", samples / name, "aasist-l")
        detector[name] = dict(result, truth="bonafide" if name in refs else "spoof")
    # Exercise the full MP3 path on a human recording, outside the three-clip WER.
    with TemporaryDirectory() as folder:
        mp3 = Path(folder) / "human-0.mp3"
        with av.open(str(samples / "human-0.wav")) as source, av.open(str(mp3), "w") as target:
            stream = target.add_stream("libmp3lame", rate=24000)
            for frame in source.decode(audio=0):
                target.mux(stream.encode(frame))
            target.mux(stream.encode(None))
        mp3_result = invoke("speech_recognition.transcribe", mp3, "whisper-tiny")
    print(json.dumps({"asr": asr, "wer": errors / total, "word_edits": errors,
                      "reference_words": total, "detector": detector, "mp3_smoke": mp3_result}, indent=2))


if __name__ == "__main__":
    main()
