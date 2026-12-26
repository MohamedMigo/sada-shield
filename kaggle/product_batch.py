"""One explicitly started, private Kaggle inference. No server, tuning or test-set access."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

SOURCE = "466510f80e066e1c026ff1195a9d24224746035c42b92580c49d0f03c0eafa12"
CAMEL_CODE = "f35fb8f7be113c379c837701d9280f2d8c4e01e51208e42a16a4ad672b9b9d2a"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checked_input(path, model):
    if model not in ("small","aradf","camel"):
        raise ValueError("Select small, aradf or camel.")
    if not path.is_file() or not 0 < path.stat().st_size <= 8*1024**2:
        raise ValueError("Select a single bounded input.")
    if model == "camel":
        if path.suffix.lower() != ".txt" or path.stat().st_size > 32000:
            raise ValueError("Supply UTF-8 Arabic text.")
        text = path.read_bytes().decode("utf-8-sig")
        if not text.strip() or len(text)>8000:
            raise ValueError("Expected 1 to 8000 characters.")
        return sha256(text.encode()).hexdigest()
    if path.suffix.lower() not in (".wav",".mp3"):
        raise ValueError("Supply a licensed WAV or MP3.")
    return digest(path)


def compute(model, path, folder, camel_code):
    from sada_runtime import preflight, require_kaggle
    require_kaggle()
    if model == "camel":
        import runpy
        if digest(camel_code) != CAMEL_CODE:
            raise ValueError("Unexpected classifier code.")
        return runpy.run_path(str(camel_code))["infer"](folder,path.read_bytes().decode("utf-8-sig"))
    import sada_models as sm
    task = "whisper" if model == "small" else "aradf"
    preflight(task)
    sm.check_runtime(task)
    if model == "small":
        sm.decode_audio(path)
    else:
        # The detector interpreter includes soundfile via librosa, not PyAV.
        import soundfile as sf
        import numpy as np
        with sf.SoundFile(str(path)) as stream:
            formats = {".wav":{"WAV","WAVEX"}, ".mp3":{"MP3","MPEG"}}
            if (stream.format not in formats[path.suffix.lower()] or not 0 < len(stream) <= 300*stream.samplerate
                    or stream.channels > 2):
                raise ValueError("Invalid audio format or duration.")
            peak = 0
            for block in stream.blocks(blocksize=65536,dtype="float32"):
                if not np.isfinite(block).all():
                    raise ValueError("Invalid audio.")
                peak = max(peak,float(np.max(np.abs(block))))
            if not peak:
                raise ValueError("Silent audio.")
    cache, files = sm.inspect_model(model)
    for name in sm.WEIGHTS[model]:
        if model == "aradf":
            sm.aradf_checkpoint_space(cache,require_space=True)
        sm.asset(model,files[name],cache,weights=True)
    func = sm.whisper_rows if model == "small" else sm.aradf_rows
    row, = func(model,cache,[(path,{})])
    common = dict(model=sm.REPOS[model],revision=sm.REVISIONS[model],processing_s=row["inference_s"])
    if model == "small":
        return dict(**common,language="ar",text=row["transcript"])
    return dict(**common,label=row["predicted"],observed_s=min(row["audio_s"],64600/16000),
                spoof_logit=row["logits"][0],bonafide_logit=row["logits"][1])


def run(source, model, input_path, *, authorized=False, install=False, folder="", camel_code=""):
    import sada_runtime as rt
    from training.runtime import mounted, worker
    from training.source_bundle import validate_source
    rt.require_kaggle()
    if authorized is not True:
        raise ValueError("Verify rights, compute allowance and download size before explicitly starting.")
    source = validate_source(source,SOURCE)
    script = mounted(__file__)
    path = mounted(input_path)
    identity = checked_input(path,model)
    target = rt.WORK/f"sada-{model}-{identity}.json"
    if target.exists():
        raise ValueError("Output already exists. Preserve and verify it before another run.")
    if model == "camel":
        folder, camel_code = mounted(folder),mounted(camel_code)
        if not folder.is_dir() or digest(camel_code)!=CAMEL_CODE:
            raise ValueError("Mount the private model directory and original classifier code.")
        python, env = worker(install)
    elif model == "aradf":
        from training.voice_reference import detector_worker
        python, env = detector_worker(source,install)
    else:
        if install:
            rt.install("whisper",source)
        python, env = rt.environment("whisper",source,rt.session_resources("whisper"))
    # Recheck pinned code immediately before executing in the isolated model interpreter.
    validate_source(source,SOURCE)
    command = [str(python),"-I","-c",BOOTSTRAP,str(source),SOURCE,str(script),digest(script),
               model,str(path),identity,str(folder),str(camel_code),str(target)]
    subprocess.run(command,env=env,check=True)
    print("Private result",target,"SHA-256",digest(target))


BOOTSTRAP = """
import hashlib, pathlib, runpy, sys
source, expected, script, script_hash, *args = sys.argv[1:]
check = lambda path: hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
if check(source) != expected or check(script) != script_hash:
    raise ValueError("Changed inference code.")
sys.path.insert(0, source)
sys.argv = [script,*args]
runpy.run_path(script,run_name="__main__")
"""

if __name__=="__main__":
    model, raw, identity, folder, code, output = sys.argv[1:]
    path = Path(raw)
    if identity != checked_input(path,model):
        raise ValueError("Changed input.")
    result = compute(model,path,Path(folder),Path(code))
    packet = dict(schema="sada-batch-v1",source=SOURCE,model=model,input_sha256=identity,result=result)
    with Path(output).open("xb") as stream:
        stream.write(json.dumps(packet,ensure_ascii=False,allow_nan=False,sort_keys=True).encode())
