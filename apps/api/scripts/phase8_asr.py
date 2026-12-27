"""Offline, paired diagnostic on previously approved speech only."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter

from .signal_checks import PINS, telephone_channel


def run():
    import numpy as np
    from sada.audio.local_worker import load_whisper
    from sada.modules.audio_common import decode_audio, measure_process
    from experiments.audio.evaluate import words, edit_distance

    root=Path("data/phase-2a/samples")
    refs=json.loads((root/"references.json").read_text(encoding="utf-8-sig"))
    samples=[]
    for i,pin in enumerate(PINS):
        p=root/f"human-{i}.wav"
        if sha256(p.read_bytes()).hexdigest()!=pin:
            raise ValueError("Public sample checksum mismatch")
        samples.append(("FLEURS",p,refs[p.name],None))
    sample=Path("../../kaggle/dist/browser-test/synthetic-question.wav")
    if sample.exists() and sha256(sample.read_bytes()).hexdigest()!="38992ca71635084bc0ae13ea1c0222aa4b13c43161824dc10a38e737c259a66c":
        raise ValueError("Unexpected synthetic question file")
    if sample.is_file():
        samples.append(("synthetic Hoda",sample,"هل أشارك رمز التحقق مع المتصل؟","رمز التحقق"))
    done=Event()
    readings=[]
    def monitor():
        while not done.is_set():
            try:
                value=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used",
                    "--format=csv,noheader,nounits","-i","0"],text=True,timeout=2)
                readings.append(int(value.strip()))
            except (OSError, ValueError, subprocess.SubprocessError):
                break
            done.wait(.12)
    timer=Thread(target=monitor,daemon=True)
    rows=[]
    with measure_process() as rss:
        timer.start()
        recognize=load_whisper("small",Path("data/live/whisper-small"),"cuda")
        recognize(np.zeros(16000,dtype=np.float32),warmup=True)
        for group,p,reference,phrase in samples:
            x=decode_audio(p)
            noise=np.random.default_rng(501).standard_normal(x.size)
            noisy=x+noise*np.linalg.norm(x)/np.linalg.norm(noise)*10**(-12/20)
            noisy=noisy/max(1,np.abs(noisy).max())
            for channel,audio in [("clean",x),("noise12",noisy),("telephone",telephone_channel(x))]:
                start=perf_counter()
                text=recognize(audio.astype(np.float32))["text"]
                elapsed=perf_counter()-start
                a,b=words(reference),words(text)
                rows.append(dict(group=group,channel=channel,sha256=sha256(p.read_bytes()).hexdigest(),
                    words=len(a),errors=edit_distance(a,b),chars=len("".join(a)),
                    char_errors=edit_distance("".join(a),"".join(b)),seconds=elapsed,
                    phrase_preserved=phrase in " ".join(b) if phrase else None))
        done.set()
        timer.join()
    print(json.dumps(dict(rows=rows,rss=rss,peak_device_used_mib=max(readings,default=None),
                          gpu_samples=len(readings),beam=1,model="Systran/faster-whisper-small")))


if __name__=="__main__":
    if "--worker" in sys.argv:
        run()
    else:
        bins=sorted(Path("data/live/cuda12/nvidia").resolve().glob("*/bin"))
        env=dict(os.environ,SADA_WORKER_BEAM="1",HF_HUB_OFFLINE="1",
                 PATH=os.pathsep.join([*(str(v) for v in bins),os.environ["PATH"]]))
        subprocess.run([sys.executable,"-m","scripts.phase8_asr","--worker"],env=env,check=True)
