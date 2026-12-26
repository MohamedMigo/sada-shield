"""Explicit, local-only latency smoke test using the existing licensed FLEURS clip."""
import argparse
from hashlib import sha256
import io
import json
from time import perf_counter
import wave

import numpy as np

from experiments.audio.evaluate import edit_distance, words

from sada.audio.live import Live, Snapshot, SAMPLES
from sada.audio.providers import settings, Unavailable
from sada.config import API_ROOT, fraud_model_path
from sada.modules.audio_common import decode_audio


from .signal_checks import PINS, telephone_channel

def run(device,noise_db=None,sample=1,telephone=False):
    config = settings()
    config.update(SADA_LIVE_ASR_DEVICE=device,SADA_LIVE_VOICE_DEVICE="cpu",SADA_LIVE_CAMEL_DEVICE="cpu")
    live = Live(config,fraud_model_path())
    source = API_ROOT / f"data/phase-2a/samples/human-{sample}.wav"
    original=source.read_bytes()
    if sha256(original).hexdigest()!=PINS[sample]:
        raise ValueError("Unexpected FLEURS recording")
    ref=words(json.loads((source.parent/"references.json").read_text(encoding="utf-8-sig"))[source.name])
    audio=decode_audio(source)
    if noise_db is not None:
        # New deterministic degradation of the same read utterance. Preserve headroom.
        noise=np.random.default_rng(501).standard_normal(audio.size)
        audio=audio+noise*np.linalg.norm(audio)/np.linalg.norm(noise)*10**(-noise_db/20)
        audio=audio/max(1,np.max(np.abs(audio)))
    if telephone:
        audio=telephone_channel(audio)
    pcm=(audio*32767).round().astype("<i2")
    report = dict(decoding="guarded-v1",simulated_telephone=telephone,beam=live.engines["asr"].beam,context=live.prompt,device=device,input=source.name,sha256=sha256(source.read_bytes()).hexdigest(),
                  startup={},windows=[],snr_db=noise_db,scope="FLEURS smoke only, no fraud labels")
    try:
        for stage in ("asr","voice","camel"):
            if stage == "camel" and not live.camel:
                continue
            worker = live.engines[stage]
            start = perf_counter()
            try:
                worker.invoke()
            except Unavailable:
                pass
            report["startup"][stage] = dict(elapsed_s=perf_counter()-start,**worker.state().model_dump())
        if report["startup"]["asr"]["ready"] and report["startup"]["voice"]["ready"]:
            state = Snapshot(id="benchmark",final=False,transcript="",windows=[],samples=0)
            for n in range((len(pcm)+SAMPLES-1)//SAMPLES):
                data = io.BytesIO()
                with wave.open(data,"wb") as out:
                    out.setparams((1,2,16000,0,"NONE","NONE"))
                    out.writeframes(pcm[n*SAMPLES:(n+1)*SAMPLES].tobytes())
                raw = data.getvalue()
                w,state.transcript = live.process(state, raw, (len(raw)-44)//2)
                state.samples+=(len(raw)-44)//2
                state.windows.append(w)
                summary = dict(start_s=w.start_s, context=w.fraud.label if w.fraud else None, sha256=sha256(raw).hexdigest(), speech_s=w.speech_s,
                               elapsed_s=w.processing_s, notes=w.notes,voice=w.voice.label if w.voice else None,
                               words=len(w.asr.text.split()) if w.asr else None)
                for name in ("asr","fraud","voice","comparison"):
                    result = getattr(w,name)
                    summary[name+"_s"] = result.processing_s if result else None
                report["windows"].append(summary)
            report.update(errors=edit_distance(ref,words(state.transcript)),reference_words=len(ref),
                          transcript_sha256=sha256(state.transcript.encode()).hexdigest())
        report["end"] = live.readiness().model_dump()
        print(json.dumps(report,indent=2))
    finally:
        for child in live.engines.values():
            child.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--snr-db",type=int,choices=[12],help="Deterministic additive noise stress check")
    p.add_argument("--sample",choices=[0,1,2],type=int,default=1)
    p.add_argument("--telephone",action="store_true")
    args=p.parse_args()
    run(args.device,args.snr_db,args.sample,args.telephone)
