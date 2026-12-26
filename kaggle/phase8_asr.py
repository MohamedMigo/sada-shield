"""Opt-in, one ASR candidate per fresh Kaggle GPU session. Preview is offline."""
import argparse
from hashlib import sha256, file_digest
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter
import unicodedata

MODELS=json.loads(Path(__file__).with_name("phase8_models.json").read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def norm(text):
    return "".join(" " if unicodedata.category(c).startswith("P") else c
                   for c in unicodedata.normalize("NFKC",text).casefold()
                   if unicodedata.category(c)!="Mn" and c!="ـ").split()


def distance(a,b):
    costs=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        new=[i]
        for j,y in enumerate(b,1):
            new.append(min(costs[j]+1,new[-1]+1,costs[j-1]+(x!=y)))
        costs=new
    return costs[-1]


def metrics(reference,hypothesis,phrases):
    a,b=norm(reference),norm(hypothesis)
    hits=0
    for phrase in phrases:
        key=norm(phrase)
        if not key or " "+" ".join(key)+" " not in " "+" ".join(a)+" ":
            raise ValueError("Critical phrase missing from reference")
        hits+=int(" "+" ".join(key)+" " in " "+" ".join(b)+" ")
    return dict(errors=distance(a,b),words=len(a),char_errors=distance("".join(a),"".join(b)),
                chars=len("".join(a)),phrase_hits=hits,phrases=len(phrases))


def checked(root,name,key):
    p=root/name
    if (Path(name).is_absolute() or ".." in Path(name).parts or p.is_symlink() or not p.resolve().is_relative_to(root.resolve()) or not p.is_file()
            or digest(p)!=key):
        raise ValueError("Untrusted or altered file")
    return p


def reviewed(path,pin,*,split="test"):
    if split not in {"validation","test"}:
        raise ValueError("Invalid evaluation split")
    if path.is_symlink() or digest(path)!=pin:
        raise ValueError("Use the reviewed manifest digest")
    rows=json.loads(path.read_text(encoding="utf8"))
    if not 1<=len(rows)<=48:
        raise ValueError("Require 1–48 reviewed excerpts")
    seen=set()
    for r in rows:
        if (r["origin"] not in ("natural_call","defensive_simulation","synthetic","read")
                or r["channel"] not in ("native","telephone") or r["split"]!=split
                or not isinstance(r["speakers"],list) or not r["speakers"]
                or not isinstance(r["reviewers"],list)
                or len({x.strip().casefold() for x in r["reviewers"]})<2
                or {x.strip().casefold() for x in r["reviewers"]} & {x.strip().casefold() for x in r["speakers"]}
                or not any("\u0621"<=c<="\u064a" for c in r["reference"]) or not norm(r["reference"])
                or not r["family"].strip() or not r["recording"].strip() or not isinstance(r["critical"],list)
                or any(not x.strip() for x in r["reviewers"]+r["speakers"])):
            raise ValueError("Incomplete review")
        for group,keys in (("speaker",r["speakers"]),("family",[r["family"]]),("recording",[r["recording"]]),("audio",[r["sha256"]])):
            for x in keys:
                key=(group,x.strip().casefold())
                if key in seen:
                    raise ValueError("Repeated evaluation group")
                seen.add(key)
        if any(len(r[k])!=64 or not all(c in "0123456789abcdef" for c in r[k])
               for k in ("review","overlap","rights","sha256")):
            raise ValueError("Invalid digest")
        if len({r["rights"],r["review"],r["overlap"]})!=3:
            raise ValueError("Require separate receipts")
        # Only pseudonymous, redacted approvals. Never attach actual consent forms.
        for kind in ("rights","review","overlap"):
            receipt=checked(path.parent,"receipts/"+r[kind]+".json",r[kind])
            obj=json.loads(receipt.read_text(encoding="utf8"))
            if (obj.get("kind")!=kind or obj.get("recording_sha256")!=r["sha256"]
                    or obj.get("approved") is not True):
                raise ValueError("Missing approval")
            if kind=="rights" and (obj.get("private_kaggle_evaluation") is not True
                    or obj.get("allow_noise_and_phone") is not True):
                raise ValueError("Missing permission for cloud processing and channel simulation")
            if kind=="review" and (obj.get("reviewers")!=r["reviewers"] or
                    obj.get("text_sha256")!=sha256(r["reference"].encode()).hexdigest()):
                raise ValueError("Review not bound to this reference")
            if kind=="overlap" and (obj.get("excluded_training_overlap") is not True or
                    not all(m["revision"] in obj.get("revisions",[]) for m in MODELS.values())):
                raise ValueError("Candidate overlap unresolved")
        metrics(r["reference"],"",r["critical"])
        checked(path.parent,r["wav"],r["sha256"])
    return rows


def preflight(manifest,name,pin):
    if not Path("/kaggle/working").is_dir() or not manifest.resolve().is_relative_to(Path("/kaggle/input")):
        raise ValueError("Only a private reviewed Kaggle Input is permitted")
    rows=reviewed(manifest,pin)
    import soundfile as sf
    import numpy as np
    for row in rows:
        a=sf.info(manifest.parent/row["wav"])
        if a.channels!=1 or a.format!="WAV" or a.samplerate!=16000 or not .5<=a.duration<=15:
            raise ValueError("Expected mono 16 kHz WAV, 0.5–15 seconds")
        audio,_=sf.read(manifest.parent/row["wav"],dtype="float32")
        if not np.isfinite(audio).all() or np.max(abs(audio))==0:
            raise ValueError("Silent or invalid input")
    gpu=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
    need=11000 if name in {"cleo","cohere"} else 6000
    if int(gpu)<need or shutil.disk_usage("/kaggle/working").free<MODELS[name]["bytes"]*2+2**30:
        raise ValueError("Insufficient VRAM or disk headroom")
    return rows


def download(name):
    from huggingface_hub import hf_hub_download
    m=MODELS[name]
    folder=Path("/kaggle/working/sada-models")/m["revision"]
    for f,size,pin in m["files"]:
        p=Path(hf_hub_download(m["repo"],f,revision=m["revision"],local_dir=folder))
        if p.stat().st_size!=size or (pin and digest(p)!=pin):
            raise ValueError("Checkpoint verification failed")
    return folder


def load(name,path,*,compute="float16"):
    if name in ("small","turbo","egypt"):
        if name=="egypt":
            from transformers import WhisperTokenizerFast, WhisperConfig
            cfg=WhisperConfig.from_pretrained(path,local_files_only=True)
            if cfg.num_mel_bins!=80 or cfg.vocab_size!=51865:
                raise ValueError("Unexpected Whisper architecture")
            from ctranslate2.converters import TransformersConverter
            output=path/"ct2"
            # Rebuild from the verified inputs after interrupted conversions.
            TransformersConverter(str(path),copy_files=["preprocessor_config.json"]).convert(
                str(output),quantization="float16",force=True)
            WhisperTokenizerFast.from_pretrained(path,local_files_only=True).backend_tokenizer.save(str(output/"tokenizer.json"))
            path=output
        from faster_whisper import WhisperModel
        model=WhisperModel(str(path),device="cuda",compute_type=compute,local_files_only=True)
        def decode(x):
            segments,_=model.transcribe(x,language="ar",beam_size=1,temperature=0,
                condition_on_previous_text=False,no_repeat_ngram_size=4,max_new_tokens=int(16+16*len(x)/16000))
            return "".join(s.text for s in segments)
        return decode
    import torch
    if name=="cleo":
        from qwen_asr import Qwen3ASRModel
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model=Qwen3ASRModel.from_pretrained(str(path),dtype=dtype,device_map="cuda:0")
        return lambda x:model.transcribe(audio=(x,16000),language="Arabic")[0].text
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration
    model=CohereAsrForConditionalGeneration.from_pretrained(path,local_files_only=True,
          trust_remote_code=False,dtype=torch.float16).to("cuda").eval()
    processor=AutoProcessor.from_pretrained(path,trust_remote_code=False,local_files_only=True)

    @torch.inference_mode()
    def decode(x):
        inputs=processor(x,sampling_rate=16000,return_tensors="pt",language="ar").to(model.device,dtype=model.dtype)
        result=model.generate(**inputs,max_new_tokens=256)
        text=processor.decode(result,skip_special_tokens=True)
        return text if isinstance(text,str) else text[0]
    return decode


def run(opts):
    name=opts.model
    rows=preflight(opts.manifest,name,opts.sha256)
    import numpy as np
    import soundfile as sf
    import psutil
    from signal_checks import telephone_channel
    if opts.approve_revision!=MODELS[name]["revision"]:
        raise ValueError("Separate approval for this exact model revision is required")
    import importlib.util
    needed={"egypt":["transformers","torch","ctranslate2","faster_whisper"],
            "cleo":["torch","qwen_asr"],"cohere":["torch","transformers"]}
    for dep in needed.get(name,["faster_whisper","ctranslate2"])+["scipy"]:
        if importlib.util.find_spec(dep) is None:
            raise ValueError("Missing "+dep)
    if name=="cohere":
        from transformers import CohereAsrForConditionalGeneration
    if name=="cleo":
        from qwen_asr import Qwen3ASRModel
    if name in ("small","turbo","egypt"):
        import ctranslate2
        if "float16" not in ctranslate2.get_supported_compute_types("cuda"):
            raise ValueError("CUDA FP16 unavailable")
    root=Path("/kaggle/working/sada-results")/opts.sha256
    root.mkdir(parents=True,exist_ok=True)
    target=root/(name+".json")
    if target.exists():
        raise ValueError("Result already exists. Use a fresh session.")
    path=download(name)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    finished=Event()
    usage=[]
    def sample():
        while not finished.is_set():
            mib=int(subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.used",
                "--format=csv,noheader,nounits"],text=True,timeout=5))
            usage.append((psutil.Process().memory_info().rss,mib))
            finished.wait(.15)
    thread=Thread(target=sample,daemon=True)
    thread.start()
    measurements=[]
    try:
        model=load(name,path)
        model(np.zeros(16000,dtype=np.float32))
        for r in rows:
            x,_=sf.read(opts.manifest.parent/r["wav"],dtype="float32")
            if not np.isfinite(x).all() or np.max(abs(x))==0:
                raise ValueError("Silent or invalid input")
            noise=np.random.default_rng(501).standard_normal(x.size)
            y=x+noise*np.linalg.norm(x)/np.linalg.norm(noise)*10**(-12/20)
            for condition,audio in [("original",x),("noise12",y/max(1,np.max(abs(y)))),("phone_sim",telephone_channel(x))]:
                audio=audio.astype(np.float32)
                start=perf_counter()
                text=model(audio)
                latency=perf_counter()-start
                measurements.append(dict(origin=r["origin"],channel=r["channel"],condition=condition,
                    source=r["sha256"],input=sha256(audio.tobytes()).hexdigest(),seconds=latency,
                    **metrics(r["reference"],text,r["critical"])))
    finally:
        finished.set()
        thread.join()
    totals={}
    for row in measurements:
        k="/".join(row[n] for n in ("origin","channel","condition"))
        group=totals.setdefault(k,{})
        for field in ("errors","words","char_errors","chars","phrases","phrase_hits","seconds"):
            group[field]=group.get(field,0)+row[field]
    for g in totals.values():
        g.update(wer=g["errors"]/g["words"],cer=g["char_errors"]/g["chars"],
                 phrase_recall=g["phrase_hits"]/g["phrases"] if g["phrases"] else None)
    target.write_text(json.dumps(dict(manifest=opts.sha256,model=MODELS[name],rows=measurements,
        totals=totals,peak_rss=max(x[0] for x in usage),peak_device_mib=max(x[1] for x in usage),
        packages=subprocess.check_output([sys.executable,"-m","pip","list","--format=json"],text=True)
        ),indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--manifest",type=Path)
    p.add_argument("--sha256")
    p.add_argument("--approve-revision")
    a=p.parse_args()
    if a.model and a.manifest and a.sha256 and a.approve_revision:
        run(a)
    else:
        for key,m in MODELS.items():
            print(key,m["repo"],m["revision"],m["bytes"])
        print("Preview only. No downloads or inference.")
