"""Hosted, single-model workers. No inference on import."""
from hashlib import sha1, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
import json
import os
import shutil
import subprocess
import sys
import wave

import sada_runtime as rt
from p9_common import (ASR, CHANNELS, DETECTORS, LLMS, WEIGHTS, cohort, ev, fingerprint,
                       prepare, require, save, voice_pcm)

CACHE = rt.SCRATCH / "phase9-assets"


def catalog(name):
    if name in ASR:
        return ASR[name]
    if name == "aradf":
        import sada_models as sm
        return dict(repo=sm.REPOS[name], revision=sm.REVISIONS[name], license="apache-2.0",
                    files=[[f,*p] for f,p in sm.WEIGHTS[name].items()])
    repo, revision, file, size, pin = WEIGHTS[name]
    return dict(repo=repo, revision=revision, license="mit" if name=="rawnet" else "apache-2.0",
                files=[[file, size, pin]])


def metadata(name):
    from urllib.request import Request, urlopen
    rt.require_kaggle()
    m = catalog(name)
    url = "https://huggingface.co/api/models/"+m["repo"]+"/revision/"+m["revision"]+"?blobs=true"
    headers = {}
    if name == "cohere":
        require(os.environ.get("HF_TOKEN"), "Accept Cohere terms and grant a private read token")
        headers["Authorization"] = "Bearer "+os.environ["HF_TOKEN"]
    with urlopen(Request(url, headers=headers), timeout=30) as response:
        doc = json.loads(response.read(1500000))
    require(doc["sha"] == m["revision"] and doc["cardData"]["license"] == m["license"],
            "License or revision drift")
    files = {r["rfilename"]:r for r in doc["siblings"]}
    for f, size, pin in m["files"]:
        info = files[f]
        require(info["size"] == size and info.get("lfs",{}).get("sha256") == pin,
                "Model asset metadata changed")
    return files


def fetch(name):
    from huggingface_hub import hf_hub_download
    rt.require_kaggle()
    m = catalog(name)
    manifests = metadata(name)
    root = CACHE / m["revision"]
    root.mkdir(parents=True, exist_ok=True)
    pending = sum(n for f,n,_ in m["files"] if not (root/f).is_file())
    reserve = (2 if name == "egypt" else 1)*rt.GIB
    require(shutil.disk_usage(root).free > pending+reserve, "Insufficient weight staging space")
    for f, size, pin in m["files"]:
        p = Path(hf_hub_download(m["repo"], f, revision=m["revision"], local_dir=root))
        require(p.resolve() == (root/f).resolve() and not p.is_symlink() and p.stat().st_size == size,
                "Unexpected weight size or path")
        if pin:
            require(ev.digest(p) == pin, "Bad weight hash")
        else:
            header = b"blob "+str(size).encode()+b"\0"
            require(size < 10_000_000 and sha1(header+p.read_bytes()).hexdigest() == manifests[f]["blobId"],
                    "Auxiliary file mismatch")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return root


def asr(model, root, cases, export_to=None):
    import numpy as np
    import soundfile as sf
    from phase8_asr import load, metrics
    from signal_checks import telephone_channel
    name = model.removesuffix("-int8")
    compute = "int8_float16" if model != name else "float16"
    path = fetch(name)
    if export_to and name in ("cleo","cohere"):
        # Leave gated/native checkpoints in scratch and export a hash-verified rehydration recipe.
        return dict(compute="native", files={}, model=ASR[name], experimental=True,
                    runtime="Kaggle only", snapshot={f:ev.digest(path/f) for f,_,_ in ASR[name]["files"]})
    started = perf_counter()
    decode = load(name, path, compute=compute)
    if export_to:
        source = path/"ct2" if name == "egypt" else path
        artifacts = {}
        for p in sorted(source.iterdir()):
            if p.is_file() and p.suffix in (".bin",".txt",".json"):
                artifacts[p.name] = ev.digest(p)
        require({"model.bin","config.json","tokenizer.json"} <= set(artifacts), "Incomplete CT2 model")
        require(shutil.disk_usage(rt.WORK).free > sum((source/f).stat().st_size for f in artifacts)+rt.GIB,
                "Insufficient private export space")
        destination = export_to/"model"
        destination.mkdir(parents=True, exist_ok=False)
        for f,digest in artifacts.items():
            require(ev.digest(Path(shutil.copyfile(source/f, destination/f))) == digest, "Export corruption")
        return dict(compute=compute, files=artifacts, model=ASR[name], experimental=True)
    decode(np.zeros(16000, dtype=np.float32))
    loaded = perf_counter()-started
    out = []
    for r in cases:
        x, rate = sf.read(root/r["wav"], dtype="float32")
        require(rate == 16000 and np.isfinite(x).all() and np.max(abs(x))>0, "Invalid input")
        noise = np.random.default_rng(501).standard_normal(x.size)
        noisy = x+noise*np.linalg.norm(x)/np.linalg.norm(noise)*10**(-12/20)
        for channel, data in zip(CHANNELS, (x, noisy/max(1,np.max(abs(noisy))), telephone_channel(x))):
            pcm = data.astype("float32")
            pin = sha256(pcm.tobytes()).hexdigest()
            started = perf_counter()
            text = decode(pcm)
            elapsed = perf_counter()-started
            out.append(dict(source=r["sha256"], origin=r["origin"], channel=r["channel"], condition=channel,
                            input=pin, duration=len(pcm)/16000, seconds=elapsed,
                            **metrics(r["reference"], text, r["critical"])))
    return dict(revision=ASR[name]["revision"], compute=compute if name!="cleo" else "native-fp16-or-bf16",
                load_and_warm_s=loaded, rows=out)


def detector(name, root, cases):
    import numpy as np
    import torch
    import sada_models as sm
    from p9_controls import RawNetLite, load_detector
    if name == "aradf":
        metadata(name)
        sm.check_runtime(name)
        folder, files = sm.inspect_model(name)
        for f in sm.WEIGHTS[name]:
            sm.aradf_checkpoint_space(folder, require_space=True)
            sm.asset(name, files[f], folder, weights=True)
        revision = sm.REVISIONS[name]
    elif name == "aasist":
        prepare.ROOT = CACHE / "naver"
        prepare.models("aasist")
        predict = load_detector(prepare.ROOT/"aasist-l", "cuda")
        revision = prepare.AASIST.rsplit("/",1)[1]
    else:
        repo, revision, file, _, _ = WEIGHTS["rawnet"]
        net = RawNetLite()
        net.load_state_dict(torch.load(fetch(name)/file, map_location="cpu", weights_only=True), strict=True)
        net.to("cuda").eval()
    results, inputs = [], []
    with TemporaryDirectory(dir=rt.SCRATCH) as folder_tmp:
        for i,r in enumerate(cases):
            raw = voice_pcm(root/r["path"], r["condition"])
            require(len(raw)==129200 and sha256(raw).hexdigest()==r["pcm"], "Voice input changed")
            row = dict(input=r["pcm"], source=r["sha256"], id=r["id"], condition=r["condition"],
                       positive=r["authenticity"]=="spoof", generator=r.get("generator_family"))
            if name == "aradf":
                wav = Path(folder_tmp)/f"{i}.wav"
                with wave.open(str(wav),"wb") as f:
                    f.setparams((1,2,16000,0,"NONE","NONE"))
                    f.writeframes(raw)
                inputs.append((wav,row))
                continue
            x = np.frombuffer(raw, dtype="<i2").astype("float32") / 32768
            start = perf_counter()
            if name == "aasist":
                logits = predict(x)
                score = logits["spoof_logit"] - logits["bonafide_logit"]
            else:
                # Preserve the Phase 7 normalization and 3-second receptive field.
                with torch.inference_mode():
                    score = net(torch.from_numpy(x[:48000]/np.max(abs(x)))[None,None].to("cuda")).item()
            results.append(dict(row, score=score, seconds=perf_counter()-start))
        if name=="aradf":
            for row in sm.aradf_rows(name, folder, inputs):
                results.append(dict(row,score=-row["bonafide_score"],seconds=row["inference_s"]))
    return dict(revision=revision, rows=results, observed_samples=48000 if name=="rawnet" else 64600)


INTENTS = (("voice", "فحص الصوت"), ("language", "تفسير الكلام"), ("summary", "تلخيص"),
           ("code", "سرية البيانات والرموز"), ("safety", "خطوات التحقق والحماية"),
           ("help", "التعرف على المساعد"))


def options(offset):
    # Every intent appears under every letter exactly once per prompt.
    return dict(zip("ABCDEF", INTENTS[offset:] + INTENTS[:offset]))


def predict_topic(llm, case, offset=0):
    # The authored topic, expected guidance and answer grammar do not enter this prompt.
    from llama_cpp import LlamaGrammar
    choices = options(offset)
    history = "\n".join(h["question"] for h in case["history"])
    task = ("اختر حرفًا واحدًا يعبر عن غرض آخر سؤال في الحوار. "
            + "، ".join(letter+" "+pair[1] for letter,pair in choices.items()) + ".\n")
    question = "<|im_start|>user\n"+task+history+"\n"+case["question"]+"<|im_end|>\n<|im_start|>assistant\n"
    tokens = llm.tokenize(question.encode(),add_bos=False,special=True)
    require(len(tokens)<1500, "Intent prompt too long")
    grammar = LlamaGrammar.from_string('root ::= [ABCDEF]',verbose=False)
    llm.reset()
    token = next(llm.generate(tokens,grammar=grammar,temp=0.0,reset=True))
    letter = llm.detokenize([token]).decode("ascii").strip()
    require(letter in tuple("ABCDEF"),"Invalid intent output")
    return dict(letter=letter, topic=choices[letter][0])


def assistant(name, cases):
    import codecs
    import llama_cpp
    from dialogue import prompt, grammar, slots, valid_prefix
    _, revision, file, _, _ = WEIGHTS[name]
    path = fetch(name)/file
    before = perf_counter()
    llm = llama_cpp.Llama(model_path=str(path), n_ctx=1536, n_threads=4, n_batch=128,
                          n_gpu_layers=0, verbose=False, seed=407)
    load_s = perf_counter()-before
    results = []
    for case in cases:
        start = perf_counter()
        parts = slots(case["topic"], case["observed"])
        rule = llama_cpp.LlamaGrammar.from_string(grammar(parts), verbose=False)
        tokens = llm.tokenize(prompt(case).encode(),add_bos=False,special=True)
        require(len(tokens)<=1408, "History exceeds context")
        decoder = codecs.getincrementaldecoder("utf8")()
        llm.reset()
        text, first, count = "", None, 0
        for token in llm.generate(tokens,temp=.55,top_p=.92,grammar=rule,reset=True):
            if token == llm.token_eos() or count>=112:
                break
            count += 1
            if first is None:
                first = perf_counter()-start
            text += decoder.decode(llm.detokenize([token]))
            require(valid_prefix(parts,text), "Unconstrained generation")
            if valid_prefix(parts,text,True):
                break
        require(first is not None and valid_prefix(parts,text,True), "Incomplete reply")
        results.append(dict(id=case["id"], input=fingerprint(case), text=text, first_s=first,
                            seconds=perf_counter()-start, tokens=count))
    for row, case in zip(results,cases):
        answers = [predict_topic(llm,case,i) for i in range(len(INTENTS))]
        row["rotations"] = answers
        row["inferred_topic"] = answers[0]["topic"]
        row["topic_match"] = row["inferred_topic"] == case["topic"]
    return dict(revision=revision, load_s=load_s, rows=results)


def probe(model):
    import psutil
    if model in LLMS:
        import llama_cpp
        require(llama_cpp.__version__=="0.3.2", "llama runtime drift")
        return
    if model in DETECTORS:
        import sada_models as sm
        sm.check_runtime("aradf")
        return
    import scipy.signal
    import soundfile
    import torch
    require(torch.__version__=="2.8.0+cu126" and torch.cuda.is_available() and torch.backends.cudnn.is_available()
            and torch.version.cuda=="12.6", "CUDA 12.6 / cuDNN required")
    if model == "cohere":
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration
    elif model == "cleo":
        from qwen_asr import Qwen3ASRModel
    else:
        import ctranslate2
        from ctranslate2.converters import TransformersConverter
        from faster_whisper import WhisperModel
        from transformers import WhisperTokenizerFast
        dtype = "int8_float16" if model.endswith("-int8") else "float16"
        require(dtype in ctranslate2.get_supported_compute_types("cuda"), "Unsupported compute type")


def run(job):
    rt.require_kaggle()
    model, task = job["model"], job["task"]
    manifest = Path(job["release"])
    rows = cohort(manifest, job["pin"], task)
    if task != "assistant":
        rows = [r for r in rows if r["split"]==job["split"]]
    probe(model)
    import psutil
    stop = Event()
    usage = []
    def monitor():
        while True:
            gpu = None
            if task != "assistant":
                gpu = int(subprocess.check_output(["nvidia-smi","-i",os.environ["CUDA_VISIBLE_DEVICES"],
                    "--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True,timeout=8))
            usage.append((psutil.Process().memory_info().rss,gpu))
            if stop.wait(.2):
                return
    thread = Thread(target=monitor, daemon=True)
    thread.start()
    try:
        if task=="asr":
            data = asr(model, manifest.parent, rows, Path(job["export"]) if job.get("export") else None)
        elif task=="voice":
            data = detector(model, manifest.parent, rows)
        else:
            data = assistant(model, rows)
    finally:
        stop.set()
        thread.join()
    require(usage, "No memory samples")
    versions = json.loads(subprocess.check_output([sys.executable,"-m","pip","list","--format=json"],text=True))
    data.update(peak_rss=max(x for x,_ in usage), peak_device_mib=max(y for _,y in usage) if task!="assistant" else None,
                samples=len(usage), packages=versions, python=sys.version.split()[0], gpu=job["gpu"])
    save(Path(job["target"]), dict(key=job["key"], data=data, checksum=fingerprint(data)))


if __name__=="__main__":
    run(json.loads(sys.stdin.read()))
