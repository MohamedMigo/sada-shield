"""Explicit Kaggle-only blind review and experimental fitting, separate from official releases."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from .data import digest, dump, grant, lines, text_hash
from .quality import RESERVED, audited_overlap
from .stages import fingerprint, stage
from .runtime import mounted, run_worker, worker
from .source_bundle import validate_source
from sada_runtime import require_kaggle

QWEN = ("Qwen/Qwen3-4B","1cfa9a7208912126459214e8b04321603b3df60c")


def launch(mode,source,source_hash,packet,snapshot,lock,blind_file,previous,install):
    require_kaggle()
    source = validate_source(source, source_hash)
    if mode=="review_ai":
        batch = mounted(blind_file)
        if digest(batch)!=lock:
            raise ValueError("Set the SHA-256 of this blind batch.")
        batch_rows=lines(batch)
        if len(batch_rows)>16 and any(r.get("review_pass")=="B" for r in batch_rows):
            raise ValueError("Bulk blind cross-review is on hold pending an independently audited reviewer. Use a diagnostic pilot of at most 16.")
        output = Path("/kaggle/working/sada-ai-reviews")/lock
        output.mkdir(exist_ok=True,parents=True)
        # Load previous successful per-token receipts within the worker. Never attach earlier pass labels to prompts.
        args = dict(mode=mode,batch=str(batch),out=str(output),prior=[str(mounted(p)) for p in previous])
        python,env = worker(install)
        run_worker(python,env,source,source_hash,"training.ai_jobs",args)
        return output
    if mode!="train_weak_fraud":
        raise ValueError("Unknown research job.")
    packet,snapshot = mounted(packet),mounted(snapshot)
    weak_rows(packet,snapshot,lock)
    roots = [Path("/kaggle/working/sada-training"),*(mounted(p) for p in previous)]
    key = fingerprint([mode,source_hash,lock,digest(packet/"additional_frozen.jsonl"),digest(packet/"independent.jsonl")])
    def execute(out):
        python,env = worker(install)
        args = dict(mode=mode,packet=str(packet),snapshot=str(snapshot),lock=lock,source_hash=source_hash,out=str(out))
        run_worker(python,env,source,source_hash,"training.ai_jobs",args)
    return stage(roots,mode,key,execute)[0]


def review_batch(batch,out,prior):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ai_review import ANGLES,PROMPT,PROTOCOL,SCHEMA,validate
    rows = lines(batch)
    if not rows or len({r["token"] for r in rows})!=len(rows) or len({r["review_pass"] for r in rows})!=1:
        raise ValueError("Expected one blind pass with unique tokens.")
    for r in rows:
        if (set(r)!={"token","text","protocol","review_pass"} or r["protocol"]!=PROTOCOL or r["review_pass"] not in ANGLES
                or not isinstance(r["text"],str) or not 0<len(r["text"])<=8000
                or len(r["token"])!=64 or any(c not in "0123456789abcdef" for c in r["token"])):
            raise ValueError("Invalid blinded input.")
    name,rev = QWEN
    model_id = name+"@"+rev
    tok = model = None
    for r in rows:
        uid = r["token"]+".json"
        dest = out/uid
        saved = next((p/uid for p in [out,*prior] if (p/uid).is_file()),None)
        if saved:
            result = json.loads(saved.read_bytes())
            if (result["token"]!=r["token"] or result["review_pass"]!=r["review_pass"] or
                    result["protocol"]!=PROTOCOL or result["model"]!=model_id):
                raise ValueError("Mismatched saved review.")
            validate({"text":r["text"]},result["result"])
        else:
            if model is None:
                tok = AutoTokenizer.from_pretrained(name,revision=rev,trust_remote_code=False)
                model = AutoModelForCausalLM.from_pretrained(name,revision=rev,torch_dtype=torch.float16,
                    use_safetensors=True,trust_remote_code=False).to("cuda").eval()
            prompt = PROMPT+" "+ANGLES[r["review_pass"]]+" Return only JSON matching "+json.dumps(SCHEMA)
            messages = [dict(role="system",content=prompt),dict(role="user",content=json.dumps(r["text"],ensure_ascii=False))]
            ids = tok.apply_chat_template(messages,add_generation_prompt=True,enable_thinking=False,
                                          return_tensors="pt").to("cuda")
            if ids.shape[1]+400>model.config.max_position_embeddings:
                raise ValueError("Full transcript exceeds reviewer's context.")
            with torch.inference_mode():
                generated = model.generate(ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=400)
            raw = tok.decode(generated[0,ids.shape[1]:],skip_special_tokens=True).split("</think>")[-1].strip()
            try:
                body = json.loads(raw)
                validate({"text":r["text"]},body)
            except (TypeError,KeyError,ValueError):
                print("Pending invalid response",r["token"],flush=True)
                continue
            result = dict(token=r["token"],protocol=PROTOCOL,review_pass=r["review_pass"],model=model_id,result=body)
        if saved!=dest:
            temp = dest.with_suffix(".tmp")
            dump(temp,result)
            temp.replace(dest)
    # Rebuild a complete import file for this batch, including reused receipts.
    from .data import write_lines
    write_lines(out/"import.jsonl",(json.loads((out/(r["token"]+".json")).read_bytes())
                for r in rows if (out/(r["token"]+".json")).is_file()))


def weak_rows(packet,snapshot,lock):
    from ai_review import validate
    from .diversity import generated
    m = json.loads((snapshot/"manifest.json").read_bytes())
    if m["sha256"]!=lock or fingerprint_manifest(m["files"])!=lock:
        raise ValueError("Snapshot checksum mismatch.")
    required = {"summary.json","weak-train.jsonl","independent-exclusions.jsonl","provenance.json"}
    if not required<=m["files"].keys():
        raise ValueError("Incomplete experimental receipt.")
    if any(digest(snapshot/name)!=m["files"][name] for name in required):
        raise ValueError("Experimental input checksum mismatch.")
    summary = json.loads((snapshot/"summary.json").read_bytes())
    registers = ("reserved.jsonl","additional_frozen.jsonl","independent.jsonl","grants.json")
    if summary.get("reference_sha256")!={name:digest(packet/name) for name in registers}:
        raise ValueError("Independent or frozen references differ from the review snapshot.")
    if (digest(packet/"candidates.jsonl")!=summary["source_sha256"] or digest(packet/"reserved.jsonl")!=RESERVED
            or summary["expand_audit"] or digest(snapshot/"provenance.json")!=digest(packet/"provenance.json")):
        raise ValueError("Source, audit or exclusion ledger mismatch.")
    rows = lines(snapshot/"weak-train.jsonl")
    if not rows or {r["label"] for r in rows}!={"scam","not_scam"}:
        raise ValueError("Experimental fitting needs eligible weak examples of both binary classes.")
    grants = json.loads((packet/"grants.json").read_bytes())
    for source in {r["source"] for r in rows}:
        grant(grants,source,"training_ok")
    originals = {r["id"]:r for r in lines(packet/"candidates.jsonl")}
    simulated = {r["id"]:r for r in generated()}
    massive = {r["id"]:text_hash(r) for r in originals.values() if r["source"]=="massive-ar-sa-train"}
    if any(r["source"]=="massive-ar-sa-train" for r in rows) and fingerprint(massive)!="a22b40315e83d3554585f5978163bdaf8b0c9dba2075d0dbd3587af9986d1e83":
        raise ValueError("MASSIVE training membership differs from the pinned subset.")
    seen = set()
    for r in rows:
        orig = originals[r["id"]]
        if (r["supervision"]!="experimental_ai_only" or r["split"]!="train" or orig["split"]!="train" or
            r["text_sha256"]!=text_hash(orig) or r["text"]!=orig["text"] or
            any(r[k]!=orig[k] for k in ("source","origin","family","dialect")) or
            r["source"] not in ("sada-sim-v1","sada-sim-v2","massive-ar-sa-train") or
            set(r["passes"])!={"A","B"} or r["semantic_group"] in seen):
            raise ValueError("Invalid, repeated or protected weak row.")
        seen.add(r["semantic_group"])
        if r["source"].startswith("sada-sim") and (orig!=simulated.get(r["id"]) or orig["core_id"]!=r["semantic_group"]):
            raise ValueError("Unverified synthetic training parent.")
        for vote in r["passes"].values():
            body = {k:v for k,v in vote.items() if k not in ("model","timestamp")}
            validate(orig,body)
            if (not vote["model"] or body["label"]!=r["label"] or body["confidence"]=="low" or body["quality"]<3 or
                    body["action"]!="keep" or set(body["flags"]) & {"unsafe","privacy","incoherent","ambiguous","unrealistic"}):
                raise ValueError("Weak review evidence conflicts.")
    return rows


def fingerprint_manifest(files):
    return sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()


def fit(packet,snapshot,lock,source_hash,out):
    from .models import CAMEL, SEED, fit_fraud
    rows = weak_rows(packet,snapshot,lock)
    refs = (lines(packet/"reserved.jsonl")+lines(packet/"additional_frozen.jsonl")+
            lines(packet/"independent.jsonl")+lines(snapshot/"independent-exclusions.jsonl"))
    overlap = audited_overlap(rows,refs)
    fit_fraud(rows,out)
    dump(out/"research-provenance.json",dict(supervision="experimental_ai_only",release=lock,
         source_zip=source_hash,base=CAMEL,seed=SEED,class_counts=dict(Counter(r["label"] for r in rows)),overlap=overlap,
         comparison_status="requires independent validation and held-out test",threshold=None,
         source_credits=json.loads((snapshot/"provenance.json").read_bytes())))
    (out/"MODEL_CARD.md").write_text("# Experimental AI-supervised SADA Fraud candidate\n\n"
        "Research weights only. Threshold selection and comparative performance require independent human evaluation.\n",
        encoding="utf-8")


if __name__=="__main__":
    require_kaggle()
    a = json.loads(sys.argv[1])
    if a["mode"]=="review_ai":
        review_batch(Path(a["batch"]),Path(a["out"]),[mounted(p) for p in a["prior"]])
    elif a["mode"]=="train_weak_fraud":
        fit(mounted(a["packet"]),mounted(a["snapshot"]),a["lock"],a["source_hash"],Path(a["out"]))
    else:
        raise ValueError("Unknown research job.")
