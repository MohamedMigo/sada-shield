"""Isolated CAMeLBERT-DA worker for the ASLC-448 historical experiment."""
import json
from pathlib import Path
import sys
from time import perf_counter

from . import models
from .data import dump, lines
from .legacy_data import baseline_predictor, measure, original_pipeline, split_ids, summarize, verify_rows
from sada_runtime import require_kaggle

RECIPE = dict(epochs=3, learning_rate=2e-5, weight_decay=.01, batch_size=4, gradient_clip=1.,
              max_tokens_per_window=256, max_windows=3, seed=models.SEED, base=list(models.CAMEL),
              optimizer="AdamW", selection="fixed final epoch; decision threshold fitted on validation only")


def fit_epoch(model, tokenizer, train, optimizer, epoch):
    import torch
    model.train()
    device = next(model.parameters()).device
    for batch in models.batches(train,RECIPE["batch_size"],epoch-1):
        targets = torch.tensor([training_label(row) for row in batch],device=device)
        optimizer.zero_grad(set_to_none=True)
        logits = models.fraud_logits(model,tokenizer,batch)
        torch.nn.functional.cross_entropy(logits,targets).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),RECIPE["gradient_clip"])
        optimizer.step()


def training_label(row):
    if row["split"]!="train" or row["label"] not in ("not_scam","scam"):
        raise ValueError("Legacy optimizer accepts original binary training labels only.")
    return int(row["label"]=="scam")


def save_resume(path, optimizer, device):
    import torch
    state = dict(optimizer=optimizer.state_dict(),cpu_rng=torch.get_rng_state())
    if device.type=="cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state(device)
    torch.save(state,path)


def restore_resume(path, optimizer, device):
    import torch
    state = torch.load(path,map_location="cpu",weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if device.type=="cuda":
        torch.cuda.set_rng_state(state["cuda_rng"],device)


def performance_environment():
    from importlib.metadata import version
    import platform
    import torch
    return dict(gpu=torch.cuda.get_device_name(0), vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                torch=str(torch.__version__),cuda=torch.version.cuda,python=platform.python_version(),
                cpu=platform.processor() or platform.machine(),
                packages={n:version(n) for n in ("transformers","scikit-learn","tokenizers","numpy","safetensors","joblib")})


def memory():
    import torch
    return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())


def train_epoch(args,out):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    prep = Path(args["prepared"])
    epoch = args["epoch"]
    if epoch not in range(1,RECIPE["epochs"]+1) or (epoch==1)!=(args["previous"] is None):
        raise ValueError("Invalid legacy epoch chain.")
    rows = verify_rows(lines(prep/"train.jsonl"),"train")
    if epoch==1:
        source,revision = models.CAMEL
        options = dict(revision=revision,trust_remote_code=False)
    else:
        previous = Path(args["previous"])
        meta = json.loads((previous/"epoch.json").read_bytes())
        if meta["epoch"]!=epoch-1 or meta["recipe"]!=RECIPE:
            raise ValueError("Checkpoint epoch or training recipe mismatch.")
        source = previous/"model"
        options = dict(local_files_only=True,trust_remote_code=False)
    models.seed()
    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(source,**options)
    model = AutoModelForSequenceClassification.from_pretrained(source,**options,use_safetensors=epoch>1,num_labels=2,
               id2label={0:"not_scam",1:"scam"},label2id={"not_scam":0,"scam":1}).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(),lr=RECIPE["learning_rate"],weight_decay=RECIPE["weight_decay"])
    if epoch>1:
        restore_resume(previous/"resume.pt",optimizer,next(model.parameters()).device)
    torch.cuda.synchronize()
    start = perf_counter()
    fit_epoch(model,tokenizer,rows,optimizer,epoch)
    torch.cuda.synchronize()
    stats = dict(epoch=epoch,training_seconds=perf_counter()-start,training_memory=memory(),recipe=RECIPE,
                 environment=performance_environment())
    model.save_pretrained(out/"model",safe_serialization=True)
    tokenizer.save_pretrained(out/"model")
    if epoch<RECIPE["epochs"]:
        save_resume(out/"resume.pt",optimizer,next(model.parameters()).device)
    else:
        val = verify_rows(lines(prep/"validation.jsonl"),"validation")
        scores=models.fraud_scores(model,tokenizer,val)
        models.freeze_threshold(val,scores,"scam",out)
        dump(out/"validation-predictions.json",[dict(id=r["id"],truth=r["label"],score=s)
                                                for r,s in zip(val,scores,strict=True)])
    dump(out/"epoch.json",stats)


def locked_threshold(checkpoint):
    stamp=json.loads((checkpoint/"epoch.json").read_bytes())
    lock=json.loads((checkpoint/"threshold.json").read_bytes())
    if (stamp["epoch"]!=RECIPE["epochs"] or stamp["recipe"]!=RECIPE or lock["split"]!="validation" or
            lock["positive"]!="scam" or lock["ids"]!=split_ids()["validation"] or not 0<=lock["threshold"]<=1):
        raise ValueError("Expected the fixed final epoch and original validation-only threshold.")
    return lock


def evaluate(args,out):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    checkpoint=Path(args["checkpoint"])
    lock=locked_threshold(checkpoint)
    test=verify_rows(lines(Path(args["test"])),"test")
    warmup=verify_rows(lines(Path(args["prepared"])/"train.jsonl"),"train")[0]
    path=Path(args["baseline"])
    baseline=original_pipeline(path)
    baseline_rows=measure(test,baseline_predictor(baseline),warmup)
    torch.cuda.reset_peak_memory_stats()
    model_dir=checkpoint/"model"
    model=AutoModelForSequenceClassification.from_pretrained(model_dir,local_files_only=True).to("cuda").eval()
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    def predict(row):
        score=models.fraud_scores(model,tokenizer,[row])[0]
        return ("scam" if score>=lock["threshold"] else "not_scam"),score
    candidate_rows=measure(test,predict,warmup,torch.cuda.synchronize)
    candidate=summarize(test,candidate_rows)
    candidate.update(model_package_bytes=sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file()),
                     weights_bytes=sum(p.stat().st_size for p in model_dir.glob("*.safetensors")),inference_memory=memory())
    reference=summarize(test,baseline_rows)
    reference.update(model_package_bytes=path.stat().st_size,inference_device="cpu",inference_gpu_bytes=None)
    paired=[dict(id=r["id"],truth=r["label"],candidate=c,baseline=b)
            for r,c,b in zip(test,candidate_rows,baseline_rows,strict=True)]
    common=[i for i,b in enumerate(baseline_rows) if b["label"] is not None]
    common_candidate=summarize([test[i] for i in common],[candidate_rows[i] for i in common]) if common else None
    dump(out/"predictions.json",paired)
    dump(out/"evaluation.json",dict(task="ASLC-448 v5 original publisher binary labels",split="historical test",
         candidate=candidate,baseline=reference,candidate_on_common=common_candidate,
         threshold=lock["threshold"],environment=performance_environment(),
         latency_method="One untimed training-row warmup per model, then one wall-clock observation per test call, batch size one. Includes preprocessing; GPU synchronized. Excludes model loading and explanations.",
         memory_method="Peak PyTorch allocator bytes on the selected GPU; excludes driver memory and other processes.",
         ranking="Scam score. PR-AUC uses trapezoids with tied scores grouped; average precision is separate."))


if __name__=="__main__":
    require_kaggle()
    args=json.loads(sys.argv[1])
    if args["action"]=="epoch":
        train_epoch(args,Path(args["out"]))
    elif args["action"]=="evaluate":
        evaluate(args,Path(args["out"]))
    else:
        raise ValueError("Unknown legacy worker action.")
