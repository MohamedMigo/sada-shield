"""Candidate-only GPU training and locked test scoring. Heavy imports are deferred."""
import json
import math
import random
from time import perf_counter

from .data import digest, dump, lines
from phase2b import binary_metrics, choose_threshold, points

CAMEL = ("CAMeL-Lab/bert-base-arabic-camelbert-da","231698eab9ebf0ae7b518a64277b81b2fe829f2d")
XLSR = ("facebook/wav2vec2-xls-r-300m","1a640f32ac3e39899438a2931f9924c02f080a54")
BASELINE_HASH = "ce8a7162dd6fcad07219720fbff61ebc3440308188c8e05bcedb0037e67622c0"
XLSR_WEIGHTS = "d5e490574712ad0a6736923b9ed11d4cd51c78609c36205f704fc4e87b11d2e0"
SEED = 42


def seed():
    from sada_runtime import require_kaggle
    require_kaggle()
    import numpy as np
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Select a Kaggle GPU accelerator.")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def batches(rows, size, epoch=None):
    order = list(rows)
    if epoch is not None:
        random.Random(SEED+epoch).shuffle(order)
    for start in range(0,len(order),size):
        yield order[start:start+size]


def fraud_logits(model, tokenizer, batch):
    import torch
    # Bound activation memory while retaining opening, middle and closing evidence in long calls.
    inputs = tokenizer([r["text"] for r in batch], return_tensors="pt", padding=True,
                       truncation=True, max_length=256, return_overflowing_tokens=True)
    owner = inputs.pop("overflow_to_sample_mapping")
    keep = []
    for i in range(len(batch)):
        indices = (owner==i).nonzero().flatten().tolist()
        keep.extend(indices if len(indices)<=3 else [indices[0],indices[len(indices)//2],indices[-1]])
    device = next(model.parameters()).device
    owner = owner[keep].to(device)
    logits = model(**{k:v[keep].to(device) for k,v in inputs.items()}).logits
    return torch.stack([logits[owner==i].mean(0) for i in range(len(batch))])


def fraud_scores(model, tokenizer, rows):
    import torch
    model.eval()
    with torch.inference_mode():
        return [s for batch in batches(rows,4) for s in fraud_logits(model,tokenizer,batch).softmax(-1)[:,1].tolist()]


def freeze_threshold(rows, scores, positive, destination):
    if not rows or any(r["split"]!="validation" for r in rows) or len(rows)!=len(scores):
        raise ValueError("Threshold fitting accepts aligned validation predictions only.")
    pairs = [(s,r["label"]==positive) for r,s in zip(rows,scores)]
    threshold = float(choose_threshold(pairs))
    dump(destination/"threshold.json", dict(split="validation",positive=positive,threshold=threshold,
         rule="score >= threshold; maximum validation F1, higher threshold wins ties",
         validation=binary_metrics(pairs,threshold), ids=[r["id"] for r in rows]))


def train_fraud(prepared, out):
    train, val = partitions(prepared)
    model, tokenizer = fit_fraud(train,out)
    freeze_threshold(val,fraud_scores(model,tokenizer,val),"scam",out)


def fit_fraud(train,out):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    seed()
    name, rev = CAMEL
    tokenizer = AutoTokenizer.from_pretrained(name,revision=rev)
    model = AutoModelForSequenceClassification.from_pretrained(name,revision=rev,num_labels=2,
                id2label={0:"not_scam",1:"scam"},label2id={"not_scam":0,"scam":1}).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(),lr=2e-5)
    for epoch in range(3):
        model.train()
        for batch in batches(train,4,epoch):
            targets = torch.tensor([int(r["label"]=="scam") for r in batch], device="cuda")
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(fraud_logits(model,tokenizer,batch), targets).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
    model.save_pretrained(out/"model", safe_serialization=True)
    tokenizer.save_pretrained(out/"model")
    return model,tokenizer


def partitions(prepared):
    rows = [lines(prepared/(split+".jsonl")) for split in ("train","validation")]
    for group,split in zip(rows,("train","validation")):
        if not group or any(r["split"]!=split for r in group):
            raise ValueError("Unexpected rows in "+split)
    return rows


def audio_window(row, media, samples):
    from .voice_qc import decode, duration_ok
    path = (media/row["path"]).resolve()
    if not path.is_relative_to(media.resolve()):
        raise ValueError("Audio changed after release validation.")
    signal, _, _, duration, _ = decode(path, row["sha256"])
    if not duration_ok(duration):
        raise ValueError("Exclude out-of-range audio before feature extraction.")
    return signal[:samples]


def audio_features(encoder, processor, rows, media):
    import torch
    features = []
    encoder.eval()
    with torch.no_grad():
        for row in rows:
            signal = audio_window(row, media, 64000)
            inputs = processor(signal,sampling_rate=16000,return_tensors="pt").to(next(encoder.parameters()).device)
            features.append(encoder(**inputs).last_hidden_state.mean(1).detach().cpu())
    return torch.cat(features)


def audio_encoder():
    from sada_runtime import require_kaggle
    require_kaggle()
    from transformers import AutoFeatureExtractor, Wav2Vec2Model
    name, rev = XLSR
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(name, "pytorch_model.bin", revision=rev)
    if digest(path) != XLSR_WEIGHTS:
        raise ValueError("Unexpected XLS-R checkpoint digest.")
    processor = AutoFeatureExtractor.from_pretrained(name, revision=rev, trust_remote_code=False)
    encoder = Wav2Vec2Model.from_pretrained(name, revision=rev, use_safetensors=False,
                                            trust_remote_code=False).to("cuda").eval()
    encoder.requires_grad_(False)
    return encoder, processor


def extract_audio(prepared, media, out):
    """No test features or labels in the resumable head-training input."""
    import torch
    from safetensors.torch import save_file
    seed()
    train, val = partitions(prepared)
    torch.cuda.reset_peak_memory_stats()
    encoder, processor = audio_encoder()
    torch.cuda.synchronize()
    start = perf_counter()
    features = {k: audio_features(encoder, processor, rows, media)
                for k, rows in (("train", train), ("validation", val))}
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    save_file(features, str(out / "features.safetensors"))
    processor.save_pretrained(out / "processor")
    dump(out / "features.json", dict(encoder=list(XLSR), weights_sha256=XLSR_WEIGHTS,
         rows={k: digest(prepared / (k+".jsonl")) for k in features},
         seconds=elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated()))


def train_audio(prepared, features, out):
    import shutil
    import torch
    from safetensors.torch import load_file, save_file
    seed()
    train, val = partitions(prepared)
    info = json.loads((features / "features.json").read_bytes())
    if (info["encoder"] != list(XLSR) or info["weights_sha256"] != XLSR_WEIGHTS or
            info["rows"] != {s: digest(prepared/(s+".jsonl")) for s in ("train", "validation")}):
        raise ValueError("Features do not match the encoder or ordered training/validation manifests.")
    vectors = load_file(str(features / "features.safetensors"))
    if set(vectors) != {"train", "validation"} or any(
            vectors[s].shape != (len(rows), 1024) or not torch.isfinite(vectors[s]).all()
            for s, rows in (("train", train), ("validation", val))):
        raise ValueError("Invalid frozen XLS-R representations.")
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    x, v = vectors["train"].cuda(), vectors["validation"].cuda()
    y = torch.tensor([int(r["label"]=="spoof") for r in train],device="cuda")
    head = torch.nn.Linear(x.shape[1],2).to("cuda")
    optimizer = torch.optim.AdamW(head.parameters(),lr=.001)
    for epoch in range(12):
        for idx in batches(range(len(y)),32,epoch):
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(head(x[idx]),y[idx]).backward()
            optimizer.step()
    with torch.inference_mode():
        scores = head.eval()(v).softmax(-1)[:,1].tolist()
    model_dir = out/"model"
    model_dir.mkdir()
    save_file(head.cpu().state_dict(),str(model_dir/"head.safetensors"))
    shutil.copytree(features/"processor",model_dir,dirs_exist_ok=True)
    dump(out/"training.json", dict(extraction=info, epochs=12, batch_size=32, optimizer="AdamW",
         learning_rate=.001, head_fit_and_validation_s=perf_counter()-start,
         head_peak_allocated_bytes=torch.cuda.max_memory_allocated()))
    dump(model_dir/"encoder.json",dict(repo=XLSR[0],revision=XLSR[1],frozen=True,window_samples=64000,
            sample_rate=16000,padding="none",pooling="mean over frames",hidden_size=x.shape[1],labels=["bonafide","spoof"]))
    freeze_threshold(val,scores,"spoof",out)


def evaluate(task, prepared, trained, media, baseline, out):
    from sada_runtime import require_kaggle
    require_kaggle()
    import torch
    rows = lines(prepared/"test.jsonl")
    if not rows or any(r["split"]!="test" for r in rows):
        raise ValueError("Expected only independent test rows.")
    lock = json.loads((trained/"threshold.json").read_bytes())
    if lock["split"]!="validation" or set(lock["ids"]) & {r["id"] for r in rows}:
        raise ValueError("Threshold lock overlaps held-out test.")
    positive, threshold = lock["positive"],lock["threshold"]
    baseline_rows = None
    if task=="fraud":
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from sada.modules.fraud_nlp.model import load_model, predict_text
        if digest(baseline)!=BASELINE_HASH:
            raise ValueError("Unexpected baseline artifact. Refusing joblib deserialization.")
        original = load_model(baseline)
        baseline_rows = []
        for r in rows:
            try:
                baseline_rows.append(predict_text(original,r["text"]))
            except ValueError as e:
                if "no terms recognized" not in str(e):
                    raise
                baseline_rows.append(None)
        model = AutoModelForSequenceClassification.from_pretrained(trained/"model",local_files_only=True).to("cuda")
        tokenizer = AutoTokenizer.from_pretrained(trained/"model",local_files_only=True)
        scores = fraud_scores(model,tokenizer,rows)
    else:
        from safetensors.torch import load_file
        if (positive != "spoof" or lock["ids"] != [r["id"] for r in lines(prepared/"validation.jsonl")]
                or not 0 <= threshold <= 1):
            raise ValueError("Incorrect voice validation threshold lock.")
        from .stages import fingerprint
        audit = json.loads((prepared/"provenance.json").read_bytes())["checks"]
        if fingerprint(rows) != audit["test_manifest"]:
            raise ValueError("Unexpected Voice v2 held-out manifest.")
        encoder,processor = audio_encoder()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = perf_counter()
        x = audio_features(encoder,processor,rows,media)
        head = torch.nn.Linear(x.shape[1],2)
        head.load_state_dict(load_file(str(trained/"model/head.safetensors")),strict=True)
        with torch.inference_mode():
            scores = head.eval()(x).softmax(-1)[:,1].tolist()
    report,measurements = score_report(task,rows,scores,baseline_rows,positive,threshold)
    if task == "deepfake":
        torch.cuda.synchronize()
        m = report["candidate"]
        m["confusion_matrix"] = [[m["tn"],m["fp"]],[m["fn"],m["tp"]]]
        report.update(matrix_order=["bonafide","spoof"],peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      evaluation_seconds=perf_counter()-start,
                      timing_scope="After encoder load, including audio I/O, feature extraction, CPU head and metrics.")
    report["threshold_sha256"] = digest(trained/"threshold.json")
    dump(out/"evaluation.json",report)
    dump(out/"predictions.json",measurements)


def pr_metrics(pairs):
    """Group score ties and integrate precision over increasing recall."""
    positives=sum(y for _,y in pairs)
    if positives==0 or positives==len(pairs):
        return dict(pr_auc=None,average_precision=None)
    area=average=previous_recall=0.
    previous_precision=1.
    for _,tp,fp,_,_ in points(pairs):
        recall=tp/positives
        precision=tp/(tp+fp)
        change=recall-previous_recall
        area+=change*(precision+previous_precision)/2
        average+=change*precision
        previous_recall,previous_precision=recall,precision
    return dict(pr_auc=area,average_precision=average)


def score_report(task,rows,scores,baseline_rows,positive,threshold):
    if (not rows or any(r["split"]!="test" for r in rows)
            or any(not math.isfinite(s) or not 0<=s<=1 for s in scores)
            or len({r["id"] for r in rows})!=len(rows)
            or (task=="fraud" and (baseline_rows is None or len(baseline_rows)!=len(rows)))):
        raise ValueError("Expected paired measurements on unique held-out IDs.")
    pairs = [(s,r["label"]==positive) for r,s in zip(rows,scores,strict=True)]
    measurements = [dict(id=r["id"],family=r["family"],dialect=r["dialect"],truth=r["label"],score=s,
                         category=r.get("category"),source=r["source"],generator=r.get("generator"))
                    for r,s in zip(rows,scores)]
    report = dict(task=task,test_rows=len(rows),
                  candidate=dict(**binary_metrics(pairs,threshold),**pr_metrics(pairs)),candidate_coverage=1.,
                  pr_auc_method="trapezoidal precision-recall area with tied scores grouped",automatic_promotion=False)
    if baseline_rows is not None:
        common, decisions = [], []
        for i,res in enumerate(baseline_rows):
            measurements[i]["baseline_label"] = res["label"] if res else None
            measurements[i]["baseline_probability"] = res["scam_probability"] if res else None
            if res:
                decisions.append((int(res["label"]=="scam"),pairs[i][1]))
                common.append(pairs[i])
        summary = binary_metrics(decisions,.5)
        # The baseline uses its original decision method. Rank metrics use continuous scores.
        ranked = binary_metrics([(r["scam_probability"],p[1]) for p,r in zip(pairs,baseline_rows) if r],.5)
        summary.update(roc_auc=ranked["roc_auc"],eer=ranked["eer"])
        summary.update(pr_metrics([(r["scam_probability"],p[1]) for p,r in zip(pairs,baseline_rows) if r]))
        common_candidate = dict(**binary_metrics(common,threshold),**pr_metrics(common))
        report.update(baseline=summary,baseline_sha256=BASELINE_HASH,baseline_abstentions=len(rows)-len(common),
                      baseline_coverage=len(common)/len(rows),candidate_on_common=common_candidate,
                      common_f1_difference=(common_candidate["f1"]-summary["f1"]
                         if common_candidate["f1"] is not None and summary["f1"] is not None else None))
    report["slices"] = {field:{value:binary_metrics([pair for row,pair in zip(rows,pairs) if row.get(field)==value],threshold)
                               for value in sorted({row[field] for row in rows if row.get(field)})}
                        for field in ("dialect","category","generator")}
    return report,measurements
