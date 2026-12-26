"""Cross-partition checks. Frozen references participate only in exclusion, never in fitting."""
import csv
from itertools import combinations
from pathlib import Path
import json

from hashlib import sha256
from .data import ASLC_TRAIN, digest, grant, lines, reviewed_rows, text_hash
from sada.modules.fraud_nlp.preprocessing import normalize_arabic

RESERVED = "750999378a3b2004bce537cd174ce407b0c520c03e915ff75a66ad487d1c466c"
SEMANTIC_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
SEMANTIC_REV = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
SPLITS = ("train","validation","test")


def separate(rows, fields):
    seen = {}
    for r in rows:
        for field in fields:
            value = r.get(field)
            if not value:
                continue
            key = (field, str(value).strip().casefold())
            if seen.setdefault(key, r["split"]) != r["split"]:
                raise ValueError(f"Cross-partition {field} at {r['id']}")


def lexical_checks(rows, reserved):
    from sklearn.feature_extraction.text import HashingVectorizer
    combined = rows+[dict(r, split="reserved") for r in reserved]
    normalized = [normalize_arabic(r["text"]) for r in combined]
    if len(set(normalized[:len(rows)])) != len(rows):
        raise ValueError("Repeated normalized candidate text. Keep one reviewed representative.")
    if set(normalized[:len(rows)]) & set(normalized[len(rows):]):
        raise ValueError("Frozen evaluation text matched.")
    separate(combined, ("id", "family","semantic_group","author_group","parent_id"))
    features = HashingVectorizer(analyzer="char", ngram_range=(4,4), n_features=2**20,
                                 alternate_sign=False, binary=True, norm="l2").transform(normalized)
    scan_neighbors(combined, features, .86, "lexical")
    return combined


def scan_neighbors(rows, vectors, cutoff, name):
    import numpy as np
    by_split = {s: [i for i,r in enumerate(rows) if r["split"] == s] for s in (*SPLITS,"reserved")}
    comparisons, largest = 0, -1.
    for left,right in combinations(by_split, 2):
        b = by_split[right]
        if not b:
            continue
        for start in range(0,len(by_split[left]),64):
            a = by_split[left][start:start+64]
            matrix = vectors[a] @ vectors[b].T
            scores = matrix.toarray() if hasattr(matrix, "toarray") else matrix
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite overlap scores.")
            i,j = np.unravel_index(scores.argmax(),scores.shape)
            best = float(scores[i,j])
            if best >= cutoff:
                raise ValueError(f"{name} overlap {best:.3f}: {rows[a[i]]['id']} / {rows[b[j]]['id']}. Quarantine or regroup before release.")
            largest = max(largest,best)
            comparisons += len(a)*len(b)
    return {"pairs": comparisons, "max_cosine": largest, "block_at": cutoff}


def semantic_vectors(rows):
    from sada_runtime import require_kaggle
    require_kaggle()
    import torch
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(SEMANTIC_MODEL, revision=SEMANTIC_REV)
    model = AutoModel.from_pretrained(SEMANTIC_MODEL, revision=SEMANTIC_REV, use_safetensors=True).to("cuda").eval()
    batches = []
    with torch.inference_mode():
        for i in range(0,len(rows),16):
            # Pool all 128-token windows of each conversation, including the end of longer calls.
            inputs = tokenizer([r["text"] for r in rows[i:i+16]], return_tensors="pt", padding=True,
                               return_overflowing_tokens=True, max_length=128, truncation=True)
            owners = inputs.pop("overflow_to_sample_mapping")
            sums, counts = [], []
            for start in range(0,len(owners),32):
                chunk = {k:v[start:start+32].to("cuda") for k,v in inputs.items()}
                tokens = model(**chunk).last_hidden_state
                mask = chunk["attention_mask"].unsqueeze(-1)
                sums.append((tokens*mask).sum(1).cpu())
                counts.append(mask.sum(1).cpu())
            sums,counts = torch.cat(sums),torch.cat(counts)
            for owner in owners.unique(sorted=True):
                group = owners == owner
                mean = sums[group].sum(0)/counts[group].sum()
                batches.append(torch.nn.functional.normalize(mean,dim=0))
    return torch.stack(batches).numpy()


def protected_partitions(folder,rows,reserved):
    admitted = [r for r in rows if r["source"]=="aslc-v5-train"]
    if not admitted:
        return reserved,[]
    with (folder/"aslc_families.csv").open(encoding="utf-8-sig",newline="") as f:
        mapping = list(csv.DictReader(f))
    family = {r["id"]:r["family"].strip() for r in mapping if r["reviewer"].strip() and r["family"].strip()}
    corpus = {r["id"]:r for r in reserved if r["id"].startswith("CONV_")}
    if len(mapping)!=448 or len(corpus)!=448 or set(family)!=set(corpus):
        raise ValueError("Admitting legacy training rows requires a reviewed scenario-family map of ASLC-448.")
    for row in admitted:
        uid=row["id"].removeprefix("aslc:")
        if uid not in ASLC_TRAIN or row["text"]!=corpus[uid]["text"]:
            raise ValueError("Legacy training row differs from the verified source.")
        row["family"]=family[uid]
    frozen,old_train=[],[]
    for r in reserved:
        item=dict(r,family=family[r["id"]]) if r["id"] in family else r
        (old_train if r["id"] in ASLC_TRAIN else frozen).append(item)
    return frozen,old_train


def audited_overlap(rows,reserved):
    separate(rows+[dict(r,split="reserved") for r in reserved],("id","family","semantic_group","author_group","parent_id"))
    combined=lexical_checks(rows,[r for r in reserved if r.get("text")])
    return scan_neighbors(combined,semantic_vectors(combined),.88,"multilingual semantic")


def text_release(folder):
    if digest(folder/"reserved.jsonl") != RESERVED:
        raise ValueError("Historical exclusion registry changed.")
    rows = reviewed_rows(folder)
    if any(r["source"]=="massive-ar-sa-train" for r in rows):
        records = {r["id"]:text_hash(r) for r in lines(folder/"candidates.jsonl") if r["source"]=="massive-ar-sa-train"}
        if sha256(json.dumps(records,sort_keys=True,separators=(",",":")).encode()).hexdigest() != "a22b40315e83d3554585f5978163bdaf8b0c9dba2075d0dbd3587af9986d1e83":
            raise ValueError("MASSIVE utterance membership or bytes changed.")
    # Greeting/closing variants of an unchanged authored event have one training vote.
    from .diversity import generated
    originals = {r["id"]:r for r in generated()}
    selected,seen_cores = [],{}
    for row in sorted(rows,key=lambda r:r["id"]):
        if row["source"] in ("sada-sim-v1","sada-sim-v2"):
            origin = originals.get(row["id"])
            if not origin or origin["family"]!=row["family"] or origin["source"]!=row["source"]:
                raise ValueError("Unknown template parent: "+row["id"])
            if normalize_arabic(origin["text"])==normalize_arabic(row["text"]):
                core = origin["core_id"]
                if core in seen_cores:
                    if row["label"] != seen_cores[core]:
                        raise ValueError("Conflicting reviewed labels within template core "+core)
                    continue
                seen_cores[core] = row["label"]
            elif row["origin"]!="human_edited_template":
                raise ValueError("Record the human edit before approval: "+row["id"])
        selected.append(row)
    removed = len(rows)-len(selected)
    rows = selected
    reserved = lines(folder/"reserved.jsonl") + lines(folder/"additional_frozen.jsonl")
    frozen,old_train = protected_partitions(folder,rows,reserved)
    report = audited_overlap(rows,frozen)
    if old_train:
        report["independent_vs_legacy_train"] = audited_overlap([r for r in rows if r["split"]!="train"],old_train)
    report.update(encoder=SEMANTIC_MODEL, revision=SEMANTIC_REV, reserved_entries=len(reserved),redundant_template_variants_removed=removed)
    return rows, report


def audio_release(folder, historical_hashes):
    rows = lines(folder/"audio.jsonl")
    if len(rows) > 14_000:
        raise ValueError("The T4 cohort is limited to 10,000/2,000/2,000 clips.")
    grants = json.loads((folder/"grants.json").read_bytes())
    protected = lines(folder/"additional_frozen.jsonl") + lines(folder/"reserved.jsonl")
    if digest(folder/"reserved.jsonl") != RESERVED:
        raise ValueError("Historical exclusion registry changed.")
    reserved_hashes = set(historical_hashes) | {r.get("sha256") for r in protected}
    reserved_text = {normalize_arabic(r["text"]) for r in protected if r.get("text")}
    hashes, ids, windows = set(), set(), set()
    for r in rows:
        fields = ("id","speaker","family","semantic_group","parent_id","source","origin_ref","path","sha256","text",
                  "dialect","split","label","annotator","qa_reviewer")
        if not all(isinstance(r.get(k),str) and r[k].strip() for k in fields):
            raise ValueError("Incomplete audio provenance or review.")
        if (r.get("decision") != "approve" or r["annotator"].strip().casefold()==r["qa_reviewer"].strip().casefold()
                or r["split"] not in SPLITS or r["label"] not in ("bonafide","spoof")
                or r["id"] in ids or r["sha256"] in hashes | reserved_hashes
                or normalize_arabic(r["text"]) in reserved_text
                or any(x in r["source"].lower() for x in ("ara-df-2026","aslc","fleurs"))
                or (r["label"] == "spoof") != bool(r.get("generator"))):
            raise ValueError("Ineligible audio row: "+r["id"])
        grant(grants, r["source"], "training_ok" if r["split"]=="train" else "evaluation_ok")
        if r["label"]=="spoof" and (r.get("voice_basis") != "licensed_stock_voice" or
                not all(isinstance(r.get(k), str) and r[k].strip() for k in ("generator", "generator_revision"))):
            raise ValueError("Synthetic audio needs a licensed stock voice and generator revision.")
        if r["source"] == "mbzuai-arvoice-asc":
            from .arvoice import SHARDS, REV
            shard = SHARDS.get(r.get("shard"))
            if (not shard or (r.get("shard_sha256"), r["speaker"], r.get("generator")) !=
                    (shard[0], shard[2], shard[3]) or r["split"] != "train" or
                    grants[r["source"]]["revision"] != REV):
                raise ValueError("ArVoice is restricted to the pinned training sources and speaker mapping.")
        file = (folder/r["path"]).resolve()
        if (Path(r["path"]).is_absolute() or not file.is_relative_to(folder.resolve())
                or file.suffix.lower() not in (".flac",".wav") or not file.is_file()
                or not 0 < file.stat().st_size <= 32*2**20 or digest(file) != r["sha256"]):
            raise ValueError("Audio path or digest mismatch: "+r["id"])
        if file.suffix.lower()==".wav":
            import wave
            with wave.open(str(file),"rb") as stream:
                rate,channels,frames = stream.getframerate(),stream.getnchannels(),stream.getnframes()
                pcm = stream.readframes(min(frames,4*rate))
                width = stream.getsampwidth()
                if len(pcm) != min(frames,4*rate)*channels*width:
                    raise ValueError("Truncated WAV window.")
        else:
            import soundfile as sf
            with sf.SoundFile(file) as stream:
                if stream.format!="FLAC":
                    raise ValueError("FLAC container mismatch.")
                rate,channels,frames = stream.samplerate,stream.channels,len(stream)
                pcm = stream.read(min(4*rate,frames), dtype="int16").astype("<i2").tobytes()
                width = 2
        if not 8000<=rate<=96000 or channels not in (1,2) or frames<=0:
            raise ValueError("Invalid audio duration or sampling format.")
        window = (rate, channels, width, sha256(pcm).digest())
        if window in windows:
            raise ValueError("Duplicate decoded audio window.")
        windows.add(window)
        ids.add(r["id"])
        hashes.add(r["sha256"])
    from .voice_qc import inspect_rows, preserve_labels
    preserve_labels(folder, rows)
    for row, result in zip(rows, inspect_rows(folder, rows), strict=True):
        if "duration" in result["flags"]:
            raise ValueError("Exclude out-of-range audio and its matched partner: "+row["id"])
        if "duplicate" in result["flags"]:
            raise ValueError("Duplicate canonical recording or model input.")
        if result["flags"] and not str(row.get("quality_note") or "").strip():
            raise ValueError("Resolve flagged audio before admission: "+row["id"]+" "+str(result["flags"]))
        if row.get("publisher_label", row["label"]) != row["label"]:
            raise ValueError("Original authenticity label changed.")
    for split in SPLITS:
        partition = [r for r in rows if r["split"]==split]
        if len(partition) > (10_000 if split=="train" else 2_000):
            raise ValueError("The T4 cohort is limited to 10,000/2,000/2,000 clips.")
        if {r["label"] for r in partition} != {"bonafide","spoof"}:
            raise ValueError("Both authenticities are required in "+split)
    generators = {s:{r["generator"].strip().casefold() for r in rows if r["split"]==s and r["label"]=="spoof"} for s in SPLITS}
    if len(generators["train"])<2 or generators["test"] & (generators["train"] | generators["validation"]):
        raise ValueError("Use at least two training engines and reserve every test engine for held-out evaluation.")
    if generators["train"] & generators["validation"]:
        raise ValueError("Reserve independent validation engines.")
    combined = rows + [dict(r, split="reserved") for r in protected]
    separate(combined, ("speaker","parent_id","family","semantic_group","origin_ref","id","generator"))
    separate([dict(r, script=normalize_arabic(r["text"])) for r in rows], ("script",))
    return rows, {s:sorted(values) for s,values in generators.items()}
