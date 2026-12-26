"""Offline inference for the private ASLC-448 epoch-3 export. No download or training."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

MODEL = "CAMeLBERT-DA / ASLC-448 v5 epoch 3"
THRESHOLD = 0.9995236396789551
REVISION = "9e0145232707c122798662e8f45543646b8e6d619d0d301ca1b69db975b60fe6"
# The verified private Kaggle legacy_export receipt pins every loadable file.
FILES = {
    "model.safetensors": REVISION,
    "config.json": "3f775cbc29de9322678ebed2ff600b9c2c91bd5f7774f356ffff3b35cd2415a1",
    "special_tokens_map.json": "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a",
    "tokenizer.json": "9684546b9941d6d0b59643e927898c4e38a8d8392efa9af63cfb5dc751dee089",
    "tokenizer_config.json": "8f3ce37d6f698f96456a9e6e5c97157cfb1a2373102787f6f3fe7d081f410641",
    "vocab.txt": "1df5f8da6ad6c56153c7a974c0b149bb7a0a6e332bcfa795c99deee6c1136ce2",
}


def verify(folder):
    if {p.name for p in folder.iterdir()} != set(FILES):
        raise ValueError("Mount the original epoch-3 model folder.")
    for name, expected in FILES.items():
        path = folder/name
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected regular checkpoint files.")
        digest = sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Unexpected ASLC checkpoint or tokenizer.")


def classify(model, tokenizer, text):
    """Use the same raw-text window selection and mean-logit pooling as training."""
    import torch
    tokens = tokenizer([text], return_tensors="pt", padding=True, truncation=True,
                       max_length=256, return_overflowing_tokens=True)
    count = len(tokens.pop("overflow_to_sample_mapping"))
    keep = list(range(count)) if count <= 3 else [0, count//2, count-1]
    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        logits = model(**{k:v[keep].to(device) for k,v in tokens.items()}).logits
        if logits.shape != (len(keep),2) or not torch.isfinite(logits).all():
            raise ValueError("Invalid classifier output.")
        return logits.mean(0).softmax(-1)[1].item()


def infer(folder, text):
    start = perf_counter()
    if not text.strip() or len(text) > 8000:
        raise ValueError("Invalid transcript length.")
    verify(folder)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    options = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(folder, **options)
    model = AutoModelForSequenceClassification.from_pretrained(folder, use_safetensors=True, **options)
    if model.config.id2label != {0:"not_scam", 1:"scam"} or not tokenizer.is_fast:
        raise ValueError("Unexpected label order or tokenizer.")
    score = classify(model.to("cuda" if torch.cuda.is_available() else "cpu"), tokenizer, text)
    return dict(model=MODEL, revision=REVISION, text_sha256=sha256(text.encode()).hexdigest(),
                label="scam" if score >= THRESHOLD else "not_scam", score=score,
                threshold=THRESHOLD, processing_s=perf_counter()-start)


if __name__ == "__main__":
    print(json.dumps(infer(Path(sys.argv[1]),sys.stdin.buffer.read(32001).decode()),allow_nan=False))
