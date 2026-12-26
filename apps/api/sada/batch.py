"""Operator-pinned, explicitly selected Kaggle output for one exact input."""
from hashlib import sha256
import json
from .config import API_ROOT

SOURCE = "466510f80e066e1c026ff1195a9d24224746035c42b92580c49d0f03c0eafa12"


def read_result(config, stage, model, fingerprint):
    prefix = "SADA_"+stage.upper()+"_BATCH"
    path = API_ROOT/(config.get(prefix) or "")
    if not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Missing batch file.")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != config.get(prefix+"_SHA256"):
        raise ValueError("Unverified batch file.")
    packet = json.loads(raw)
    if (not isinstance(packet,dict) or packet.get("schema")!="sada-batch-v1"
            or packet.get("source")!=SOURCE or packet.get("model")!=model
            or packet.get("input_sha256")!=fingerprint or not isinstance(packet.get("result"),dict)):
        raise ValueError("No matching Kaggle batch result.")
    return json.dumps(packet["result"],allow_nan=False).encode()
