"""Corpus-relative screening across sources, after collapsing known simulator cores."""
from collections import defaultdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

from ai_review import directory,hashed
from training.data import digest
from training.diversity import audit


def screen(packet,rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["source"],r.get("core_id",r["id"]))].append(r)
    key = hashed("representative-tfidf-lsa-1/"+digest(packet/"candidates.jsonl"))
    path = directory(packet)/("similarity-"+key+".json")
    if path.exists():
        cache = json.loads(path.read_bytes())
    else:
        selected = [dict(min(group,key=lambda r:r["id"]),core_id=core) for (_,core),group in sorted(groups.items())]
        if len(selected)<3:
            return {},None
        report,warnings = audit(selected)
        cache = dict(algorithm="char TF-IDF and 64-dimensional word LSA; cosine >= 0.90",
                     population="one per designed core plus all individual publisher candidates",report=report,warnings=warnings)
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=path.parent,delete=False) as f:
            json.dump(cache,f)
        os.replace(f.name,path)
    warnings = {}
    for group in groups.values():
        rep = min(r["id"] for r in group)
        if rep in cache["warnings"]:
            for r in group:
                warnings[r["id"]] = cache["warnings"][rep]
    return warnings,{k:v for k,v in cache.items() if k!="warnings"}
