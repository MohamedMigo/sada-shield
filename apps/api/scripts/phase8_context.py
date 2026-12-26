"""Replay pinned outputs on public/scripted data only. No refitting or threshold search."""
from hashlib import sha256
import json
from pathlib import Path

from sada.modules.fraud_nlp.context import evidence
from sada.modules.fraud_nlp.camel_infer import THRESHOLD

ROOT=Path(__file__).resolve().parents[1]


def run():
    frozen=json.loads((ROOT.parents[1]/"docs/evidence/phase-7.json").read_text(encoding="utf8"))
    result={}
    for item in frozen["text"]:
        stage=item["stage"]
        folder=ROOT/"data/calls"
        digest=item["report_sha256"]
        path=folder/f"{stage}-{digest[:16]}.json"
        if sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError("Previous evidence changed")
        a,b=json.loads(path.read_text(encoding="utf8"))["models"].values()
        if stage=="probe":
            source=json.loads((ROOT/"tests/call_probes.json").read_text(encoding="utf8"))
            texts=[row[2] for row in source]
        else:
            texts=[r["text"] for r in json.loads((folder/"vishguard.json").read_text(encoding="utf8"))["rows"]]
        trace=[]
        matrix=[[0,0],[0,0]]
        for text,tf,camel in zip(texts,a["rows"],b["rows"],strict=True):
            if not sha256(text.encode()).hexdigest()==tf["sha256"]==camel["sha256"]:
                raise ValueError("Mismatched text")
            ev=evidence(text)
            paired=tf["decision"] is not None and camel["decision"] is not None
            if camel["score"] is not None and (camel["score"]>=THRESHOLD)!=camel["decision"]:
                raise ValueError("Unexpected threshold")
            if tf["expected"] is not None:
                matrix[tf["expected"]][int(ev.alert)]+=1
            trace.append(dict(id=tf["id"],expected=tf["expected"],category=ev.category,sensitive=ev.sensitive,
                              alert=ev.alert,tf=tf["decision"],camel=camel["decision"],camel_score=camel["score"],
                              disagreement=paired and tf["decision"]!=camel["decision"]))
        result[stage]=dict(frozen=digest,rule_alerts=matrix,trace=trace)
    print(json.dumps(result))


if __name__=="__main__":
    run()
