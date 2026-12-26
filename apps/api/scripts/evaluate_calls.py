"""Read-only shift diagnostics. No fitting, data promotion or threshold changes."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from typing import Literal
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

from sada.audio.persistent import workers
from sada.audio.providers import settings
from sada.config import API_ROOT, fraud_model_path
from sada.modules.fraud_nlp import camel_infer
from sada.modules.fraud_nlp.dataset import load_aslc448, SIMILARITY
from sada.modules.fraud_nlp.model import MODEL_ID, load_model, predict_text
from sada.modules.fraud_nlp.preprocessing import contains_arabic, normalize_arabic

BASELINE="ce8a7162dd6fcad07219720fbff61ebc3440308188c8e05bcedb0037e67622c0"
ROOT=API_ROOT/"data/calls"


class Case(BaseModel):
    """One redacted conversation per incident. Independent of model decisions."""
    model_config=ConfigDict(extra="forbid",str_strip_whitespace=True,strict=True)
    id:str=Field(min_length=1)
    source:str=Field(min_length=1)
    origin:Literal["Egyptian conversation","defensive simulation","synthetic script","read speech"]
    category:Literal["banking","service","everyday","information","warning","attempt","ambiguous"]
    recording:str=Field(min_length=1)
    speakers:list[str]=Field(min_length=1)
    family:str=Field(min_length=1)
    rights_receipt:str=Field(pattern="^[a-f0-9]{64}$")
    review_receipt:str=Field(pattern="^[a-f0-9]{64}$")
    split:Literal["validation","test"]
    reference:str=Field(min_length=1,max_length=8000)
    asr:str|None=Field(default=None,max_length=8000)
    channel:Literal["clean","noisy","telephone","text"]


def digest(data):
    return sha256(data).hexdigest()


VISHGUARD_ROWS="0172540f1ab2d3d7d6c14345a8224dbe1aa337a734737f599a259e3b22eaaac2"


def publisher_inputs(raw, aslc):
    obj=json.loads(raw)
    rows=obj["rows"]
    fingerprint=digest(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode())
    if (obj["doi"]!="10.5281/zenodo.20429763" or obj["license"]!="cc-by-4.0"
            or fingerprint!=VISHGUARD_ROWS):
        raise ValueError("Unexpected external sample, license or revision")
    def signature(text):
        norm=normalize_arabic(text)
        return {norm[i:i+4] for i in range(len(norm)-3)}
    known=[signature(text) for text in aslc]
    inputs=[]
    for r in rows:
        text=r["text"]
        sig=signature(text)
        if (not sig or digest(text.encode())!=r["sha256"] or
                any(len(sig & other)>=SIMILARITY*len(sig | other) for other in known)):
            raise ValueError("Integrity error or near duplicate in external data")
        known.append(sig)
        inputs.append((Path(r["member"]).stem,r["publisher_label"],"VISHGUARD v3 synthetic MSA",text))
    return inputs


def validate(rows, root, aslc):
    ids=set()
    groups={}
    signatures=[]
    def signature(value):
        norm=normalize_arabic(value)
        return {norm[i:i+4] for i in range(max(1,len(norm)-3))}
    for text in aslc:
        signatures.append(signature(text))
    for row in rows:
        if row.id in ids or not contains_arabic(normalize_arabic(row.reference)):
            raise ValueError("Repeated ID or missing Arabic")
        ids.add(row.id)
        for name in ("rights_receipt","review_receipt"):
            key=getattr(row,name)
            p=root/"receipts"/key
            if not p.is_file() or p.is_symlink() or digest(p.read_bytes())!=key:
                raise ValueError("Missing or altered authorization or annotation receipt")
        if row.rights_receipt==row.review_receipt:
            raise ValueError("Separate approval and review records required")
        for field,values in [("recording",[row.recording]),("family",[row.family]),("speaker",row.speakers)]:
            for value in values:
                key=field,value.strip().casefold()
                if not key[1] or groups.setdefault(key,row.split)!=row.split:
                    raise ValueError("Cross-split or missing group")
        if groups.get(("seen",row.recording.casefold())):
            raise ValueError("Multiple rows for one recording")
        groups["seen",row.recording.casefold()]=True
        current=[]
        for text in (row.reference,row.asr):
            if not text or not contains_arabic(normalize_arabic(text)):
                continue
            sig=signature(text)
            if any(len(sig & other)>=SIMILARITY*len(sig | other) for other in signatures):
                raise ValueError("Possible ASLC overlap or repeated conversation")
            current.append(sig)
        signatures.extend(current)
    if not rows:
        raise ValueError("Empty cohort")


def metrics(rows):
    known=[r for r in rows if r["expected"] is not None]
    selected=[r for r in known if r["score"] is not None]
    y=[r["expected"] for r in selected]
    pred=[r["decision"] for r in selected]
    cm=confusion_matrix(y,pred,labels=[0,1]).tolist() if selected else [[0,0],[0,0]]
    (tn,fp),(fn,tp)=cm
    both=len(set(y))==2
    squared=[(r["score"]-r["expected"])**2 for r in selected]
    return dict(brier=sum(squared)/len(squared) if squared else None,total=len(rows),unresolved=len(rows)-len(known),abstentions=len(known)-len(y),
                unscored_all=sum(r["score"] is None for r in rows),
                accuracy=(tp+tn)/len(y) if y else None,
                coverage=len(y)/len(known) if known else None,confusion=cm,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                fpr=fp/(fp+tn) if tn+fp else None,
                macro_f1=float(f1_score(y,pred,average="macro")) if both else None,
                pr_auc_ap=float(average_precision_score(y,[r["score"] for r in selected])) if both else None)


def assess(cases, pipeline, camel=None):
    models={MODEL_ID:[]}
    if camel:
        models[camel_infer.MODEL]=[]
    for key,category,origin,text in cases:
        expected=None if category in {"ambiguous","unlabeled"} else int(category in {"attempt","fraud"})
        base=dict(id=key,category=category,origin=origin,expected=expected,sha256=digest(text.encode()),
                  decision=None,score=None)
        tf=base.copy()
        if contains_arabic(normalize_arabic(text)):
            try:
                started=perf_counter()
                item=predict_text(pipeline,text)
                tf["processing_s"]=perf_counter()-started
                tf.update(decision=int(item["label"]=="scam"),score=item["scam_probability"])
            except ValueError:
                pass
        models[MODEL_ID].append(tf)
        if camel:
            exp=base.copy()
            if contains_arabic(normalize_arabic(text)):
                result,_=camel.invoke(text)
                exp["processing_s"]=result.processing_s
                exp.update(decision=int(result.label=="scam"),score=result.score)
            models[camel_infer.MODEL].append(exp)
    reports={}
    common=set.intersection(*[{r["id"] for r in values if r["score"] is not None} for values in models.values()])
    for model,values in models.items():
        reports[model]=dict(summary=metrics(values),
            paired=metrics([r for r in values if r["id"] in common]) if camel else None,
            by_origin={k:metrics([r for r in values if r["origin"]==k]) for k in sorted({r["origin"] for r in values})},
            by_category={k:metrics([r for r in values if r["category"]==k]) for k in sorted({r["category"] for r in values})},
            rows=values)
    return reports


def run(args):
    path=fraud_model_path()
    if digest(path.read_bytes())!=BASELINE:
        raise ValueError("Use the verified original TF-IDF artifact")
    pipeline=load_model(path)
    aslc=[r.text for r in load_aslc448(API_ROOT/"data/aslc448/arabic_scam_dataset_complete.xlsx")]
    engine=workers(settings())["camel"] if args.both else None
    report=dict(baseline=BASELINE,thresholds="original frozen classifiers only",stage=args.stage,
                camel=camel_infer.REVISION if engine else None,camel_cutoff=camel_infer.THRESHOLD if engine else None)
    if args.stage=="probe":
        raw=(API_ROOT/"tests/call_probes.json").read_bytes()
        probes=json.loads(raw)
        if len({r[2] for r in probes})!=len(probes):
            raise ValueError("Repeated probe")
        inputs=[("probe-"+str(n),group,"AI-authored diagnostic",text) for n,(group,_,text) in enumerate(probes)]
        report["scope"]="Development probes only. Expected intent is authored, without human annotation."
        report["ordinary_word_sensitivity"]={}
        for key,category,_,text in inputs:
            if category in {"attempt","ambiguous"}:
                continue
            try:
                value=predict_text(pipeline,text)
            except ValueError:
                continue
            if value["label"]!="scam":
                continue
            changes={}
            for term in value["supporting_terms"]:
                altered=(" "+normalize_arabic(text)+" ").replace(" "+term+" "," ").strip()
                try:
                    changes[term]=round(value["scam_probability"]-predict_text(pipeline,altered)["scam_probability"],5)
                except ValueError:
                    changes[term]=None
            report["ordinary_word_sensitivity"][key]=changes
    elif args.stage=="vishguard":
        if args.asr:
            raise ValueError("VISHGUARD subset contains scripts only")
        raw=(ROOT/"vishguard.json").read_bytes()
        inputs=publisher_inputs(raw,aslc)
        report.update(scope="VISHGUARD v3 synthetic text only. Original publisher labels. No human review.",
                      doi="10.5281/zenodo.20429763", rows_sha256=VISHGUARD_ROWS)
    elif args.stage=="read":
        folder=API_ROOT/"data/phase-2a"
        raw=(folder/"results.json").read_bytes()
        refs=json.loads((folder/"samples/references.json").read_text(encoding="utf-8-sig"))
        inputs=[]
        for name,entry in json.loads(raw.decode("utf-8-sig"))["asr"].items():
            for kind,text in (("reference",refs[name]),("Whisper Tiny",entry["text"])):
                inputs.append((name+"/"+kind,"unlabeled",kind,text))
        report["scope"]="FLEURS read speech. Count flags only. No fraud ground truth."
    else:
        raw=(ROOT/"cohort.json").read_bytes()
        if digest(raw)!=args.sha256:
            raise ValueError("Pass the reviewed and frozen cohort SHA-256")
        rows=[Case.model_validate(r) for r in json.loads(raw)]
        validate(rows,ROOT,aslc)
        selected=[r for r in rows if r.split==args.stage]
        if not selected:
            raise ValueError("No eligible examples for this split")
        if args.asr and any(r.asr is None for r in selected):
            raise ValueError("Provide every ASR outcome, with empty strings for abstentions")
        inputs=[(r.id,r.category,r.origin,r.asr if args.asr else r.reference) for r in selected]
        report.update(scope="Reviewed external diagnostic only",input="asr" if args.asr else "reference",
                      channels=dict(Counter(r.channel for r in selected)))
    report["source_sha256"]=digest(raw)
    try:
        if engine:
            engine.invoke()
        result=report["models"]=assess(inputs,pipeline,engine)
        if engine:
            report["worker"]=engine.state().model_dump()
    finally:
        if engine:
            engine.close()
    ROOT.mkdir(parents=True,exist_ok=True)
    data=json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False).encode()
    target=ROOT/(args.stage+"-"+digest(data)[:16]+".json")
    if not target.exists():
        with target.open("xb") as stream:
            stream.write(data)
    print(target)
    for name,res in result.items():
        print(name,res["summary"])
        print("Flagged",dict(Counter(x["category"] for x in res["rows"] if x["decision"])))
    if args.stage=="probe":
        print("Score change after removal",report["ordinary_word_sensitivity"])
    if args.stage=="vishguard":
        for row,(_,_,_,text) in zip(result[MODEL_ID]["rows"],inputs):
            if row["decision"]==1 and row["expected"]==0:
                print("False alarm",row["id"],predict_text(pipeline,text)["supporting_terms"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("probe","read","vishguard","validation","test"))
    cli.add_argument("--sha256")
    cli.add_argument("--asr",action="store_true")
    cli.add_argument("--both",action="store_true",help="Require verified local CAMeLBERT alongside the baseline")
    run(cli.parse_args())
