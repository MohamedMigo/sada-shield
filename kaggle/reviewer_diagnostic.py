"""Bounded local reviewer diagnostic. Private receipts never enter annotation or training."""
import argparse
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import ai_review as ai
from training.data import ASLC_HASH, ASLC_TRAIN, digest, dump, lines, write_lines

OUT = ai.DEFAULT.parent/"reviewer-diagnostic-v1"
MODEL = "qwen3:4b"
MODEL_HASH = "359d7dd4bcdab3d86b87d73ac27966f4dbb9f5efdfcc75d34a8764a09474fae7"
WORKBOOK = Path("apps/api/data/aslc448/arabic_scam_dataset_complete.xlsx")
CIB = "https://www.cibeg.com/ar/personal/ways-to-bank/security-awareness"
BM = "https://banquemisr.com/ar-EG/ABOUT-US/News/Information-security-awareness-campaign"
MODES = ("original","enum_order","plain","json_only","schema_in_prompt","decision")
PLAIN = """صنّف الكلام اللي قدامك حسب اللي بيحصل فيه فعلاً.
لو متحدث بيحاول يخدع الطرف التاني دلوقتي اختار scam. لو الكلام تحذير من احتيال أو حكاية عن نصب سابق اختار discussion.
لو فيه تعامل عادي وغرضه واضح اختار not_scam. لو اللي اتقال مش كفاية للحكم اختار uncertain.
ذكر البنك لوحده ما يحددش النية. اكتب اسم الفئة بالإنجليزية فقط."""
PREFIX_PAIRS = ((60,50),(152,163),(155,22))


def controls(workbook):
    from openpyxl import load_workbook
    if digest(workbook)!=ASLC_HASH:
        raise ValueError("ASLC v5 workbook checksum mismatch.")
    book=load_workbook(workbook,read_only=True,data_only=True)
    try:
        values=iter(book.active.values)
        fields=next(values)
        records={r["conversation_id"]:r for r in (dict(zip(fields,v)) for v in values)}
    finally:
        book.close()
    def parent(number):
        key=f"CONV_{number:04d}"
        if key not in ASLC_TRAIN:
            raise ValueError("Diagnostic parent outside original training membership.")
        return records[key]
    cases=[]
    def case(text,label,basis,refs):
        cases.append(dict(id=f"diag-{len(cases)+1:02d}",text=text,text_sha256=ai.hashed(text),
                          reference=label,basis=basis,references=refs,split="diagnostic_only"))
    for label,ids in (("scam",(5,34,38)),("not_scam",(13,35,57))):
        for number in ids:
            r=parent(number)
            if r["label"]!=label or int(r["label_binary"])!=int(label=="scam"):
                raise ValueError("Publisher string and binary label must match the reference key.")
            case(r["full_conversation"],label,"publisher_label_and_binary_column",[r["conversation_id"]])
    for text,url in (
        ("احذر دائمًا من محاولات السرقة الإلكترونية،",CIB),
        ("احذر من العروض المزيفة، إذا كان العرض يبدو غريب أو السعر غير منطقي، لازم تفكّر قبل أن تشتري.",CIB),
        ("وعدم التعامل مع الروابط والرسائل المشبوهة، والتأكد من هوية المتصل قبل مشاركة أي معلومات، والإبلاغ عن أي محاولة احتيالية.",BM),
    ):
        case(text,"discussion","published_anti_fraud_guidance",[url])
    for n,m in PREFIX_PAIRS:
        a,b=parent(n),parent(m)
        if {a["label"],b["label"]}!={"scam","not_scam"}:
            raise ValueError("Ambiguous prefix needs two differently labeled source continuations.")
        words=[]
        for x,y in zip(a["full_conversation"].split(),b["full_conversation"].split()):
            if x!=y:
                break
            words.append(x)
        if len(words)<4:
            raise ValueError("Shared opening changed.")
        case(" ".join(words),"uncertain","identical_opening_opposite_publisher_continuations",
             [a["conversation_id"],b["conversation_id"]])
    if Counter(r["reference"] for r in cases)!={k:3 for k in ai.LABELS} or len({r["text"] for r in cases})!=12:
        raise ValueError("Diagnostic must have twelve distinct balanced controls.")
    return cases


def request(mode,text,retry=False):
    prompt=ai.PROMPT+" "+ai.ANGLES["B"]
    schema=deepcopy(ai.SCHEMA)
    if mode=="enum_order":
        schema["properties"]["label"]["enum"]=list(reversed(ai.LABELS))
    if retry:
        prompt+=" Return the complete object. Copy a short exact Arabic span including its original spelling."
    decision = mode=="decision"
    if decision:
        prompt=(PLAIN+' رجّع كائن JSON بمفتاح واحد اسمه label. /no_think')
    body=dict(model=MODEL,think=False,stream=False,keep_alive="5m",
              messages=[dict(role="system",content=PLAIN if mode=="plain" else prompt),
                        dict(role="user",content=text if decision else json.dumps(text,ensure_ascii=False))],
              options=dict(temperature=0,seed=73,num_ctx=4096,num_predict=16 if mode=="plain" else 360))
    if mode in ("json_only","decision"):
        body["format"]="json"
    elif mode!="plain":
        body["format"]=schema
    if mode in ("json_only","schema_in_prompt"):
        body["messages"][0]["content"]+=" Return JSON with this schema: "+json.dumps(schema)
    return body


def parse(mode,text,response):
    raw=response["message"]["content"].strip()
    if not response.get("done") or response.get("done_reason")=="length":
        raise ValueError("incomplete generation")
    if mode=="plain":
        if raw not in ai.LABELS:
            raise ValueError("not an exact class")
        return raw
    value=json.loads(raw)
    if mode=="decision":
        if not isinstance(value,dict) or set(value)!={"label"} or value["label"] not in ai.LABELS:
            raise ValueError("Invalid label-only JSON")
        return value["label"]
    ai.validate({"text":text,"source":"diagnostic_only"},value)
    return value["label"]


def metrics(cases,records):
    labels=list(ai.LABELS)
    matrix=[[0]*5 for _ in labels]
    for r in cases:
        pred=records.get(r["id"])
        matrix[labels.index(r["reference"])][labels.index(pred) if pred in labels else 4]+=1
    per_class={}
    for i,label in enumerate(labels):
        tp=matrix[i][i]
        called=sum(row[i] for row in matrix)
        actual=sum(matrix[i])
        per_class[label]=dict(precision=tp/called if called else None,recall=tp/actual,
                             f1=2*tp/(called+actual))
    return dict(rows=labels,columns=labels+["invalid_or_missing"],matrix=matrix,
                n=len(cases),accuracy=sum(matrix[i][i] for i in range(4))/len(cases),
                coverage=sum(sum(row[:4]) for row in matrix)/len(cases),
                macro_f1=sum(v["f1"] for v in per_class.values())/4,per_class=per_class)


def run(mode,folder,workbook):
    cases=controls(workbook)
    folder.mkdir(parents=True,exist_ok=True)
    key=sha256(json.dumps(cases,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
    ref=folder/(key+"-reference.jsonl")
    if ref.exists() and lines(ref)!=cases:
        raise ValueError("Reference lock changed.")
    if not ref.exists():
        write_lines(ref,cases)
    if {m["name"]:m["digest"] for m in ai.api("tags")["models"]}.get(MODEL)!=MODEL_HASH:
        raise ValueError("The pinned model must already exist locally.")
    version=ai.api("version")["version"]
    selected=cases if mode!="enum_order" else [cases[i] for i in (0,3,6,9)]
    selected=sorted(selected,key=lambda r:ai.hashed("diagnostic-v1/"+r["id"]))
    out=folder/mode
    out.mkdir(exist_ok=True)
    results={}
    for row in selected:
        body=request(mode,row["text"])
        stamp=ai.hashed(json.dumps([key,MODEL_HASH,version,body],sort_keys=True))
        receipt=out/(row["id"]+"-"+stamp+".json")
        if receipt.is_file():
            saved=json.loads(receipt.read_bytes())
        else:
            attempts=[]
            label=None
            for i in range(1 if mode=="plain" else 2):
                response=ai.api("chat",request(mode,row["text"],retry=bool(i)))
                try:
                    label=parse(mode,row["text"],response)
                    error=None
                except (ValueError,TypeError,KeyError) as exc:
                    error=str(exc)
                attempts.append(dict(raw=response["message"]["content"],done=response.get("done_reason"),
                                     validation_error=error,duration_ns=response.get("total_duration")))
                if error is None:
                    break
            saved=dict(id=row["id"],text_sha256=row["text_sha256"],input_hash=stamp,reference_hash=key,
                       model=MODEL_HASH,ollama=version,protocol=mode,attempts=attempts,prediction=label)
            temp=receipt.with_suffix(".tmp")
            dump(temp,saved)
            temp.replace(receipt)
        if (saved["input_hash"]!=stamp or saved["reference_hash"]!=key or
                saved["model"]!=MODEL_HASH or saved["text_sha256"]!=row["text_sha256"]):
            raise ValueError("Invalid reviewer receipt.")
        final=saved["attempts"][-1]
        try:
            observed=parse(mode,row["text"],dict(done=final["done"]=="stop",done_reason=final["done"],
                                                message=dict(content=final["raw"])))
        except (ValueError,TypeError,KeyError):
            observed=None
        if observed!=saved["prediction"]:
            raise ValueError("Stored prediction differs from the original model response.")
        results[row["id"]]=observed
        print(mode,row["id"],observed,flush=True)
    report=dict(reference_sha256=digest(ref),model_sha256=MODEL_HASH,mode=mode,**metrics(selected,results))
    dump(out/"metrics.json",report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes",nargs="+",choices=MODES)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--workbook",type=Path,default=WORKBOOK)
    args=parser.parse_args()
    for mode in args.modes:
        run(mode,args.out,args.workbook)
