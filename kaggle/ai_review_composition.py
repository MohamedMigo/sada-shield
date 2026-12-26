"""Lossless grouping for the original four-turn simulator. No proposal or source label is used."""
from collections import defaultdict
import json

from ai_review import directory, hashed, validate
from training.data import lines
from training.drafts import OPEN, ASK, END


def decompose(text):
    turns = text.split("\n")
    if len(turns)!=4 or turns[1] not in ASK or turns[3] not in END:
        return None
    starts = [opening for opening in OPEN if turns[0].startswith(opening+" ")]
    if len(starts)!=1:
        return None
    event = turns[0][len(starts[0])+1:]
    if not event or not turns[2]:
        return None
    return (starts[0],event,turns[1],turns[2],turns[3])


def template_catalog(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["source"]!="sada-sim-v1":
            continue
        parts = decompose(row["text"])
        if parts:
            core = hashed(json.dumps([parts[1],parts[3]],ensure_ascii=False))
            groups[core].append((row,parts))
    return groups


def messages(rows):
    groups = template_catalog(rows)
    return dict(openings=OPEN,followups=ASK,closings=END,
                cores=[dict(key=k,event=group[0][1][1],outcome=group[0][1][3],
                            representative=group[0][0]["text"],variants=len(group)) for k,group in groups.items()])


def suggestions(packet,rows):
    path = directory(packet)/"composition-codex.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_bytes())
    groups = template_catalog(rows)
    wrappers = hashed(json.dumps([OPEN,ASK,END],ensure_ascii=False))
    if wrappers!=data["wrappers"] or len({r["key"] for r in data["cores"]})!=len(data["cores"]):
        raise ValueError("The reviewed template language changed.")
    result = {}
    for entry in data["cores"]:
        for row,parts in groups[entry["key"]]:
            review = dict(entry["result"])
            validate(row,review)
            if parts[2]=="عرفت التفاصيل منين؟" and parts[3].startswith(("حطينا","نقلنا","قسمنا","سبناها")):
                review = dict(review,quality=min(2,review["quality"]),action="audit",
                              flags=sorted(set(review["flags"]+["incoherent"])),
                              rationale=review["rationale"]+" The follow-up asks for a source but the reply describes an action.")
            result[row["id"]] = dict(**review,model=data["model"],basis="verified_template_composition",
                                     reviewed_core=entry["key"],wrappers_sha256=wrappers)
    return result
