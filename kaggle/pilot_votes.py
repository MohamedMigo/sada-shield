"""Issue blind forms and record only a person's explicitly completed votes in the existing ledger."""
import argparse
import csv
from pathlib import Path

import ai_review as ai
import review_store as store
from training.data import text_hash

FIELDS=("token","sha256","text","decision","label","semantic_group")


def membership(db):
    result={}
    for row in db.execute("SELECT id,text,rev FROM items"):
        token=ai.hashed("sada-human-pilot/"+ai.token(row)+"/"+str(row["rev"]))
        result[token]=row
    return result


def form(packet,path):
    with store.database(packet) as db:
        items=membership(db)
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        for token,row in sorted(items.items()):
            writer.writerow(store.spreadsheet_row(dict(token=token,sha256=text_hash(row),text=row["text"])))


def apply_form(packet,path,role,identity):
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if tuple(reader.fieldnames or ())!=FIELDS:
            raise ValueError("Unexpected human form fields.")
        decisions=[r for r in reader if r["decision"].strip()]
    with store.database(packet) as db:
        items=membership(db)
        seen=set()
        for r in decisions:
            row=items.get(r["token"])
            if (not row or r["token"] in seen or r["sha256"]!=text_hash(row) or
                    store.spreadsheet_row({"text":row["text"]})["text"]!=r["text"] or
                    r["decision"] not in ("approve","reject") or r["label"] not in store.LABELS or
                    (r["decision"]=="approve" and not r["semantic_group"].strip())):
                raise ValueError("Stale, duplicate or incomplete human decision.")
            seen.add(r["token"])
    saved=0
    for r in decisions:
        row=items[r["token"]]
        # Native record() locks and validates the revision and role. A matching retry is a no-op.
        with store.database(packet) as db:
            saved+=store.record(db,row["id"],row["rev"],role,identity,r["decision"],label=r["label"],
                                group=r["semantic_group"],initial_only=True)
    return saved


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("form","submit"))
    parser.add_argument("packet",type=Path)
    parser.add_argument("csv",type=Path)
    parser.add_argument("--role",choices=store.ROLES)
    parser.add_argument("--identity")
    args=parser.parse_args()
    if args.action=="form":
        form(args.packet,args.csv)
    elif args.identity and args.role:
        print("New human votes saved",apply_form(args.packet,args.csv,args.role,args.identity))
    else:
        parser.error("Each submission needs the actual person's identity and role.")
