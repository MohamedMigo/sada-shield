"""Offline preparation for already authorized private evaluation files. Never sets approval flags."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"apps/api"))

from p9_common import file_at, require, voice_pcm, ev, cohort, source_ok
from phase2b_custom import variants, WORKBOOK


def channels(root, pin):
    masters = file_at(root,"masters.jsonl",pin)
    file_at(root,"aslc-v5.xlsx",WORKBOOK)
    rows = [json.loads(s) for s in masters.read_text(encoding="utf8").splitlines() if s.strip()]
    require(0 < len(rows) <= 400, "Empty or excessive number of masters")
    target = root/"manifest.jsonl"
    require(not target.exists(), "A manifest already exists. Preserve it and prepare a fresh directory.")
    result = []
    for r in rows:
        uid = r["id"]
        require(re.fullmatch("[A-Za-z0-9_-]{1,80}",uid) and r["reviewed"] is True and
                r["rights_verified"] is True and r["public_cloud_ok"] is True and
                r["derivatives_ok"] is True and r["attribution"].strip() and r["reviewer"].strip(),
                "Need a safe ID, review, provenance and grants")
        r["sha256"] = r["master_sha256"]
        source_ok(r)
        clean = file_at(root, "clean/"+uid+".wav", r["master_sha256"])
        voice_pcm(clean,"clean")
        seed = int(sha256(f"{r['conversation']}/{r['turn']}".encode()).hexdigest()[:8],16)
        out = root/"audio"/uid
        require(out.resolve().is_relative_to(root) and not out.exists(),"Use a fresh output directory")
        variants(clean,out,seed)
        for ch,desc in [("clean","original PCM"),("phone","G.711 mu-law 8 kHz"),
                        ("noisy_phone",f"12 dB seed {seed} then G.711 mu-law 8 kHz")]:
            f = out/(ch+".wav")
            result.append(dict(r,id=uid+"-"+ch,path=f.relative_to(root).as_posix(),sha256=ev.digest(f),
                               condition=ch,recipe=desc))
    with target.open("xb") as f:
        for r in result:
            f.write((json.dumps(r,ensure_ascii=False)+"\n").encode())
    print(len(result),"channel rows awaiting complete release review",ev.digest(target))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action",choices=("channels","check"))
    cli.add_argument("root",type=Path)
    cli.add_argument("--sha256",required=True)
    args = cli.parse_args()
    root = args.root.resolve(strict=True)
    if args.action=="channels":
        channels(root,args.sha256)
    else:
        path = file_at(root,"release.json",args.sha256)
        task = json.loads(path.read_bytes())["task"]
        print(task,len(cohort(path,args.sha256,task)),"evaluation rows verified")
