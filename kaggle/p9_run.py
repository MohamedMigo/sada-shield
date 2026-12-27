"""Unified Kaggle notebook driver. Only the verified notebook calls this entry point."""
from pathlib import Path
import json
import os
import secrets
import sys

import sada_runtime as rt
from p9_common import (DETECTORS, LLMS, ORDER, QUANT, canonical, cohort, ev, fingerprint, require, save)
from p9_reports import assistant_report, check_frozen, freeze, model_report, publish

ACTIONS = {"check","validation","freeze","test","assistant","report","export"}


def mounted(value, pin):
    p = Path(value)
    require(p.is_absolute() and p.resolve().is_relative_to(rt.INPUT.resolve()) and p.is_file()
            and not p.is_symlink() and ev.digest(p)==pin, "Select the exact trusted Kaggle Input and SHA-256")
    return p


def plan_for(task, requested):
    if task == "asr":
        ordered = ORDER+QUANT
        require(requested and requested[0]=="small" and "egypt" in requested
                and list(requested)==[k for k in ordered if k in requested]
                and all(k.removesuffix("-int8") in requested for k in requested),
                "Freeze an ordered ASR protocol including Small and Egyptian Small")
        return list(requested)
    require(task in ("voice","assistant"),"Invalid study")
    return list(DETECTORS if task=="voice" else LLMS)


def setup(cfg):
    rt.require_kaggle()
    require(cfg["action"] in ACTIONS,"Unknown action")
    task = cfg["task"]
    manifest = mounted(cfg["release"],cfg["pin"])
    cases = cohort(manifest,cfg["pin"],task)
    plan = plan_for(task,cfg["asr_plan"])
    identity = fingerprint([cfg["source"],cfg["pin"],task,plan])
    folder = rt.WORK/"sada-results"/"phase9"/identity
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/"state.json"
    current = dict(identity=identity, source=cfg["source"],release=cfg["pin"],task=task,plan=plan,
                   validation={},test={},assistant={})
    if path.exists() or cfg["previous"]:
        if not path.exists():
            prev = mounted(cfg["previous"],cfg["previous_sha256"])
            raw = prev.read_bytes()
        else:
            raw = path.read_bytes()
        obj = json.loads(raw)
        current = obj["state"]
        require(obj["checksum"] == fingerprint(current) and current["identity"]==identity
                and current["plan"]==plan and current["release"]==cfg["pin"]
                and current["task"]==task and current["source"]==cfg["source"], "Mismatched result state")
        if not path.exists():
            ev.atomic_write(path,raw)
    if task=="assistant":
        current.setdefault("salt",secrets.token_hex(24))
    print("Admission checks passed",len(cases),"rows |",task,plan,folder,flush=True)
    return current, folder, cases


def checkpoint(folder, state):
    path = folder/"state.json"
    ev.atomic_write(path,canonical(dict(state=state,checksum=fingerprint(state))))
    print("STATE SHA-256",ev.digest(path),flush=True)


def admit_action(state, action, pin):
    task = state["task"]
    if action=="check":
        return
    if task=="assistant":
        require(action in {"assistant","report"}, "Use assistant then report")
        return
    require(action != "assistant", "Wrong study")
    if action in {"test","export"} or (action=="report" and state["test"]):
        check_frozen(state,pin)
    if action=="validation":
        require(not state.get("locked") and not state["test"],"Validation already locked")
    if action=="export":
        require(task=="asr" and set(state["test"])==set(state["plan"]), "Need complete held-out ASR evidence")



def results(cfg, folder, state, cases):
    task = state["task"]
    if task=="assistant":
        ratings = None
        if cfg["ratings"]:
            ratings = json.loads(mounted(cfg["ratings"],cfg["ratings_sha256"]).read_bytes())
        publish(folder,"assistant",assistant_report(state,cases,folder,ratings))
        return
    for split in ("validation","test"):
        if state[split]:
            publish(folder,task+"-"+split,model_report(state,split))
    if state.get("locked"):
        save(folder/"freeze.json",state["locked"])
        print("LOCK SHA-256",state["freeze_sha256"],state["locked"],flush=True)


def run(cfg, token=None):
    state, folder, cases = setup(cfg)
    action, task = cfg["action"],cfg["task"]
    admit_action(state,action,cfg["freeze_sha256"])
    if action=="check":
        return
    if action=="freeze":
        state["locked"] = freeze(state)
        state["freeze_sha256"] = fingerprint(state["locked"])
        checkpoint(folder,state)
        results(cfg,folder,state,cases)
        return
    if action=="report":
        require(task=="assistant" or state.get("locked"), "Freeze completed validation first")
        results(cfg,folder,state,cases)
        return
    require(cfg["run_on_free_kaggle"] is True,"Explicit free Kaggle execution switch required")
    from p9_runtime import execute
    split = "test" if action=="export" else action
    if action=="export":
        requested = [state["locked"]["winner"]]
        model_report(state,"test")
    else:
        pending = [m for m in state["plan"] if m not in state[split]]
        if not pending:
            print("Stage complete. Use freeze or report.")
            return
        requested = cfg["models"] or pending[:1]
        require(requested == pending[:len(requested)], "Resume in the registered model order, without omissions")
    for name in requested:
        if name=="aradf":
            require(cfg["allow_aradf"] is True,"Enable the separate 7.60 GB stage explicitly")
        key = fingerprint([state["identity"],action,name,state.get("freeze_sha256")])
        target = folder/(action+"-"+name+".json")
        job = dict(task=task, model=name, split=split, release=cfg["release"], pin=cfg["pin"],
                   key=key, target=str(target))
        if action=="export":
            job["export"] = str(folder/"private-candidate")
        if not target.exists():
            execute(job,token)
        packet = json.loads(target.read_bytes())
        data = packet["data"]
        require(packet["key"]==key and packet["checksum"]==fingerprint(data), "Incompatible cached result")
        if action=="export":
            destination = folder/"private-candidate"
            for file,digest in data["files"].items():
                require(ev.digest(destination/"model"/file)==digest,"Altered export")
            save(destination/"experimental.json",dict(identity=state["identity"], source=cfg["source"],
                selected_on="validation", locked=state["locked"],test=model_report(state,"test"),
                candidate=name, activation=False, **data))
            print("Private candidate only",destination)
            return
        expected = [r for r in cases if task=="assistant" or r["split"]==split]
        if task=="asr":
            require(sorted(r["source"] for r in data["rows"])==sorted(r["sha256"] for r in expected for _ in range(3)),
                    "Missing ASR inputs")
        elif task=="voice":
            require([(r["id"], r["input"],r["positive"]) for r in data["rows"]]==
                    [(r["id"],r["pcm"],r["authenticity"]=="spoof") for r in expected],"Unmatched voice scores")
        else:
            require([r["input"] for r in data["rows"]]==[fingerprint(r) for r in cases],"Wrong case order")
        state[split][name] = data
        checkpoint(folder,state)
    if len(state[split])==len(state["plan"]) and action!="validation":
        results(cfg,folder,state,cases)


if __name__=="__main__":
    config = json.loads(sys.stdin.read())
    os.environ["SADA_P9_PIN"] = config["source"]
    run(config,os.environ.pop("HF_TOKEN",None))
