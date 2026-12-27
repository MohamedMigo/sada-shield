"""Pure, auditable comparisons. Test scores never feed threshold choice."""
from collections import defaultdict
import statistics

from p9_common import (LLMS, binary, canonical, ev, fingerprint,
                       paired, require, summary, table)


def asr_table(results):
    paired(results)
    return [r for name,packet in results.items() for r in summary(name,packet)]


def choose_asr(validation):
    # Optimize pooled errors on real Egyptian conversations in the validation release.
    paired(validation)
    ranks = {}
    for model, packet in validation.items():
        rows = [r for r in packet["rows"] if r["origin"]=="natural_call"]
        require(rows, "No natural conversational validation measurements")
        def total(field):
            return sum(r[field] for r in rows)
        ranks[model] = [total("errors")/total("words"),total("char_errors")/total("chars"),
                        -total("phrase_hits"),total("seconds")]
    return min(ranks, key=lambda k:(ranks[k],k)), ranks


def detector_pairs(rows):
    return [(r["score"], r["positive"]) for r in rows]


def voice_table(results, thresholds):
    signature = None
    reports = []
    for model, packet in results.items():
        sig = sorted((r["id"],r["input"],r["positive"],r["condition"]) for r in packet["rows"])
        if signature is None:
            signature = sig
        require(sig == signature and sig and len({r[0] for r in sig}) == len(sig), "Unpaired detector input")
        groups = defaultdict(list)
        for row in packet["rows"]:
            groups["all"].append(row)
            groups[row["condition"]].append(row)
        for group, rows in groups.items():
            reports.append(dict(model=model, condition=group, observed_samples=packet["observed_samples"],
                **binary(detector_pairs(rows), thresholds[model]),
                mean_ms=1000*statistics.mean(r["seconds"] for r in rows), peak_rss_mib=packet["peak_rss"]/2**20,
                peak_device_mib=packet["peak_device_mib"]))
    require(len({p["gpu"] for p in results.values()})==1, "Compare detector runtimes on the same GPU type")
    return reports


def freeze(state):
    val = state["validation"]
    require(set(val)==set(state["plan"]) and not state["test"], "Complete validation before freeze")
    obj = dict(run=state["identity"], validation_sha256=fingerprint(val))
    if state["task"]=="asr":
        winner, ranks = choose_asr(val)
        obj.update(winner=winner, validation_ranks=ranks)
    elif state["task"]=="voice":
        thresholds = {model:ev.choose_threshold(detector_pairs(packet["rows"])) for model,packet in val.items()}
        voice_table(val, thresholds)
        obj["thresholds"] = thresholds
    else:
        raise ValueError("No test threshold in the assistant study")
    return obj


def check_frozen(state, pin):
    locked = state.get("locked")
    require(locked and fingerprint(locked)==pin and locked==freeze(dict(state,test={})),
            "The independently recorded validation lock does not match")


def model_report(state, split):
    require(split in ("validation","test"), "Invalid split")
    results = state[split]
    require(set(results)==set(state["plan"]), "Missing benchmark stage")
    if split=="test":
        check_frozen(state,state["freeze_sha256"])
    if state["task"]=="voice":
        return voice_table(results, state["locked"]["thresholds"])
    return asr_table(results)


AXES = ("egyptian_understanding","naturalness","multi_turn","grounding","hallucination")


def make_blind(results, cases, salt):
    require(set(results)==set(LLMS), "Both assistants required")
    samples = []
    for i,case in enumerate(cases):
        order = sorted(LLMS,key=lambda k:fingerprint([salt,case["id"],k]))
        for alias, model in zip("AB", order):
            row = results[model]["rows"][i]
            require(row["input"] == fingerprint(case) and row["id"] == case["id"],"Unpaired assistant prompt")
            samples.append(dict(case=case["id"],alias=alias,question=case["question"],history=case["history"],
                                observed=case["observed"],expected=case["expected_guidance"],reply=row["text"],
                                model=model))
    return samples


def order_check(rows, cases):
    from p9_worker import options, INTENTS
    hits = stable = 0
    letters = defaultdict(int)
    for row,case in zip(rows,cases,strict=True):
        answers = row["rotations"]
        require(len(answers)==len(INTENTS), "Incomplete order comparison")
        for i,a in enumerate(answers):
            require(a["letter"] in options(i) and options(i)[a["letter"]][0]==a["topic"],
                    "Intent and answer position disagree")
            hits += a["topic"]==case["topic"]
            letters[a["letter"]] += 1
        stable += len({a["topic"] for a in answers})==1
    total = len(rows)*len(INTENTS)
    return dict(rotated_topic_match=hits/total, stable_topic_fraction=stable/len(rows),
                dominant_position_fraction=max(letters.values())/total)


def assistant_report(state, cases, folder, ratings=None):
    results = state["assistant"]
    samples = make_blind(results,cases,state["salt"])
    visible = [{k:v for k,v in r.items() if k!="model"} for r in samples]
    packet = fingerprint(visible)
    ev.atomic_write(folder/"blind.json",canonical(visible))
    template = [dict(packet=packet, reviewer="", case=r["case"],alias=r["alias"],**{k:None for k in AXES})
                for r in visible]
    ev.atomic_write(folder/"rubric.json",canonical(template))
    report = []
    votes = defaultdict(list)
    if ratings is not None:
        mapping = {(r["case"],r["alias"]):r["model"] for r in samples}
        seen, reviewers = set(), set()
        for v in ratings:
            key = v["case"], v["alias"]
            who = v["reviewer"].strip().casefold()
            require(who and key in mapping and (key,who) not in seen and v["packet"]==packet,
                    "Missing reviewer, changed packet or duplicate vote")
            seen.add((key,who))
            reviewers.add(who)
            for axis in AXES:
                score = v[axis]
                require(type(score) is int and (score in (0,1) if axis=="hallucination" else 1<=score<=5),
                        "Unrated dimension")
                votes[mapping[key],axis].append(score)
        require(len(reviewers)>=2 and len(seen)==len(mapping)*len(reviewers),"Need two complete blind reviews")
    for model in LLMS:
        p = results[model]
        lat = statistics.mean(r["seconds"] for r in p["rows"])
        matches = [row["topic_match"] for row in p["rows"]]
        multi = [match for match,case in zip(matches,cases) if case["history"]]
        report.append(dict(model=model, cases=len(cases), load_s=p["load_s"],
            authored_topic_match=sum(matches)/len(matches), **order_check(p['rows'],cases),
            prior_turn_topic_match=sum(multi)/len(multi) if multi else None,
            mean_first_s=statistics.mean(r["first_s"] for r in p["rows"]), mean_reply_s=lat,
            peak_rss_mib=p["peak_rss"]/2**20,
            **{axis:statistics.mean(votes[model,axis]) if votes[model,axis] else None for axis in AXES}))
    return report


def publish(folder, label, rows):
    table(folder/(label+".csv"),rows)
    ev.atomic_write(folder/(label+".json"),canonical(rows))
    fields = list(rows[0])
    lines = ["# SADA Shield · "+label, "", "Research measurements only. Empty numeric fields are unavailable.",
             "", "| "+" | ".join(fields)+" |","|"+"---|"*len(fields)]
    def show(v):
        return "—" if v is None else f"{v:.6g}" if isinstance(v,float) else str(v)
    lines.extend("| "+" | ".join(show(r[f]) for f in fields)+" |" for r in rows)
    ev.atomic_write(folder/(label+".md"),("\n".join(lines)+"\n").encode())
    for r in rows:
        if r.get("condition","all")=="all":
            print(r)
