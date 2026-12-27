"""Phase 9 release gates and metrics. Imports are offline, including in the notebook kernel."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import csv
import io
import json
from array import array
import sys
from tempfile import TemporaryDirectory
import statistics
import wave

import phase2b as ev
from experiments.audio import prepare

HERE = Path(__file__).resolve().parent
DEVELOPMENT_PROMPTS = "79b1fa13f6e7654c24e969d767c3c13d219b637a2e23324c625cffb683c118c0"
ASR = json.loads((HERE / "phase8_models.json").read_bytes())
ORDER = ("small", "egypt", "turbo", "cleo", "cohere")
QUANT = tuple(k+"-int8" for k in ORDER[:3])
DETECTORS = ("aasist", "rawnet", "aradf")
LLMS = ("q05", "q15")
WEIGHTS = {
    "q05": ("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "9217f5db79a29953eb74d5343926648285ec7e67",
            "qwen2.5-0.5b-instruct-q4_k_m.gguf", 491400032, "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"),
    "q15": ("Qwen/Qwen2.5-1.5B-Instruct-GGUF", "91cad51170dc346986eccefdc2dd33a9da36ead9",
            "qwen2.5-1.5b-instruct-q4_k_m.gguf", 1117320736, "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
    "rawnet": ("SpeechAntiSpoofingBenchmarks/RawNetLite", "f37dee3dabef8af2be3e9731d5b6c95d7d486dfc",
               "triple_cross_domain_focal_rawnet_lite.pt", 986880, "6154d91f34f0a49d58e30bac602915f6b6853419419804be63b5274603891a9b"),
}
SPLITS = ("validation", "test")
CHANNELS = ("original", "noise12", "phone_sim")
EXCLUDED = set(prepare.HUMAN.values()) | {v[2] for v in prepare.SYNTH.values()}
SOURCES = ("aslc-448", "p384bgyzz3", "google/fleurs", "ara-df-2026", "asr-egarbsc", "casablanca", "vishguard")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def fingerprint(obj):
    return sha256(canonical(obj)).hexdigest()


def file_at(root, name, digest):
    p = root/name
    require(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve())
            and ev.digest(p) == digest, "Missing or changed file: "+name)
    return p


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = canonical(obj)
    if path.exists():
        require(path.read_bytes() == payload, "Existing file differs. Use a fresh result directory.")
    else:
        ev.atomic_write(path, payload)
    return sha256(payload).hexdigest()


def table(path, rows):
    require(rows, "Nothing to report")
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    ev.atomic_write(path, out.getvalue().encode())


def voice_pcm(path, condition):
    if condition=="clean":
        with wave.open(str(path), "rb") as f:
            require((f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getcomptype())==(1,2,16000,"NONE")
                    and 64600<=f.getnframes()<=60*16000, "Need full natural mono PCM16 speech")
            data = f.readframes(f.getnframes())
            require(len(data)==2*f.getnframes(),"Truncated speech")
            return data[:129200]
    # Phase 2B stores canonical 8 kHz G.711 mu-law WAV, not a PCM container.
    # Decode the exact paired input and interpolate to 16 kHz once for all three models.
    raw = path.read_bytes()
    require(raw[:4]==b"RIFF" and raw[8:16]==b"WAVEfmt " and raw[20:24]==b"\x07\x00\x01\x00"
            and int.from_bytes(raw[24:28],"little")==8000 and raw[50:54]==b"data", "Expected Phase 2B G.711 WAV")
    n = int.from_bytes(raw[54:58],"little")
    require(32300<=n<=480000 and len(raw)==58+n+n%2,"Truncated or short telephone input")
    x = array("h")
    for code in raw[58:58+min(n,32301)]:
        u = code ^ 255
        magnitude = (((u & 15)*8+132) << ((u >> 4)&7))-132
        x.append(-magnitude if u & 128 else magnitude)
    out = array("h")
    for i in range(32300):
        out.append(x[i])
        out.append((x[i]+x[min(i+1,len(x)-1)])//2)
    if sys.byteorder!="little":
        out.byteswap()
    return out.tobytes()


def audio_check(path, seen):
    with wave.open(str(path), "rb") as f:
        n = f.getnframes()
        require((f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getcomptype()) == (1, 2, 16000, "NONE")
                and 8000 <= n <= 240000, "Need full 16 kHz mono PCM16 WAV")
        data = f.readframes(n)
    require(len(data) == 2*n and any(data), "Invalid, truncated or silent PCM")
    key = sha256(data).hexdigest()
    require(key not in seen, "Repeated or silent evaluation audio")
    seen.add(key)
    return key


def group(book, field, value, split):
    require(isinstance(value, str) and value.strip(), "Missing independent group: "+field)
    key = field, value.strip().casefold()
    require(book.setdefault(key, split) == split, "Cross-split "+field)


def source_ok(r):
    require(r["sha256"] not in EXCLUDED and r.get("master_sha256") not in EXCLUDED
            and r["source"].strip() and not any(s in r["source"].casefold() for s in SOURCES),
            "Excluded or unresolved source")


def asr_cohort(root, release):
    from phase8_asr import reviewed, norm
    groups, pcm, refs, rows = {}, set(), [], []
    for split in SPLITS:
        batch = reviewed(root/(split+".json"), release["files"][split+".json"], split=split)
        require(any(r["origin"] == "natural_call" for r in batch) and any(r["critical"] for r in batch),
                "Include independent natural conversation and predeclared phrases in each split")
        for r in batch:
            source_ok(r)
            require(r["dialect"] == "arz" and r["dialect_verified"] is True, "Unverified Egyptian dialect")
            keys = [tuple(norm(p)) for p in r["critical"]]
            require(len(set(keys)) == len(keys), "Repeated normalized phrase")
            for speaker in r["speakers"]:
                group(groups, "speaker", speaker, split)
            for key in ("family", "recording", "author_group"):
                group(groups, key, r[key], split)
            if r["origin"] == "synthetic":
                group(groups, "generator_family", r["generator_family"], split)
            words = " ".join(norm(r["reference"]))
            grams = {words[i:i+4] for i in range(max(1, len(words)-3))}
            require(not any(len(grams & g) >= .70*len(grams | g) for g in refs), "Potential script duplication")
            refs.append(grams)
            audio_check(root/r["wav"], pcm)
            rows.append(r)
    require(not {x.strip().casefold() for x in release["reviewers"]} &
            {s.strip().casefold() for r in rows for s in r["speakers"]}, "Reviewer and speaker overlap")
    return rows


def voice_cohort(root, release):
    from phase2b_custom import overlap_audit, variants
    rows = ev.manifest(file_at(root, "manifest.jsonl", release["files"]["manifest.jsonl"]))
    require(len(rows) <= 1200, "Use a bounded matched pilot")
    groups, pcm, providers, master = {}, set(), defaultdict(set), {}
    channels = defaultdict(dict)
    for r in rows:
        source_ok(r)
        for key in ("family", "speaker", "conversation", "author_group", "recording"):
            group(groups, key, r[key], r["split"])
        if r["authenticity"] == "spoof":
            for key in ("generator", "generator_family"):
                group(groups, key, r[key], r["split"])
            providers[r["split"], r["fraud"]].add(r["generator_family"].strip().casefold())
        require(r["reviewed"] is True and r["rights_verified"] is True and r["derivatives_ok"] is True
                and r["attribution"].strip() and r["reviewer"].strip()
                and r["reviewer"].strip().casefold()!=r["speaker"].strip().casefold(),
                "Missing voice adjudication or permission")
        identity = (r["conversation"], r["rendition"], r["turn"])
        require(master.setdefault(r["recording"], identity) == identity, "Reused recording")
        require(master.setdefault(identity, r["recording"]) == r["recording"], "Channel variants need one parent")
        channels[identity][r["condition"]] = r
        buf = voice_pcm(root/r["path"],r["condition"])
        r["pcm"] = sha256(buf).hexdigest()
        require(any(buf) and len(buf)==129200 and r["pcm"] not in pcm,"Repeated or silent detector input")
        pcm.add(r["pcm"])
    with TemporaryDirectory() as tmp:
        for (conversation, _, turn), trio in channels.items():
            clean = trio["clean"]
            seed = int(sha256(f"{conversation}/{turn}".encode()).hexdigest()[:8],16)
            variants(root/clean["path"],Path(tmp),seed)
            for channel, row in trio.items():
                require(row["master_sha256"]==clean["sha256"] and
                        ev.digest(Path(tmp)/(channel+".wav"))==row["sha256"],"Mismatched channel derivative")
    for split in SPLITS:
        require(len(providers[split, "scam"] & providers[split, "not_scam"]) >= 2,
                "Require two distinct generator families per class and split")
    from phase2b_custom import WORKBOOK
    overlap_audit(rows, file_at(root, "aslc-v5.xlsx", WORKBOOK).read_bytes())
    return rows


def assistant_cases(root, release):
    rows = json.loads(file_at(root, "questions.json", release["files"]["questions.json"]).read_bytes())
    topics = {"voice", "language", "summary", "code", "safety", "help"}
    require(1 <= len(rows) <= 60 and len({r["id"] for r in rows}) == len(rows), "Repeated / missing cases")
    require({r["topic"] for r in rows} == topics and any(r["history"] for r in rows)
            and {r["observed"] for r in rows} == {True, False}, "Cover all topics, prior turns and missing evidence")
    for r in rows:
        require(r["id"].isalnum() and len(r["id"]) <= 40 and type(r["observed"]) is bool
                and r["question"].strip() and len(r["question"]) <= 220 and r["expected_guidance"].strip()
                and len(r["history"]) <= 3 and all(h["question"].strip() and len(h["question"]) <= 220
                    and isinstance(h["followup"], str) and len(h["followup"]) <= 220 for h in r["history"]),
                "Invalid assistant input")
    return rows


def cohort(path, pin, task):
    require(path.name == "release.json" and file_at(path.parent, path.name, pin) == path, "Release digest")
    obj = json.loads(path.read_bytes())
    if task=="assistant" and pin==DEVELOPMENT_PROMPTS:
        # This exact authored study contains no human data or review claims.
        # It never qualifies for ASR, detector, fraud, or training admission.
        return assistant_cases(path.parent,obj)
    require(obj["task"] == task and obj["evaluation_only"] is True and obj["private_kaggle_ok"] is True
            and obj["approved"] is True and obj["redacted"] is True and obj["overlap_cleared"] is True,
            "No authorized independent release")
    names = [x.strip().casefold() for x in obj["reviewers"]]
    require(len(set(names)) >= 2 and all(names), "Independent review is required")
    if task != "assistant":
        require(obj["all_party_consent"] is True and obj["derivatives_ok"] is True
                and obj["unseen_speakers"] is True, "Missing audio permissions or speaker audit")
    if task == "voice":
        require(obj["unseen_generators"] is True, "Unresolved generator provenance")
    return {"asr": asr_cohort, "voice": voice_cohort, "assistant": assistant_cases}[task](path.parent, obj)


def summary(model, packet):
    rows = packet["rows"]
    result = []
    groups = defaultdict(list)
    for row in rows:
        groups["all", "all", "all"].append(row)
        groups[row["origin"], row["channel"], row["condition"]].append(row)
        groups["all", "all", row["condition"]].append(row)
    for (origin, channel, condition), part in sorted(groups.items()):
        def total(key):
            return sum(r[key] for r in part)
        result.append(dict(model=model, dialect="arz", origin=origin, channel=channel, condition=condition,
            clips=len(part), wer=total("errors")/total("words"), cer=total("char_errors")/total("chars"),
            phrases=total("phrases"), phrase_recall=total("phrase_hits")/total("phrases") if total("phrases") else None,
            mean_ms=1000*statistics.mean(r["seconds"] for r in part), rtf=total("seconds")/total("duration"),
            peak_rss_mib=packet["peak_rss"]/2**20, peak_device_mib=packet["peak_device_mib"]))
    return result


def paired(results):
    signature = None
    for obj in results.values():
        sig = sorted((r["source"],r["condition"],r["input"],r["origin"],r["channel"],r["words"],r["chars"],r["phrases"])
                     for r in obj["rows"])
        require(sig and len({x[:2] for x in sig}) == len(sig)
                and all({b for a,b,*_ in sig if a == key} == set(CHANNELS) for key in {x[0] for x in sig}),
                "Missing/duplicate condition")
        if signature is None:
            signature = sig
        require(sig == signature, "Unpaired acoustic inputs")
    require(len({r["gpu"] for r in results.values()}) == 1, "Benchmark on a common GPU model")


def binary(pairs, cutoff):
    v = ev.binary_metrics(pairs, cutoff)
    tn, fp, fn, tp = [v[k] for k in ("tn","fp","fn","tp")]
    return dict(**v, confusion=[[tn,fp],[fn,tp]], fpr=fp/(fp+tn) if fp+tn else None,
                fnr=fn/(fn+tp) if fn+tp else None)
