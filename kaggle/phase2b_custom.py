"""Assemble released masters and adjudicated annotations in an explicit Kaggle CPU stage."""

from array import array
from collections import defaultdict
import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import random
import struct
import sys
import wave
from xml.etree import ElementTree
from zipfile import ZipFile

from experiments.audio import prepare
import phase2b as ev
from phase2b_kit import plan
from phase2b_public import bounded
import sada_runtime as rt
from sada.modules.fraud_nlp.preprocessing import normalize_arabic

WORKBOOK = "c797ac903e06834ed2b4bbbd71463bdfa2cac1529a2e4b50b89fb2c47f996ee6"
WORKBOOK_URL = ("https://data.mendeley.com/public-files/datasets/p384bgyzz3/files/"
                "06b7b823-d3e9-4595-8c0a-3267fc512104/file_downloaded")
CONDITIONS = ("clean", "phone", "noisy_phone")
CODEC = "16k PCM -> 17-tap 3.4kHz Hamming FIR -> 8k G.711 mu-law v1"
FIR = (-99, 13, 370, 291, -1142, -1898, 2054, 9813, 13964, 9813, 2054, -1898, -1142, 291, 370, 13, -99)


def csv_index(path, key):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {r[key]: r for r in rows}
    if "" in result or len(result) != len(rows):
        raise ValueError(f"Duplicate or missing {key} in {path.name}")
    return result


def verified_masters(root):
    planned = plan(root / "scenarios.tsv")
    annotations = csv_index(root / "annotations.csv", "id")
    ledger = csv_index(root / "rights.csv", "slot")
    if {r["id"] for r in planned} != set(annotations):
        raise ValueError("Expected all 200 annotated masters.")
    rows, slots, speakers, hashes, engines = [], set(), {}, set(), {}
    excluded = set(prepare.HUMAN.values()) | {x[2] for x in prepare.SYNTH.values()}
    for p in planned:
        uid = p["id"]
        a = annotations[uid]
        if any(a[k] != str(v) for k, v in p.items()) or a["accepted"] != "yes" or not a["reviewer"].strip():
            raise ValueError(f"Unreviewed take or modified assignment: {uid}")
        ref, keywords = a["reference"].strip(), json.loads(a["keywords"])
        if (not ev.words(ref) or not isinstance(keywords, list)
                or any(not isinstance(k, str) or not ev.words(k) or
                       not ev.occurrences(ev.words(ref), ev.words(k)) for k in keywords)):
            raise ValueError(f"Missing reference or invalid phrase annotations: {uid}")
        r = ledger[p["slot"]]
        if (not all(r[k].strip() for k in ("speaker", "source", "license", "rights_ref", "attribution"))
                or any(r[k] != "yes" for k in ("public_cloud_ok", "derivatives_ok", "release_ok"))):
            raise ValueError(f"Missing public evaluation grant for {p['slot']}")
        if speakers.setdefault(r["speaker"], p["split"]) != p["split"]:
            raise ValueError("Performer or stock voice appears in both splits.")
        human = p["rendition"] == "human"
        gen = r["generator"].strip()
        if human == bool(gen):
            raise ValueError(f"Generator provenance inconsistent: {uid}")
        if gen:
            engine_slot = p["slot"].split("-engine-")[1]
            if engines.setdefault(engine_slot, gen) != gen:
                raise ValueError("Use the same independent engine for each planned slot across splits.")
        slots.add(p["slot"])
        source = (root / "clean" / (uid + ".wav")).resolve()
        if not source.is_relative_to(root.resolve()) or not source.is_file() or not 0 < source.stat().st_size <= 2_000_000:
            raise ValueError(f"Missing or oversized released PCM master: {uid}")
        checksum = ev.digest(source)
        if checksum in excluded or checksum in hashes:
            raise ValueError(f"Repeated or prior benchmark recording: {uid}")
        hashes.add(checksum)
        rows.append(dict(id=uid, split=p["split"], family=p["family"], conversation=p["conversation"], turn=p["turn"],
                         rendition=p["rendition"], scenario=p["scenario"], fraud=p["fraud"], dialect="arz",
                         authenticity="bonafide" if human else "spoof", speaker=r["speaker"], generator=gen or None,
                         reference=ref, keywords=keywords, source=r["source"], license=r["license"],
                         rights_ref=r["rights_ref"], attribution=r["attribution"], public_cloud_ok=True,
                         master_sha256=checksum, reviewer=a["reviewer"]))
    if set(ledger) != slots or len(set(engines.values())) != 2:
        raise ValueError("Review the voice ledger and supply two independent synthesis engines.")
    return rows


def overlap_audit(rows, workbook_bytes):
    if sha256(workbook_bytes).hexdigest() != WORKBOOK:
        raise ValueError("ASLC v5 workbook hash mismatch.")
    def grams(text):
        text = normalize_arabic(text)
        return {text[i:i+4] for i in range(max(1, len(text)-3))}
    # This hash-pinned workbook uses inline strings in Sheet1.
    with ZipFile(io.BytesIO(workbook_bytes)) as book:
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
    it = iter(sheet.findall("{*}sheetData/{*}row"))
    header = [c.findtext("{*}is/{*}t") for c in next(it)]
    index = header.index("full_conversation")
    baseline = [grams(row[index].findtext("{*}is/{*}t")) for row in it]
    if len(baseline) != 448:
        raise ValueError("Unexpected number of ASLC conversations.")
    conversations = defaultdict(dict)
    for row in rows:
        turn, ref = row["turn"], row["reference"]
        turns = conversations[row["conversation"]]
        if turns.setdefault(turn, ref) != ref:
            raise ValueError("Matched voices need the same adjudicated turn text.")
    for name, turns in conversations.items():
        candidate = grams(" ".join(turns[t] for t in sorted(turns)))
        if any(len(candidate & other) >= .70 * len(candidate | other) for other in baseline):
            raise ValueError(f"Conversation overlaps the fraud baseline source: {name}")
    return dict(aslc_v5_sha256=WORKBOOK, excluded_source_rows=len(baseline), conversations=len(conversations),
                comparison="normalized character four-gram Jaccard >= 0.70")


def mulaw(sample):
    level = sample >> 2
    biased = min(8191, abs(level) + 33)
    segment = min(7, biased.bit_length()-6)
    code = (segment << 4) | ((biased >> (segment+1)) & 15)
    return code ^ (0x7f if level < 0 else 0xff)


def telephone_wav(pcm):
    # Symmetric low-pass before 2:1 decimation. Extend the endpoints by eight samples.
    padded = array("h", [pcm[0]]*8) + pcm + array("h", [pcm[-1]]*8)
    codes = bytearray()
    for i in range(0, len(pcm), 2):
        total = sum(tap * v for tap, v in zip(FIR, padded[i:i+len(FIR)]))
        codes.append(mulaw(max(-32768, min(32767, round(total/32768)))))
    def chunk(name, payload):
        return name + struct.pack("<I", len(payload)) + payload + bytes(len(payload) % 2)
    fmt = struct.pack("<HHIIHHH", 7, 1, 8000, 8000, 1, 8, 0)
    riff = b"WAVE" + chunk(b"fmt ", fmt) + chunk(b"fact", struct.pack("<I", len(codes))) + chunk(b"data", bytes(codes))
    return b"RIFF" + struct.pack("<I", len(riff)) + riff


def variants(clean, destination, seed):
    with wave.open(str(clean), "rb") as audio:
        if (audio.getnchannels(), audio.getframerate(), audio.getsampwidth(), audio.getcomptype()) != (1, 16000, 2, "NONE"):
            raise ValueError(f"Expected mono 16 kHz PCM16 WAV: {clean.name}")
        size = audio.getnframes()
        raw = audio.readframes(size)
    if not 0 < size <= 60*16000 or len(raw) != 2*size:
        raise ValueError("Truncated or overlong turn.")
    pcm = array("h", raw)
    if sys.byteorder != "little":
        pcm.byteswap()
    power = sum(v*v for v in pcm)/size
    if not power:
        raise ValueError("Silent master.")
    rng = random.Random(seed)
    noise = array("f", (rng.uniform(-1, 1) for _ in pcm))
    gain = math.sqrt(power * size / sum(n*n for n in noise)) * 10**(-12/20)
    peak = max(abs(v + n*gain) for v, n in zip(pcm, noise))
    scale = min(1, 32760/max(1, peak))
    noisy = array("h", (round((v+n*gain)*scale) for v,n in zip(pcm,noise)))
    destination.mkdir(parents=True, exist_ok=True)
    ev.atomic_write(destination/"clean.wav", clean.read_bytes())
    for condition, samples in (("phone", pcm), ("noisy_phone", noisy)):
        ev.atomic_write(destination/(condition+".wav"), telephone_wav(samples))


def assemble(packet, source_hash, previous=None):
    rt.require_kaggle()
    root = Path(packet).resolve()
    if not root.is_relative_to(rt.INPUT.resolve()) or not root.is_dir():
        raise ValueError("Select a released recording packet mounted under Kaggle Input.")
    rows = verified_masters(root)
    inputs = {n: ev.digest(root/n) for n in ("scenarios.tsv", "annotations.csv", "rights.csv")}
    identity = dict(source_sha256=source_hash, inputs=inputs, masters={r["id"]:r["master_sha256"] for r in rows},
                    telephone_recipe=CODEC, workbook_sha256=WORKBOOK)
    key = ev.fingerprint(identity)
    folder = rt.WORK/"sada-results/acquisition/custom"/key
    history = Path(previous).resolve() if previous else None
    if history and (not history.is_relative_to(rt.INPUT.resolve()) or history.name != key or not history.is_dir()):
        raise ValueError("Select the matching saved custom run directory under Input.")
    audit = ev.read_stage(folder, history, "overlap", key)
    if not audit:
        audit = ev.save_stage(folder/"overlap.json", key, overlap_audit(rows, bounded(WORKBOOK_URL, 138155)))
    manifest = []
    for r in rows:
        uid = r["id"]
        dest = folder/"audio"/uid
        seed = int(sha256(f"{r['conversation']}/{r['turn']}".encode()).hexdigest()[:8],16)
        cached = ev.read_stage(dest, None, "hashes", key)
        old = history/"audio"/uid if history else None
        if old and not cached:
            saved = ev.read_stage(old, None, "hashes", key)
            if saved:
                for c in CONDITIONS:
                    wav = old/(c+".wav")
                    if wav.stat().st_size > 2_000_000 or ev.digest(wav) != saved["data"][c]:
                        raise ValueError(f"Corrupt saved channel for {uid}.")
                    ev.atomic_write(dest/wav.name, wav.read_bytes())
                cached = ev.save_stage(dest/"hashes.json", key, saved["data"])
        if cached:
            hashes = cached["data"]
            if any(ev.digest(dest/(c+".wav")) != hashes[c] for c in CONDITIONS):
                raise ValueError(f"Corrupt cached channel for {uid}.")
        else:
            variants(root/"clean"/(uid+".wav"), dest, seed)
            hashes = {c:ev.digest(dest/(c+".wav")) for c in CONDITIONS}
            if hashes["clean"] != r["master_sha256"]:
                raise ValueError("Released master changed during preparation.")
            ev.save_stage(dest/"hashes.json", key, hashes)
        for c in CONDITIONS:
            recipe = {"clean":"original PCM", "phone":"G.711 mu-law 8 kHz",
                      "noisy_phone":f"white noise 12 dB seed {seed}, then G.711 mu-law 8 kHz"}[c]
            manifest.append(dict(r, id=uid+"-"+c, condition=c, path=f"audio/{uid}/{c}.wav", sha256=hashes[c], recipe=recipe))
    path = folder/"manifest.jsonl"
    payload = "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in manifest).encode()
    pending = folder/"candidate.jsonl"
    ev.atomic_write(pending, payload)
    ev.manifest(pending)
    pending.replace(path)
    ev.save_stage(folder/"provenance.json", key, dict(identity=identity, manifest_sha256=ev.digest(path),
                  overlap=audit["data"], clean_masters=len(rows), channel_rows=len(manifest)))
    ev.atomic_write(folder/"SHA256SUMS", "".join(f"{ev.digest(folder/n)}  {n}\n" for n in
                    ("manifest.jsonl", "overlap.json", "provenance.json")).encode())
    print("Verified matched manifest:", path)
    return path
