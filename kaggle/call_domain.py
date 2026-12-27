"""Opt-in text-only VISHGUARD sampler. Never imports training code or unpacks paths."""
import argparse
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import ssl
from zlib import crc32
import unicodedata
from zipfile import ZipFile

SIZE = 6454015665
MD5 = "b6bf4c29812159ddecf7e6042fe0958f"
RECORD = "https://zenodo.org/api/records/20429763"
NAME = "vishguard_dataset.zip"
BUDGET = 8_000_000
TARGET = Path(__file__).resolve().parents[1]/"apps/api/data/calls/vishguard.json"
ARABIC = re.compile(r"(?:^|/)lot[0-9]+_ar_(fraud|legit)_[0-9]+b?\.txt$",re.I)


class Ranges(io.RawIOBase):
    """Bound network bytes across the ZIP directory and selected tiny members."""
    def __init__(self, client, size=SIZE, budget=BUDGET):
        self.client, self.size, self.budget = client, size, budget
        self.pos = self.used = 0

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        at = (0,self.pos,self.size)[whence]+offset
        if at < 0:
            raise OSError("Negative offset")
        self.pos = at
        return at

    def read(self, n=-1):
        start = self.pos
        stop = self.size if n<0 else min(self.size,start+n)
        if start>=stop:
            return b""
        if stop-start+self.used > self.budget:
            raise ValueError("Range budget exhausted")
        headers={"Range":f"bytes={start}-{stop-1}","Accept-Encoding":"identity"}
        with self.client.stream("GET",f"{RECORD}/files/{NAME}/content",headers=headers) as response:
            if (response.status_code!=206 or response.headers.get("Content-Range")!=f"bytes {start}-{stop-1}/{self.size}"
                    or response.headers.get("Content-Encoding","identity")!="identity"):
                raise ValueError("Range unavailable. Refusing the full archive.")
            buf=bytearray()
            for block in response.iter_raw(8192):
                if len(buf)+len(block)>stop-start:
                    raise ValueError("Excess response data")
                buf.extend(block)
            if len(buf)!=stop-start:
                raise ValueError("Truncated range")
            self.used+=len(buf)
            self.pos=stop
            return bytes(buf)


# Only the index, the internal license and the publisher annotation member.
# Pin the four measured HTTP ranges. No audio bytes or executable scripts required.
BLOCKS = {
    (6454015537,SIZE):"8b5dcc4d9ae776e644678055ec5ff7890f17ed485f0aa6d4d657e85ce1a9c838",
    (6453232044,6454015567):"2b8bcd2c5bad33236e0cf5015eb280572b7fbdb06fd43e06cc58a42eebc506db",
    (6451697834,6451701900):"3dca18315d66466ef05861abfa35283b57bf149c378a0ce4f515ee3104a31a64",
    (80,465419):"5433f0ffa8a2ce91187b6519d9d37c7e8372f764aed9783822b65403587ca91b",
}


class PinnedArchive(Ranges):
    def __init__(self, client, folder):
        super().__init__(client)
        self.blocks={}
        folder.mkdir(parents=True,exist_ok=True)
        for (start,end),pin in BLOCKS.items():
            cache=folder/f"{start}-{end}"
            if cache.exists():
                raw=cache.read_bytes()
            else:
                if client is None:
                    raise ValueError("Missing approved cache")
                self.seek(start)
                raw=super().read(end-start)
            if len(raw)!=end-start or sha256(raw).hexdigest()!=pin:
                raise ValueError("Archive range differs from the pinned v3 release")
            if not cache.exists():
                with cache.open("xb") as f:
                    f.write(raw)
            self.blocks[start]=raw
        self.pos=0

    def read(self,n=-1):
        p=self.pos
        end=SIZE if n<0 else min(SIZE,p+n)
        for start,raw in self.blocks.items():
            if start<=p and end<=start+len(raw):
                self.pos=end
                return raw[p-start:end-start]
        raise ValueError("Unapproved ZIP range")


def signature(text):
    clean="".join(c for c in unicodedata.normalize("NFKC",text) if c.isalnum())
    return {clean[i:i+4] for i in range(len(clean)-3)}


def sample(stream, per_label=12):
    prefix="vishguard_dataset/"
    with ZipFile(stream) as archive:
        license_text=archive.read(prefix+"documentation/LICENSE")
        if not b"Creative Commons Attribution 4.0 International License" in license_text:
            raise ValueError("Unrecognized internal license")
        annotations=archive.read(prefix+"annotations_with_audio.json")
        data=json.loads(annotations)
        groups={"fraud":[],"legit":[]}
        seen=set()
        excluded=[]
        for r in data:
            if r["language"]!="ar":
                continue
            key=r["id"]
            match=ARABIC.fullmatch(key+".txt")
            if not match or key in seen:
                raise ValueError("Unexpected Arabic identifier")
            seen.add(key)
            label=match[1]
            if r["type"]!={"fraud":"fraudulent","legit":"legitimate"}[label]:
                raise ValueError("Label mismatch")
            text=r["script"]
            raw=text.encode()
            info=archive.getinfo(prefix+"transcripts/"+key+".txt")
            if (not 0<len(text)<=8000 or
                    info.file_size!=len(raw) or info.CRC!=crc32(raw)):
                raise ValueError("Annotation differs from transcript member")
            letters=[c for c in text if c.isalpha()]
            if not letters or sum("ARABIC" in unicodedata.name(c,"") for c in letters)<len(letters)/2:
                excluded.append(key)
                continue
            if re.search(r"[\d][\d -]{6,}[\d]|@|https?://",text):
                continue
            groups[label].append(dict(member=info.filename,sha256=sha256(raw).hexdigest(),
                                      publisher_label=label,text=text,kind="synthetic_script",language="ar-MSA"))
    rows=[]
    used=[]
    for group in groups.values():
        group.sort(key=lambda x:sha256(("sada-call-v1/"+x["member"]).encode()).digest())
        count=0
        for row in group:
            sig=signature(row["text"])
            if not sig or any(len(sig & other)>=.70*len(sig | other) for other in used):
                continue
            rows.append(row)
            used.append(sig)
            count+=1
            if count==per_label:
                break
        if count!=per_label:
            raise ValueError("Insufficient nonduplicate coverage")
    return rows,dict(annotation_sha256=sha256(annotations).hexdigest(),
                     license_sha256=sha256(license_text).hexdigest(),annotations=len(data),
                     arabic_matched=len(seen),language_exclusions=excluded,eligible_per_label={k:len(g) for k,g in groups.items()},
                     unique_raw_texts=len({x["text"] for group in groups.values() for x in group}))


def acquire():
    import httpx
    if TARGET.exists():
        raise ValueError("Retain the existing private sample. No overwrite.")
    with httpx.Client(verify=ssl.create_default_context(),timeout=25,follow_redirects=False) as client:
        # Verify the immutable record metadata separately from the ranged ZIP.
        record=client.get(RECORD).raise_for_status().json()
        file,=[f for f in record["files"] if f["key"]==NAME]
        license_id=record["metadata"]["license"]["id"]
        if (file["size"]!=SIZE or file["checksum"]!="md5:"+MD5 or
                license_id.lower() not in ("cc-by-4.0","cc-by-4.0-international")):
            raise ValueError("Publisher record changed")
        stream=PinnedArchive(client,TARGET.parent/"cache-v3")
        rows,audit=sample(stream)
        print(audit)
        report=dict(doi="10.5281/zenodo.20429763",license=license_id,creators=record["metadata"]["creators"],
                    archive_md5_declared=MD5,whole_archive_verified=False,range_bytes=sum(b-a for a,b in BLOCKS),audit=audit,
                    use="publisher-label evaluation only",rows=rows)
        TARGET.parent.mkdir(parents=True,exist_ok=True)
        with TARGET.open("x",encoding="utf8") as f:
            json.dump(report,f,ensure_ascii=False,indent=2)
        print(Counter(r["publisher_label"] for r in rows),report["range_bytes"],"archive bytes including cache",sha256(TARGET.read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("preview","acquire"))
    parser.add_argument("--approve-vishguard",action="store_true")
    args=parser.parse_args()
    print("VISHGUARD · 12 scripts per publisher class · at most",BUDGET,"ZIP bytes · evaluation only")
    if args.stage=="acquire":
        if not args.approve_vishguard:
            parser.error("Explicit permission required.")
        acquire()
