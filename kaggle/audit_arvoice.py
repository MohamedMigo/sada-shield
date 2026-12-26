"""Read only projected ArVoice metadata via hard-bounded HTTP ranges. No audio decoding."""
import io
from pathlib import Path
from urllib.request import Request, urlopen

import training_bundle
from training import arvoice
from training.data import dump, write_lines


class MetadataRanges(io.RawIOBase):
    def __init__(self, name):
        self.url = arvoice.URL + name
        self.size = arvoice.SHARDS[name][1]
        self.pos = self.total = 0

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def read(self, size=-1):
        if not size:
            return b""
        if not (0 < size <= 500_000 and self.total + size <= 1_000_000 and 0 <= self.pos <= self.size - size):
            raise ValueError("Refusing an unbounded metadata read.")
        span = f"{self.pos}-{self.pos + size - 1}"
        request = Request(self.url, headers={"Range": "bytes=" + span, "Accept-Encoding": "identity"})
        with urlopen(request, timeout=45) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {span}/{self.size}":
                raise ValueError("Server ignored the bounded metadata range.")
            data = response.read(size + 1)
        if len(data) != size:
            raise ValueError("Invalid metadata range length.")
        self.pos += size
        self.total += size
        return data


if __name__ == "__main__":
    import pyarrow.parquet as pq
    from concurrent.futures import ThreadPoolExecutor

    readers = {name: MetadataRanges(name) for name in arvoice.SHARDS}
    with ThreadPoolExecutor(max_workers=3) as pool:
        tables = dict(zip(readers, pool.map(lambda f: arvoice.metadata(pq.ParquetFile(f)), readers.values())))
    rows, summary = arvoice.select(tables)
    dest = training_bundle.HERE / "dist/voice-v2" / summary["selection_sha256"]
    dest.mkdir(parents=True, exist_ok=True)
    write_lines(dest / "metadata-only.jsonl", rows)
    dump(dest / "audit.json", dict(summary, ranges_bytes=sum(f.total for f in readers.values()), source=arvoice.CREDIT))
    print((dest / "audit.json").read_text(encoding="utf8"))
