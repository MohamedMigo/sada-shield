"""Opt-in Windows artifacts, pinned publisher digests, private install only."""
import argparse
from hashlib import file_digest
import os
from pathlib import Path
import ssl
import subprocess
from zipfile import ZipFile
import httpx

ROOT=Path(__file__).resolve().parents[1]/"data/live"
MODEL={
    "rawnet":("SpeechAntiSpoofingBenchmarks/RawNetLite","f37dee3dabef8af2be3e9731d5b6c95d7d486dfc",
              "triple_cross_domain_focal_rawnet_lite.pt",986880,"6154d91f34f0a49d58e30bac602915f6b6853419419804be63b5274603891a9b"),
    "qwen":("Qwen/Qwen2.5-0.5B-Instruct-GGUF","9217f5db79a29953eb74d5343926648285ec7e67",
            "qwen2.5-0.5b-instruct-q4_k_m.gguf",491400032,"74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"),
}
CUDA=[
    ("nvidia-cuda-runtime-cu12","12.6.77",891773,"86c58044c824bf3c173c49a2dbc7a6c8b53cb4e4dca50068be0bf64e9dab3f7f"),
    ("nvidia-cublas-cu12","12.6.4.1",434535301,"9e4fa264f4d8a4eb0cdbd34beadc029f453b3bafae02401e999cf3d5a5af75f8"),
    ("nvidia-cudnn-cu12","9.6.0.74",502799547,"6a6466301b5ab1f0d8e62b14cdd02a714158f32f70ee99892218bec661e76595"),
    ("nvidia-cuda-nvrtc-cu12","12.6.85",39026436,"a419e2c95e75b88b602f8bb66f82a6c5651e8475a509841c958486b1b71510bf"),
]


def verify(p,size,pin):
    if not p.is_file() or p.is_symlink() or p.stat().st_size!=size:
        raise ValueError("Missing or incorrect size: "+p.name)
    with p.open("rb") as f:
        if file_digest(f,"sha256").hexdigest()!=pin:
            raise ValueError("SHA-256 mismatch: "+p.name)


def fetch(client,url,p,size,pin):
    p.parent.mkdir(exist_ok=True,parents=True)
    if not p.exists():
        part=p.with_suffix(p.suffix+".part")
        offset=part.stat().st_size if part.exists() else 0
        if offset<size:
            headers={"Accept-Encoding":"identity"}
            if offset:
                headers["Range"]=f"bytes={offset}-"
            with client.stream("GET",url,headers=headers) as r:
                if r.url.scheme!="https" or r.status_code!=(206 if offset else 200):
                    raise ValueError(f"Download refused for {p.name}, HTTP {r.status_code}")
                if offset and r.headers.get("content-range")!=f"bytes {offset}-{size-1}/{size}":
                    raise ValueError("Range mismatch")
                with part.open("ab" if offset else "xb") as target:
                    for block in r.iter_raw(512*1024):
                        if target.tell()+len(block)>size:
                            raise ValueError("Size exceeds approval")
                        target.write(block)
        verify(part,size,pin)
        part.rename(p)
    verify(p,size,pin)
    print("Verified",p.name,size,flush=True)


RUNTIME = (
    ("llama_cpp_python-0.3.2-cp311-cp311-win_amd64.whl", 3182367,
     "d6401ac01f53467255e1f62fe02ab757ba925b66097ac1cfb113498c4547df07"),
    ("diskcache-5.6.3-py3-none-any.whl", 45550,
     "5e31b2d5fbad117cc363ebaf6b689474db18a1f6438bc82358b024abd4c2ca19"),
)


def install_runtime(client):
    py = ROOT.parent/"phase-2a/venv/Scripts/python.exe"
    if os.name != "nt" or subprocess.check_output(
            [str(py), "-c", "import sys; print(sys.version_info[:2])"], text=True).strip() != "(3, 11)":
        raise ValueError("Use the isolated Phase 2A Windows Python 3.11 environment")
    folder = ROOT / "qwen-runtime"
    wheels = []
    for name, size, pin in RUNTIME:
        path = ROOT / "wheels" / name
        url = "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.2/" + name
        if name.startswith("diskcache") and not path.exists():
            data = client.get("https://pypi.org/pypi/diskcache/5.6.3/json").raise_for_status().json()
            url, = [x["url"] for x in data["urls"] if x["filename"] == name and x["digests"]["sha256"] == pin]
        fetch(client, url, path, size, pin)
        wheels.append(str(path))
    if not folder.exists():
        subprocess.run([str(py), "-m", "pip", "install", "--disable-pip-version-check", "--no-index",
                        "--no-deps", "--no-cache-dir", "--target", str(folder), *wheels], check=True)
    for file in wheels:
        with ZipFile(file) as wheel:
            for member in wheel.namelist():
                if member.lower().endswith((".py", ".dll", ".pyd")):
                    if (folder / member).read_bytes() != wheel.read(member):
                        raise ValueError("Local runtime differs from pinned wheel")


def provision(key):
    with httpx.Client(verify=ssl.create_default_context(),follow_redirects=True,timeout=240) as client:
        if key == "runtime":
            return install_runtime(client)
        if key in MODEL:
            repo,rev,name,size,pin=MODEL[key]
            if size > {"qwen":550000000,"rawnet":5000000}[key]:
                raise ValueError("Over budget")
            fetch(client,f"https://huggingface.co/{repo}/resolve/{rev}/{name}",ROOT/key/name,size,pin)
            return
        if key!="cuda" or os.name!="nt" or sum(x[2] for x in CUDA)>1000000000:
            raise ValueError("Unsupported setup")
        folder=ROOT/"cuda12"
        for package,version,size,pin in CUDA:
            d=client.get(f"https://pypi.org/pypi/{package}/{version}/json").raise_for_status().json()
            entry,=[f for f in d["urls"] if f["filename"].endswith("win_amd64.whl") and f["digests"]["sha256"]==pin]
            wheel=folder/"wheels"/Path(entry["filename"]).name
            fetch(client,entry["url"],wheel,size,pin)
            with ZipFile(wheel) as z:
                for f in z.infolist():
                    if f.filename.lower().endswith(".dll") or "license" in f.filename.lower():
                        if not (folder/f.filename).resolve().is_relative_to(folder.resolve()):
                            raise ValueError("Unexpected wheel member")
                        z.extract(f,folder)
        (folder/"verified.txt").write_text("\n".join(x[3] for x in CUDA),encoding="ascii")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("asset",choices=("qwen","rawnet","cuda","runtime"))
    ap.add_argument("--approved",action="store_true",required=True)
    try:
        provision(ap.parse_args().asset)
    except httpx.HTTPError as error:
        raise SystemExit("Download interrupted: "+type(error).__name__) from None
