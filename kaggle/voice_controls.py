"""Small research controls. Only public prompts and two stock, non-neural engines."""
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import wave

AR1 = "fe05a0ccef6a941207fd6aaad0b31294a1f93a51"
MBROLA = "274dead162f2826dc38c208fba92efeddb724c33"
WHEEL = "41f1e08ac9deda2efd1ea9de0b81dab9f5ae3c4b24284f76533d0a7b1dd7abd7"
DATABASE = "4bf5dc3769c1e9431e80dd59e5014dc524c34db0797769062e379fbc4faac4b1"
# Research-only broad pronunciations for public prompts, keyed by Commons page ID.
# AR1 symbols follow the voice database documentation. Review before evaluation.
PHONES = {
    171984331: "a b uu _ d aa w uu d", 171985663: "S u w a j j a",
    171984343: "k a l aa w i", 172390690: "i X n a",
    172390930: "m u m k i n", 172390777: "t aa n i",
    171984317: "Z a z z aa r", 172390786: "x a l aa s.",
    179706179: "i s m a H n ii", 179711915: "a l _ u x d uu d",
    179712004: "a l _ u r d u n", 179712074: "a l _ i x w aa n",
    179351059: "a l X i Z aa z", 179706254: "a l x a j m a",
    179351050: "a l b a r a k a", 179712013: "u m m _ S a r ii k",
}


def mbrola(tools, page, destination):
    phones = PHONES[page].split()
    instructions = ["_ 70 0 125"]
    for i, phone in enumerate(phones):
        length = 195 if phone in ("aa", "ii", "uu") else 96
        pitch = 128 - round(22 * i / len(phones))
        instructions.append(f"{phone} {length} 50 {pitch}")
    instructions.append("_ 100")
    path = destination.with_suffix(".pho")
    path.write_bytes(("\n".join(instructions)+"\n").encode("ascii"))
    run = subprocess.run([str(tools/"mbrola.exe"), str(tools/"ar1"), str(path), str(destination)],
                         check=True, capture_output=True, timeout=15)
    if run.stderr:
        raise ValueError(run.stderr.decode(errors="replace")[:200])


def espeak_engine(tools):
    base = tools/"espeakng_loader"
    dll = ctypes.CDLL(str(base/"espeak-ng.dll"))
    dll.espeak_Info.restype = ctypes.c_char_p
    rate = dll.espeak_Initialize(2, 0, str(base).encode(), 0x8000)
    if rate != 22050 or dll.espeak_Info(None) != b"1.52.0" or dll.espeak_SetVoiceByName(b"ar"):
        raise ValueError("Unexpected eSpeak NG runtime or no Arabic voice.")
    dll.espeak_Synth.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint, ctypes.c_int,
                                 ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]

    def render(text, destination):
        blocks = []

        @ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p)
        def collect(samples, count, events):
            if samples and count:
                blocks.append(ctypes.string_at(samples, count*2))
            return 0

        dll.espeak_SetSynthCallback(collect)
        raw = text.encode("utf8")
        if dll.espeak_Synth(raw, len(raw)+1, 0, 1, 0, 1, None, None) or not blocks:
            raise ValueError("eSpeak synthesis failed.")
        with wave.open(str(destination), "wb") as stream:
            stream.setparams((1, 2, rate, 0, "NONE", ""))
            stream.writeframes(b"".join(blocks))

    return render


def generate(root):
    """Use the frozen, locally audited Commons plan and hash-checked research tools."""
    import zipfile
    import numpy as np
    from math import gcd
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    import training_bundle
    from training.data import digest, dump, write_lines
    from training.stages import fingerprint
    from training.voice_qc import measure, triage
    from sada.modules.fraud_nlp.preprocessing import normalize_arabic

    tools = root/"tools"
    wheel = next(tools.glob("espeakng_loader-0.2.4-*-win_amd64.whl"))
    if (digest(wheel) != WHEEL or digest(tools/"ar1") != DATABASE
            or digest(tools/"mbrola.exe") != "05ff24e58ba2ded9e44c2e0db86bf0c2dbba0f162d5fde7e9319041a5708b795"):
        raise ValueError("Unexpected local control engine.")
    with zipfile.ZipFile(wheel) as z:
        for name in z.namelist():
            if name.startswith("espeakng_loader/") and not name.endswith("/") and (tools/name).read_bytes()!=z.read(name):
                raise ValueError("Changed eSpeak NG runtime.")
    render = espeak_engine(tools)
    plan = json.loads((root/"sources/commons-plan.json").read_bytes())
    if fingerprint(plan) != "159656aa86b8c641bab269528aa28d17c1525e6a96116069481d6e401eae38d6":
        raise ValueError("Unexpected Commons provenance.")
    target = root/"controls-packet"
    (target/"controls").mkdir(exist_ok=True,parents=True)
    originals = root/"stock-outputs"
    originals.mkdir(exist_ok=True)
    rows, credits, stats = [], {}, []
    for entry in plan:
        page = entry["page"]
        revision = entry["revision"]
        link = f"https://commons.wikimedia.org/w/index.php?oldid={revision}"
        source = root/f"sources/{page}.wav"
        from hashlib import sha1
        if (source.stat().st_size != entry["size"] or sha1(source.read_bytes()).hexdigest() != entry["sha1"]
                or digest(source) != entry["sha256"] or entry["license"] not in ("CC BY 4.0","CC0")):
            raise ValueError("Unverified input recording.")
        stock = originals/f"{page}.wav"
        if page in PHONES:
            mbrola(tools,page,stock)
            engine, version, voice, split = "mbrola", MBROLA, "ar1", "test"
            rights = f"https://github.com/numediart/MBROLA-voices/blob/{AR1}/data/ar1/license.txt"
            engine_credit = "MBROLA, AR1 by Nawfal Tounsi, Faculte Polytechnique de Mons. Stock diphones."
            terms = "AR1 voice-specific synthesis terms. Further reuse needs review."
        else:
            render(entry["text"],stock)
            engine, version, voice, split = "espeak-ng","1.52.0", "ar", "validation"
            rights = "https://github.com/espeak-ng/espeak-ng"
            engine_credit = "eSpeak NG 1.52.0 generic Arabic formant voice. Loader 0.2.4."
            terms = "GPL-3.0-or-later engine. Output rights require separate review."
        script = "ll:"+sha256(normalize_arabic(entry["text"]).encode()).hexdigest()
        for kind, path in (("recorded",source),("synthetic",stock)):
            synthetic = kind=="synthetic"
            label = "spoof" if synthetic else "bonafide"
            identifier = f"ll-{page}-{kind}"
            media = target/"controls"/(identifier+".wav")
            original_hash = digest(path)
            stats.append(dict(id=identifier,**measure(path,original_hash)))
            rate, pcm = wavfile.read(path)
            if pcm.dtype!=np.int16 or pcm.ndim!=1:
                raise ValueError("Expected verified mono PCM16.")
            d = gcd(rate,16000)
            signal = resample_poly(pcm.astype("float32"),16000//d,rate//d)
            wavfile.write(media,16000,np.rint(np.clip(signal,-32768,32767)).astype("<i2"))
            key = f"ll-{page}" if not synthetic else "stock-"+engine
            credits[key] = dict(training_ok=False,evaluation_ok=False,kaggle_ok=False,
                license=terms if synthetic else entry["license"],
                attribution=engine_credit if synthetic else entry["author"]+" / speaker "+entry["speaker"],
                rights_ref=rights if synthetic else link, revision=version if synthetic else str(revision),
                provenance="Text-only stock synthesis, no speaker audio supplied." if synthetic else
                           "Lingua Libre original recording. Converted to 16 kHz mono PCM16.")
            rows.append(dict(id=identifier,source=key,split=split,label=label,
                label_basis="Executed stock engine on the written prompt" if synthetic else "Lingua Libre speaker recording metadata",
                family=script,semantic_group=script,parent_id=f"ll-prompt-{page}",text=entry["text"],
                dialect="ar-stock" if synthetic else ("arz" if entry["lang"]=="Q29919" else "ara"),
                speaker=engine+":"+voice if synthetic else "ll:"+entry["speaker"].strip().casefold(),
                generator=engine if synthetic else None, generator_revision=version if synthetic else "",
                voice_basis="licensed_stock_voice" if synthetic else None,
                voice_revision=(AR1 if engine=="mbrola" else WHEEL) if synthetic else None,
                phonemes=PHONES.get(page) if synthetic else None,
                path=media.relative_to(target).as_posix(),sha256=digest(media),original_sha256=original_hash,
                origin_ref=(link+"#"+engine if synthetic else link),prompt_source=link,
                attribution=entry["author"],prompt_license=entry["license"],decision="",annotator="",qa_reviewer=""))
    write_lines(root/"controls-original-quality.jsonl",stats)
    write_lines(target/"review.jsonl",rows)
    dump(target/"grants.template.json",credits)
    print(triage(target, rows))


if __name__ == "__main__":
    generate(Path(__file__).resolve().parent/"dist/voice-v2")
