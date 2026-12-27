"""Offline acquisition checks. Audio and affirmative ledger entries here are unit fixtures only."""

import base64
import csv
import io
import json
import random
import shutil
import struct
import sys
import tarfile
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave

import bundle
sys.path.insert(0, str(bundle.API))
import phase2b as ev
import phase2b_custom as custom
import phase2b_kit as kit
import phase2b_public as public
import phase2b_run as runner
import phase2b_tts as tts

SCRIPTS = bundle.HERE.parent/"docs/phase-2b-kit/scenarios.tsv"


def wav(seed):
    out = io.BytesIO()
    rng = random.Random(seed)
    with wave.open(out, "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", ""))
        stream.writeframes(struct.pack("<256h", *(rng.randrange(-20000, 20000) for _ in range(256))))
    return out.getvalue()


def fill_fixture(root):
    kit.packet(SCRIPTS, root)
    shutil.copyfile(SCRIPTS, root/"scenarios.tsv")
    (root/"clean").mkdir()
    for name, field in [("annotations.csv", "id"), ("rights.csv", "slot")]:
        rows = custom.csv_index(root/name, field)
        for key, row in rows.items():
            if field == "id":
                (root/"clean"/(key+".wav")).write_bytes(wav(key))
                row.update(reference=row["prompt"], keywords=json.dumps([ev.words(row["prompt"])[0]]),
                           reviewer="test-fixture", accepted="yes")
            else:
                row.update(speaker=key, generator=key[-1] if "-engine-" in key else "",
                           source="fixture", license="fixture", rights_ref="fixture", attribution="fixture",
                           public_cloud_ok="yes", derivatives_ok="yes", release_ok="yes")
        with (root/name).open("w", encoding="utf8", newline="") as out:
            w = csv.DictWriter(out, fieldnames=list(next(iter(rows.values()))))
            w.writeheader()
            w.writerows(rows.values())


class AcquisitionTests(unittest.TestCase):
    def test_unsigned_kit_and_frozen_split(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)
            kit.packet(SCRIPTS, dest)
            records = custom.csv_index(dest/"annotations.csv", "id")
            rights = custom.csv_index(dest/"rights.csv", "slot")
            self.assertEqual((len(records), len(rights)), (200, 8))
            self.assertTrue(all(not r["accepted"] and not r["reference"] for r in records.values()))
            self.assertTrue(all(not r["public_cloud_ok"] for r in rights.values()))
            self.assertEqual(sum(r["split"]=="validation" for r in records.values()),80)
            shutil.copyfile(SCRIPTS, dest/"scenarios.tsv")
            with self.assertRaisesRegex(ValueError,"Unreviewed"):
                custom.verified_masters(dest)

    def test_codec_reference_and_incomplete_workbook(self):
        samples = [-32768,-8192,-1024,-1,0,1,1024,8192,32767]
        self.assertEqual(bytes(map(custom.mulaw, samples)).hex(), "001f4d7effffcd9f80")
        with self.assertRaisesRegex(ValueError,"hash mismatch"):
            custom.overlap_audit([], b"wrong workbook")

    def test_complete_acquisition_resumes_and_rejects_corruption(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            inp, work = root/"input", root/"working"
            packet = inp/"packet"
            fill_fixture(packet)
            with patch.object(custom.rt, "INPUT", inp), patch.object(custom.rt, "WORK", work), \
                    patch.object(custom.rt, "require_kaggle"), patch.object(custom, "bounded"), \
                    patch.object(custom, "overlap_audit", return_value={"aslc_v5_sha256":custom.WORKBOOK}):
                path = custom.assemble(packet, "fixture")
                self.assertEqual(runner.matched_manifest(path), path)
                self.assertEqual(len(ev.manifest(path)), 600)
                old = inp/path.parent.name
                shutil.copytree(path.parent, old)
                with patch.object(custom.rt, "WORK", root/"new-working"), patch.object(custom, "variants") as encode:
                    restored = custom.assemble(packet, "fixture", old)
                    self.assertEqual(path.read_bytes(), restored.read_bytes())
                    encode.assert_not_called()
                (path.parent/"audio/D01-human-1/phone.wav").write_bytes(b"damaged")
                with self.assertRaisesRegex(ValueError, "Corrupt cached"):
                    custom.assemble(packet, "fixture")

    def test_public_limits_and_resumable_diagnostics(self):
        response = io.BytesIO(b"abcd")
        response.status, response.headers = 200, {}
        with patch.object(public.rt, "require_kaggle"), patch.object(public, "urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError,"range"):
                public.bounded("https://example.invalid",4,offset=2)
            with self.assertRaisesRegex(ValueError,"budget"):
                public.bounded("https://example.invalid", public.PREFIX+1)
            with self.assertRaisesRegex(ValueError,"rights-cleared"):
                public.acquire("aradf","fake")
        with TemporaryDirectory() as tmp, patch.object(public.rt,"require_kaggle"), patch.object(public.rt,"WORK",Path(tmp)):
            def control(folder):
                clip = folder/"control.wav"
                ev.atomic_write(clip,wav("fixture"))
                return dict(rows=[dict(path=clip.name,sha256=ev.digest(clip))])
            with patch.object(public,"fleurs",side_effect=control) as fetch:
                folder = public.acquire("fleurs","fixture")
                public.acquire("fleurs","fixture")
                fetch.assert_called_once()
                self.assertTrue((folder/"SHA256SUMS").is_file())
                (folder/"control.wav").write_bytes(b"other")
                with self.assertRaisesRegex(ValueError,"Corrupt"):
                    public.acquire("fleurs","fixture")

    def test_renderer_uses_disjoint_stock_voices_and_requires_valid_wav(self):
        self.assertEqual(len({v for _,v in tts.VOICES.values()}),4)
        for engine, voice in tts.VOICES.values():
            audio = wav(voice)
            reply = audio if engine.startswith("Azure") else json.dumps({"audioContent":base64.b64encode(audio).decode()}).encode()
            with patch.object(tts,"urlopen",return_value=io.BytesIO(reply)) as fetch:
                self.assertEqual(tts.synthesize(engine,voice,"fixture",lambda k:"test"),audio)
                request = fetch.call_args.args[0]
                self.assertIn(voice,request.data.decode())
                self.assertNotIn("?", request.full_url)

    def test_pinned_public_selectors_join_references_and_require_member_hashes(self):
        import zlib
        from hashlib import sha256
        names = [next(iter(public.prepare.HUMAN)), *(f"{i}.wav" for i in range(8))]
        tsv = "".join(f"i\t{n}\traw\tref{i}\n" for i,n in enumerate(names)).encode()
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode="w:gz") as tar:
            for n in names:
                data = wav(n)
                entry = tarfile.TarInfo("test/"+n)
                entry.size = len(data)
                tar.addfile(entry, io.BytesIO(data))
        with TemporaryDirectory() as tmp, patch.object(public,"bounded",side_effect=[tsv,out.getvalue()]), \
                patch.object(public,"sha1") as git_blob:
            git_blob.return_value.hexdigest.return_value = "2ba16a9f43f6fee262819f2bee5fd6662a748d98"
            rows = public.fleurs(Path(tmp))["rows"]
            self.assertEqual([r["id"] for r in rows], names[1:])
            self.assertEqual(rows[-1]["reference"], "ref8")
        data = wav("synthetic")
        compressor = zlib.compressobj(wbits=-15)
        raw = compressor.compress(data) + compressor.flush()
        with TemporaryDirectory() as tmp, patch.object(public,"bounded",return_value=raw), \
                patch.dict(public.prepare.SYNTH, {"CONV_fixture":(0,len(raw),sha256(data).hexdigest())},clear=True):
            self.assertEqual(public.aslc(Path(tmp))["rows"][0]["authenticity"], "spoof")
            public.prepare.SYNTH["CONV_fixture"] = (0,len(raw),"wrong")
            with self.assertRaisesRegex(ValueError, "Changed"):
                public.aslc(Path(tmp))

    def test_tts_stage_resumes_without_provider_calls_and_rejects_missing_grant(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            inp = root/"input"
            inp.mkdir()
            shutil.copyfile(SCRIPTS, inp/"scenarios.tsv")
            ledger = {slot:dict(speaker=v,generator=e,rights_ref="fixture",source="unit",license="unit",
                                attribution="unit",release_ok="yes",derivatives_ok="yes",public_cloud_ok="yes")
                      for slot,(e,v) in tts.VOICES.items()}
            with patch.object(tts.rt,"require_kaggle"), patch.object(tts.rt,"INPUT",inp), \
                    patch.object(tts.rt,"WORK",root/"work"), patch.object(tts,"csv_index",return_value=ledger), \
                    patch.dict(sys.modules,{"kaggle_secrets":SimpleNamespace(UserSecretsClient=lambda:SimpleNamespace(get_secret=None))}), \
                    patch.object(tts,"synthesize",return_value=wav("fixture")) as synth:
                tts.render(inp, "fixture")
                tts.render(inp, "fixture")
                self.assertEqual(synth.call_count,100)
                ledger["test-engine-A"]["release_ok"] = ""
                with self.assertRaisesRegex(ValueError,"grant"):
                    tts.render(inp, "fixture")
