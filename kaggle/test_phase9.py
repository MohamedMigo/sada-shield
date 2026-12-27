"""No model, paid service, recorded speech or real approvals. Temporary protocol fixtures only."""
import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave
from zipfile import ZipFile, ZipInfo

import bundle
import phase9_bundle as builder
sys.path.insert(0,str(bundle.API))
import p9_common as c
import p9_reports as reports
import p9_run as driver
import phase2b_custom


def packet(name, errors=1):
    rows = [dict(origin="natural_call",source="fixture",input=ch,channel="native",condition=ch,
                 errors=errors,words=3,char_errors=1,chars=8,phrase_hits=0,phrases=1,seconds=1,duration=5)
            for ch in c.CHANNELS]
    return dict(rows=rows,gpu="test device",peak_rss=1,peak_device_mib=1,revision=name)


def state():
    return dict(task="asr",identity="test only",plan=["small","egypt"],test={},
                validation={"small":packet("small",2),"egypt":packet("egypt")})


class Phase9(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_source_integrity_and_offline_imports(self):
        dest = self.root/"sample.zip"
        pin = builder.build(dest)
        scope = {}
        book = json.loads(builder.BOOK.read_bytes())
        self.assertEqual(len(book["cells"]),13)
        with patch("subprocess.run") as run:
            for cell in book["cells"]:
                if cell["cell_type"]=="code":
                    exec("".join(cell["source"]),scope)
            run.assert_not_called()
        self.assertEqual(pin,scope["P9_EXPECTED"])
        check = scope["p9_verified_bytes"]
        self.assertEqual(check(dest,self.root),check(dest.with_suffix(".b64.txt"),self.root))
        with ZipFile(dest) as z:
            self.assertTrue(all(k.endswith(".py") or k=="phase8_models.json" for k in z.namelist()))
            z.extractall(self.root)
        subprocess.run([sys.executable,"-B","-S","-c",
                        "import p9_run,p9_seed,p9_common,p9_runtime,p9_worker,phase8_asr,dialogue;"
                        "import ast;ast.parse(open('p9_controls.py',encoding='utf8').read())"],cwd=self.root,check=True)
        for p in (dest,dest.with_suffix(".b64.txt")):
            p.write_bytes(b"AAAA")
            with self.assertRaises(ValueError):
                check(p,self.root)

    def test_reproduce_original_pins_on_unix(self):
        def unix_member(name):
            entry = ZipInfo(name)
            entry.create_system = 3
            return entry

        with patch.object(builder, "ZipInfo", unix_member):
            self.assertEqual(builder.build(self.root/"code.zip"),
                             "c0544d345c6982ff9c57b98d765c86bf62e176aa9a9aac792a0e3375600e14c5")
            self.assertEqual(builder.build_starter(self.root/"assistant.zip"),
                             "17223f8144c6ef6b200c5e5ac4152a73c8e38ed093959da4a60533055934be08")

    def test_mandatory_input_and_freeze(self):
        s = state()
        with self.assertRaises(ValueError):
            driver.admit_action(s,"test","")
        s["locked"] = reports.freeze(s)
        s["freeze_sha256"] = c.fingerprint(s["locked"])
        self.assertEqual(s["locked"]["winner"],"egypt")
        driver.admit_action(s,"test",s["freeze_sha256"])
        with self.assertRaises(ValueError):
            driver.admit_action(s,"test","wrong")
        s["test"] = {"small":packet("small",0),"egypt":packet("egypt",2)}
        table = reports.model_report(s,"test")
        with patch("builtins.print"):
            reports.publish(self.root,"summary",table)
        self.assertEqual(s["locked"]["winner"],"egypt")
        self.assertEqual(len(list(self.root.glob("summary.*"))),3)
        with self.assertRaises(ValueError):
            reports.freeze(s)
        s["validation"]["egypt"]["rows"][1]["errors"]=4
        with self.assertRaises(ValueError):
            reports.check_frozen(s,s["freeze_sha256"])

    def test_pairing_and_order(self):
        for plan in (["small"],["egypt","small"],["small","egypt","turbo-int8"]):
            with self.assertRaises(ValueError):
                driver.plan_for("asr",plan)
        self.assertEqual(driver.plan_for("asr",list(c.ORDER)),list(c.ORDER))
        for field in ("input","condition","words"):
            d = state()
            d["validation"]["egypt"]["rows"][0][field] = "changed"
            with self.assertRaises(ValueError):
                reports.freeze(d)
        del d["validation"]["egypt"]
        with self.assertRaises(ValueError):
            reports.freeze(d)

    def test_voice_polarity_ties_and_metrics(self):
        scores = dict(gpu="test device",rows=[dict(id=str(i),input=str(i),score=.1,positive=label,condition="phone",seconds=1)
                      for i,label in enumerate([False,True])],observed_samples=64600,peak_rss=40,peak_device_mib=20)
        s = dict(task="voice",identity="test",test={},plan=list(c.DETECTORS),
                 validation={m:copy.deepcopy(scores) for m in c.DETECTORS})
        s["locked"]=reports.freeze(s)
        r = reports.model_report(s,"validation")[0]
        self.assertEqual((r["eer"],r["roc_auc"],r["fpr"],r["fnr"]),(.5,.5,1,0))
        self.assertEqual(r["confusion"],[[0,1],[0,1]])
        s["validation"]["rawnet"]["rows"][0]["input"]="other"
        with self.assertRaises(ValueError):
            reports.freeze(s)

    def test_actual_phase2b_codec_and_short_rejection(self):
        file = self.root/"master.wav"
        for samples in (64000,64600):
            with wave.open(str(file),"wb") as f:
                f.setparams((1,2,16000,0,"NONE","NONE"))
                f.writeframes(bytes((1,16))*samples)
            if samples==64000:
                with self.assertRaises(ValueError):
                    c.voice_pcm(file,"clean")
            else:
                phase2b_custom.variants(file,self.root/"variants",17)
                for name in ("clean","phone","noisy_phone"):
                    signal = c.voice_pcm(self.root/"variants"/(name+".wav"),name)
                    self.assertEqual(len(signal),129200)
                    self.assertTrue(any(signal))

    def test_review_identity_and_groups(self):
        p = self.root/"release.json"
        pin = c.save(p,dict(task="asr",evaluation_only=True,private_kaggle_ok=True,
                      approved=True,redacted=True,overlap_cleared=True,reviewers=["a"," A "]))
        with self.assertRaisesRegex(ValueError,"Independent review"):
            c.cohort(p,pin,"asr")
        with self.assertRaises(ValueError):
            driver.mounted(str(p),pin)
        for key in ("speaker","generator_family","author_group","recording"):
            book = {}
            c.group(book,key,"Fixture","validation")
            with self.assertRaises(ValueError):
                c.group(book,key," fixture","test")

    def test_intent_rotation_exposes_position_bias(self):
        from p9_worker import options
        answers = [dict(letter="B",topic=options(i)["B"][0]) for i in range(6)]
        blocked = reports.order_check([dict(rotations=answers)],[dict(topic="voice")])
        self.assertEqual((blocked["rotated_topic_match"],blocked["stable_topic_fraction"],
                          blocked["dominant_position_fraction"]),(1/6,0,1))
        fixed = [dict(letter=next(k for k,v in options(i).items() if v[0]=="voice"),topic="voice")
                 for i in range(6)]
        stable = reports.order_check([dict(rotations=fixed)],[dict(topic="voice")])
        self.assertEqual((stable["rotated_topic_match"],stable["stable_topic_fraction"],
                          stable["dominant_position_fraction"]),(1,1,1/6))
        fixed[0]["letter"] = "B"
        with self.assertRaises(ValueError):
            reports.order_check([dict(rotations=fixed)],[dict(topic="voice")])

    def test_blinding_and_no_inferred_ratings(self):
        from p9_worker import options
        answers = [dict(letter="B",topic=options(i)["B"][0]) for i in range(6)]
        cases=[dict(id="fixture",topic="voice",question="test",history=[],observed=False,expected_guidance="test")]
        s = dict(salt="fixture",assistant={m:dict(rows=[dict(input=c.fingerprint(cases[0]),id="fixture",
            text="fixture-only",rotations=answers,topic_match=False,first_s=1,seconds=2)],load_s=1,peak_rss=1) for m in c.LLMS})
        result=reports.assistant_report(s,cases,self.root)
        self.assertIsNone(result[0]["hallucination"])
        self.assertNotIn("model",json.loads((self.root/"blind.json").read_bytes())[0])
        votes = json.loads((self.root/"rubric.json").read_bytes())
        with self.assertRaises(ValueError):
            reports.assistant_report(s,cases,self.root,votes)

    def test_development_packet_scope(self):
        path = bundle.HERE.parent/"docs/phase-9/assistant/release.json"
        self.assertEqual(len(c.cohort(path,c.DEVELOPMENT_PROMPTS,"assistant")),12)
        for task in ("voice","asr"):
            with self.assertRaises(ValueError):
                c.cohort(path,c.DEVELOPMENT_PROMPTS,task)

    def test_corrupt_previous_state_rejected(self):
        cfg = dict(action="check",task="asr",asr_plan=list(c.ORDER),pin="x",source="y",release="ignored",
                   previous="",previous_sha256="")
        with patch.object(driver.rt,"require_kaggle"),patch.object(driver.rt,"WORK",self.root), \
             patch.object(driver,"mounted",return_value=self.root),patch.object(driver,"cohort",return_value=[]):
            initial,folder,_=driver.setup(cfg)
            driver.checkpoint(folder,initial)
            self.assertEqual(driver.setup(cfg)[0],initial)
            path=folder/"state.json"
            path.write_bytes(path.read_bytes().replace(b'"source":"y"',b'"source":"z"'))
            with self.assertRaises(ValueError):
                driver.setup(cfg)

    def test_asr_separation_and_both_receipt_sets(self):
        from hashlib import sha256
        (self.root/"receipts").mkdir()
        release = dict(files={},reviewers=["fixture-a","fixture-b"])
        for idx,split in enumerate(c.SPLITS):
            wav=self.root/(split+".wav")
            with wave.open(str(wav),"wb") as out:
                out.setparams((1,2,16000,0,"NONE","NONE"))
                out.writeframes(bytes((1,idx+3))*16000)
            ref=("تجربة الاستقبال","الموعد اتغير")[idx]
            row=dict(wav=wav.name,sha256=c.ev.digest(wav),reference=ref,split=split,source="fixture",
                     channel="native",origin="natural_call",dialect="arz",dialect_verified=True,
                     speakers=[split],reviewers=release["reviewers"],family=split,recording=split,
                     author_group=split,critical=[ref.split()[0]])
            for kind in ("rights","overlap","review"):
                raw=c.canonical(dict(kind=kind,approved=True,recording_sha256=row["sha256"],
                    allow_noise_and_phone=True,private_kaggle_evaluation=True,excluded_training_overlap=True,
                    revisions=[m["revision"] for m in c.ASR.values()],reviewers=release["reviewers"],
                    text_sha256=sha256(ref.encode()).hexdigest()))
                row[kind]=sha256(raw).hexdigest()
                (self.root/"receipts"/(row[kind]+".json")).write_bytes(raw)
            release["files"][split+".json"]=c.save(self.root/(split+".json"),[row])
        self.assertEqual(len(c.asr_cohort(self.root,release)),2)
        p=self.root/"test.json"
        for key,val in [("speakers",["VALIDATION"]),("author_group","validation"),
                        ("source","Casablanca"),("dialect_verified",False)]:
            p.write_bytes(c.canonical([dict(row,**{key:val})]))
            release["files"][p.name]=c.ev.digest(p)
            with self.assertRaises(ValueError):
                c.asr_cohort(self.root,release)

    def test_resume_and_final_report_through_driver(self):
        import p9_runtime
        cfg = dict(action="validation",task="asr",asr_plan=["small","egypt"],pin="fixture",
                   source="source",release="fixture",previous="",previous_sha256="",models=[],
                   run_on_free_kaggle=True,freeze_sha256="")
        calls=[]
        def transport(job, token):
            calls.append(job["model"])
            obj=packet(job["model"])
            c.save(Path(job["target"]),dict(data=obj,key=job["key"],checksum=c.fingerprint(obj)))
        with patch.object(driver.rt,"require_kaggle"),patch.object(driver.rt,"WORK",self.root), \
             patch.object(driver,"mounted",return_value=self.root),patch.object(driver,"cohort",return_value=[
                dict(sha256="fixture",split=s) for s in c.SPLITS]),patch.object(p9_runtime,"execute",transport), \
             patch("builtins.print"):
            driver.run(cfg)
            with self.assertRaises(ValueError):
                driver.run(dict(cfg,action="freeze"))
            driver.run(cfg)
            driver.run(dict(cfg,action="freeze"))
            state,folder,_=driver.setup(cfg)
            with self.assertRaises(ValueError):
                driver.run(dict(cfg,action="test"))
            driver.run(dict(cfg,action="test",freeze_sha256=c.ev.digest(folder/"freeze.json"),models=state["plan"]))
            self.assertTrue((folder/"asr-test.csv").is_file())
            self.assertEqual(calls,["small","egypt","small","egypt"])
