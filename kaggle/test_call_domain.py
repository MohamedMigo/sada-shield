import io
import json
import unittest
from unittest.mock import Mock
from contextlib import nullcontext
from zipfile import ZipFile, ZIP_DEFLATED

import call_domain as calls


class Client:
    def __init__(self,data,code=206):
        self.data,self.code=data,code

    def stream(self,method,url,headers):
        start,end=map(int,headers["Range"].split("=")[1].split("-"))
        reply=Mock(status_code=self.code,headers={"Content-Range":f"bytes {start}-{end}/{len(self.data)}"})
        reply.iter_raw.return_value=[self.data[start:end+1]]
        return nullcontext(reply)


class AcquisitionTest(unittest.TestCase):
    def fixture(self, *, mismatch=False, no_ar=False):
        buf=io.BytesIO()
        with ZipFile(buf,"w") as z:
            folder="vishguard_dataset/"
            z.writestr(folder+"audio/lot1_ar_fraud_001.wav",b"x"*100000)
            z.writestr(folder+"documentation/LICENSE","Creative Commons Attribution 4.0 International License")
            rows=[dict(id="lot7_ar_fraud_001b",language="ar",type="fraudulent",script="نص تجريبي"),
                  dict(id="lot8_ar_legit_002",language="ar",type="legitimate",script="نص مختلف"),
                  dict(id="lot2_ar_fraud_195b",language="ar",type="fraudulent",script="English only")]
            for row in rows:
                z.writestr(folder+"transcripts/"+row["id"]+".txt",row["script"],compress_type=ZIP_DEFLATED)
            if mismatch:
                rows[0]["type"]="legitimate"
            if no_ar:
                rows=rows[-1:]
            z.writestr(folder+"annotations_with_audio.json",json.dumps(rows))
        return buf.getvalue()

    def test_bounded_text_only(self):
        data=self.fixture()
        stream=calls.Ranges(Client(data),len(data),3000)
        rows,audit=calls.sample(stream,1)
        self.assertEqual([i["publisher_label"] for i in rows],["fraud","legit"])
        self.assertLess(stream.used,3000)
        self.assertEqual(audit["language_exclusions"],["lot2_ar_fraud_195b"])
        self.assertLess(sum(b-a for a,b in calls.BLOCKS),calls.BUDGET)

    def test_conflicting_labels_stop_acquisition(self):
        with self.assertRaises(ValueError):
            calls.sample(io.BytesIO(self.fixture(mismatch=True)),1)

    def test_refuses_full_and_over_budget(self):
        with self.assertRaises(ValueError):
            calls.Ranges(Client(b"abcd",200),4,4).read(2)
        with self.assertRaises(ValueError):
            calls.Ranges(Client(b"abcd"),4,2).read()

    def test_no_label_guess(self):
        with self.assertRaises(ValueError):
            calls.sample(io.BytesIO(self.fixture(no_ar=True)),1)
