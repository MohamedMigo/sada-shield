"""The product batch adapter is opt-in and bound to the verified hosted sources."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import product_batch as batch
import training_bundle
from training import screening, stages
from sada import batch as adapter


class ProductBatchTests(unittest.TestCase):
    def test_hosted_evidence_chain_and_model_script(self):
        root = training_bundle.HERE.parent
        evidence = json.loads((root/"docs/evidence/voice-final-audit.json").read_bytes())
        audit, receipt = evidence["audit"], evidence["receipt"]
        self.assertEqual(batch.SOURCE,adapter.SOURCE)
        self.assertEqual(audit["audit_source"],batch.SOURCE)
        self.assertEqual(receipt["key"],stages.fingerprint([batch.SOURCE,screening.RECEIPT]))
        self.assertEqual(stages.fingerprint([receipt["key"],receipt["files"]]),receipt["sha256"])
        self.assertEqual(receipt["sha256"],"759714cda33e2d337a93c3b32a1df28d65fa062dc8c6b3e08979c86f9c4e36d5")
        self.assertEqual(receipt["files"]["screen-audit.json"],
                         sha256((json.dumps(audit,indent=2)+"\n").encode()).hexdigest())
        self.assertEqual(audit["admitted"],0)
        code = (root/"apps/api/sada/modules/fraud_nlp/camel_infer.py").read_bytes().replace(b"\r\n",b"\n")
        self.assertEqual(sha256(code).hexdigest(),batch.CAMEL_CODE)

    def test_never_provisions_by_default(self):
        with patch("sada_runtime.require_kaggle"), patch("sada_runtime.install") as install:
            with self.assertRaisesRegex(ValueError,"rights"):
                batch.run(None,"aradf","no-file")
            install.assert_not_called()

    def test_exact_text_and_audio_input_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = Path(tmp)/"sample.txt"
            text.write_bytes("موعد".encode())
            self.assertEqual(batch.checked_input(text,"camel"),sha256(text.read_bytes()).hexdigest())
            for name in ("aradf","small","other"):
                with self.assertRaises(ValueError):
                    batch.checked_input(text,name)
            text.write_bytes(b"x"*8001)
            with self.assertRaises(ValueError):
                batch.checked_input(text,"camel")
