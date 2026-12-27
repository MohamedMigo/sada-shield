"""Offline checks for the training notebook's code transport and data boundaries."""
import base64
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import training_bundle
from training import ai_jobs, legacy, runtime, source_bundle as source

NOTEBOOK = training_bundle.HERE / "SADA_Shield_Model_Training.ipynb"


class TrainingSourceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.inputs, self.work = self.root / "input", self.root / "working"
        self.upload = self.inputs / "private" / "version"
        self.upload.mkdir(parents=True)
        self.work.mkdir()
        self.text = self.upload / source.SOURCE_TEXT
        self.archive = self.upload / source.SOURCE_NAME
        self.restored = self.work / source.SOURCE_NAME
        self.expected = training_bundle.build(self.archive)
        self.raw = self.archive.read_bytes()
        for module, name, value in ((source, "SOURCE_INPUT", self.inputs), (source, "SOURCE_WORK", self.work),
                                    (runtime, "INPUT", self.inputs), (legacy, "INPUT", self.inputs)):
            context = patch.object(module, name, value)
            context.start()
            self.addCleanup(context.stop)

    def encode(self):
        self.archive.unlink()
        self.text.write_bytes(base64.b64encode(self.raw) + b"\n")

    def test_reproducible_notebook_and_upload(self):
        target = self.root / NOTEBOOK.name
        shutil.copyfile(NOTEBOOK, target)
        self.assertEqual(training_bundle.package(self.upload, target), self.expected)
        self.assertEqual(target.read_text(encoding="utf8"), NOTEBOOK.read_text(encoding="utf8"))
        self.assertEqual(base64.b64decode(self.text.read_bytes().strip(), validate=True), self.raw)
        self.assertEqual(source.load_source(self.expected), self.restored)
        self.assertEqual(source.validate_source(self.restored, self.expected), self.restored)
        self.assertEqual(self.restored.read_bytes(), self.raw)

    def test_intact_zip_alone_and_conflicting_previous_output(self):
        self.assertEqual(source.load_source(self.expected), self.archive)
        self.assertFalse(self.restored.exists())
        self.text.write_bytes(base64.b64encode(self.raw))
        self.archive.write_bytes(self.raw + b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            source.load_source(self.expected)
        self.assertFalse(self.restored.exists())

    def test_explicit_input_ignores_old_archives_but_never_falls_back(self):
        stale = self.inputs / "previous-notebook"
        stale.mkdir()
        (stale / source.SOURCE_NAME).write_bytes(b"older version")
        (stale / source.SOURCE_TEXT).write_bytes(b"unrelated")
        self.assertEqual(source.load_source(self.expected, self.archive), self.archive)
        self.assertEqual(source.load_source(self.expected, self.upload), self.archive)
        for bad in (stale, stale / source.SOURCE_NAME, self.root, self.restored, self.inputs,
                    self.upload / "never-existed", self.upload / ".." / "version" / self.archive.name):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                source.load_source(self.expected, bad)
        self.encode()
        with patch.object(source, "_source_input", wraps=source._source_input) as trusted:
            self.assertEqual(source.load_source(self.expected, self.text), self.restored)
            self.assertTrue(all(call.args[0] == self.text for call in trusted.call_args_list))
        identity = (str(self.restored), self.expected, str(self.text))
        with patch.object(sys, "_sada_training_source", identity, create=True):
            self.assertEqual(source.validate_source(self.restored, self.expected), self.restored)
            self.text.write_bytes(base64.b64encode(b"changed"))
            with patch.object(runtime.subprocess, "run") as run, self.assertRaisesRegex(ValueError, "SHA-256"):
                runtime.run_worker(sys.executable, {}, self.restored, self.expected, "training.runtime", {})
            run.assert_not_called()

    def test_reject_wrong_digest_before_import_or_write(self):
        self.encode()
        before = list(sys.path)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            source.activate_source("0" * 64)
        for bad in (base64.b64encode(self.raw[:-1]), b"!!!!", b"X" * 3_000_001, b""):
            self.text.write_bytes(bad)
            with self.assertRaises(ValueError):
                source.activate_source(self.expected)
        self.assertEqual(sys.path, before)
        self.assertFalse(self.restored.exists())

    def test_missing_or_ambiguous_trusted_input_and_unrelated_paths(self):
        self.encode()
        self.restored.write_bytes(self.raw)
        (self.inputs / self.text.name).write_bytes(self.text.read_bytes())
        with self.assertRaises(ValueError):
            source.load_source(self.expected)
        (self.inputs / self.text.name).unlink()
        self.text.unlink()
        with self.assertRaises(ValueError):
            source.load_source(self.expected)
        outside = self.root / source.SOURCE_NAME
        outside.write_bytes(self.raw)
        for path in (self.restored, outside):
            with self.assertRaises(ValueError):
                source.validate_source(path, self.expected)

    def test_tampered_working_copy_or_changed_source_input(self):
        self.encode()
        self.text.write_bytes(b"\xef\xbb\xbf" + base64.encodebytes(self.raw))
        self.assertEqual(source.load_source(self.expected), self.restored)
        self.restored.write_bytes(self.raw + b"modified")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            source.load_source(self.expected)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            source.validate_source(self.restored, self.expected)
        self.restored.write_bytes(self.raw)
        self.text.write_bytes(base64.b64encode(self.raw[:-2]))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            source.validate_source(self.restored, self.expected)

    def test_working_symlink_fails_before_write(self):
        self.encode()
        with patch.object(Path, "is_symlink", lambda p: p == self.restored):
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                source.load_source(self.expected)
        self.assertFalse(self.restored.exists())

    def test_cached_training_from_another_path_requires_restart(self):
        self.encode()
        before = list(sys.path)
        with self.assertRaisesRegex(RuntimeError, "Restart"):
            source.activate_source(self.expected)
        self.assertEqual(sys.path, before)

    def test_real_worker_modules_load_from_reconstructed_zip_before_host_guard(self):
        self.encode()
        path = source.load_source(self.expected)
        env = os.environ.copy()
        env.pop("KAGGLE_KERNEL_RUN_TYPE", None)
        run = subprocess.run
        for module in ("training.runtime", "training.legacy_worker", "training.ai_jobs"):
            with self.subTest(module=module), patch.object(
                runtime.subprocess, "run", side_effect=lambda *a, **kw: run(*a, capture_output=True, **kw)
            ):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    runtime.run_worker(sys.executable, env, path, self.expected, module, {})
                self.assertIn(b"Open a hosted Kaggle Notebook", error.exception.stderr)

    def test_launchers_keep_working_data_outside_input_boundary(self):
        self.encode()
        path = source.load_source(self.expected)
        with (patch.object(runtime, "require_kaggle"), patch.object(legacy, "require_kaggle"),
              patch.object(ai_jobs, "require_kaggle")):
            for action in (
                lambda: runtime.mounted(path),
                lambda: runtime.review_packet(path, self.expected, self.work, []),
                lambda: runtime.launch("prepare_text", "fraud", path, self.expected, self.work, "", [], "", False, False),
                lambda: legacy.attachment(path, "baseline", self.expected),
                lambda: legacy.launch("legacy_prepare", path, self.expected, path, "", [], False, 3, False),
                lambda: ai_jobs.launch("review_ai", path, self.expected, "", "", "", path, [], False),
            ):
                with self.assertRaisesRegex(ValueError, "trusted Kaggle Input"):
                    action()

    def test_isolated_worker_checks_modified_bytes_before_any_package_import(self):
        marker = self.work / "worker.json"
        with ZipFile(self.archive, "w") as archive:
            archive.writestr("training/__init__.py", f"from pathlib import Path\nPath({str(marker)!r}).touch()")
            archive.writestr("training/legacy_worker.py",
                             "import sys, pathlib\nassert sys.flags.isolated\n"
                             f"pathlib.Path({str(marker)!r}).write_text(sys.argv[1])")
        self.raw = self.archive.read_bytes()
        expected = sha256(self.raw).hexdigest()
        self.encode()
        path = source.load_source(expected)
        args = {"action": "fixture"}
        runtime.run_worker(sys.executable, os.environ.copy(), path, expected, "training.legacy_worker", args)
        self.assertEqual(json.loads(marker.read_bytes()), args)
        marker.unlink()
        real_run = subprocess.run

        def change_after_parent_check(command, **kwargs):
            path.write_bytes(self.raw + b"tampered")
            return real_run(command, capture_output=True, **kwargs)

        with patch.object(runtime.subprocess, "run", side_effect=change_after_parent_check):
            with self.assertRaises(subprocess.CalledProcessError) as error:
                runtime.run_worker(sys.executable, os.environ.copy(), path, expected, "training.legacy_worker", args)
        self.assertIn(b"SHA-256 mismatch", error.exception.stderr)
        self.assertFalse(marker.exists())

    def test_notebook_encoded_legacy_prepare(self):
        # Always exercise both unmodified notebook cells in a clean interpreter.
        # On a private checkout also run the real workbook, baseline and receipt reuse.
        self.encode()
        prior = self.inputs/"previous"/"sada-training"
        prior.mkdir(parents=True)
        (prior/source.SOURCE_NAME).write_bytes(b"previous notebook output")
        (prior/source.SOURCE_TEXT).write_bytes(b"previous attached text")
        data = training_bundle.HERE.parent / "apps/api/data"
        pair = [data / "aslc448" / legacy.WORKBOOK_NAME, data / "models" / legacy.BASELINE_NAME]
        if all(p.is_file() for p in pair):
            for path in pair:
                shutil.copyfile(path, self.upload / path.name)
        result = subprocess.run([sys.executable, "-I", "-c", _RUN_NOTEBOOK, str(NOTEBOOK), str(self.root)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Verified training source", result.stdout)
        self.assertEqual(self.restored.read_bytes(), self.raw)
        if all(p.is_file() for p in pair):
            self.assertIn("Reused", result.stdout)
            self.assertIn("267 90 91", result.stdout)
        else:
            self.assertIn("Workbook required", result.stdout)


_RUN_NOTEBOOK = """
import json, os, sys
from pathlib import Path
from unittest.mock import patch
notebook, root = map(Path, sys.argv[1:])
cells = {c["id"]: "".join(c["source"]) for c in json.loads(notebook.read_bytes())["cells"]}
scope = {}
exec(cells["settings"], scope)
scope["MODE"] = "legacy_prepare"
scope["SOURCE_PATH"] = str(root/"input"/"private"/"version"/"sada-training-source.b64.txt")
real = bool(list((root / "input").rglob("*.xlsx")))
if real:
    import openpyxl, sklearn
# pathlib moved path parsing into __init__ in Python 3.12.
method = "__init__" if sys.version_info >= (3, 12) else "__new__"
original_parser = getattr(Path, method)
def remap(cls, *parts):
    if parts and isinstance(parts[0], str) and parts[0].startswith("/kaggle/"):
        parts = (root / parts[0][8:], *parts[1:])
    return original_parser(cls, *parts)
with (patch.object(Path, method, remap), patch.object(sys, "platform", "linux"),
      patch.dict(os.environ, KAGGLE_KERNEL_RUN_TYPE="Interactive")):
    try:
        exec(cells["stage"], scope)
    except ValueError as exc:
        if real or "Attach exactly one arabic_scam_dataset_complete.xlsx" not in str(exc):
            raise
        print("Workbook required")
    assert sys.modules["training"].__loader__.archive == str(root / "working/sada-training-source.zip")
    if real:
        out = scope["output"]
        assert not (out / "test.jsonl").exists()
        counts = json.loads((out / "split-ids.json").read_bytes())
        print(*(len(counts[k]) for k in ("train", "validation", "test")))
        exec(cells["stage"], scope)
        assert scope["output"] == out
        for name in ("fraud-baseline.joblib", "arabic_scam_dataset_complete.xlsx"):
            copy = next((root / "input").rglob(name))
            original = copy.read_bytes()
            copy.write_bytes(original + b"modified")
            try:
                exec(cells["stage"], scope)
            except ValueError as exc:
                assert "Incorrect historical attachment" in str(exc)
            else:
                raise AssertionError("A modified attachment bypassed the gate during resume.")
            copy.write_bytes(original)
"""
