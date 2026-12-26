"""Offline checks. All example measurements here are test fixtures."""

import copy
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

import bundle

sys.path.insert(0, str(bundle.API))
import sada_metrics as metrics
import sada_models as models
import sada_runtime as runtime
from experiments.audio import prepare


def fixture(kind):
    names = ["base", "small"] if kind == "whisper" else ["aradf"]
    rows = []
    samples = [(name, sha, "bonafide") for name, sha in prepare.HUMAN.items()]
    if kind == "aradf":
        samples.extend((name + ".wav", info[2], "spoof") for name, info in prepare.SYNTH.items())
    for model in names:
        for name, digest, truth in samples:
            row = dict(model=model, sample=name, sha256=digest, truth=truth, revision=models.REVISIONS[model],
                       load_s=1., audio_s=2., inference_s=0.5)
            if kind == "whisper":
                row.update(reference="واحد اثنان", transcript="واحد")
            else:
                score = float(truth == "bonafide")
                row.update(bonafide_score=score, predicted=truth, logits=[0.5, score])
            rows.append(row)
    return dict(schema=1, run_id=kind, kind=kind, rows=rows,
                metadata=dict(source_sha256="fixture", model_revisions={m: models.REVISIONS[m] for m in names}))


class WorkflowTests(unittest.TestCase):
    def kaggle_host(self, minor, *, patch_level=1, free_threaded=False, glibc="2.35"):
        stack = ExitStack()
        self.addCleanup(stack.close)
        scratch = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        for name, value in (("SCRATCH", scratch), ("WORK", scratch), ("require_kaggle", lambda: None),
                            ("host_available", lambda: 27 * runtime.GIB)):
            stack.enter_context(patch.object(runtime, name, value))
        stack.enter_context(patch.object(runtime.platform, "machine", return_value="x86_64"))
        stack.enter_context(patch.object(runtime.platform, "libc_ver", return_value=("glibc", glibc)))
        stack.enter_context(patch.object(runtime.platform, "python_version", return_value=f"3.{minor}.{patch_level}"))
        stack.enter_context(patch.object(runtime.sys, "version_info", (3, minor, patch_level)))
        stack.enter_context(patch.object(runtime.sysconfig, "get_config_var", return_value=int(free_threaded)))
        stack.enter_context(patch.object(runtime.importlib.util, "find_spec", return_value=object()))
        stack.enter_context(patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}))
        stack.enter_context(patch.object(shutil, "disk_usage", return_value=SimpleNamespace(free=39*runtime.GIB//2)))
        stack.enter_context(patch("subprocess.check_output", return_value=(
            "GPU-a, Tesla T4, 570.1, 7.5, 15360, 13200\nGPU-b, Tesla T4, 570.1, 7.5, 15360, 15000")))
        return stack

    def test_whisper_preflight_on_two_t4s_for_supported_python_versions(self):
        for minor, ct2, numpy in [(10, "4.6.0", "1.26.4"), (11, "4.6.0", "1.26.4"),
                                  (12, "4.6.0", "1.26.4"), (13, "4.6.2", "2.3.5"), (14, "4.6.2", "2.3.5")]:
            with self.subTest(minor=minor), self.kaggle_host(minor), patch("subprocess.run") as run:
                result = runtime.preflight("whisper", installing=True)
                self.assertEqual(result["worker_python"], f"3.{minor}.1")
                self.assertFalse(result["managed_worker"])
                self.assertEqual(result["gpu_uuid"], "GPU-b")
                pins = runtime.whisper_pins((3, minor))
                self.assertEqual((pins["ctranslate2"], pins["numpy"]), (ct2, numpy))
                run.assert_not_called()

    def test_unverified_abi_plans_fallback_without_installing(self):
        for minor, free_threaded in [(15, False), (13, True)]:
            with self.subTest(minor=minor), self.kaggle_host(minor, free_threaded=free_threaded), \
                    patch("subprocess.run") as run:
                plan = runtime.preflight("whisper")
                self.assertEqual(plan["worker_python"], runtime.MANAGED_PYTHON)
                self.assertTrue(plan["managed_worker"])
                with self.assertRaisesRegex(RuntimeError, "installation cell"):
                    runtime.launch("whisper", "inspect", ".")
                run.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "No verified"):
            runtime.whisper_pins((3, 15))
        with self.kaggle_host(13), patch.object(runtime.importlib.util, "find_spec", return_value=None):
            self.assertTrue(runtime.preflight("whisper")["managed_worker"])

    def test_glibc_and_aradf_guards_run_before_install(self):
        with self.kaggle_host(14, glibc="2.27"), patch("subprocess.run") as run:
            with self.assertRaisesRegex(RuntimeError, "glibc 2.28"):
                runtime.install("whisper", ".")
            with self.assertRaisesRegex(RuntimeError, "glibc 2.28"):
                runtime.install("aradf", ".")
            run.assert_not_called()

    def test_install_and_launch_select_same_worker_and_wheel_pins(self):
        for minor, onnx, managed in [(13, "1.24.4", False), (15, "1.23.2", True)]:
            with self.subTest(minor=minor), self.kaggle_host(minor), patch("subprocess.run") as run, \
                    patch.object(runtime, "managed_interpreter", return_value="/scratch/managed/python") as bootstrap:
                runtime.install("whisper", ".")
                commands = [call.args[0] for call in run.call_args_list]
                self.assertEqual(bootstrap.called, managed)
                self.assertEqual(commands[0][0], "/scratch/managed/python" if managed else sys.executable)
                self.assertIn("--only-binary=:all:", commands[1])
                self.assertIn("onnxruntime==" + onnx, commands[1])
                self.assertIn("check_runtime('whisper')", commands[-1][-1])
                python = Path(commands[1][0])
                python.parent.mkdir(parents=True)
                python.touch()
                runtime.launch("whisper", "inspect", ".")
                self.assertEqual(run.call_args.args[0], [str(python), "-m", "sada_models", "whisper", "inspect"])

    def test_managed_bootstrap_is_versioned_and_scoped_to_scratch(self):
        with self.kaggle_host(14), patch("subprocess.run") as run, \
                patch("subprocess.check_output", return_value="/tmp/worker\n"):
            self.assertEqual(runtime.managed_interpreter({}), "/tmp/worker")
            bootstrap, install = run.call_args_list
            self.assertIn("uv==" + runtime.UV_VERSION, bootstrap.args[0])
            self.assertEqual(install.args[0][-3:], ["python", "install", runtime.MANAGED_PYTHON])
            for key in ("UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "UV_PYTHON_BIN_DIR"):
                self.assertTrue(Path(install.kwargs["env"][key]).is_relative_to(runtime.SCRATCH))

    def test_worker_checks_actual_pins_libraries_and_float16(self):
        pins = runtime.whisper_pins((3, 14))
        backend = MagicMock()
        backend.get_cuda_device_count.return_value = 1
        backend.get_supported_compute_types.return_value = {"float16"}
        with patch.object(sys, "version_info", (3, 14)), patch.object(models.packages, "version", side_effect=pins.get), \
                patch.object(models.ctypes, "CDLL") as load, patch("builtins.print"), \
                patch.dict(sys.modules, ctranslate2=backend, faster_whisper=SimpleNamespace(WhisperModel=object)):
            models.check_runtime("whisper")
            self.assertEqual([call.args[0] for call in load.call_args_list],
                             ["libcublas.so.12", "libcudnn.so.9", "libcudnn_ops.so.9"])
            backend.get_supported_compute_types.return_value = {"float32"}
            with self.assertRaisesRegex(RuntimeError, "float16"):
                models.check_runtime("whisper")
            pins["ctranslate2"] = "4.6.0"
            with self.assertRaisesRegex(RuntimeError, "ctranslate2==4.6.2"):
                models.check_runtime("whisper")

    def test_checked_in_notebooks_run_in_preview(self):
        notebooks = sorted(bundle.HERE.glob("*.ipynb"))
        self.assertEqual({p.stem for p in notebooks}, {"01_whisper_benchmark", "02_arabic_deepfake",
                                                       "03_audio_evaluation", "SADA_Shield_All_in_One_Kaggle",
                                                       "Phase_2B_Egyptian_Audio_Evaluation", "SADA_Shield_Model_Training"})
        for notebook in notebooks:
            document = json.loads(notebook.read_text(encoding="utf-8"))
            self.assertEqual(document["nbformat"], 4)
            scope = {}
            with patch.dict(os.environ, {"KAGGLE_KERNEL_RUN_TYPE": ""}), patch("subprocess.run") as run:
                for cell in document["cells"]:
                    if cell["cell_type"] == "code":
                        self.assertEqual(cell["outputs"], [])
                        self.assertIsNone(cell["execution_count"])
                        exec(compile("".join(cell["source"]), str(notebook), "exec"), scope)
                run.assert_not_called()
                self.assertFalse(any(v for k, v in scope.items()
                                     if k.startswith(("RUN_", "INSTALL_", "INSPECT_", "PREPARE_"))))

    def test_source_bundle_reproducible_and_importable(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "source.zip"
            fingerprint = bundle.build(dest)
            first = dest.read_bytes()
            bundle.build(dest)
            self.assertEqual(first, dest.read_bytes())
            with ZipFile(dest) as archive:
                self.assertTrue(all(name.endswith(".py") for name in archive.namelist()))
            cmd = "import sada_models, sada_metrics, sada_source; print(sada_source.SHA256)"
            output = subprocess.check_output([sys.executable, "-S", "-c", cmd], cwd=tmp,
                                             env=dict(os.environ, PYTHONPATH=str(dest)), text=True)
            self.assertEqual(output.strip(), fingerprint)

    def test_local_gates_precede_network_and_installs(self):
        with patch.dict(os.environ, {"KAGGLE_KERNEL_RUN_TYPE": ""}), patch("subprocess.run") as run:
            for operation in [lambda: runtime.install("aradf", "."), lambda: runtime.launch("whisper", "run", "."),
                              lambda: models.asset("small", {}, Path(".")),
                              lambda: prepare.fetch("invalid", 50_000_001)]:
                with self.assertRaises((RuntimeError, ValueError)):
                    operation()
            run.assert_not_called()

    def test_resource_failure_before_install(self):
        with self.kaggle_host(13, patch_level=16), \
                patch("subprocess.check_output", return_value="GPU-0, T4, 570, 7.5, 16000, 500"), \
                patch("subprocess.run") as run:
            with self.assertRaisesRegex(RuntimeError, "Resource preflight"):
                runtime.install("aradf", ".")
            run.assert_not_called()

    def test_aradf_routes_preflight_install_inspect_and_run_from_31316(self):
        with self.kaggle_host(13, patch_level=16), patch("subprocess.run") as run, \
                patch.object(runtime, "managed_interpreter", return_value="/managed/bin/python3.10") as provision:
            plan = runtime.session_resources("aradf")
            self.assertEqual((plan["python"], plan["worker_python"], plan["gpu_uuid"]),
                             ("3.13.16", "3.10.19", "GPU-b"))
            python, env = runtime.environment("aradf", "reviewed.zip", plan)
            whisper, _ = runtime.environment("whisper", "reviewed.zip", runtime.session_resources("whisper"))
            self.assertNotEqual(python, whisper)
            self.assertEqual((env["CUDA_VISIBLE_DEVICES"], env["TMPDIR"]), ("GPU-b", str(runtime.SCRATCH)))
            runtime.prepare_aradf_worker("reviewed.zip")
            self.assertEqual(provision.call_args.args[1], "3.10.19")
            create, probe = [call.args[0] for call in run.call_args_list]
            self.assertEqual(create, ["/managed/bin/python3.10", "-m", "venv", str(python.parent.parent)])
            self.assertEqual(probe[:2], [str(python), "-c"])
            self.assertIn("preflight('aradf', installing=False)", probe[-1])
            python.parent.mkdir(parents=True)
            python.touch()
            run.reset_mock()
            runtime.install("aradf", "reviewed.zip")
            runtime.launch("aradf", "inspect", "reviewed.zip")
            runtime.launch("aradf", "run", "reviewed.zip")
            cmds = [c.args[0] for c in run.call_args_list]
            self.assertTrue(all(c[0] == str(python) for c in cmds))
            self.assertIn("preflight('aradf', installing=True)", cmds[0][-1])
            self.assertIn("torch==2.8.0+cu126", cmds[1])
            self.assertIn(runtime.DEEPFENSE, " ".join(cmds[2]))
            self.assertIn("check_runtime('aradf')", cmds[-3][-1])
            self.assertEqual([c[1:] for c in cmds[-2:]],
                             [["-m", "sada_models", "aradf", "inspect"], ["-m", "sada_models", "aradf", "run"]])
            provision.assert_called_once()

    def test_aradf_worker_checks_patch_and_venv_even_on_direct_invocation(self):
        with self.kaggle_host(13, patch_level=16), self.assertRaisesRegex(RuntimeError, "3.10.19"):
            models.check_runtime("aradf")
        with self.kaggle_host(10, patch_level=19):
            with self.assertRaisesRegex(RuntimeError, "worker at"):
                runtime.preflight("aradf")
            with patch.object(sys, "prefix", str(runtime.SCRATCH / runtime.ARADF_VENV)):
                self.assertEqual(runtime.preflight("aradf")["python"], "3.10.19")

    def test_aradf_space_checks_scratch_separately_from_working(self):
        with self.kaggle_host(13, patch_level=16), patch.object(runtime, "WORK", Path("/kaggle/working")), \
                patch.object(shutil, "disk_usage", side_effect=lambda p: SimpleNamespace(
                    free=39*runtime.GIB//2 if p == runtime.WORK else 3*runtime.GIB)), \
                patch.object(runtime, "managed_interpreter") as provision:
            self.assertEqual(runtime.session_resources("aradf")["scratch_free_bytes"], 3*runtime.GIB)
            with self.assertRaisesRegex(RuntimeError, "scratch GiB"):
                runtime.install("aradf", ".")
            provision.assert_not_called()

    def test_aradf_checkpoint_budget_accounts_for_cache_and_atomic_rename(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(models.WEIGHTS, {"aradf": {
                "detector.pth": (4, "unused"), "frontend.pt": (3, "unused")}}), \
                patch.object(shutil, "disk_usage", return_value=SimpleNamespace(free=2*runtime.GIB+3)):
            root = Path(tmp)
            self.assertFalse(models.aradf_checkpoint_space(root)["fits"])
            with self.assertRaisesRegex(RuntimeError, "checkpoint scratch"):
                models.aradf_checkpoint_space(root, require_space=True)
            (root / "detector.pth").write_bytes(b"1234")
            space = models.aradf_checkpoint_space(root, require_space=True)
            self.assertEqual(space["required_free_bytes"], 2*runtime.GIB+3)
            (root / "frontend.pt").write_bytes(b"9")
            with self.assertRaisesRegex(ValueError, "cached checkpoint"):
                models.aradf_checkpoint_space(root)

    def test_inspect_cannot_download_weights_and_low_disk_blocks_run(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, sada_source=SimpleNamespace(SHA256="test")), \
                patch.object(models, "preflight", return_value={}), patch.object(models, "check_runtime"), \
                patch.object(models, "inspect_model", return_value=(Path(tmp), {})), patch.object(models, "clips"), \
                patch.object(shutil, "disk_usage", return_value=SimpleNamespace(free=2*runtime.GIB)), \
                patch.object(models, "asset") as download, patch("builtins.print"):
            models.main("aradf", "inspect")
            with self.assertRaisesRegex(RuntimeError, "checkpoint scratch"):
                models.main("aradf", "run")
            download.assert_not_called()

    def test_bounded_read_and_git_hash(self):
        self.assertEqual(models.file_hash(io.BytesIO(b"abc"), 3, False),
                         hashlib.sha1(b"blob 3\x00abc").hexdigest())
        for size in (2, 4):
            with self.assertRaises(ValueError):
                models.file_hash(io.BytesIO(b"abc"), size, True)

    def test_header_probe_refuses_whole_checkpoint(self):
        response = MagicMock(status=200)
        with patch.object(models, "urlopen") as request:
            request.return_value.__enter__.return_value = response
            with self.assertRaisesRegex(ValueError, "bounded"):
                models.inspect_header("aradf", "best_model.pth")
            response.read.assert_not_called()

    def test_shape_checks_reject_mismatched_frontend_and_head(self):
        key = "encoder.layers.23.self_attn.k_proj.weight"
        frontend = {key: (1024, 1024), "mask_emb": (1024,)}
        detector = {"frontend.model." + k: v for k, v in frontend.items()}
        detector.update({"losses.0.fc.weight": (2, 160), "losses.0.fc.bias": (2,)})
        models.check_aradf_shapes(detector, frontend)
        for field in ["frontend.model.mask_emb", "losses.0.fc.weight"]:
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                models.check_aradf_shapes(dict(detector, **{field: (5,)}), frontend)

    def test_known_metrics_and_auc_ties(self):
        asr, det = fixture("whisper"), fixture("aradf")
        base, small, score = metrics.summarize(asr, det)
        self.assertEqual((base["wer"], small["rtf"], score["tp"], score["tn"], score["bonafide_auc"]),
                         (0.5, 0.25, 3, 3, 1.0))
        for row in det["rows"]:
            row.update(bonafide_score=1., logits=[0., 1.], predicted="bonafide")
        result = metrics.summarize(asr, det)[2]
        self.assertEqual((result["bonafide_auc"], result["precision"], result["fn"]), (0.5, None, 3))

    def test_rejects_partial_duplicate_mismatched_or_nonfinite_data(self):
        asr, det = fixture("whisper"), fixture("aradf")
        for change in [lambda d: d["rows"].pop(), lambda d: d["rows"].append(d["rows"][0]),
                       lambda d: d["rows"][0].update(sha256="wrong"), lambda d: d["rows"][0].update(truth="spoof"),
                       lambda d: d["rows"][0].update(inference_s=float("nan")),
                       lambda d: d["metadata"].update(source_sha256="other")]:
            bad = copy.deepcopy(det)
            change(bad)
            with self.assertRaises(ValueError):
                metrics.summarize(asr, bad)

    def test_json_csv_export_is_complete_or_absent(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(runtime, "require_kaggle"), \
                patch.object(runtime, "WORK", Path(tmp)):
            folder = runtime.export("evaluation", {}, [{"metric": 1}])
            self.assertEqual(json.loads((folder / "evaluation.json").read_text())["rows"], [{"metric": 1}])
            self.assertEqual((folder / "evaluation.csv").read_text().splitlines(), ["metric", "1"])
            with self.assertRaises(ValueError):
                runtime.export("evaluation", {}, [{"metric": float("nan")}])
            self.assertEqual(list(folder.parent.iterdir()), [folder])

    def test_cpu_evaluation_reads_paired_json_and_records_sources(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(metrics, "require_kaggle"), \
                patch.object(runtime, "require_kaggle"), patch.object(runtime, "WORK", Path(tmp)), \
                patch.object(metrics, "INPUT", Path(tmp)), \
                patch.dict(sys.modules, sada_source=SimpleNamespace(SHA256="fixture")):
            paths = []
            for kind in ("whisper", "aradf"):
                path = Path(tmp) / (kind + ".json")
                path.write_text(json.dumps(fixture(kind)), encoding="utf-8")
                paths.append(path)
            folder = metrics.evaluate(*paths)
            result = json.loads((folder / "evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(len(result["rows"]), 3)
            self.assertEqual(result["metadata"]["inputs"]["whisper"]["sha256"],
                             hashlib.sha256(paths[0].read_bytes()).hexdigest())


class UnifiedNotebookTests(unittest.TestCase):
    def setUp(self):
        notebook = bundle.HERE / "SADA_Shield_All_in_One_Kaggle.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
        self.cells = {c["id"]: compile("".join(c["source"]), str(notebook), "exec")
                      for c in cells if c["cell_type"] == "code"}
        self.scope = {}
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name).resolve()
        with patch.dict(os.environ, {"KAGGLE_KERNEL_RUN_TYPE": ""}), patch("builtins.print"):
            for cell in self.cells.values():
                exec(cell, self.scope)
        self.scope.update(ROOT=self.workspace / "sada-results", SOURCE=self.workspace / "source.zip",
                          metrics=metrics, runtime=runtime)

    def test_accepts_one_exact_zip_or_extraction_and_rejects_stale_code(self):
        archive = self.workspace / "sada-audio-source.zip"
        self.assertEqual(bundle.build(archive), self.scope["EXPECTED_SOURCE"])
        verify = self.scope["verified_source"]
        self.assertEqual(verify(self.workspace), archive)
        extracted = self.workspace / "inputs" / "code"
        with ZipFile(archive) as cache:
            cache.extractall(extracted)
        with self.assertRaisesRegex(RuntimeError, "exactly one"):
            verify(self.workspace)
        self.assertEqual(verify(extracted.parent), extracted)
        (extracted / "sada_runtime.py").write_text("# modified", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            verify(extracted.parent)

    def test_worker_seed_precedes_cuda_index_in_the_detector_venv(self):
        worker = self.workspace / "venv-aradf" / "bin" / "python"
        worker.parent.mkdir(parents=True)
        worker.touch()
        resources = dict(worker_python="3.10.19", gpu="fixture", scratch_free_bytes=1)
        events = []

        def command(args, **kwargs):
            events.append(args)
            # Both package checks and runtime smoke checks initially find an incomplete venv.
            return SimpleNamespace(returncode=int(kwargs.get("capture_output", False)))

        with patch.object(runtime, "prepare_aradf_worker", side_effect=lambda _: events.append("prepare")), \
                patch.object(runtime, "session_resources", return_value=resources), \
                patch.object(runtime, "environment", return_value=(worker, {})), \
                patch.object(runtime, "install", side_effect=lambda *_: events.append("install")), \
                patch("subprocess.run", side_effect=command), patch("builtins.print"):
            self.scope["ready_worker"]("aradf")
        self.assertEqual((events[0], events[-1]), ("prepare", "install"))
        self.assertTrue(all(c[0] == str(worker) for c in events[1:-1]))
        seeds = [c for c in events[1:-1] if "https://pypi.org/simple" in c]
        self.assertEqual([c[-1] for c in seeds], ["pip==25.3", "typing-extensions==4.15.0"])

    def test_standalone_install_uses_verified_bootstrap_on_fresh_worker(self):
        standalone = json.loads((bundle.HERE / "02_arabic_deepfake.ipynb").read_bytes())
        cells = {c["id"]: "".join(c["source"]) for c in standalone["cells"]}
        measured = json.loads((bundle.HERE / "SADA_Shield_All_in_One_Kaggle.ipynb").read_bytes())
        setup = next("".join(c["source"]) for c in measured["cells"] if "def seed_detector_pip" in "".join(c["source"]))
        self.assertEqual(cells["verified-worker"], setup.split("def producer(")[0].rstrip())
        scope = dict(source_path=lambda: self.workspace, TASK="aradf", subprocess=subprocess)
        exec(cells["verified-worker"], scope)
        resources = dict(worker_python="3.10.19", gpu="fixture", scratch_free_bytes=1)
        events = []
        python = self.workspace / "fresh-venv" / "bin" / "python"
        def invoke(args, **kw):
            self.assertEqual(args[0], str(python))
            events.append(args)
            return SimpleNamespace(returncode=int(kw.get("capture_output", False)))
        with patch.object(runtime, "prepare_aradf_worker"), patch.object(runtime, "session_resources", return_value=resources), \
                patch.object(runtime, "environment", return_value=(python, {})), patch("subprocess.run", side_effect=invoke), \
                patch.object(runtime, "install", side_effect=lambda *_: events.append("cuda-install")), patch("builtins.print"):
            exec(cells["install"].replace("INSTALL_PACKAGES = False", "INSTALL_PACKAGES = True"), scope)
        self.assertIn("ensurepip", events[1])
        self.assertEqual([a[-1] for a in events if "https://pypi.org/simple" in a],
                         ["pip==25.3", "typing-extensions==4.15.0"])
        self.assertEqual(events[-1], "cuda-install")

    def test_resume_after_interruption_and_rebuild_final_report(self):
        calls = []
        source_hash = self.scope["EXPECTED_SOURCE"]

        def launch(kind, action, source):
            self.assertEqual((action, source), ("run", self.scope["SOURCE"]))
            calls.append(kind)
            if calls == ["whisper", "aradf"]:
                raise RuntimeError("interrupted fixture")
            doc = fixture(kind)
            doc["metadata"]["source_sha256"] = source_hash
            runtime.export(kind, doc["metadata"], doc["rows"])

        self.scope.update(MODE="all", ready_worker=lambda _: None)
        def run_cells():
            for key in ("whisper", "aradf", "final-report"):
                exec(self.cells[key], self.scope)

        with patch.object(runtime, "WORK", self.workspace), patch.object(metrics, "WORK", self.workspace), \
                patch.object(runtime, "require_kaggle"), patch.object(metrics, "require_kaggle"), \
                patch.dict(sys.modules, sada_source=SimpleNamespace(SHA256=source_hash)), \
                patch.object(runtime, "launch", side_effect=launch), patch("builtins.print"):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                run_cells()
            stale = fixture("whisper")
            runtime.export("whisper", stale["metadata"], stale["rows"])
            run_cells()
            report, = self.scope["ROOT"].glob("evaluation-*/report.md")
            summary = json.loads(report.with_name("evaluation.json").read_bytes())
            self.assertEqual(summary["metadata"]["source_sha256"], source_hash)
            self.assertEqual([r["model"] for r in summary["rows"]], ["base", "small", "aradf"])
            self.assertIn("50.00%", report.read_text(encoding="utf-8"))
            report.unlink()
            run_cells()
            self.assertTrue(report.is_file())
            self.assertEqual(len(list(self.scope["ROOT"].glob("evaluation-*/evaluation.csv"))), 1)
            self.assertEqual(calls, ["whisper", "aradf", "aradf"])
            path = self.scope["measured_path"]("aradf").with_suffix(".csv")
            path.write_text("invalid", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "JSON/CSV mismatch"):
                run_cells()


if __name__ == "__main__":
    unittest.main()
