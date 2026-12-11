"""Exercise process isolation without a GPU or production data."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import textwrap
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import launch_training


def make_prepared(path, payload=b'{"fixture":true}\n', status="PREPARED"):
    with ZipFile(path, "w") as archive:
        archive.writestr("data_report.json", json.dumps({"status": status}))
        archive.writestr("training_items.jsonl", payload)
    return path


class TrainingLaunchTests(unittest.TestCase):
    def test_prepared_digest_and_duplicate_archives(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            old = make_prepared(root / "nlp_gateway_training_data_one.zip")
            new = make_prepared(root / "nlp_gateway_training_data_two.zip")
            (root / "nlp_gateway_training_data_invalid.zip").write_bytes(b"not a zip")
            os.utime(old, ns=(1, 1))
            os.utime(new, ns=(2, 2))
            self.assertEqual(launch_training.prepared_digest(old), sha256(b'{"fixture":true}\n').hexdigest())
            self.assertEqual(launch_training.find_prepared(root, input_root=root / "absent"), new)
            other = make_prepared(root / "nlp_gateway_training_data_three.zip", b"different corpus\n")
            with self.assertRaisesRegex(ValueError, "Multiple different"):
                launch_training.find_prepared(root, input_root=root / "absent")
            self.assertEqual(launch_training.find_prepared(root, new, input_root=root / "absent"), new)
            with self.assertRaises(ValueError):
                bad = make_prepared(root / "blocked.zip", status="BLOCKED")
                launch_training.find_prepared(root, bad, input_root=root / "absent")

    def test_prepare_and_train_use_fresh_distinct_processes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            project = root / "project"
            project.mkdir()
            shutil.copyfile(launch_training.__file__, project / "launch_training.py")
            # Simulate the preparation phase caching optional dependency state.
            (project / "prepare_training.py").write_text(textwrap.dedent('''
                import json, os, sys, types
                from pathlib import Path
                from zipfile import ZipFile
                def prepare(output_root, install=True):
                    assert install is False
                    sys.modules['old_dependency_cache'] = types.ModuleType('old_dependency_cache')
                    result = Path(output_root) / 'nlp_gateway_training_data_fixture.zip'
                    with ZipFile(result, 'w') as z:
                        z.writestr('data_report.json', json.dumps({'status':'PREPARED','prepare_pid':os.getpid()}))
                        z.writestr('training_items.jsonl', '{"fixture":true}\\n')
                    return result
                '''), encoding="utf-8")
            (project / "train_adapter.py").write_text(textwrap.dedent('''
                import json, os, sys
                from pathlib import Path
                from zipfile import ZipFile
                def run_training(output_root, data_zip, repository, commit, *, github_token=None,
                                 compare_extraction=True, dependencies_preinstalled=False):
                    assert 'old_dependency_cache' not in sys.modules
                    assert dependencies_preinstalled is True
                    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
                    assert repository == 'owner/repo' and commit == '0' * 40
                    with ZipFile(data_zip) as z:
                        prepare = json.loads(z.read('data_report.json'))
                    result = Path(output_root) / 'nlp_gateway_training_fixture.zip'
                    with ZipFile(result, 'w') as z:
                        z.writestr('training_report.json', json.dumps({'status':'FIXTURE',
                          'train_pid':os.getpid(),'prepare_pid':prepare['prepare_pid'],
                          'compare':compare_extraction}))
                    return result
                '''), encoding="utf-8")
            spec = importlib.util.spec_from_file_location("fixture_launcher", project / "launch_training.py")
            launcher = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(launcher)
            out = root / "out"
            with patch.object(launcher, "install_runtime") as install:
                actual = launcher.launch(out, "owner/repo", "0" * 40, compare_extraction=False)
                install.assert_called_once()
            with ZipFile(actual) as z:
                report = json.loads(z.read("training_report.json"))
            self.assertEqual(report["status"], "FIXTURE")
            self.assertEqual(len({os.getpid(), report["prepare_pid"], report["train_pid"]}), 3)
            self.assertFalse(report["compare"])
            # Reuse the prepared corpus on retry without a second preparation.
            with patch.object(launcher, "install_runtime"):
                result = launcher.launch(out, "owner/repo", "0" * 40)
            with ZipFile(result) as z:
                retry = json.loads(z.read("training_report.json"))
            self.assertEqual(report["prepare_pid"], retry["prepare_pid"])
            self.assertTrue(retry["compare"])

    def test_launcher_exports_dependency_failure_before_training(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(launch_training, "install_runtime", side_effect=RuntimeError("fixture install failure")):
                result = launch_training.launch(temp, "owner/repo", "0" * 40)
            with ZipFile(result) as z:
                report = json.loads(z.read("training_report.json"))
            self.assertEqual(report["training_steps"], 0)
            self.assertEqual(report["blocked_stage"], "install_pinned_dependencies")
            self.assertEqual(report["status"], "BLOCKED")

    def test_worker_crash_does_not_claim_zero_optimizer_steps(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corpus = make_prepared(root / "nlp_gateway_training_data_fixture.zip")
            with patch.object(launch_training, "install_runtime"), \
                 patch.object(launch_training, "run_worker", side_effect=RuntimeError("worker interrupted")):
                result = launch_training.launch(root, "owner/repo", "0" * 40, data_zip=corpus)
            with ZipFile(result) as z:
                report = json.loads(z.read("training_report.json"))
            self.assertIsNone(report["training_steps"])
            self.assertEqual(report["blocked_stage"], "train_in_fresh_process")
