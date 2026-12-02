import contextlib
import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from chorus.__main__ import main
from chorus.eda_contract import validate_result

ROOT = Path(__file__).resolve().parents[1]


class Execution(unittest.TestCase):
    def invoke(self, argv, env):
        with patch.object(sys, "argv", ["chorus", *argv]), patch.dict(os.environ, env, clear=True):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                main()

    def test_execute_requires_opt_in(self):
        env = {"TRAIN_DATASET": "train", "EVAL_DATASET": "eval", "RUN_NAMESPACE": "test"}
        with self.assertRaises(SystemExit):
            self.invoke(["plan", str(ROOT / "configs/rl.json"), "--execute"], env)

    def test_dry_run_does_not_spawn_or_expose_secrets(self):
        env = {"TRAIN_DATASET": "train", "EVAL_DATASET": "eval", "RUN_NAMESPACE": "test",
               "OPD_HTTP_TOKEN": "unit-test-secret"}
        output = io.StringIO()
        with patch.object(sys, "argv", ["chorus", "plan", str(ROOT / "configs/opd_best_skip.json")]):
            with patch.dict(os.environ, env, clear=True), patch("os.execvpe") as execute:
                with contextlib.redirect_stdout(output):
                    main()
        execute.assert_not_called()
        self.assertNotIn("unit-test-secret", output.getvalue())
        self.assertTrue(json.loads(output.getvalue())["dry_run"])

    def test_handoff_replaces_python_wrapper(self):
        env = {"TRAIN_DATASET": "train", "EVAL_DATASET": "eval",
               "MODEL_NAME": "/models/student", "ROOT_DIR": "/runs",
               "SAVE_DIR_SUFFIX": "_test", "CHORUS_DEDICATED_CONTAINER": "1",
               "EDA_TRANSPORT": "local", "EDA_SERVER": "local", "EDA_REPO_DIR": "/eda"}
        with patch("chorus.__main__.Path.exists", return_value=True):
            with patch("os.chdir") as chdir, patch("os.execvpe") as execute:
                self.invoke(["plan", str(ROOT / "configs/rl.json"), "--execute"], env)
        chdir.assert_called_once()
        self.assertEqual(execute.call_args.args[0], "bash")
        self.assertIn("--no-verify-student-step999", execute.call_args.args[1])

    def test_sftp_missing_settings_fail_before_handoff(self):
        env = {"TRAIN_DATASET": "train", "EVAL_DATASET": "eval",
               "MODEL_NAME": "/models/student", "ROOT_DIR": "/runs",
               "SAVE_DIR_SUFFIX": "_test", "CHORUS_DEDICATED_CONTAINER": "1",
               "EDA_TRANSPORT": "sftp", "EDA_SERVER": "eda", "EDA_REPO_DIR": "/eda"}
        with patch("chorus.__main__.Path.exists", return_value=True), patch("os.execvpe") as execute:
            with self.assertRaises(SystemExit):
                self.invoke(["plan", str(ROOT / "configs/rl.json"), "--execute"], env)
        execute.assert_not_called()

    def test_evaluation_requires_writable_intermediate_mount(self):
        env = {"SERVE_MODEL": "model", "EVAL_OUTPUT": "/results/run",
               "CHORUS_DEDICATED_CONTAINER": "1", "EDA_TRANSPORT": "local",
               "EDA_SERVER": "local", "EDA_REPO_DIR": "/eda"}
        for present, writable in [(False, True), (True, False)]:
            with self.subTest(present=present, writable=writable):
                with patch("chorus.__main__.Path.exists", return_value=True), \
                     patch("chorus.__main__.Path.is_dir", return_value=present), \
                     patch("chorus.__main__.os.access", return_value=writable), \
                     patch("os.execvpe") as execute:
                    with self.assertRaises(SystemExit):
                        self.invoke(["plan", str(ROOT / "configs/eval_cvdp.json"), "--execute"], env)
                execute.assert_not_called()

    def test_evaluation_handoff_with_writable_intermediate_mount(self):
        env = {"SERVE_MODEL": "model", "EVAL_OUTPUT": "/results/run",
               "CHORUS_DEDICATED_CONTAINER": "1", "EDA_TRANSPORT": "local",
               "EDA_SERVER": "local", "EDA_REPO_DIR": "/eda"}
        with patch("chorus.__main__.Path.exists", return_value=True), \
             patch("chorus.__main__.Path.is_dir", return_value=True), \
             patch("chorus.__main__.os.access", return_value=True), \
             patch("os.chdir"), patch("os.execvpe") as execute:
            self.invoke(["plan", str(ROOT / "configs/eval_cvdp.json"), "--execute"], env)
        self.assertIn("batch_query_eval.py", execute.call_args.args[1][1])

    def test_malformed_eda_types(self):
        for result in [{"status": ""}, {"status": "success", "cov_info": None},
                       {"status": "success", "cov_info": {"summary": {}}},
                       {"status": "success", "cov_info": {"summary": "invalid"}}]:
            with self.assertRaises(ValueError):
                validate_result(result)
