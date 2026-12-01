import json
import os
import tempfile
import unittest
from pathlib import Path
from chorus.eda_contract import validate_result
from chorus.__main__ import plan

class Contracts(unittest.TestCase):
    def test_coverage(self):
        for value in [0, 0.5, 1]:
            validate_result({"status":"success","cov_info":{"summary":[{"Overall Average":value}]}})
    def test_reject_bad_coverage(self):
        for value in [True, -1, 1.1, float("nan"), float("inf"), None]:
            with self.assertRaises(ValueError):
                validate_result({"status":"success","cov_info":{"summary":[{"Overall Average":value}]}})
    def test_failure_is_not_success(self):
        self.assertEqual(validate_result({"status":"xrun_failed","err_msg":"mock failure"})["status"], "xrun_failed")
    def test_missing_summary(self):
        with self.assertRaises(ValueError):
            validate_result({"status":"success"})
    def test_plan_requires_values(self):
        root=Path(__file__).resolve().parents[1]
        with self.assertRaises(KeyError):
            plan(root/"configs/opd_best_skip.json", {})
    def test_opd_plan(self):
        root=Path(__file__).resolve().parents[1]
        args=plan(root/"configs/opd_best_skip.json", {"TRAIN_DATASET":"train.parquet","EVAL_DATASET":"eval.parquet","RUN_NAMESPACE":"test"})
        self.assertIn("reward_gate",args)
        self.assertIn("skip",args)
        self.assertNotIn("--opd-gate-stat",args)
        self.assertEqual(args[args.index("--steps")+1],"100")
    def test_non_default_seed_rejected(self):
        root=Path(__file__).resolve().parents[1]
        spec=json.loads((root/"configs/rl.json").read_text());spec["train_seed"]=999
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/"config.json";p.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):plan(p,{})

    def test_private_worker_url_override(self):
        root = Path(__file__).resolve().parents[1]
        args = plan(root / "configs/opd_best_skip.json",
                    {"TRAIN_DATASET": "train", "EVAL_DATASET": "eval",
                     "RUN_NAMESPACE": "test", "OPD_HTTP_URL": "http://chorus-worker:19090"})
        self.assertEqual(args[args.index("--opd-http-url") + 1], "http://chorus-worker:19090")
