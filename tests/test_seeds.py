import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from chorus.__main__ import plan

ROOT = Path(__file__).resolve().parents[1]
ENV = {"TRAIN_DATASET": "train.parquet", "EVAL_DATASET": "eval.parquet",
       "RUN_NAMESPACE": "test"}


class Seeds(unittest.TestCase):
    def recipe(self, train, order):
        spec = json.loads((ROOT / "configs/opd_best_skip.json").read_text())
        spec.update(train_seed=train, rollout_seed=order)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "config.json"
            p.write_text(json.dumps(spec))
            return plan(p, ENV)

    def test_independent_seeds_reach_real_shell_parser(self):
        command = self.recipe(20261104, 12345678)
        source = (ROOT / "scripts/train.sh").read_text()
        prefix = source.split("# clean up stale ray / sglang / python from prior runs")[0]
        result = subprocess.run(["bash", "-s", "--", *command[2:]],
                                input=prefix + '\nprintf "%s|%s" "$TRAIN_SEED" "$ROLLOUT_SEED"\n',
                                text=True, capture_output=True, env={"PATH": "/usr/bin:/bin"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "20261104|12345678")
        self.assertIn('--seed "${TRAIN_SEED}"', source)
        self.assertIn('--rollout-seed           "${ROLLOUT_SEED}"', source)

    def test_zero_seeds(self):
        self.assertIn("0", self.recipe(0, 0))

    def test_invalid_seeds(self):
        for seed in [-1, 2**32, True, 1.5, "1234"]:
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                self.recipe(seed, 42)
