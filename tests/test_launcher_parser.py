"""Validate the pinned shell argument parser, stopping before all cleanup."""
import json
import subprocess
import unittest
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[1]


class LauncherParser(unittest.TestCase):
    def check_recipe(self, name, expected):
        spec = json.loads((ROOT / "configs" / name).read_text())
        source = (ROOT / "third_party/slime" / spec["launcher"]).read_text()
        marker = "# clean up stale ray / sglang / python from prior runs"
        self.assertEqual(source.count(marker), 1)
        prefix = source.split(marker)[0]
        # Never invoke the destructive/accelerator portion in this CPU test.
        for command in ("\npkill ", "\nray ", "\ndocker ", "\nnvidia-smi "):
            self.assertNotIn(command, prefix)
        environment = {"PATH": "/usr/bin:/bin", "TRAIN_DATASET": "train.parquet",
                       "EVAL_DATASET": "eval.parquet", "RUN_NAMESPACE": "parser_test"}
        args = [Template(a).substitute({"OPD_HTTP_URL": "http://127.0.0.1:19090", **environment})
                for a in spec["args"]]
        prefix += '\nprintf "%s|%s|%s|%s" "$NUM_ROLLOUT" "$CKPT_INTERVAL" "$PROMPT_BATCH_SIZE" "$N_STUDENT"\n'
        result = subprocess.run(["bash", "-s", "--", *args], input=prefix,
                                env=environment, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), expected)

    def test_rl_parser(self):
        self.check_recipe("rl.json", "1000|50|2|4")

    def test_opd_parser(self):
        self.check_recipe("opd_best_skip.json", "100|50|2|4")
