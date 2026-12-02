"""Verify tracking is offline by default and disabled needs no credentials."""
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TrackingMode(unittest.TestCase):
    def probe(self, mode=None):
        source = (ROOT / "scripts/train.sh").read_text()
        block = source.split("# -------------------- tracking (explicit mode) --------------------\n", 1)[1]
        block = block.split("# -------------------- artifact sync helpers", 1)[0]
        env = {"PATH": "/usr/bin:/bin", "RUN_DIR": "/tmp/synthetic-run"}
        if mode is not None:
            env["WANDB_MODE"] = mode
        command = block + '\nprintf "%s\\n" "' + chr(36) + '{WANDB_ARGS[@]}"\n'
        return subprocess.run(["bash", "-e", "-c", command],env=env,capture_output=True,text=True)

    def test_default_is_explicitly_offline(self):
        p = self.probe()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--wandb-mode\noffline\n", p.stdout)

    def test_disabled_does_not_enable_tracking(self):
        p = self.probe("disabled")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertNotIn("--use-wandb", p.stdout)
        self.assertNotIn("--wandb-mode", p.stdout)

    def test_online_requires_explicit_mode(self):
        p = self.probe("online")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("--wandb-mode\nonline\n", p.stdout)

    def test_invalid_mode_rejected(self):
        self.assertNotEqual(self.probe("invalid").returncode, 0)
