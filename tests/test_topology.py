"""Exercise topology parsing without querying or using a GPU."""
import shlex
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Topology(unittest.TestCase):
    def run_probe(self, topology, exit_code=0):
        lines = (ROOT / "scripts/train.sh").read_text().splitlines()
        probe = "\n".join(line for line in lines if line.startswith(("NVLINK_COUNT=", "HAS_NVLINK=")))
        fake = "nvidia-smi() { printf '%s\\n' " + shlex.quote(topology) + "; return " + str(exit_code) + "; }\n"
        return subprocess.run(["bash", "-e", "-o", "pipefail", "-c",
                               fake + probe + '\nprintf "%s|%s" "$NVLINK_COUNT" "$HAS_NVLINK"'],
                              capture_output=True, text=True)

    def test_pcie_only_does_not_abort(self):
        p = self.run_probe("GPU0 X SYS\nGPU1 SYS X\nNV# = legend")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, "0|0")

    def test_nvlink_count(self):
        p = self.run_probe("GPU0 X NV4\nGPU1 NV4 X\nNV# = legend")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout, "2|1")

    def test_driver_probe_failure_still_aborts(self):
        self.assertNotEqual(self.run_probe("", 1).returncode, 0)
