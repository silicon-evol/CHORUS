"""Exercise the real stdlib-only file transport, never commercial EDA."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "third_party/llm4cov/src/llm4cov/eda_client/xfer_client.py"
spec = importlib.util.spec_from_file_location("chorus_xfer_protocol_test", MODULE)
xfer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(xfer)


class LocalEDAProtocol(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "incoming").mkdir()
        (self.root / "results").mkdir()
        self.transport = xfer.LocalTransport(str(self.root))

    def tearDown(self):
        self.transport.close()
        self.temp.cleanup()

    def publish(self, result, done=True):
        path = self.root / "results/job"
        path.mkdir()
        (path / "result.json").write_text(json.dumps(result))
        if done:
            (path / ".done").touch()
        return path

    def test_submit_preserves_manifest_and_payload(self):
        manifest = {"job_id": "job", "inputs_sha256": {"tb.sv": xfer._sha(b"module tb; endmodule")}}
        self.transport.submit("job", {"tb.sv": b"module tb; endmodule"}, manifest)
        path = self.root / "incoming/job"
        self.assertEqual(json.loads((path / "manifest.json").read_text()), manifest)
        self.assertEqual((path / "inputs/tb.sv").read_bytes(), b"module tb; endmodule")
        self.assertFalse((self.root / "incoming/job.staging").exists())

    def test_done_marker_is_required(self):
        path = self.publish({"status": "success"}, done=False)
        with self.assertRaises(TimeoutError):
            self.transport.poll_result("job", timeout=0)
        (path / ".done").touch()
        self.assertEqual(self.transport.poll_result("job", timeout=1)["status"], "success")

    def test_failure_is_preserved(self):
        self.publish({"status": "xrun_failed", "err_msg": "synthetic compile failure"})
        self.assertEqual(self.transport.poll_result("job", timeout=1)["status"], "xrun_failed")

    def test_broken_result_is_not_accepted(self):
        path = self.publish({"status": "success"})
        (path / "result.json").write_text("{")
        with self.assertRaises(json.JSONDecodeError):
            self.transport.poll_result("job", timeout=1)

    def test_optional_timing(self):
        path = self.publish({"status": "success"})
        (path / "relay_timing.json").write_text('{"queue_seconds": 0.1}')
        result = self.transport.poll_result("job", timeout=1)
        self.assertEqual(result["relay_timing"]["queue_seconds"], 0.1)

    def test_cleanup_is_ephemeral(self):
        self.transport.submit("job", {"tb.sv": b"test"}, {})
        self.publish({"status": "success"})
        self.transport.cleanup("job")
        self.assertFalse((self.root / "incoming/job").exists())
        self.assertFalse((self.root / "results/job").exists())
