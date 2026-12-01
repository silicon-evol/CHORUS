import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from chorus.replay import RecordedExchange, checked_files


class Replay(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.request = self.root / "request"
        self.request.mkdir()
        payload = b"recorded prompt"
        (self.request / "prompt.txt").write_bytes(payload)
        self.manifest = {"job_id": "job", "files": {
            "prompt.txt": {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}}}
        (self.request / "manifest.json").write_text(json.dumps(self.manifest))
        self.result = self.root / "job"
        self.result.mkdir()
        (self.result / ".done").touch()
        _, self.files = checked_files(self.request)

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_request_can_replay(self):
        exchange = RecordedExchange(self.files, self.result)
        self.assertEqual(exchange.submit_and_wait("job", self.files), self.result)

    def test_changed_prompt_fails_instead_of_returning_stale_response(self):
        files = {**self.files, "prompt.txt": b"changed prompt"}
        with self.assertRaises(ValueError):
            RecordedExchange(self.files, self.result).submit("job", files)

    def test_missing_completion_is_not_success(self):
        (self.result / ".done").unlink()
        with self.assertRaises(ValueError):
            RecordedExchange(self.files, self.result).submit_and_wait("job", self.files)

    def test_payload_corruption_is_rejected(self):
        (self.request / "prompt.txt").write_text("corrupted")
        with self.assertRaises(ValueError):
            checked_files(self.request)

    def test_manifest_traversal_is_rejected(self):
        self.manifest["files"] = {"../outside": {"bytes": 0, "sha256": "ignored"}}
        (self.request / "manifest.json").write_text(json.dumps(self.manifest))
        with self.assertRaises(ValueError):
            checked_files(self.request)
