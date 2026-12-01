import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from chorus.artifacts import verify_model


class Artifacts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.files = {"config.json": b"{}", "tokenizer_config.json": b"{}",
                      "tokenizer.json": b"{}", "model.safetensors": b"synthetic-test-bytes",
                      "model.safetensors.index.json": json.dumps({"weight_map": {"w": "model.safetensors"}}).encode()}
        for name, data in self.files.items():
            (self.root / name).write_bytes(data)
        self.manifest = "".join(hashlib.sha256(data).hexdigest() + "  " + name + "\n"
                                for name, data in self.files.items())
        (self.root / "SHA256SUMS").write_text(self.manifest)

    def tearDown(self):
        self.temp.cleanup()

    def test_complete(self):
        self.assertEqual(verify_model(self.root)["verified_shards"], 1)

    def test_corruption(self):
        (self.root / "model.safetensors").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            verify_model(self.root)

    def test_duplicate(self):
        (self.root / "SHA256SUMS").write_text(self.manifest + self.manifest.splitlines()[0] + "\n")
        with self.assertRaises(ValueError):
            verify_model(self.root)

    def test_traversal(self):
        (self.root / "SHA256SUMS").write_text("0" * 64 + "  ../outside\n")
        with self.assertRaises(ValueError):
            verify_model(self.root)

    def test_missing_metadata(self):
        (self.root / "SHA256SUMS").write_text("")
        with self.assertRaises(ValueError):
            verify_model(self.root)

    def test_missing_index_shard(self):
        name = "model.safetensors.index.json"
        data = json.dumps({"weight_map": {"w": "missing.safetensors"}}).encode()
        (self.root / name).write_bytes(data)
        lines = [line for line in self.manifest.splitlines() if not line.endswith("  " + name)]
        lines.append(hashlib.sha256(data).hexdigest() + "  " + name)
        (self.root / "SHA256SUMS").write_text("\n".join(lines) + "\n")
        with self.assertRaises(ValueError):
            verify_model(self.root)
