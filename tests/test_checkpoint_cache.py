"""Synthetic CPU tests: no real model, simulator, torchrun or GPU is executed."""
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from chorus.checkpoint_cache import MARKER, seal, source_identity, verify

ROOT = Path(__file__).resolve().parents[1]


class CheckpointCache(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.hf = self.root / "student"
        self.hf.mkdir()
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            (self.hf / name).write_text('{"synthetic": true}')
        header = json.dumps({"weight": {"dtype": "F32", "shape": [1],
                                         "data_offsets": [0, 4]}}).encode()
        header += b" " * (-len(header) % 8)
        self.weight = self.hf / "model.safetensors"
        self.weight.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", 1.0))
        tools = self.root / "runtime/tools"
        tools.mkdir(parents=True)
        self.converter = tools / "convert_hf_to_torch_dist.py"
        self.converter.write_text("# synthetic conversion input\n")
        self.native = self.root / "student_torch_dist"
        self.native.mkdir()
        (self.native / "latest_checkpointed_iteration.txt").write_text("release")
        release = self.native / "release"
        release.mkdir()
        for name in (".metadata", "common.pt", "rank0.distcp"):
            (release / name).write_bytes(b"synthetic native bytes")
        self.settings = ["--num-layers", "1"]
        self.identity = self.identify()

    def tearDown(self):
        self.temp.cleanup()

    def identify(self):
        return source_identity(self.hf, self.converter, self.settings)

    def finish(self):
        seal(self.native, self.identity, self.identify())

    def test_complete_cache_reused(self):
        self.finish()
        verify(self.native, self.identify())

    def test_nonempty_unmarked_cache_rejected(self):
        with self.assertRaises(FileNotFoundError):
            verify(self.native, self.identity)

    def test_truncated_hf_rejected(self):
        self.weight.write_bytes(self.weight.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            self.identify()

    def test_missing_metadata_rejected(self):
        (self.hf / "tokenizer_config.json").unlink()
        with self.assertRaises(FileNotFoundError):
            self.identify()

    def test_missing_indexed_shard_rejected(self):
        (self.hf / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": "missing.safetensors"}}))
        with self.assertRaises(ValueError):
            self.identify()

    def test_manifest_corruption_rejected(self):
        (self.hf / "SHA256SUMS").write_text("0" * 64 + "  model.safetensors\n")
        with self.assertRaises(ValueError):
            self.identify()

    def test_changed_source_rejected(self):
        self.finish()
        (self.hf / "config.json").write_text('{"changed": true}')
        with self.assertRaises(ValueError):
            verify(self.native, self.identify())

    def test_changed_settings_rejected(self):
        self.finish()
        self.settings += ["--rotary-base", "99"]
        with self.assertRaises(ValueError):
            verify(self.native, self.identify())

    def test_changed_converter_rejected(self):
        self.finish()
        self.converter.write_text("# different converter\n")
        with self.assertRaises(ValueError):
            verify(self.native, self.identify())

    def test_same_size_native_corruption_rejected(self):
        self.finish()
        path = self.native / "release/rank0.distcp"
        path.write_bytes(b"X" * path.stat().st_size)
        with self.assertRaises(ValueError):
            verify(self.native, self.identity)

    def test_incomplete_native_cannot_be_sealed(self):
        (self.native / "release/.metadata").unlink()
        with self.assertRaises(ValueError):
            self.finish()
        self.assertFalse((self.native / MARKER).exists())

    def test_source_change_during_conversion_not_sealed(self):
        with self.assertRaises(ValueError):
            seal(self.native, self.identity, "changed")
        self.assertFalse((self.native / MARKER).exists())

    def test_cli_preserves_conversion_options(self):
        p = subprocess.run([sys.executable, "-m", "chorus.checkpoint_cache", "identity",
                            "--hf", str(self.hf), "--converter", str(self.converter),
                            "--", *self.settings], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.strip(), self.identity)

    def helper(self, converter_mode="forbid"):
        bindir = self.root / "bin"
        bindir.mkdir(exist_ok=True)
        fake = bindir / "torchrun"
        fake.write_text("#!" + sys.executable + "\n" + 'import os,sys,pathlib\nroot=pathlib.Path(sys.argv[sys.argv.index("--save")+1])\nmode=os.environ["TEST_CONVERTER_MODE"]\nif mode=="forbid":\n    sys.exit(21)\nroot.mkdir(exist_ok=True)\nif mode=="fail":\n    (root/"partial.tmp").write_text("preserved partial output")\n    sys.exit(23)\n(root/"latest_checkpointed_iteration.txt").write_text("release")\nrelease=root/"release";release.mkdir()\nfor name in (".metadata","common.pt","rank0.distcp"):\n    (release/name).write_text("synthetic native bytes")\nif mode=="mutate":\n    (pathlib.Path(os.environ["MODEL_NAME"])/"config.json").write_text(\'{"changed": true}\')\n')
        fake.chmod(0o700)
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"),
               "MODEL_NAME": str(self.hf), "ROOT_DIR": str(self.root),
               "PATH": str(bindir) + os.pathsep + os.environ["PATH"],
               "TEST_CONVERTER_MODE": converter_mode,
               "SLIME_ROOT": str(self.root / "runtime"), "SAVE_DIR_SUFFIX": "_test",
               "SAVE_DIR_ON_EXIST": "stop"}
        command = 'MODEL_ARGS=(--num-layers 1); source "$1"; printf "HELPER_ACCEPTED\\n"'
        return subprocess.run(["bash", "-c", command, "review",
                               str(ROOT / "scripts/_setup_checkpoints.sh")],
                              env=env, capture_output=True, text=True)

    def test_helper_rejects_unmarked_cache_before_torchrun(self):
        p = self.helper()
        self.assertNotEqual(p.returncode, 0)
        self.assertNotIn("HELPER_ACCEPTED", p.stdout)
        self.assertTrue((self.native / "release/rank0.distcp").exists())

    def test_helper_reuses_verified_cache(self):
        self.finish()
        p = self.helper()
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("verified completed conversion cache", p.stdout)

    def test_helper_rejects_partial_hf_without_mutating_it(self):
        self.weight.write_bytes(b"partial")
        before = hashlib.sha256(self.weight.read_bytes()).hexdigest()
        p = self.helper()
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(hashlib.sha256(self.weight.read_bytes()).hexdigest(), before)

    def test_helper_supports_local_hf_outside_output_root(self):
        self.finish()
        external = self.root / "elsewhere"
        external.mkdir()
        moved = external / "student"
        self.hf.rename(moved)
        self.hf = moved
        p = self.helper()
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_worker_address_matches_compose(self):
        guide = (ROOT / "docs/opd.md").read_text()
        self.assertIn("http://worker:19090", guide)
        self.assertNotIn("http://chorus-worker:19090", guide)

    def empty_native(self):
        assert self.native.is_relative_to(self.root)
        shutil.rmtree(self.native)

    def test_helper_seals_only_after_successful_conversion(self):
        self.empty_native()
        p = self.helper("ok")
        self.assertEqual(p.returncode, 0, p.stderr)
        verify(self.native, self.identify())

    def test_helper_preserves_failed_conversion_without_marker(self):
        self.empty_native()
        p = self.helper("fail")
        self.assertNotEqual(p.returncode, 0)
        self.assertTrue((self.native / "partial.tmp").exists())
        self.assertFalse((self.native / MARKER).exists())

    def test_helper_source_change_during_conversion_is_rejected(self):
        self.empty_native()
        p = self.helper("mutate")
        self.assertNotEqual(p.returncode, 0)
        self.assertFalse((self.native / MARKER).exists())
        self.assertTrue((self.native / "release/rank0.distcp").exists())

    def test_complete_source_checksum_manifest_accepted(self):
        files = sorted(p for p in self.hf.iterdir() if p.is_file())
        (self.hf / "SHA256SUMS").write_text("".join(
            hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.name + "\n" for p in files))
        self.assertEqual(self.identify(), self.identity)

    def test_complete_sharded_source_accepted(self):
        self.weight.rename(self.hf / "model-00001-of-00001.safetensors")
        (self.hf / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {"weight": "model-00001-of-00001.safetensors"}}))
        self.assertEqual(len(self.identify()), 64)

    def test_index_traversal_rejected(self):
        (self.hf / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"w": "../escape.safetensors"}}))
        with self.assertRaises(ValueError):
            self.identify()

    def test_malformed_conversion_marker_rejected(self):
        (self.native / MARKER).write_text("[]")
        with self.assertRaises(ValueError):
            verify(self.native, self.identity)

    def test_external_release_directory_symlink_rejected(self):
        external = self.root / "external_release"
        (self.native / "release").rename(external)
        (self.native / "release").symlink_to(external, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.finish()
        self.assertFalse((self.native / MARKER).exists())

    def test_native_tensor_file_symlink_rejected(self):
        shard = self.native / "release/rank0.distcp"
        external = self.root / "external_shard"
        shard.rename(external)
        shard.symlink_to(external)
        with self.assertRaises(ValueError):
            self.finish()
        self.assertTrue(external.exists())

    def test_conversion_marker_symlink_rejected(self):
        self.finish()
        marker = self.native / MARKER
        external = self.root / "external_marker"
        marker.rename(external)
        marker.symlink_to(external)
        with self.assertRaises(ValueError):
            verify(self.native, self.identity)
        self.assertTrue(external.exists())

    def test_shard_named_directory_is_not_a_tensor_file(self):
        shard = self.native / "release/rank0.distcp"
        shard.unlink()
        shard.mkdir()
        with self.assertRaises(ValueError):
            self.finish()
