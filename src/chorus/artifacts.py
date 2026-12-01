"""CPU-only verification of a release snapshot pinned by its trusted HF revision."""
import hashlib
import json
import re
from pathlib import Path


def verify_model(directory):
    root = Path(directory).resolve()
    listed = set()
    for line in (root / "SHA256SUMS").read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split("  ", 1)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or name in listed:
            raise ValueError("Unsafe or duplicate checksum path")
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid SHA256 digest")
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Missing or external model file")
        actual = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                actual.update(block)
        if actual.hexdigest() != digest:
            raise ValueError("Model checksum mismatch: " + name)
        listed.add(name)
    required = {"config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors.index.json"}
    if not required.issubset(listed):
        raise ValueError("Release checksum manifest lacks required model metadata")
    index = json.loads((root / "model.safetensors.index.json").read_text())
    if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
        raise ValueError("Invalid model index weight_map")
    values = index["weight_map"].values()
    if not all(isinstance(value, str) for value in values):
        raise ValueError("Index shard names must be strings")
    shards = set(values)
    if not shards or not all(isinstance(s, str) and s.endswith(".safetensors") and s in listed for s in shards):
        raise ValueError("Index references missing or unverified shards")
    return {"verified_files": len(listed), "verified_shards": len(shards)}
