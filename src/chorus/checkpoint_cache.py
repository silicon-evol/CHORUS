"""CPU integrity checks for HF inputs and completed HF-to-native caches."""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

MARKER = ".chorus-conversion.json"


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path, root):
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError("Missing or empty checkpoint file: " + path.name)
    return {"path": path.relative_to(root).as_posix(),
            "bytes": path.stat().st_size, "sha256": _sha(path)}


def _json_object(path):
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not data:
        raise ValueError("Invalid checkpoint JSON: " + path.name)
    return data


def _relative(root, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Unsafe checkpoint path")
    return root / relative


def _safetensors_structure(path):
    size = path.stat().st_size
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError("Truncated safetensors header")
        length = struct.unpack("<Q", raw)[0]
        if not 0 < length <= min(size - 8, 100_000_000):
            raise ValueError("Invalid safetensors header length")
        header = json.loads(stream.read(length))
    if not isinstance(header, dict):
        raise ValueError("Invalid safetensors header")
    tensors = [v for k, v in header.items() if k != "__metadata__"]
    if not tensors:
        raise ValueError("No tensor entries in safetensors")
    ends = []
    for tensor in tensors:
        offsets = tensor.get("data_offsets") if isinstance(tensor, dict) else None
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(v) is not int for v in offsets)
                or not 0 <= offsets[0] <= offsets[1] <= size - 8 - length):
            raise ValueError("Truncated or invalid safetensors payload")
        ends.append(offsets[1])
    if max(ends) != size - 8 - length:
        raise ValueError("Safetensors payload length mismatch")


def source_identity(hf, converter, settings):
    hf, converter = Path(hf), Path(converter)
    _json_object(hf / "config.json")
    _json_object(hf / "tokenizer_config.json")
    if (hf / "tokenizer.json").exists():
        _json_object(hf / "tokenizer.json")
    elif not (hf / "tokenizer.model").is_file():
        raise ValueError("Missing tokenizer.json or tokenizer.model")
    index = hf / "model.safetensors.index.json"
    if index.exists():
        weight_map = _json_object(index).get("weight_map")
        if (not isinstance(weight_map, dict) or not weight_map
                or not all(isinstance(v, str) for v in weight_map.values())):
            raise ValueError("Invalid safetensors index")
        shards = {_relative(hf, name) for name in weight_map.values()}
    else:
        shards = {hf / "model.safetensors"}
    for path in shards:
        if path.suffix != ".safetensors" or not path.is_file():
            raise ValueError("Missing indexed safetensors shard")
        _safetensors_structure(path)
    files = set(shards)
    for pattern in ("*.json", "*.model", "*.tiktoken", "*.txt", "*.py"):
        files.update(p for p in hf.glob(pattern) if p.is_file())
    records = [_record(p, hf) for p in sorted(files)]
    manifest = hf / "SHA256SUMS"
    if manifest.exists():
        listed = {}
        for line in manifest.read_text().splitlines():
            if not line.strip():
                continue
            expected, name = line.split("  ", 1)
            if name in listed:
                raise ValueError("Duplicate model checksum path")
            listed[name] = expected
            if _sha(_relative(hf, name)) != expected:
                raise ValueError("Model checksum mismatch")
        if not {r["path"] for r in records}.issubset(listed):
            raise ValueError("Model manifest omits source payloads")
    identity = {"version": 1, "hf_files": records,
                "converter_sha256": _sha(converter), "settings": list(settings)}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def native_snapshot(directory):
    root = Path(directory)
    entries = sorted(root.rglob("*"))
    if any(p.is_symlink() or not p.resolve().is_relative_to(root.resolve()) for p in entries):
        raise ValueError("Converted cache must be self-contained without symlinks")
    tracker = root / "latest_checkpointed_iteration.txt"
    if tracker.read_text().strip() != "release":
        raise ValueError("Converted cache must have a release tracker")
    release = root / "release"
    for name in (".metadata", "common.pt"):
        _record(release / name, root)
    if not any(p.is_file() for p in release.glob("*.distcp")):
        raise ValueError("Converted cache lacks distributed tensor shards")
    files = [p for p in entries if p.is_file() and p != root / MARKER]
    return [_record(p, root) for p in files]


def seal(directory, expected_identity, actual_identity):
    if expected_identity != actual_identity:
        raise ValueError("HF source or conversion settings changed during conversion")
    root = Path(directory)
    marker = root / MARKER
    if marker.exists():
        raise ValueError("Refusing to overwrite a completed cache marker")
    data = {"version": 1, "kind": "chorus_hf_conversion",
            "source_identity": actual_identity, "files": native_snapshot(root)}
    temporary = root / (MARKER + ".tmp")
    if temporary.exists():
        raise ValueError("Incomplete cache marker already exists")
    with temporary.open("x") as stream:
        json.dump(data, stream, sort_keys=True)
        stream.write("\n")
    temporary.replace(marker)


def verify(directory, identity):
    root = Path(directory)
    if (root / MARKER).is_symlink():
        raise ValueError("Conversion marker must not be a symlink")
    marker = json.loads((root / MARKER).read_text())
    if (not isinstance(marker, dict) or marker.get("version") != 1
            or marker.get("kind") != "chorus_hf_conversion"
            or marker.get("source_identity") != identity):
        raise ValueError("Converted cache belongs to another source or settings")
    if marker.get("files") != native_snapshot(root):
        raise ValueError("Converted cache integrity mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["identity", "verify", "seal"])
    parser.add_argument("--hf", type=Path)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--converter", type=Path)
    parser.add_argument("--expected")
    argv = sys.argv[1:]
    boundary = argv.index("--") if "--" in argv else len(argv)
    settings = argv[boundary + 1:]
    args = parser.parse_args(argv[:boundary])
    try:
        if args.mode == "identity":
            print(source_identity(args.hf, args.converter, settings))
        elif args.mode == "verify":
            verify(args.native, args.expected)
        else:
            seal(args.native, args.expected,
                 source_identity(args.hf, args.converter, settings))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, "Checkpoint cache rejected: " + str(exc)
                    + ". Existing files were preserved; use a new cache/run directory.\n")


if __name__ == "__main__":
    main()
