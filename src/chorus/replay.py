"""Strict, read-only boundaries for external recorded replay fixtures."""
import hashlib
import json
from pathlib import Path


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def checked_files(directory):
    directory = Path(directory).resolve()
    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    files = {"manifest.json": manifest_bytes}
    for name, info in manifest["files"].items():
        path = directory / name
        if Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink():
            raise ValueError("Unsafe recorded payload path")
        if not path.resolve().is_relative_to(directory):
            raise ValueError("Recorded payload escapes its directory")
        data = path.read_bytes()
        if len(data) != info["bytes"] or hashlib.sha256(data).hexdigest() != info["sha256"]:
            raise ValueError("Recorded payload integrity mismatch")
        files[name] = data
    return manifest, files


class RecordedExchange:
    """Return only the result belonging to an exactly matching request bundle."""

    def __init__(self, request_files, result_directory):
        self.expected = {key: hashlib.sha256(value).hexdigest()
                         for key, value in request_files.items()}
        self.result_directory = Path(result_directory)
        self.submitted = False

    def submit(self, job_id, files):
        actual = {key: hashlib.sha256(value).hexdigest() for key, value in files.items()}
        if actual != self.expected:
            differing = sorted(set(actual) ^ set(self.expected) |
                               {key for key in actual.keys() & self.expected.keys()
                                if actual[key] != self.expected[key]})
            raise ValueError("Recorded request mismatch in: " + ", ".join(differing))
        manifest = json.loads(files["manifest.json"])
        if manifest["job_id"] != job_id or self.result_directory.name != job_id:
            raise ValueError("Recorded job identity mismatch")
        self.submitted = True

    def wait_result(self, job_id, **_):
        if not self.submitted or self.result_directory.name != job_id:
            raise ValueError("No matching request was submitted")
        if not (self.result_directory / ".done").is_file():
            raise ValueError("Recorded result has no completion marker")
        return self.result_directory

    def submit_and_wait(self, job_id, files, **kwargs):
        self.submit(job_id, files)
        return self.wait_result(job_id, **kwargs)

    def timing(self):
        return {}

    def close(self):
        pass
