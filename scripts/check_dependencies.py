import json
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
pins = json.loads((root / "DEPENDENCIES.json").read_text())
for entry in pins["dependencies"]:
    path = root / entry["path"]
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != entry["commit"]:
        raise SystemExit("Dependency commit mismatch: " + entry["path"])
    print(entry["path"] + ": pinned commit OK")
bridge = root / "third_party/slime/third_party/llm4cov_oss"
if not (bridge / "src/llm4cov/eda_client/xfer_client.py").is_file():
    raise SystemExit("Missing llm4cov compatibility bridge; clone both submodules on Linux.")
