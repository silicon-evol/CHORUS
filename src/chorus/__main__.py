import argparse
import json
import os
import subprocess
from pathlib import Path
from string import Template

from .eda_contract import validate_result

ROOT = Path(__file__).resolve().parents[2]


def plan(path, environment=None):
    environment = os.environ if environment is None else environment
    spec = json.loads(Path(path).read_text())
    # The historical runtime pins these defaults; do not silently fake seed support.
    if (spec["train_seed"], spec["rollout_seed"]) != (1234, 42):
        raise ValueError("Non-default seeds require a separately validated runtime launcher.")
    args = [Template(arg).substitute(environment) for arg in spec["args"]]
    return ["bash", str(ROOT / "third_party/slime" / spec["launcher"]), *args]


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("mock-eda")
    run = commands.add_parser("plan")
    run.add_argument("config")
    run.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.command == "mock-eda":
        sample = {"status": "success", "err_msg": "", "cov_info": {"summary": [{"Overall Average": 0.5}]}}
        validate_result(sample)
        print(json.dumps({"mock_only": True, "result": sample}))
        return
    command = plan(args.config)
    if not args.execute:
        print(json.dumps({"dry_run": True, "argv": command}, indent=2))
        return
    if os.environ.get("CHORUS_DEDICATED_CONTAINER") != "1":
        parser.error("Execution requires CHORUS_DEDICATED_CONTAINER=1 in an isolated training container.")
    for name in ("MODEL_NAME", "ROOT_DIR", "SAVE_DIR_SUFFIX", "EDA_TRANSPORT"):
        if not os.environ.get(name):
            parser.error("Missing deployment setting: " + name)
    if "--use-opd-relay" in command and not os.environ.get("OPD_HTTP_TOKEN"):
        parser.error("OPD_HTTP_TOKEN must be loaded from an external secret.")
    subprocess.run(command, cwd=ROOT / "third_party/slime", check=True)


if __name__ == "__main__":
    main()
