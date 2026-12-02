import argparse
import json
import os
import sys
from pathlib import Path
from string import Template

from .eda_contract import validate_result

ROOT = Path(__file__).resolve().parents[2]


def plan(path, environment=None):
    environment = os.environ if environment is None else environment
    spec = json.loads(Path(path).read_text())
    if spec.get("kind") == "evaluation":
        substitutions = {"SERVE_BASE_URL": "http://127.0.0.1", "SERVE_PORT": "8000", **environment}
        args = [Template(arg).substitute(substitutions) for arg in spec["args"]]
        from chorus.runtime import llm4cov_root
        return [sys.executable, str(llm4cov_root(environment) / spec["launcher"]), *args]
    seeds = (spec["train_seed"], spec["rollout_seed"])
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Seeds must be integers in [0, 2**32).")
    substitutions = {"OPD_HTTP_URL": "http://127.0.0.1:19090", **environment}
    args = [Template(arg).substitute(substitutions) for arg in spec["args"]]
    return ["bash", str(ROOT / spec["launcher"]), "--train-seed", str(seeds[0]),
            "--rollout-seed", str(seeds[1]), *args]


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
    evaluation = json.loads(Path(args.config).read_text()).get("kind") == "evaluation"
    required = ("EDA_TRANSPORT",) if evaluation else ("MODEL_NAME", "ROOT_DIR", "SAVE_DIR_SUFFIX", "EDA_TRANSPORT")
    for name in required:
        if not os.environ.get(name):
            parser.error("Missing deployment setting: " + name)
    if "--use-opd-relay" in command and not os.environ.get("OPD_HTTP_TOKEN"):
        parser.error("OPD_HTTP_TOKEN must be loaded from an external secret.")
    if not (Path("/.dockerenv").exists() or Path("/run/.containerenv").exists()):
        parser.error("Execute only inside a dedicated Docker/Podman training container.")
    for name in ("EDA_SERVER", "EDA_REPO_DIR"):
        if not os.environ.get(name):
            parser.error("Missing deployment setting: " + name)
    if os.environ["EDA_TRANSPORT"] == "sftp":
        for name in ("EDA_SFTP_HOST", "EDA_SFTP_USER", "EDA_SFTP_KEY"):
            if not os.environ.get(name):
                parser.error("Missing deployment setting: " + name)
        if not Path(os.environ["EDA_SFTP_KEY"]).is_file():
            parser.error("EDA_SFTP_KEY must point to a mounted credential file.")
    elif os.environ["EDA_TRANSPORT"] != "local":
        parser.error("EDA_TRANSPORT must be local or sftp.")
    from chorus.runtime import runtime_root, llm4cov_root
    if evaluation:
        intermediate = llm4cov_root() / "eda_intermediate"
        if not intermediate.is_dir() or not os.access(intermediate, os.W_OK | os.X_OK):
            parser.error("Mount a writable, per-run directory at " + str(intermediate)
                         + " before evaluation; preserve it with the evaluation outputs.")
    os.environ["CHORUS_ROOT"] = str(ROOT)
    os.environ["CHORUS_RUNTIME_ROOT"] = str(runtime_root())
    os.chdir(runtime_root())
    # Replace this Python process: the inherited launcher cleans stale Python jobs.
    os.execvpe(command[0], command, os.environ.copy())


if __name__ == "__main__":
    main()
