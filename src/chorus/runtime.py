"""Locate pinned runtime sources in a checkout or container."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def runtime_root(environment=None):
    environment = os.environ if environment is None else environment
    return Path(environment.get("CHORUS_RUNTIME_ROOT", str(ROOT / "third_party/slime")))


def llm4cov_root(environment=None):
    environment = os.environ if environment is None else environment
    return Path(environment.get("CHORUS_LLM4COV_ROOT", str(ROOT / "third_party/llm4cov")))
