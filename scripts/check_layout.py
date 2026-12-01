"""Check source layout without Git metadata or CUDA; usable inside the image."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
paths = [
    "src/chorus/agentic/rollout.py",
    "src/chorus/agentic/opd_worker.py",
    "src/chorus/backends/megatron.py",
    "src/chorus/opd.py",
    "scripts/train.sh",
    "third_party/slime/examples/agentic_cov/run-qwen3-4B-2xH100.sh",
    "third_party/slime/examples/agentic_cov/opd_worker.py",
    "third_party/llm4cov/scripts/batch_query_eval.py",
    "third_party/slime/third_party/llm4cov_oss/src/llm4cov/eda_client/xfer_client.py",
]
for name in paths:
    if not (root / name).is_file():
        raise SystemExit("Incomplete source layout: " + name)
print("Source layout and llm4cov compatibility bridge: OK")
