# CHORUS

Coverage-driven testbench generation with agentic reinforcement learning and
reward-gated on-policy distillation.

This is the private modular release candidate. Commercial EDA is an external
service: implement the [adapter contract](docs/eda_adapter.md) for your tool.
No simulator, license, model weights, datasets or credentials are bundled.

## Quick Start

```bash
git clone --branch main --recurse-submodules https://github.com/silicon-evol/CHORUS.git
cd CHORUS
python scripts/check_dependencies.py
python -m pip install --no-deps -e .
python -m chorus mock-eda
export TRAIN_DATASET=/data/datasets/train.parquet
export EVAL_DATASET=/data/datasets/eval.parquet
export RUN_NAMESPACE=example_dry_run
python -m chorus plan configs/opd_best_skip.json
```

The mock and command planner use the CPU only. They do not verify actual
simulation or train a model. Training requires the runtime image, model and
dataset access, and a real EDA adapter. See [installation](docs/installation.md).

## Choose a Workflow

| Goal | Guide |
|---|---|
| Understand the code boundaries | [Architecture](docs/architecture.md) |
| Install and build | [Installation](docs/installation.md) |
| Isolate Student, worker and teachers | [Deployment](docs/deployment.md) |
| Prepare datasets | [Data](docs/data.md) |
| Download model releases | [Models](docs/models.md) |
| Run RL | [RL](docs/rl.md) |
| Run OPD | [OPD](docs/opd.md) |
| Evaluate | [Evaluation](docs/evaluation.md) |
| Integrate commercial EDA | [EDA adapter](docs/eda_adapter.md) |
| Audit reproducibility | [Reproduction](docs/reproduction.md) |
| Resolve failures | [Troubleshooting](docs/troubleshooting.md) |
| Inspect CPU readiness and remaining blockers | [CPU review](docs/cpu_review.md) |
| Audit implementation against the release plan | [Release audit](docs/release_audit.md) |

## Repository Boundary

CHORUS owns orchestration, configurations, adapter contracts and documentation.
Patched Slime and llm4cov are separate commit-pinned submodules under
third_party/. The algorithm integration still resides in the patched runtime;
it has not been rewritten or presented as vanilla upstream Slime.
See DEPENDENCIES.json and [third-party notices](THIRD_PARTY_NOTICES.md).

Reference OPD uses a Stage 2 RL student and Stage 0/1 RL teachers. Stage names
identify initialization families, not iteration numbers. Released RL models are
step999; released OPD is step99.

## Status

Do not interpret this candidate as a tested end-to-end reproduction. Static,
CPU and fresh-clone validation is recorded in VALIDATION.json. The training image
also builds on a CPU host; GPU execution, real EDA and full experiments still
require separate verification. Licensing of
CHORUS-specific additions and data redistribution remains pending. All three
GitHub repositories and model releases remain private.
