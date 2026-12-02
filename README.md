# CHORUS

Coverage-driven testbench generation with agentic reinforcement learning and
reward-gated on-policy distillation.

Commercial EDA is an external service: implement the
[adapter contract](docs/eda_adapter.md) for your tool.
No simulator, EDA license, model weights, datasets or credentials are bundled.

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

## Repository Boundary

CHORUS owns orchestration, configurations, adapter contracts and documentation.
The CHORUS algorithms live under src/chorus. Patched Slime and llm4cov are
separate commit-pinned submodules under third_party/. Slime retains backend
integration hooks; it is not presented as vanilla upstream Slime.
See DEPENDENCIES.json and [third-party notices](THIRD_PARTY_NOTICES.md).

Reference OPD uses a Stage 2 RL student and Stage 0/1 RL teachers. Stage names
identify initialization families, not iteration numbers. Released RL models are
step999; released OPD is step99.

## Requirements and Limitations

- Model and dataset access is separate from code access. An external EDA
  service and compatible NVIDIA GPUs are required for training and evaluation.
- CPU tests cover orchestration and protocol behavior, not GPU execution,
  simulator integration or reproduction of paper results.
- Training and prompt-order seeds are independent config fields. Reference
  defaults are1234/42; each run needs its own output namespace.
- Model and dataset redistribution remains governed by its respective terms;
  the code license does not grant rights to external assets.

## License

CHORUS-specific code, configurations and documentation are licensed under
[Apache-2.0](LICENSE). See [NOTICE](NOTICE) and
[third-party notices](THIRD_PARTY_NOTICES.md) for provenance and exceptions.
Slime retains Apache-2.0 and llm4cov retains MIT; dependencies keep their own
licenses. This code license does not cover model weights, datasets or commercial
EDA software.
