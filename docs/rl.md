# Agentic RL

Use a dedicated two-GPU container and a working external EDA adapter.
Prepare model/data and deployment using [deployment.md](deployment.md).
Fresh RL initializes from the matching SFT export, not the released RL result.

## Configuration

configs/rl.json sets 1000 steps, save/eval interval50, prompt batch2,
four student samples per prompt and two sequential agentic rounds.

train_seed controls training RNG; rollout_seed controls prompt ordering.
Set both integer fields explicitly in a per-run config. Defaults1234/42
preserve the reference launcher behavior. They are forwarded to Megatron's
--seed and Slime's --rollout-seed, respectively. Changing an unrelated
environment variable does not change the seeds.

Use a unique output directory and suffix for each run. The template disables
the historical RL-step999 reference hash check because fresh RL uses SFT.
Verify the SFT payload independently rather than treating that override as an
integrity check.

## Launch

Inside a dedicated runtime container, preview and then execute:

```bash
python -m chorus plan configs/rl.json
CHORUS_DEDICATED_CONTAINER=1 python -m chorus plan configs/rl.json --execute
```

Execution requires an authorized GPU allocation. The launcher refuses to clean
processes outside an explicitly marked Docker/Podman container. Never share
its PID namespace with workers or another experiment.

For a smoke, use a separate config/output with one step. Verify finite loss and
reward, successful real EDA and one completed perf step; this is not an
experiment replication.

## Resume and Retention

Resume only from complete native state with matching optimizer, RNG,
dataset/order and seeds. HF model exports are not native resume state.
SAVE_DIR_ON_EXIST=stop is the safe default; set resume only after reviewing
the intended checkpoint and run directory.

Total horizon affects scheduling. Interrupting a 1000-step run after100 steps
is not equivalent to configuring100 total steps. Deadline guards and verified
resume retention are site responsibilities; the package does not delete
resume files or upload model artifacts automatically unless explicitly enabled.
