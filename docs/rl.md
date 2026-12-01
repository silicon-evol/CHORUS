# Agentic RL

Use a dedicated two-GPU student container and an external working EDA adapter.
Read installation.md and data.md first. Source your site settings from outside
Git. Supply MODEL_NAME (SFT initialization), ROOT_DIR, a unique SAVE_DIR_SUFFIX,
TRAIN_DATASET and EVAL_DATASET. Keep optional artifact upload disabled.
The fresh-RL template disables the historical fixed RL-step999 reference hash
check because its input is SFT. Independently verify your SFT snapshot SHA;
this override does not validate or replace that integrity check.

```bash
python -m chorus plan configs/rl.json
CHORUS_DEDICATED_CONTAINER=1 python -m chorus plan configs/rl.json --execute
```

The first command only displays argv; the second really starts training and
must run only during an authorized GPU allocation. The example requests 1000
steps, save/eval interval 50, prompt batch 2, four student samples and two
agentic rounds through the pinned two-GPU launcher. It is a launch template,
not a claim that every paper run used exactly this deployment configuration.

For a smoke test create a separate config with --steps 1 and a separate output
suffix. Do not call it an experiment replication. Confirm one completed perf
step, finite loss/reward, successful real EDA and no Ray failure.

Resume only from complete native state with matching data/order/optimizer/RNG.
Total training horizon can affect scheduling. Shortening it is not equivalent
to interrupting a longer run after a checkpoint. Deadline guards and retention
are deployment responsibilities; this package does not delete resume files.
