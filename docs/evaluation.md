# Evaluation

Use a complete verified model export with a compatible vLLM OpenAI endpoint.
Keep it on loopback or a private container/Tailscale network with access limited
to the evaluator. Model serving and the external EDA service are site-owned.

The two checked recipes are configs/eval_cvdp.json and eval_autoeval.json.
Both call the pinned llm4cov batch evaluator with five samples, markov-agentic
mode, three follow-up rounds, temperature0.7/top_p0.8, 16384 maximum completion
tokens and 1200s client timeout. Direct and agentic clients use the same server.
These are explicit recipes, not a claim of reproducing a historical run.

The pinned evaluator writes generated testbenches, round inputs and raw EDA
results below its llm4cov checkout's eda_intermediate directory. With a
site-selected non-root UID, mount a separate writable per-run directory there;
do not make the source tree writable or switch the evaluator to root. For the
provided runtime image, add this bind mount when creating the evaluator:

```bash
mkdir -p "$RUN_DIR/eda_intermediate"
# Use the host output owner's UID/GID for the container.
# Add this option to your site-owned docker run command:
--mount "type=bind,src=$RUN_DIR/eda_intermediate,dst=/root/slime/third_party/llm4cov_oss/eda_intermediate"
```

The directory must be writable by that UID. Preserve the mounted directory
alongside EVAL_OUTPUT; a dataset-cache mount is separate and does not replace it.
For another runtime layout, use $CHORUS_LLM4COV_ROOT/eda_intermediate as the
container target. The execute command rejects a missing/unwritable target before
starting LLM requests. A dry run does not create or modify directories.

Inside the prepared runtime container:

```bash
export SERVE_MODEL=your-served-model-name
export SERVE_BASE_URL=http://your-private-vllm
export SERVE_PORT=8000
export EVAL_OUTPUT=/data/eval/cvdp_unique_run
python -m chorus plan configs/eval_cvdp.json
```

Review the dry-run command. EDA_SERVER, EDA_REPO_DIR and local/SFTP transport
settings must be configured as in the [adapter guide](eda_adapter.md).
Only with an authorized serving allocation:

```bash
CHORUS_DEDICATED_CONTAINER=1 python -m chorus plan configs/eval_cvdp.json --execute
```

For AutoEval, use eval_autoeval.json and a different EVAL_OUTPUT. Keep debug
outputs, generated testbenches and EDA result files. Record dataset revision,
model SHA, serving versions, rounds, sampling parameters and every failure.

The pinned EDA xfer client cleans transient incoming/result queue directories
after retrieval. Debug round snapshots do not replace a full raw EDA archive.
Configure site-side archival before queue cleanup if every submitted testbench
and per-round EDA log must be retained. Do not claim those raw artifacts are
preserved solely because --debug was enabled.

Compute Pass@1/@5 and Coverage@1/@5 with the pinned evaluator's denominators.
Do not average interrupted segment percentages: aggregate unique completed
tasks/samples. Infrastructure faults and generated compile/simulation failures
are distinct categories; retain both. Repeated evaluations remain separate runs.
