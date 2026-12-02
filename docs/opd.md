# Reward-Gated OPD

## Setup

Follow the [deployment guide](deployment.md): student on GPU0/1, Stage0 teacher
on GPU2, Stage1 teacher on GPU3, and a CPU worker in a separate container.
Use one private bridge and separate PID namespaces. A worker in the student
container can be killed by the inherited launcher's cleanup.

Verify the model exports and datasets, start both teachers, then start the
worker. The student uses the same [validated initialization cache](rl.md#initialization-cache-integrity)
as RL; incomplete or unmarked conversion caches are rejected without deletion.
Confirm worker health, namespace and authentication before the student.
Set OPD_HTTP_URL=http://worker:19090 and load the shared OPD HTTP
credential externally. Do not publish Ray or teacher APIs on the host.

## Launch

Inside the prepared student container, preview the reference command:

```bash
python -m chorus plan configs/opd_best_skip.json
```

During an authorized GPU allocation, start it with:

```bash
CHORUS_DEDICATED_CONTAINER=1 python -m chorus plan configs/opd_best_skip.json --execute
```

Training and prompt-order seeds are independent config fields as in [RL](rl.md).
Keep defaults1234/42 unless intentionally running a new-seed comparison.

## Reference Configuration

| Setting | Value |
|---|---|
| Student | Stage2 RL step999 |
| Teachers | Stage0/Stage1 RL step999 |
| Teacher candidates | 2 + 2 per prompt |
| Training steps; save/eval interval | 100; 50 |
| Prompt batch; student samples | 2; 4 per prompt |
| Agentic rounds | 2 |
| Routing; gate statistic; rejection | reward_gate; best; skip |
| Objective; coefficient | vopd_topk; 1.0 |
| Top-K; mode | 16; posthoc |
| Student rollouts scored | Yes |
| Student job timeout; teacher EDA timeout | 1200s; 360s |
| Teacher context length | 65536 |

The configuration relies on the runtime's default best gate statistic; it does
not pass --opd-gate-stat. Four teacher candidates require two servers, not four.

## Verification

Confirm effective settings in runtime logs. Report gate slots, accepted groups,
eligible student samples and nonzero-gradient steps separately. Invalid EDA or
truncated responses are not valid rejected-gate examples.

The template sets a total horizon of 100 steps. A longer scheduling horizon
interrupted after 100 steps can have a different learning-rate schedule; do not
treat the two recipes as equivalent. Preserve logs, generated testbenches and
evaluation outputs for reproducibility.
