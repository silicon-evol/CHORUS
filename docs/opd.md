# Reward-Gated OPD

## Recommended isolation

Use the [private-bridge deployment](deployment.md): student, worker and each
teacher have separate PID namespaces. Set OPD_HTTP_URL=http://chorus-worker:19090.
A worker inside the student container can be killed by the inherited cleanup.

The legacy loopback notes below are not a complete network configuration for
separate containers. Do not fix reachability by publishing Ray or teacher
ports to the host/public network.

## Legacy loopback notes

Reference deployment: student on GPU0/1, Stage0 teacher GPU2 and Stage1 teacher
GPU3. Teacher sampling and worker queues must be ready before student training.
Ports are examples: bind to loopback or an authorized private interface only.

1. Verify three model exports and data.
2. Run third_party/slime/examples/agentic_cov/start-opd-teachers.sh with
   OPD_TEACHER_IMAGE=chorus:local, OPD_TEACHER_MODEL_ROOT pointing to the teacher
   directories stage0_step999 and stage1_step999, and GPU selectors 2 and 3.
3. Start the runtime OPD worker in the runtime directory:

```bash
export OPD_QUEUE_TRANSPORT=http
export OPD_NAMESPACE=$RUN_NAMESPACE
export OPD_HTTP_BIND=127.0.0.1
export OPD_HTTP_PORT=19090
export OPD_LOCAL_XFER_DIR=/data/opd_queue
export OPD_EDA_TIMEOUT=360
export OPD_TEACHER_SCORE_POSITION_TOPK=1
export OPD_EDA_SERVER=$EDA_SERVER
export OPD_EDA_REPO_DIR=$EDA_REPO_DIR
# Set OPD_TEACHERS_JSON with stage0/stage1 generate URLs and model paths.
# Load OPD_HTTP_TOKEN from an external secret; share it with the student.
python -m examples.agentic_cov.opd_worker
```

Set OPD_TEACHERS_JSON as documented by the worker: each stage has url
(http://127.0.0.1:18080/generate or :18081/generate) and model_path.
A container's loopback is not the host's loopback: select a consistent private
network topology and verify reachability. Do not expose Ray or teacher APIs publicly.

Then run python -m chorus plan configs/opd_best_skip.json; --execute requires
a dedicated student container. Reference defaults: 100 steps, interval50,
batch2, n_student4, two rounds, teacher samples2+2, vopd_topk, posthoc K16,
reward_gate, default gate_stat=best (no --opd-gate-stat), rejection action skip,
Student job timeout1200s and Teacher EDA timeout360s.

Confirm actual runtime logs rather than assuming environment variables took
effect. Invalid EDA/truncated responses are not valid negative gate examples.
Report gate slots, accepted groups, eligible student samples and nonzero
gradient steps separately. Four teacher candidates do not mean four servers.

The 100-step example is not proof of a historical 1000-horizon/100-step stop
recipe. Verify the original run's schedule when reproducing a published result.
