# Private-Bridge Deployment Reference

This reference needs operator review. No GPU service was launched during
source packaging to validate the topology.

## Isolation

- Student container: GPU0/1 and a dedicated default PID namespace.
- Worker container: CPU only, separate from Student.
- Each teacher: its own container and GPU2 or GPU3.
- One user-defined Docker bridge, e.g. chorus-net; no host-published
  teacher, worker or Ray ports. Never use --pid=host.
- Outbound routing to the external EDA service must work; a Docker internal
  network without outbound routing would block EDA.
- Use unique container names and never replace another experiment's containers.

Build chorus:local. Verify models before mounting them read-only, prepare
writable output/queue mounts, and load credentials from external files.
All components must share the run namespace and OPD HTTP credential.

## Teachers

Names: chorus-teacher-stage0 and chorus-teacher-stage1. Each uses the bridge
and mounts its verified model at /model:ro. Run python3 -m sglang.launch_server
with model-path and tokenizer-path /model, served-model-name stage0 or stage1,
host 0.0.0.0, port8000, tp-size1, mem-fraction-static0.82 and context-length65536.
Match the remaining flags in the pinned start-opd-teachers.sh.

0.0.0.0 is inside the private container with no published ports, not on the host.
The inherited teacher script removes fixed container names and publishes
loopback ports. It is not the bridge launcher; do not run it blindly on a
shared host.

## Worker

Name: chorus-worker. Workdir: /root/slime. Run
python -m examples.agentic_cov.opd_worker without GPU device requests.
Supply the external EDA settings and:

    OPD_QUEUE_TRANSPORT=http
    OPD_HTTP_BIND=0.0.0.0
    OPD_HTTP_PORT=19090
    OPD_EDA_TIMEOUT=360
    OPD_TEACHER_SCORE_POSITION_TOPK=1
    OPD_MAX_CONCURRENT_JOBS=2
    OPD_MAX_JOB_WORKERS=4
    OPD_POLL_SEC=1
    OPD_LOCAL_XFER_DIR=/data/opd_queue

Set OPD_NAMESPACE to RUN_NAMESPACE; OPD_EDA_SERVER/OPD_EDA_REPO_DIR must match
EDA_SERVER/EDA_REPO_DIR. Supply OPD_TEACHERS_JSON with stage0 and stage1 entries:
their URLs are http://chorus-teacher-stage0:8000/generate and
http://chorus-teacher-stage1:8000/generate. Each entry also needs model_path,
such as /models/stage0 or /models/stage1, mounted read-only in the worker where
required by its scoring mode. Load OPD_HTTP_TOKEN externally.

Check worker health, authentication and namespace before the student.

## Student

Use the same bridge but not the worker's PID namespace. Set
OPD_HTTP_URL=http://chorus-worker:19090, CHORUS_DEDICATED_CONTAINER=1 and
site settings from configs/deployment.env.example. From /opt/chorus:

    python -m chorus plan configs/opd_best_skip.json

Only inside an authorized GPU allocation, append --execute. The dry-run must
show the bridge worker URL. Execution replaces the Python wrapper with Bash
before inherited stale-process cleanup. Do not publish the inherited Ray
ports to the host. Verify actual GPU UUID placement and network isolation in
the later hardware smoke; CPU tests cannot establish that behavior.
