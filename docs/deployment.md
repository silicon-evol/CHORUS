# Container Deployment

The Compose reference isolates each process in its own PID namespace and uses
an outbound-capable private bridge. It publishes no Ray, worker or teacher
ports. Worker receives no GPU devices. GPU UUIDs are selected explicitly.

## Prepare

1. Build the runtime image using [installation.md](installation.md).
2. Verify complete model exports and datasets.
3. Copy configs/deployment.env.example to an absolute path outside Git.
   Set DEPLOYMENT_ENV to that same path, use a unique COMPOSE_PROJECT_NAME,
   RUN_NAMESPACE and empty RUN_DIR, and populate actual model/data paths.
4. Set the allocated GPU UUIDs. For RL only STUDENT_GPU0/1 are used; teacher
   fields may retain unused placeholders. Never select another user's devices.
5. Copy configs/rl.json or configs/opd_best_skip.json to TRAIN_CONFIG_FILE,
   outside Git. Set both seeds in that per-run JSON. It is mounted read-only,
   so changing a run config does not require rebuilding the image.
6. Configure the external EDA endpoint and mount only its dedicated SFTP key.
   Add a fresh nonempty OPD_HTTP_TOKEN to the external env file for OPD.
   Student and worker must share this credential. Do not print rendered config.
7. TRAIN_DATASET/EVAL_DATASET use container paths under /datasets.
   The verified student is mounted at /data/student. Resume requires a reviewed
   native checkpoint, not an HF weights-only export.

```bash
export SITE_ENV=/absolute/path/site.env
docker compose --env-file "$SITE_ENV" -f docker/compose.yaml config --quiet
```

This command parses configuration only. It does not start services or verify
the GPU allocation, EDA service or model contents. Set the config seeds before
launch as described in [rl.md](rl.md).

## OPD

Only during an authorized GPU allocation:

```bash
docker compose --env-file "$SITE_ENV" -f docker/compose.yaml --profile opd up -d --wait stage0 stage1 worker
docker compose --env-file "$SITE_ENV" -f docker/compose.yaml --profile opd run --rm student
```

Teacher health is checked before the worker starts. Worker health includes the
namespace; the training client also authenticates OPD requests. Match the
teacher model labels to the routing configuration. Model mounts are read-only;
queues, checkpoints and training logs persist under RUN_DIR.

## RL

```bash
docker compose --env-file "$SITE_ENV" -f docker/compose.yaml --profile rl run --rm rl
```

For fresh RL, STUDENT_MODEL_DIR points to the SFT initialization, not an RL
result. This profile starts no teachers or OPD worker.

## Stop

```bash
docker compose --env-file "$SITE_ENV" -f docker/compose.yaml --profile opd --profile rl stop
```

Use only the unique project for this run. Preserve RUN_DIR and simulator-side
audit results. This reference has no automatic reservation deadline: deploy a
site-approved stop guard before leaving a long job unattended. Never restart
past an allocation boundary. Hardware placement and real EDA need a later
authorized end-to-end smoke.
