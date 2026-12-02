# Container Deployment

The Compose reference isolates each process in its own PID namespace and uses
an outbound-capable private bridge. It publishes no Ray, worker or teacher
ports. Worker receives no GPU devices. GPU UUIDs are selected explicitly.
Services run as the host output owner rather than relying on root DAC privileges.

## Prepare

1. Build the runtime image using [installation.md](installation.md).
2. Verify complete model exports and datasets.
3. Copy configs/deployment.env.example to an absolute path outside Git.
   Set DEPLOYMENT_ENV to that same path, use a unique COMPOSE_PROJECT_NAME,
   RUN_NAMESPACE and empty RUN_DIR, and populate actual model/data paths.
   Set RUN_UID/RUN_GID to the output of id -u/id -g. Pre-create RUN_DIR and
   RUN_DIR/llm4cov_cache as that user; ensure the models, data, run config and
   dedicated EDA credential are readable by that UID. Do not make model or
   credential files world-writable. The cache bind mount refuses absent paths.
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
   CodeV loading also uses the auxiliary Qwen3-Coder tokenizer from llm4cov.
   For offline operation, prepare its trusted HF cache and mount that cache
   read-only through a site-specific Compose override; do not mount credentials
   or a personal SSH directory. The dataset cache above must remain writable.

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
past an allocation boundary. Validate hardware placement and the real EDA adapter at your site; see the
[GPU smoke scope](reproduction.md#gpu-smoke-validation-scope) for existing coverage.
