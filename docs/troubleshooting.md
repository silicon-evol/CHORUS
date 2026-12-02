# Troubleshooting

- Missing submodule commit: check organization access, run submodule update
  --init --recursive, then scripts/check_dependencies.py. Never switch to main.
- Broken llm4cov imports: verify both sibling submodules and the runtime relative
  symlink; use Linux or the root Docker build, not an isolated runtime copy.
- Tokenizer/config missing: download the whole HF root snapshot and verify SHA.
- Zero OPD samples: examine reward gates and eligibility separately from
  transport health. Do not force gates to pass to conceal a fault.
- Slow OPD: separate generation, EDA, teacher scoring and transfer timing.
  Verify per-position K16 scoring and the actual patched SGLang path.
- EDA pending: verify manifests, hashes, atomic completion, client/server auth
  and reachable private endpoints. A mock pass does not establish EDA health.
- Seed mismatch: check train_seed/rollout_seed in the config and effective
  --seed/--rollout-seed arguments. Keep both unchanged for a native resume.
- Resume failure: HF weights are not native optimizer/RNG/dataset state.
- Local tests lack Megatron: use the intended runtime image for those tests;
  do not stub core training dependencies and report the tests as passed.
- Pinned-image package metadata: pip check reports Torch2.9.1 requesting
  cuDNN9.10.2.21 while cuDNN9.16.0.29 is installed, and a TransformerEngine2.10.0
  wheel-platform warning. These also occur in the pre-refactor pinned runtime.
  CPU imports/tests do not establish GPU binary compatibility. Validate the
  intended GPU/driver before experiments; do not independently upgrade/downgrade
  CUDA packages or suppress the metadata errors.

- PCIe-only GPUs: an absent NVLink connection is supported; topology parsing
  must return zero, not abort the shell under pipefail. An actual driver probe
  failure is still fatal.
- W&B login prompt: tracking defaults to explicit offline mode. Set
  WANDB_MODE=disabled to omit tracking completely; online mode is opt-in.
- Output/cache PermissionError: set RUN_UID/RUN_GID to the host directory owner
  and pre-create the dedicated llm4cov cache directory. Unknown numeric UIDs
  use the image's USER/LOGNAME for cache naming. Do not add DAC override or
  change permissions on existing shared model assets to work around this.
