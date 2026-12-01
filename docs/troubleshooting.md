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
- Seed mismatch: the inherited launcher pins rollout42. A variable name alone
  does not parameterize it. Review changes and verify effective runtime args.
- Resume failure: HF weights are not native optimizer/RNG/dataset state.
- Local tests lack Megatron: use the intended runtime image for those tests;
  do not stub core training dependencies and report the tests as passed.
