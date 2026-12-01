# Reproduction Checklist

This release is a runnable integration candidate, not a substitute for the
original experiment provenance. Record:
- CHORUS commit, both dependency commits, image digest and resolved packages;
- GPU/driver/CUDA details and EDA vendor/version/adapter configuration;
- task snapshot hashes, splits, row counts/order and both seeds;
- student and teacher export hashes, native resume identity if used;
- total scheduling horizon, actual stop boundary, save/validation schedule;
- rollout counts, eligibility, accepted gates and nonzero-gradient steps;
- evaluator command, samples/rounds, failures and raw-output manifests.

The private HF releases identify four final models; they do not supply training
data or native optimizer state. No paper metric is claimed reproduced by CPU
tests. VALIDATION.json separates completed checks from GPU/image/EDA checks.
All private dependency repositories need the same intended-reader access as
CHORUS. Approve code/model/data licensing before a public release.
