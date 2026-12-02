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
tests. Ensure access to both pinned dependency repositories as well as the
required models and data. Check their respective code/model/data license terms.

## Offline Differential Checks

Saved outputs can test serialization, result decoding, teacher ranking,
testbench extraction, feedback formatting and evaluation aggregation without
running a language model or an EDA tool. Keep recorded payloads outside Git.

Run both implementations in separate CPU-only processes using the same runtime
image and dependencies. Disable GPU visibility and network access. In baseline
mode, supply the pre-refactor Slime and llm4cov checkouts, not the current shims.

A replay fixture contains:
- corpus_manifest.json: a files list with relative path, bytes and sha256;
- corpus/: matching incoming/<namespace>/<job>/ request bundles and
  results/<namespace>/<job>/ completed results, including original NPZ and audit
  files; retain their enclosing worker transfer directory;
- optional scalar gate logs containing the original OPD_GATE records;
- optional evaluation JSON outputs, each accompanied by <name>.replay.json
  containing n_samples and pad_missing_runs taken from its saved command.

For each implementation, run inside the CPU-only runtime:

```bash
python scripts/replay_history.py \
  --implementation current \
  --corpus-manifest /fixtures/corpus_manifest.json \
  --gate-log /fixtures/gates.log \
  --evaluation /fixtures/cvdp.json \
  --evaluation /fixtures/autoeval.json \
  --output /reports/current.json
```

Repeat with --implementation baseline --baseline-runtime /baseline/slime
--baseline-client /baseline/llm4cov and a different output path. Compare the
jobs, scalar_gates and evaluations report sections, not implementation names
or source hashes. Requests must match the recording byte-for-byte; altered
prompts, mismatched jobs and incomplete results fail rather than return stale
outputs. Verify fixture file hashes against their original archive manifests
before replay. Reports contain counts, metrics and hashes, not generated text.

A separate controlled objective probe uses recorded teacher K16 scores with a
tiny CPU actor:

```bash
python scripts/probe_cpu_objective.py \
  --implementation current \
  --teacher-sidecar /fixtures/teacher_scores.npz \
  --output /reports/current-objective.json
```

Repeat with --implementation baseline --baseline-runtime /baseline/slime.
Compare the cases section. The probe covers RL, accepted OPD, skip, mixed and
partially masked batches, with three Adam updates per case. GPU/distributed
forward plumbing is substituted; the policy objective and single-rank reducer
are real. It uses eager CPU execution, not compiled GPU kernels.

These checks **do not prove full training equivalence**. Historical teacher
requests may omit actor/rollout probabilities by design. Missing historical
values must never be filled in and presented as recorded values. Rounded gate
logs cannot resolve near-ties, and scalar maxima do not reconstruct a candidate
pool. A tiny actor does not reproduce the original model, optimizer or RNG.
Asynchronous ReAct scheduling, GPU kernels, distributed execution, checkpoint
resume and actual EDA execution still need their own validation.

## GPU Smoke Validation Scope

A two-H100-NVL, PCIe-only site smoke exercised the pinned runtime with
CHORUS code, real EDA feedback and two local task rows. It initialized from
a released Stage2 RL model, trained rollout0, saved one complete native bundle,
loaded it with the driver starting at rollout1 and continued through rollout2.
The resumed rollout1 produced finite loss and a nonzero gradient norm.
Native files, optimizer/RNG payload presence and rollout cursor were checked;
the original native bundle remained byte-identical after continuation.

This is a plumbing smoke, not a fresh SFT-to-RL experiment or metric replication.
A supplemental two-case smoke saved iteration1 after nonzero-gradient updates.
Selected Adam first-moment tensors were finite and nonzero; the native bundle
contained optimizer state, two RNG payloads and the rollout cursor. Both actors
loaded iteration1 and continued from rollout2 with finite loss and nonzero
gradient norm. All eight native files remained SHA-identical after continuation.
This checks loading and continuation of nonzero optimizer history, not bitwise
equivalence to an uninterrupted training trajectory.

A separate vLLM-to-EDA evaluator smoke completed one successful four-round
sample for one real CVDP task. Two other samples ended with truncated model
responses; two were interrupted at the allocation stop wall. A missing writable
intermediate-directory mount was identified and fixed, with fail-fast checks
and CPU regressions. This partial smoke is not a complete evaluator benchmark
or a model-quality result.

Full OPD teacher/worker GPU integration, other hardware and full evaluator
datasets remain separate checks.
A successful smoke does not remove the need to verify your own EDA adapter,
permissions, data access, GPU allocation and stop guard.
