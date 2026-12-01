# Architecture

CHORUS owns the experiment implementation:

- src/chorus/agentic: dataset adapters, multi-round rollout, coverage reward,
  reward gating, teacher exchange and OPD worker.
- src/chorus/opd.py: top-K control-variate statistics.
- src/chorus/backends: OPD advantages and the policy objective.
- scripts/train.sh: two-GPU training launch and checkpoint setup.
- configs: explicit RL, OPD and evaluation recipes.

The commit-pinned Slime dependency owns training/distributed tensor plumbing,
SGLang integration and checkpoint handling. Its compatibility modules forward
to CHORUS; they do not contain a second algorithm implementation.
The llm4cov dependency supplies parsing, dataset loading, EDA transport and
the evaluator. Both pins are recorded in DEPENDENCIES.json.

Slime still contains integration hooks and rollout tensor-field plumbing.
It is a maintained patched runtime, not interchangeable with upstream main.
Only use the pinned pair with the matching CHORUS revision.

Data flow: task -> generation -> EDA feedback -> routing and eligibility ->
teacher scores -> objective -> checkpoint. Teacher generation can overlap
student generation; forced scoring depends on the student sequence. ReAct
rounds remain sequential because later prompts use earlier responses and EDA
feedback. The EDA service itself is site-owned and is not distributed here.
