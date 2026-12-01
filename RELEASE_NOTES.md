# Release Candidate Notes

This is a source snapshot, not a new training implementation. All non-Markdown
source files are byte-identical to the supplied review snapshot. Documentation
uses generic compute/EDA server names. Adapt those example aliases to your site.

External requirements: NVIDIA runtime and sufficient GPU memory, a compatible
CUDA/container stack, external training data, and independently licensed EDA.
The public model locations are listed in README.md; no weights are bundled.
Optional model upload/synchronization remains disabled by default.

The snapshot is not claimed to contain every later experiment-specific repair.
No training hyperparameters, rewards, gates or distillation mathematics were
changed during packaging. Verify deployment behavior in an isolated smoke run.

Before public release: approve licensing for original additions, review dataset
redistribution, pin a resolved environment, and complete GPU/EDA smoke tests.
