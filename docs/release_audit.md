# Post-Merge Release Audit

Date: 2026-12-01. Audited main merge: 6ccc408056b0e685ef918769aa08396bcc474aef.

## Summary

The modular repository and CPU-readiness phase is complete. The complete public, portable experiment reproduction is not.
The original objectives are grouped into 14 auditable outcomes: 7 complete, 5 partial, 1 not done and 1 not verified. These counts are not a percentage of implementation effort.
No GPU, real EDA, model/data transfer or repository visibility change was performed in this audit.

## Plan Coverage

| Objective | Status | Evidence and Remaining Work |
|---|---|---|
| CHORUS-owned root package and lightweight CLI | complete | README.md; src/chorus; pyproject.toml. Root no longer presents itself as Slime. |
| Commit-pinned external source repositories | complete | DEPENDENCIES.json; .gitmodules; scripts/check_dependencies.py. Two root-level submodules and a relative compatibility bridge; both pins and clean trees verified. |
| Extract CHORUS algorithm plugins from patched runtime | not_done | MIGRATION.json; docs/architecture.md. Rollout, gate, worker and losses still live in patched Slime. No clean-upstream/minimal-patch claim. |
| Preserve implementation during structural migration | complete | Git blob comparison against baseline. 355 runtime and 33 llm4cov Python/Shell/patch files match the baseline byte-for-byte. This is not GPU numerical-equivalence evidence. |
| Replace product-level legacy documentation | complete | README.md; docs/. One root README and CHORUS-specific installation, architecture, RL, OPD, eval, model, data and adapter guides. All explicit root-doc Markdown links resolve. |
| Remove ambiguity from inherited usage guides | partial | third_party/slime/README.md; third_party/slime/examples/agentic_cov/README.md; third_party/llm4cov/README.md. Upstream attribution is retained, but legacy deployment/vendor/SSH instructions remain. Add clear historical banners and links to canonical CHORUS guides; do not blindly delete notices. |
| Run RL, OPD and eval on another server | partial | configs/rl.json; configs/opd_best_skip.json; docs/deployment.md; docs/evaluation.md. Dry-run and parser checks pass. Non-default seeds are explicitly rejected; deployment is an operator-reviewed recipe, not a tested complete launcher. Evaluation guide still requires assembling exact pinned CLI options. |
| Keep commercial EDA external with a client contract | complete | docs/eda_adapter.md; src/chorus/eda_contract.py; tests/test_local_eda_protocol.py. Result validation, synthetic mock and actual local file-queue protocol tests exist. Delivering a commercial EDA server is intentionally out of scope. |
| Identify and verify the four model exports | complete | configs/models.json; scripts/download_model.py; src/chorus/artifacts.py. Pinned revisions, payload SHA256, metadata and shard-reference checks implemented. This does not verify inference quality or publish model access. |
| Make experiment inputs and reproduction provenance explicit | partial | docs/data.md; docs/reproduction.md; examples/data/codev_shape.json. Schema and provenance requirements documented; only a synthetic shape example is bundled. Original ordered data snapshots and redistribution/access approval remain external. |
| Pin build/runtime environment sufficiently for reproduction | partial | docker/Dockerfile; DEPENDENCIES.json; environment/runtime-packages.json. Base-image digests and 340 installed-package records exist; complete wheel/source hashes are not locked, and some Docker installs use version ranges. Inventory is not an installable lock. |
| Run feasible no-GPU integration checks | complete | VALIDATION.json; tests/; docs/cpu_review.md. Full runtime image built on CPU. Post-merge rerun: 27 root tests + 22 inherited OPD tests pass with no GPU devices and network disabled. |
| Verify hardware deployment and real simulator end to end | not_verified | VALIDATION.json; docs/deployment.md. No fresh GPU training, Teacher/worker topology smoke or real-EDA reproduction was run. Requires a future authorized GPU allocation and site EDA adapter. |
| Prepare a genuinely shareable public release | partial | LICENSE; THIRD_PARTY_NOTICES.md; docs/reproduction.md. Repositories remain private. CHORUS-specific license approval, dependency-reader access and model/data distribution terms must be settled before publication. |

## Verified Evidence

- PR #1 merged without conflicts; original baseline remains in Git history.
- Both submodule pins and clean source trees verified after merge.
- Baseline/source comparison: all 388 Python, Shell and patch files match (355 runtime; 33 llm4cov).
- Post-merge CPU rerun: 27 CHORUS tests and 22 inherited OPD tests passed; GPU devices and network disabled.
- Existing full runtime CPU-build evidence remains in VALIDATION.json; this audit did not rebuild the image.
- Root README/docs explicit relative Markdown links resolve. This does not certify every inherited dependency document.

## Recommended Order

1. Finish canonical usage documentation: mark inherited guides as historical and supply reviewed runnable deployment/evaluation examples.
2. Implement and test genuine independent training/data-order seed overrides if multi-seed experiments are part of the delivered API.
3. Authorize a later isolated GPU and real-EDA smoke, then test native resume and metric aggregation against real artifacts.
4. Decide the CHORUS license and model/data/dependency access terms before changing any visibility.
5. If the full architectural target remains required, extract algorithm plugins and document a minimal patch against a known upstream base; review this separately from packaging.

The commercial EDA server remains user/site-owned. The audit does not propose bundling proprietary simulators.

## Mechanical Documentation Corrections

- Quick-start clone target and installation guide now use main.
- Migration metadata records baseline preservation in history, not an obsolete claim that main still contains the old layout.
- Historical CPU-review notes distinguish removed local caches and obsolete early blockers from successful remote validation.

Machine-readable checklist: [release_audit.json](release_audit.json).
