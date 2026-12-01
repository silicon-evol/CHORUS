# CHORUS

Private source release candidate for coverage-driven Verilog/SystemVerilog
testbench generation using agentic RL and reward-gated on-policy distillation.
This repository includes Slime integration and vendored llm4cov tooling.

## Start Here

- [RL, OPD, EDA and evaluation guide](OPD_USAGE.md)
- [Deployment-independent configuration](RELEASE_NOTES.md)
- [Upstream Slime documentation](UPSTREAM_README.md)
- [Third-party notices and licensing status](THIRD_PARTY_NOTICES.md)

## Environment

Use Linux with NVIDIA GPUs for training and serving. The EDA server needs a
separately installed and licensed simulator; no simulator binaries or licenses
are distributed here. Training datasets are external dependencies, not bundled.
Exact deployment addresses and credentials must be supplied at runtime.

```bash
docker build -f docker/Dockerfile.llm4cov -t chorus:local .
```

The image applies the included SGLang scoring patches. Consult OPD_USAGE.md
before launching; launchers must run in dedicated containers, not a shared
host namespace. Model files, training outputs and resume state are not included.

## Model Releases

| Model | Hugging Face repository |
|---|---|
| Stage 0 RL | silicon-evol/CHORUS-Stage0-Base-RL |
| Stage 1 RL | silicon-evol/CHORUS-Stage1-Base-RL |
| Stage 2 RL | silicon-evol/CHORUS-Stage2-Base-RL |
| OPD | silicon-evol/CHORUS-OPD |

These models are currently private. Download the complete root snapshot; do not
request a legacy step subdirectory. Set MODEL_NAME to its local directory.
Historical step-only download utilities require legacy-layout repositories;
they are not the downloader for the new root-layout model releases.

## Validation Status

This candidate is packaged without prior Git history, agent configuration,
cached bytecode or inherited CI workflows. See VALIDATION.json for CPU/static
checks. A full GPU training, image build and licensed EDA reproduction are still
required before claiming end-to-end reproducibility.

## License Status

Upstream license texts are preserved. No new blanket license grant is asserted
for CHORUS-specific additions pending the maintainers' release decision.
Keep this candidate private until that decision and dependency review finish.
