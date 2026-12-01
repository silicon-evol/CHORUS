# Installation

Use Linux for the relative symlink and GPU runtime. Read access to all three
private GitHub repositories is required; CHORUS access alone is insufficient.

1. Clone the refactor/modular-release branch with --recurse-submodules.
2. Run python scripts/check_dependencies.py. Never use submodule update --remote.
3. Install the lightweight package: python -m pip install --no-deps -e .
4. Run PYTHONPATH=src python -m unittest discover -s tests -v.
5. Run python -m chorus mock-eda for a contract-only demonstration.
6. Build the training image from this repository root:

```bash
docker build -f docker/Dockerfile -t chorus:local .
```

The base image is slimerl/slime:v0.2.4; SGLang receives the included per-position
and IDs-only patches. The exact base-image digest and resolved GPU dependency
lock still need capture on the intended GPU host. The image has not been built
as part of CPU-only source packaging.

Install a compatible NVIDIA driver and Container Toolkit on the host. Keep
training inside a dedicated container. The inherited runtime launchers stop
Ray/SGLang processes and must never be run in another user's shared runtime.

Mount model/data read-only, output writable, and only purpose-specific secrets
read-only. Do not mount a personal SSH directory. The root image does not use
the historical SSH-copy entrypoint. Configure EDA and credentials explicitly.
