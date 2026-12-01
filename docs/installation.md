# Installation

Use Linux for the relative symlink and GPU runtime. Read access to all three
private GitHub repositories is required; CHORUS access alone is insufficient.

1. Clone the main branch with --recurse-submodules.
2. Run python scripts/check_dependencies.py. Never use submodule update --remote.
3. Install the lightweight package: python -m pip install --no-deps -e .
4. Run PYTHONPATH=src python -m unittest discover -s tests -v.
5. Run python -m chorus mock-eda for a contract-only demonstration.
6. Optionally build the small CPU-only verification image, then the training
   image from this repository root:

```bash
docker build --target cpu-check -f docker/Dockerfile -t chorus:cpu-check .
docker run --rm --network none --read-only --cap-drop ALL chorus:cpu-check
docker build --target runtime -f docker/Dockerfile -t chorus:local .
```

The Linux/amd64 training base is slimerl/slime:v0.2.4, pinned by digest in
Dockerfile and DEPENDENCIES.json. SGLang receives the included per-position
and IDs-only patches. CUDA extensions are compiled on CPU with the default
TORCH_CUDA_ARCH_LIST=9.0 (Hopper); this does not prove GPU execution.
Pass another supported architecture at build time only for a reviewed target.
MAX_JOBS=2 bounds compilation concurrency. The base image pins preinstalled
packages by digest. requirements/runtime.txt locks added runtime packages and
their dependency closure to versions and wheel SHA256 values; cpu.txt locks the
CPU build tools. These wheel locks target CPython3.12 Linux/amd64.

If your Docker installation has no buildx plugin, use DOCKER_BUILDKIT=0 before
the build command. That uses Docker's deprecated legacy builder; installing
buildx is preferred. Neither build command requires --gpus.

Install a compatible NVIDIA driver and Container Toolkit on the host. Keep
training inside a dedicated container. The inherited runtime launchers stop
Ray/SGLang processes and must never be run in another user's shared runtime.

Mount model/data read-only, output writable, and only purpose-specific secrets
read-only. Do not mount a personal SSH directory. The root image does not use
the historical SSH-copy entrypoint. Configure EDA and credentials explicitly.

Execution also requires CHORUS_DEDICATED_CONTAINER=1 and a recognized container
marker, model/output settings, and complete EDA transport settings. The CLI
replaces itself with Bash before the inherited cleanup runs; it does not
launch a vulnerable parent Python process around the runtime launcher.
