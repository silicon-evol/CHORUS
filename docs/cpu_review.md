# CPU Readiness Review

## Remote CPU follow-up

The training image now builds successfully on a remote CPU-only host. Both
SGLang patches applied in the actual base image, and the CUDA extension
compiled without exposing GPU devices. Slime, llm4cov, Torch and Transformers
imported successfully in a network-disabled, read-only runc container.

49 CPU tests passed: 27 CHORUS tests and 22 inherited OPD tests. The latter
require a writable temporary /root/.cache for the FlashInfer log file; no GPU
devices or network were enabled. Earlier read-only failures remain in the
external audit logs and are not silently discarded.

The runtime package inventory records 340 distributions, including
1 unnamed metadata entry. It is an inventory, not a complete
standalone source/wheel lock. Exact image IDs and the validated source revision
are in VALIDATION.json. GPU execution and real EDA remain untested.

## Resolved integration issues

1. A Python wrapper around the inherited launcher could be killed by that
   launcher's stale-Python cleanup. The wrapper now validates deployment
   settings and replaces itself with Bash using exec, rather than spawning a
   vulnerable parent Python process.
2. Separate student/worker containers cannot share loopback addresses. The OPD
   URL is deployment-configurable; the private-bridge reference isolates their
   PID namespaces. Teacher startup remains an operator-reviewed action.
3. A clean Python 3.12 image lacked the editable-build backend. The CPU
   verification stage now bootstraps fixed setuptools/wheel versions before
   copying source, so documentation changes reuse that dependency layer.
4. Model downloads previously lacked automatic payload verification. They now
   check SHA256SUMS, required metadata and index-referenced shards on CPU.
5. Dependency commit checks now reject modified and untracked source files.

Training, reward, routing and loss implementation files in the pinned
dependencies were not modified by this review. The OPD algorithm defaults,
sample counts and data order are unchanged.

## Completed evidence

- 27 stdlib-only orchestration, artifact, contract and actual file-transport
  tests, including parsing of the real launcher's argument section only.
- Five inherited OPD context/top-K CPU tests in the local development environment.
- Fresh-clone and editable-install checks; source layout and Docker COPY
  compatibility are exercised in the CPU verification image.
- CPU image builds from the pinned Python digest and runs without GPU device
  requests. Its mock also runs read-only and without network access.
- Current model repository revisions and the training base-image digest are
  recorded without downloading model weights.

## Historical local-only limits (superseded by remote follow-up)

The initial local training-image attempt was stopped during a slow base-layer
download, before runtime installation. A separate local SGLang wheel download
also did not complete. Task-specific local image/container/download caches
were subsequently removed.

Those early limits are historical, not current build blockers: the remote
CPU follow-up above completed the actual training-image build, patch application,
runtime import checks and package inventory. No GPU experiment, real EDA job,
teacher service or Ray job was started. GPU execution and end-to-end
reproduction remain pending; CPU tests are not model-quality measurements.
