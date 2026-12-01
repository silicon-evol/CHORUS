# External EDA Adapter Contract

CHORUS does not install or operate a commercial EDA server. Implement the
existing client protocol or replace its transport at your integration boundary.
The source authority is third_party/llm4cov/src/llm4cov/eda_client/xfer_client.py.

## File-queue transport

A job contains manifest.json and inputs/. Manifest fields include job_id, dut,
tb, sv_files, cov_type, metrics, timeout, skip_detail, inputs_sha256 and
eda_repo_dir. RTL and testbench names must match the inputs and hashes.
Reject traversal paths; isolate jobs, simulator processes, time and resources.

The server publishes results/JOB/result.json completely before publishing
results/JOB/.done. The client polls the completion marker; partial JSON is not
a completion. Implement equivalent atomicity for other transports.

## Result shape

Success: status="success", err_msg="", cov_info.summary is a nonempty list.
The first summary row's "Overall Average" is a finite numeric fraction in
[0,1], not a percentage. Preserve cov_info.detail and structured uncovered
feedback where used by the chosen rollout mode.

Failure: preserve a non-success status and err_msg. The runtime recognizes
xrun_failed and imc_failed in feedback formatting. For another vendor, map
compile/simulation/coverage failures explicitly and retain original diagnostics.
Do not fabricate success with zero coverage for an infrastructure failure.

## Adapter checks

Use python -m chorus mock-eda and tests/test_contracts.py as lightweight
shape checks. This mock neither executes RTL nor validates complete uncovered
feedback or real simulator equivalence. Implement known-good and intentionally
bad testbench integration cases using your own service.

tests/test_local_eda_protocol.py also exercises the actual existing LocalTransport
with temporary synthetic files: input publication, done-marker gating, failure
preservation, malformed JSON, optional timing, and ephemeral cleanup. This is a
client-protocol test, not a delivered commercial EDA server or simulator.

The existing client calls transport.cleanup after fetching a result; its
transport may remove queue copies. Preserve server-side audit artifacts outside
ephemeral queue paths if retention is needed. A queue copy is not a permanent
research archive.
