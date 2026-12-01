# Architecture and Code Ownership

CHORUS orchestrates Slime training, SGLang sampling, an OPD worker and an external
EDA adapter. Data flows: task -> student/teacher generation -> EDA feedback ->
routing and eligibility -> teacher scores -> training loss -> checkpoint.

Teacher generation can overlap student generation. Teacher forced scoring needs
the student sequence. The next ReAct round depends on the previous student
responses, EDA feedback and worst-candidate selection; rounds are not independent.

## Dependency boundaries

- third_party/slime/slime: training backend, patched integration and losses.
- third_party/slime/examples/agentic_cov: CHORUS rollout, gate and OPD worker.
- third_party/llm4cov: context/data parsing, EDA client and evaluation.
- src/chorus: lightweight orchestration and contract checks, not a second loss implementation.

Both dependencies are root-level submodules pinned in DEPENDENCIES.json.
The runtime has a relative compatibility symlink to the sibling llm4cov
submodule. This preserves imports without duplicating source. Docker explicitly
copies both trees into the historical runtime layout.

These are project-maintained source snapshots with upstream notices, not an
assertion of a known clean upstream base commit. A minimal upstream diff and
migration of algorithm plugins out of the runtime remain future work. Do not
replace either submodule with upstream main or update it independently.

The patched runtime is part of the implementation, not an interchangeable
vanilla Slime dependency. Keep its pinned version when running these recipes.
