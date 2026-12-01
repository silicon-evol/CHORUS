# Anonymous paper artifact

This snapshot is prepared for double-blind review. It vendors the
`third_party/llm4cov_oss` source tree so that the artifact does not depend on a
personal repository URL or a searchable submodule commit.

Only the following public Hugging Face references are intentionally retained;
they identify published prior work cited by the paper, not the submission
repository:

- `hez2024/LLM4Cov-Qwen3-4B-SFT-Stage0`
- `hez2024/LLM4Cov-Qwen3-4B-SFT-Stage1`
- `hez2024/LLM4Cov-Qwen3-4B-SFT-Stage2`
- `hez2024/CVDP-ECov-eval`
- `hez2024/AutoEval-ECov`

Any other repository under that namespace must be supplied through anonymous
runtime configuration. Upstream slime project links, contributor attribution,
scholarly citations, and third-party license notices are retained for
provenance.

## Configuration removed from the snapshot

Machine- and account-specific values must be supplied at runtime:

- `MODEL_NAME`: student checkpoint path or Hugging Face model ID for the formal
  2xH100 OPD launcher.
- `STAGE0_REPO` and `STAGE1_REPO`: teacher checkpoint repositories used by
  `scripts/download_teacher_step999_only.sh`.
- `LLM4COV_TRAINING_DATASET_REPO`: private validation/training bundle consumed
  by `load_slimerl_training_dataset`.
- `LLM4COV_CODEV_DATASET_REPO`: private CodeV-format training dataset, when
  applicable.
- `EDA_SERVER`, `EDA_REPO_DIR`, `EDA_XFER_DIR`, and the `EDA_SFTP_*` /
  `OPD_SFTP_*` variables: deployment-specific EDA relay configuration.
- `HF_SYNC_REPO_PREFIX`, `REMOTE_SYNC_BASE`, and authentication variables:
  optional artifact synchronization destinations and credentials.
- `VERTEX_PROJECT_ID`: required only when Vertex AI is selected.

Checkpoint synchronization is disabled by default. Credentials belong in
environment files outside the repository; `.gitignore` and `.dockerignore`
exclude common credential and SSH-key locations.

## Preparing a public version after review

After the anonymity period, replace the runtime-only model/dataset values with
the final public artifact locations if desired. Do not restore personal host
paths, private service addresses, credentials, or the pre-submission Git
history.
