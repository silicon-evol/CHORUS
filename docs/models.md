# Models

HF releases are silicon-evol/CHORUS-Stage0-Base-RL, CHORUS-Stage1-Base-RL,
CHORUS-Stage2-Base-RL and CHORUS-OPD. All currently require access.

Use scripts/download_model.py with a model suffix, --revision COMMIT and
--output DIRECTORY. Verify SHA256SUMS after download. The models are at the
repository root: do not pass step_999 or step_99 as a subfolder.

Install the optional download dependency with pip install -e '.[models]'.
Use the audited commit IDs in configs/models.json, not a floating main revision.
The download helper now verifies every payload SHA, required metadata and the
shard names referenced by the index. It does not run GPU inference, prove
tensor semantics, or authenticate a manifest independently of its trusted
repository revision.

For fresh RL, initialize from the matching external SFT model, not the released
RL checkpoint. To run reference OPD, use Stage2 RL as student and Stage0/1 RL
as teachers. Stage labels mean initialization families. The released iteration
indices 999 and 99 mean 1000 and 100 completed iterations.

HF model releases are inference/full model exports, not native resume state.
Native resumption additionally needs optimizer, RNG and dataset state. Never
claim a weights-only checkpoint reproduces a continuation.

Inherited reference hash checks may need a reviewed update for a new export.
Do not blindly disable checks to conceal an incorrect model; perform independent
SHA verification before using the documented custom-model override.
