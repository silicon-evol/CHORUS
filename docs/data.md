# Data

Training and validation data are external. No snapshot is redistributed here.
Supply an accessible HF dataset ID or local Parquet and record its revision,
split, ordered task IDs, row count and SHA256. A dataset name without revision
does not identify a reproducible experiment.

CodeV-style input uses problem_id, question and ground_truth; targets is optional.
These are not plain question/RTL strings in the CodeV loader: question is a
message list (the specification is read from question[1].content), and
ground_truth is a message list (RTL is read from ground_truth[0].content).
Some local Parquet paths also accept JSON-encoded lists. See
../examples/data/codev_shape.json for a synthetic shape-only example; it is
not a training snapshot, a simulator-validated task, or a claimed paper sample.
CVDP-style input includes id, rtl_files, spec_files, instruction,
dut_module_name and dut_instance_name. Use the loaders in third_party/llm4cov
as the schema authority; do not assume every field is interchangeable.

Validate unique IDs, RTL parsing and a real EDA response before training. The
private original training snapshot has not yet been released; fresh users need
maintainer-provided data access or their own compatible dataset. Alternative
data supports running the system but does not reproduce paper numbers.

Training seed and rollout-order seed are distinct. The current pinned launcher
uses the historical 1234/42 pair; changing environment names alone does not
change the launcher's seeds. Non-default seeds require a reviewed launcher.
