"""Controlled CPU differential probe; not a historical model-update replay."""
import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation", choices=["baseline", "current"], required=True)
    parser.add_argument("--baseline-runtime", type=Path)
    parser.add_argument("--teacher-sidecar", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.implementation == "baseline":
        if not args.baseline_runtime:
            parser.error("Baseline mode requires its source root")
        sys.path.insert(0, str(args.baseline_runtime))
        os.environ["OPD_SLIME_DIR"] = str(args.baseline_runtime)
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    import numpy as np
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    from slime.backends.megatron_utils import loss as plumbing
    from slime.backends.megatron_utils import cp_utils
    objective = plumbing if args.implementation == "baseline" else importlib.import_module("chorus.backends.megatron")
    # The real reducer takes its single-rank CPU path; PPO/vOPD math is unchanged.
    cp_utils.mpu.get_context_parallel_world_size = lambda: 1
    with np.load(args.teacher_sidecar, allow_pickle=False) as source:
        topk = source["teacher_topk_log_probs"].astype(np.float32)
        mask = source["teacher_topk_logprob_masks"].astype(np.float32)
        sampled = source["teacher_log_probs"].astype(np.float32)
    valid = np.where((mask > 0).all(axis=1) & np.isfinite(topk).all(axis=1) & np.isfinite(sampled))[0][:8]
    if len(valid) != 8 or topk.shape[1] != 16:
        raise ValueError("Probe requires eight complete finite K16 teacher rows")
    teacher = torch.tensor(topk[valid])
    teacher_sampled = torch.tensor(sampled[valid])
    length = len(valid)
    lengths = [length, length]
    support = [torch.arange(16).expand(length, -1).clone() for _ in lengths]
    tokens = [torch.arange(length) % 16 for _ in lengths]

    def sampled_log_probs(logits, **kwargs):
        values = logits.log_softmax(-1)
        chunks = list(values.split(length, dim=0))
        return logits.new_empty(0), {
            "log_probs": [chunk.gather(-1, ids[:, None]).squeeze(-1) for chunk, ids in zip(chunks, tokens)],
            "entropy": [-(chunk.exp() * chunk).sum(-1) for chunk in chunks],
        }

    def support_log_probs(logits, **kwargs):
        return [chunk.gather(-1, ids) for chunk, ids in zip(
            logits.log_softmax(-1).split(length, dim=0), kwargs["topk_token_ids"])]
    plumbing.get_log_probs_and_entropy = sampled_log_probs
    plumbing.get_topk_log_probs = support_log_probs
    config = SimpleNamespace(
        use_opd_relay=True, use_rollout_logprobs=False, opd_algorithm="vopd_topk",
        opd_lambda=1.0, opd_kl_coef=0.0, calculate_per_token_loss=False,
        qkv_format="thd", use_opsm=False, advantage_estimator="grpo", eps_clip=0.2,
        eps_clip_high=0.28, get_mismatch_metrics=False, use_tis=False,
        custom_pg_loss_reducer_function_path=None, entropy_coef=0.0, use_kl_loss=False)

    def tensor_hash(values):
        h = hashlib.sha256()
        for value in values:
            array = value.detach().cpu().contiguous().numpy()
            h.update(str((array.shape, str(array.dtype))).encode())
            h.update(array.tobytes())
        return h.hexdigest()

    report = {"implementation": args.implementation,
              "teacher_sidecar_sha256": hashlib.sha256(args.teacher_sidecar.read_bytes()).hexdigest(),
              "boundaries": ["Tiny CPU actor and fixed inputs, not the historical language model.",
                             "Original teacher K16 rows; support IDs remapped to a 16-value probe vocabulary.",
                             "Only forward/distributed plumbing substituted; real reducer and policy objective.",
                             "No original actor probabilities, optimizer state or RNG state reconstructed."],
              "cases": {}}
    cases = {"rl": ["rl", "rl"], "opd": ["opd", "opd"], "skip": ["rl", "rl"],
             "mixed": ["rl", "opd"], "rl_skip": ["rl", "rl"], "masked_opd": ["opd", "opd"]}
    for case, loss_types in cases.items():
        torch.manual_seed(1729)
        model = torch.nn.Linear(5, 16)
        x = torch.randn(2 * length, 5)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0)
        initial = [p.detach().clone() for p in model.parameters()]
        frozen = sampled_log_probs(model(x))[1]["log_probs"]
        masks = [torch.ones(length) for _ in lengths]
        if case == "skip":
            masks = [torch.zeros(length) for _ in lengths]
        if case == "rl_skip":
            masks[1].zero_()
        if case == "masked_opd":
            masks[0][::2] = 0
            masks[1][1::2] = 0
        batch = {
            "response_lengths": lengths, "total_lengths": [length + 1] * 2,
            "unconcat_tokens": tokens, "loss_types": loss_types, "loss_masks": masks,
            "advantages": [torch.linspace(-0.8, 0.7, length) if kind == "rl" else torch.zeros(length)
                           for kind in loss_types],
            "log_probs": [v.detach().clone() for v in frozen],
            "rollout_log_probs": [v.detach().clone() for v in frozen],
            "teacher_log_probs": [teacher_sampled.clone() for _ in lengths],
            "teacher_logprob_masks": [torch.ones(length) for _ in lengths],
            "opd_topk_token_ids": support,
            "opd_topk_teacher_log_probs": [teacher.clone() for _ in lengths],
            "opd_topk_masks": [torch.ones_like(teacher) for _ in lengths],
            "opd_weights": [1.0 if kind == "opd" else 0.0 for kind in loss_types],
        }
        saved_advantages = tensor_hash(batch["advantages"])
        steps = []
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            reducer = plumbing.get_sum_of_sample_mean(
                batch["total_lengths"], lengths, masks, False, "thd")
            loss, metrics = objective.policy_loss_function(config, batch, model(x), reducer)
            assert torch.isfinite(loss)
            assert tensor_hash(batch["advantages"]) == saved_advantages
            loss.backward()
            gradients = [p.grad for p in model.parameters()]
            assert all(g is not None and torch.isfinite(g).all() for g in gradients)
            gradient_max = max(g.abs().max().item() for g in gradients)
            gradient_hash = tensor_hash(gradients)
            optimizer.step()
            changed = max((p - start).abs().max().item() for p, start in zip(model.parameters(), initial))
            if case == "skip":
                assert gradient_max == 0 and changed == 0
            else:
                assert gradient_max > 0 and changed > 0
            states = [value for state in optimizer.state.values() for _, value in sorted(state.items())
                      if isinstance(value, torch.Tensor)]
            steps.append({"loss": loss.item(), "metrics": {k: v.item() for k, v in metrics.items()},
                          "gradient_max": gradient_max, "parameter_delta_max": changed,
                          "gradient_sha256": gradient_hash,
                          "parameters_sha256": tensor_hash(list(model.parameters())),
                          "optimizer_sha256": tensor_hash(states)})
        report["cases"][case] = steps
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"cases": len(report["cases"]), "optimizer_steps_per_case": 3}))


if __name__ == "__main__":
    main()
