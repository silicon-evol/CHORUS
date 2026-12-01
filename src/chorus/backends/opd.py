"""OPD advantage transforms; shared with the patched training backend."""
from argparse import Namespace
import torch
from slime.utils.types import RolloutBatch
from chorus.opd import vopd_topk_statistics


def apply_opd_kl_to_advantages(
    args: Namespace,
    rollout_data: RolloutBatch,
    advantages: list[torch.Tensor],
    student_log_probs: list[torch.Tensor] | None,
) -> None:
    """Apply reverse-KL OPD as a token-level policy-gradient signal.

    Teacher log-probs are computed on the *student sampled tokens*.  For OPD
    relay samples the task reward is zeroed upstream, so this penalty is the only
    advantage signal when the gate passes.
    """

    if student_log_probs is None:
        return

    teacher_log_probs = rollout_data.get("teacher_log_probs")
    if teacher_log_probs is None:
        raise ValueError("OPD requires teacher_log_probs, but they are missing.")

    device = student_log_probs[0].device
    teacher_log_probs = [t.to(device=device) for t in teacher_log_probs]
    teacher_masks = rollout_data.get("teacher_logprob_masks")
    if teacher_masks is None:
        teacher_masks = [torch.ones_like(t, dtype=torch.float32, device=device) for t in teacher_log_probs]
    else:
        teacher_masks = [m.to(device=device, dtype=torch.float32) for m in teacher_masks]

    default_coef = float(getattr(args, "opd_lambda", getattr(args, "opd_kl_coef", 0.0)) or 0.0)
    opd_weights = rollout_data.get("opd_weights") or [default_coef] * len(student_log_probs)

    reverse_kls = []
    for i, adv in enumerate(advantages):
        coef = float(opd_weights[i]) if i < len(opd_weights) else default_coef
        reverse_kl = (student_log_probs[i] - teacher_log_probs[i]) * teacher_masks[i]
        advantages[i] = adv - coef * reverse_kl
        reverse_kls.append(reverse_kl)

    rollout_data["opd_reverse_kl"] = reverse_kls



def _opd_algorithm(args: Namespace) -> str:
    return str(getattr(args, "opd_algorithm", "vopd_topk") or "vopd_topk")



@torch.no_grad()
def apply_vopd_topk_to_advantages(
    args: Namespace,
    rollout_data: RolloutBatch,
    advantages: list[torch.Tensor],
    student_topk_log_probs: list[torch.Tensor] | None = None,
) -> None:
    """Apply sampled-token OPD with a detached normalized top-k baseline.

    This is the vOPD estimator.  The sampled-token term supplies the unbiased
    OPD policy-gradient signal; the support-normalized top-k KL is only a
    control variate and never receives a policy gradient.
    """

    rollout_log_probs = rollout_data.get("rollout_log_probs")
    teacher_log_probs = rollout_data.get("teacher_log_probs")
    # Keep rollout SGLang on its IDs-only fast path. vOPD obtains the student
    # probabilities from the already-required actor forward below, where they
    # are detached before becoming a control-variate baseline.
    student_topk = student_topk_log_probs
    if student_topk is None:
        student_topk = rollout_data.get("opd_topk_student_log_probs")
    teacher_topk = rollout_data.get("opd_topk_teacher_log_probs")
    topk_masks = rollout_data.get("opd_topk_masks")
    loss_types = rollout_data.get("loss_types") or []
    if any(value is None for value in (rollout_log_probs, teacher_log_probs, student_topk, teacher_topk, topk_masks)):
        raise ValueError("vOPD requires rollout sampled log-probs and complete student/teacher top-k tensors.")

    teacher_masks = rollout_data.get("teacher_logprob_masks")
    default_coef = float(getattr(args, "opd_lambda", getattr(args, "opd_kl_coef", 0.0)) or 0.0)
    opd_weights = rollout_data.get("opd_weights") or [default_coef] * len(advantages)
    sampled_kls: list[torch.Tensor] = []
    baseline_kls: list[torch.Tensor] = []
    centered_kls: list[torch.Tensor] = []

    for i, advantage in enumerate(advantages):
        if i >= len(loss_types) or loss_types[i] != "opd":
            sampled_kls.append(torch.zeros_like(advantage, dtype=torch.float32))
            baseline_kls.append(torch.zeros_like(advantage, dtype=torch.float32))
            centered_kls.append(torch.zeros_like(advantage, dtype=torch.float32))
            continue

        rollout_lp = rollout_log_probs[i].to(device=advantage.device, dtype=torch.float32)
        teacher_lp = teacher_log_probs[i].to(device=advantage.device, dtype=torch.float32)
        if rollout_lp.shape != teacher_lp.shape or rollout_lp.shape != advantage.shape:
            raise ValueError(
                f"vOPD sampled log-prob shape mismatch sample={i}: "
                f"rollout={tuple(rollout_lp.shape)} teacher={tuple(teacher_lp.shape)} "
                f"advantage={tuple(advantage.shape)}"
            )
        if teacher_masks is None:
            teacher_valid = torch.ones_like(rollout_lp, dtype=torch.bool)
        else:
            teacher_valid = teacher_masks[i].to(device=advantage.device, dtype=torch.bool)
            if teacher_valid.shape != rollout_lp.shape:
                raise ValueError(
                    f"vOPD sampled mask shape mismatch sample={i}: "
                    f"mask={tuple(teacher_valid.shape)} expected={tuple(rollout_lp.shape)}"
                )
        stats = vopd_topk_statistics(
            student_topk[i].to(device=advantage.device),
            teacher_topk[i].to(device=advantage.device),
            topk_masks[i].to(device=advantage.device),
            validate=False,
        )
        baseline_kl = stats["baseline_kl"]
        if baseline_kl.shape != rollout_lp.shape:
            raise ValueError(
                f"vOPD baseline shape mismatch sample={i}: "
                f"baseline={tuple(baseline_kl.shape)} expected={tuple(rollout_lp.shape)}"
            )
        sampled_kl = rollout_lp - teacher_lp
        centered_kl = sampled_kl - baseline_kl
        coef = float(opd_weights[i]) if i < len(opd_weights) else default_coef
        advantages[i] = (advantage.to(dtype=torch.float32) - coef * centered_kl).to(dtype=advantage.dtype)
        sampled_kls.append(sampled_kl)
        baseline_kls.append(baseline_kl)
        centered_kls.append(centered_kl)

    rollout_data["opd_vopd_sampled_kl"] = sampled_kls
    rollout_data["opd_vopd_baseline_kl"] = baseline_kls
    rollout_data["opd_vopd_centered_kl"] = centered_kls
