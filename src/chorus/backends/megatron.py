"""CHORUS policy objective with Slime tensor/distributed plumbing."""
from argparse import Namespace
from collections.abc import Callable
import torch
from slime.utils.misc import load_function
from slime.utils.types import RolloutBatch
from slime.utils.ppo_utils import compute_approx_kl, compute_gspo_kl, compute_opsm_mask
from slime.backends.megatron_utils.cp_utils import all_gather_with_cp
from chorus.opd import vopd_topk_statistics
from .opd import _opd_algorithm, apply_vopd_topk_to_advantages


def policy_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute policy loss (PPO/GSPO) and metrics.

    Computes current log-probabilities and entropy from model logits, then
    calculates PPO-style clipped policy gradient loss. For GSPO, gathers
    full sequences via context-parallel all-gather before computing per-sample
    KL. Optionally applies TIS (Truncated Importance Sampling) correction and
    adds KL loss term if configured.

    Args:
        args: Configuration controlling advantage estimator, clipping thresholds,
            entropy/KL coefficients, and TIS settings.
        batch: Mini-batch containing "advantages", "log_probs" (old policy),
            "unconcat_tokens", "response_lengths", "total_lengths", "loss_masks",
            and optionally "ref_log_probs" and "rollout_log_probs".
        logits: Policy logits with shape `[1, T, V]`.
        sum_of_sample_mean: Reduction function that averages per-sample values.

    Returns:
        Tuple of `(loss, metrics)` where `loss` is a scalar tensor and `metrics`
        is a dict containing detached scalars: "loss", "pg_loss",
        "entropy_loss", "pg_clipfrac", "ppo_kl". Additional keys "kl_loss",
        "tis", "ois", "tis_clipfrac" are included when the respective features
        are enabled.
    """
    from slime.backends.megatron_utils.loss import (
        get_log_probs_and_entropy, get_topk_log_probs, vanilla_tis_function,
        get_sum_of_sample_mean, compute_policy_loss,
    )
    response_lengths = batch["response_lengths"]
    total_lengths = batch["total_lengths"]
    max_seq_lens = batch.get("max_seq_lens", None)

    loss_types = batch.get("loss_types") or ["rl"] * len(response_lengths)
    base_loss_masks = batch["loss_masks"]
    has_opd_samples = any(loss_type == "opd" for loss_type in loss_types)
    has_topk_opd = (
        has_opd_samples
        and batch.get("opd_topk_token_ids") is not None
        and batch.get("opd_topk_teacher_log_probs") is not None
    )
    has_vopd_topk = has_topk_opd and _opd_algorithm(args) == "vopd_topk"
    has_legacy_topk_opd = has_topk_opd and _opd_algorithm(args) == "legacy_topk_kl"
    if has_vopd_topk and batch.get("rollout_log_probs") is None:
        raise ValueError("vOPD requires rollout_log_probs as the frozen behavior-policy log-probs.")
    old_log_probs = batch["rollout_log_probs"] if (args.use_rollout_logprobs or has_vopd_topk) else batch["log_probs"]
    rl_loss_masks = [
        loss_mask if loss_type == "rl" else torch.zeros_like(loss_mask)
        for loss_mask, loss_type in zip(base_loss_masks, loss_types, strict=False)
    ]
    opd_loss_masks = [
        loss_mask if loss_type == "opd" else torch.zeros_like(loss_mask)
        for loss_mask, loss_type in zip(base_loss_masks, loss_types, strict=False)
    ]
    rl_sum_of_sample_mean = (
        get_sum_of_sample_mean(
            total_lengths,
            response_lengths,
            rl_loss_masks,
            args.calculate_per_token_loss,
            args.qkv_format,
            max_seq_lens,
        )
        if has_opd_samples
        else sum_of_sample_mean
    )
    opd_sum_of_sample_mean = get_sum_of_sample_mean(
        total_lengths,
        response_lengths,
        opd_loss_masks,
        args.calculate_per_token_loss,
        args.qkv_format,
        max_seq_lens,
    )

    _, log_probs_and_entropy = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        with_entropy=True,
        max_seq_lens=max_seq_lens,
    )

    log_probs_by_sample = log_probs_and_entropy["log_probs"]
    log_probs = log_probs_by_sample
    topk_log_probs = None
    vopd_advantages: list[torch.Tensor] | None = None
    if has_vopd_topk:
        # This is a detached control variate, never a vocabulary-level loss.
        # The helper uses one logsumexp + gather over the rollout-provided
        # support, preserving the IDs-only SGLang rollout optimization.
        with torch.no_grad():
            topk_log_probs = get_topk_log_probs(
                logits,
                args=args,
                unconcat_tokens=batch["unconcat_tokens"],
                total_lengths=total_lengths,
                response_lengths=response_lengths,
                topk_token_ids=batch["opd_topk_token_ids"],
                max_seq_lens=max_seq_lens,
            )
        # policy_loss_function can run repeatedly for PPO minibatches/epochs.
        # Never mutate the stored rollout advantages here, or the same control
        # variate would be cumulatively applied on later passes.
        vopd_advantages = [advantage.clone() for advantage in batch["advantages"]]
        apply_vopd_topk_to_advantages(
            args=args,
            rollout_data=batch,
            advantages=vopd_advantages,
            student_topk_log_probs=topk_log_probs,
        )
    elif has_legacy_topk_opd:
        topk_log_probs = get_topk_log_probs(
            logits,
            args=args,
            unconcat_tokens=batch["unconcat_tokens"],
            total_lengths=total_lengths,
            response_lengths=response_lengths,
            topk_token_ids=batch["opd_topk_token_ids"],
            max_seq_lens=max_seq_lens,
        )

    # Pre-gather log probs if needed by OPSM or GSPO to avoid duplicate gathering
    need_full_log_probs = args.use_opsm or args.advantage_estimator == "gspo"

    full_log_probs = None
    full_old_log_probs = None
    if need_full_log_probs:
        full_log_probs = [
            all_gather_with_cp(log_prob, total_length, response_length)
            for log_prob, total_length, response_length in zip(
                log_probs, total_lengths, response_lengths, strict=False
            )
        ]
        full_old_log_probs = [
            all_gather_with_cp(old_log_prob, total_length, response_length)
            for old_log_prob, total_length, response_length in zip(
                old_log_probs, total_lengths, response_lengths, strict=False
            )
        ]

    # Compute OPSM mask if enabled
    if args.use_opsm:
        opsm_mask, opsm_clipfrac = compute_opsm_mask(
            args=args,
            full_log_probs=full_log_probs,
            full_old_log_probs=full_old_log_probs,
            advantages=vopd_advantages if vopd_advantages is not None else batch["advantages"],
            loss_masks=rl_loss_masks if has_opd_samples else batch["loss_masks"],
        )

    # Compute KL divergence (GSPO uses sequence-level KL, others use per-token KL)
    if args.advantage_estimator == "gspo":
        ppo_kl = compute_gspo_kl(
            full_log_probs=full_log_probs,
            full_old_log_probs=full_old_log_probs,
            local_log_probs=log_probs,
            loss_masks=rl_loss_masks if has_opd_samples else batch["loss_masks"],
        )
        old_log_probs = torch.cat(old_log_probs, dim=0)
        log_probs = torch.cat(log_probs, dim=0)
    else:
        old_log_probs = torch.cat(old_log_probs, dim=0)
        log_probs = torch.cat(log_probs, dim=0)
        ppo_kl = old_log_probs - log_probs

    advantages_by_sample = vopd_advantages if vopd_advantages is not None else batch["advantages"]
    advantages = torch.cat(advantages_by_sample, dim=0)
    pg_loss, pg_clipfrac = compute_policy_loss(ppo_kl, advantages, args.eps_clip, args.eps_clip_high)

    if args.use_opsm:
        pg_loss = pg_loss * opsm_mask

    # Apply off-policy correction using importance sampling if enabled
    if args.get_mismatch_metrics or args.use_tis:
        # NOTE:
        # `tis_func` may apply rejection-sampling style masking (RS) and return `modified_response_masks`.
        # We rebuild `sum_of_sample_mean` with those masks to correct denominators for loss/backprop.
        #
        # However, mismatch/TIS/RS metrics (e.g., "truncate_fraction") are often defined over the
        # *pre-RS* valid tokens. If we aggregate metrics with `modified_response_masks`, the rejected
        # tokens are excluded from the denominator and the metric can be artificially driven to 0.
        # Keep a copy of the original reducer (based on `batch["loss_masks"]`) for metric aggregation.
        sum_of_sample_mean_for_mismatch_metrics = rl_sum_of_sample_mean

        assert "rollout_log_probs" in batch, "rollout_log_probs must be provided for TIS"

        ois = (-ppo_kl).exp()
        tis_kwargs = {
            "args": args,
            "pg_loss": pg_loss,
            "train_log_probs": batch["log_probs"],
            "rollout_log_probs": batch["rollout_log_probs"],
            "loss_masks": rl_loss_masks if has_opd_samples else batch["loss_masks"],
            "total_lengths": total_lengths,
            "response_lengths": response_lengths,
        }

        if args.custom_tis_function_path is not None:
            tis_func = load_function(args.custom_tis_function_path)
        else:
            tis_func = vanilla_tis_function
        pg_loss, modified_response_masks, tis_metrics = tis_func(**tis_kwargs)

        # [decouple IS and rejection] Rebuild sum_of_sample_mean with modified_response_masks for denominator correction
        # modified_response_masks will be sliced with cp in get_sum_of_sample_mean
        sum_of_sample_mean = get_sum_of_sample_mean(
            total_lengths,
            response_lengths,
            modified_response_masks,
            args.calculate_per_token_loss,
            args.qkv_format,
            max_seq_lens,
        )

    pg_loss_tokens = pg_loss

    # Determine pg_loss reducer: use custom if specified, otherwise default
    if getattr(args, "custom_pg_loss_reducer_function_path", None) is not None:
        custom_pg_loss_reducer_func = load_function(args.custom_pg_loss_reducer_function_path)
        # Determine which loss_masks to use for pg_loss reducer
        pg_loss_masks = (
            modified_response_masks
            if (args.get_mismatch_metrics or args.use_tis)
            else (rl_loss_masks if has_opd_samples else batch["loss_masks"])
        )
        pg_loss_reducer = custom_pg_loss_reducer_func(
            total_lengths, response_lengths, pg_loss_masks, args.calculate_per_token_loss
        )
    else:
        pg_loss_reducer = rl_sum_of_sample_mean

    pg_loss = pg_loss_reducer(pg_loss_tokens)
    pg_clipfrac = rl_sum_of_sample_mean(pg_clipfrac)
    ppo_kl = rl_sum_of_sample_mean(ppo_kl)

    # entropy loss applies to RL tokens only in mixed OPD/RL batches.
    entropy = log_probs_and_entropy["entropy"]
    entropy = torch.cat(entropy, dim=0)
    entropy_loss = rl_sum_of_sample_mean(entropy)

    opd_loss = log_probs.new_tensor(0.0)
    opd_sampled_kl = None
    opd_teacher_logprob_coverage = None
    opd_topk_kl = None
    opd_topk_mass = None
    opd_topk_teacher_coverage = None
    opd_vopd_sampled_kl = None
    opd_vopd_baseline_kl = None
    opd_vopd_centered_kl = None
    opd_vopd_advantage = None
    opd_student_support_mass = None
    opd_teacher_support_mass = None
    opd_vopd_support_coverage = None
    if has_opd_samples:
        if has_legacy_topk_opd and topk_log_probs is not None:
            default_opd_weight = float(getattr(args, "opd_lambda", 1.0) or 0.0)
            opd_weights = batch.get("opd_weights") or [default_opd_weight] * len(response_lengths)
            token_kls = []
            token_losses = []
            token_masses = []
            token_coverages = []
            for i, student_topk in enumerate(topk_log_probs):
                teacher_topk = batch["opd_topk_teacher_log_probs"][i].to(
                    device=log_probs.device, dtype=log_probs.dtype
                )
                topk_mask = batch["opd_topk_masks"][i].to(device=log_probs.device, dtype=log_probs.dtype)
                if student_topk.shape != teacher_topk.shape or student_topk.shape != topk_mask.shape:
                    raise ValueError(
                        f"OPD top-k shape mismatch sample={i}: "
                        f"student={tuple(student_topk.shape)} teacher={tuple(teacher_topk.shape)} "
                        f"mask={tuple(topk_mask.shape)}"
                    )
                student_prob = student_topk.exp()
                token_kl = (student_prob * (student_topk - teacher_topk) * topk_mask).sum(dim=-1)
                coef = float(opd_weights[i]) if i < len(opd_weights) else default_opd_weight
                token_kls.append(token_kl)
                token_losses.append(coef * token_kl)
                token_masses.append((student_prob * topk_mask).sum(dim=-1))
                token_coverages.append(topk_mask.mean(dim=-1))
            opd_loss = opd_sum_of_sample_mean(torch.cat(token_losses, dim=0))
            opd_topk_kl = opd_sum_of_sample_mean(torch.cat(token_kls, dim=0))
            opd_topk_mass = opd_sum_of_sample_mean(torch.cat(token_masses, dim=0))
            opd_topk_teacher_coverage = opd_sum_of_sample_mean(torch.cat(token_coverages, dim=0))
        else:
            opd_loss = opd_sum_of_sample_mean(pg_loss_tokens)

            if has_vopd_topk:
                if (
                    batch.get("rollout_log_probs") is None
                    or batch.get("teacher_log_probs") is None
                    or batch.get("opd_topk_teacher_log_probs") is None
                    or batch.get("opd_topk_masks") is None
                    or topk_log_probs is None
                ):
                    raise ValueError("vOPD batch is missing frozen sampled or top-k teacher log-probs.")

                sampled_values = []
                baseline_values = []
                centered_values = []
                advantage_values = []
                student_mass_values = []
                teacher_mass_values = []
                support_coverage_values = []
                teacher_coverage_values = []
                for i, loss_type in enumerate(loss_types):
                    zeros = torch.zeros_like(log_probs_by_sample[i], dtype=torch.float32)
                    if loss_type != "opd":
                        sampled_values.append(zeros)
                        baseline_values.append(zeros)
                        centered_values.append(zeros)
                        advantage_values.append(zeros)
                        student_mass_values.append(zeros)
                        teacher_mass_values.append(zeros)
                        support_coverage_values.append(zeros)
                        teacher_coverage_values.append(zeros)
                        continue

                    rollout_lp = batch["rollout_log_probs"][i].to(device=log_probs.device, dtype=torch.float32)
                    teacher_lp = batch["teacher_log_probs"][i].to(device=log_probs.device, dtype=torch.float32)
                    if rollout_lp.shape != teacher_lp.shape or rollout_lp.shape != log_probs_by_sample[i].shape:
                        raise ValueError(
                            f"vOPD sampled log-prob shape mismatch sample={i}: "
                            f"rollout={tuple(rollout_lp.shape)} teacher={tuple(teacher_lp.shape)} "
                            f"expected={tuple(log_probs_by_sample[i].shape)}"
                        )
                    if batch.get("teacher_logprob_masks") is None:
                        teacher_valid = torch.ones_like(rollout_lp, dtype=torch.bool)
                    else:
                        teacher_valid = batch["teacher_logprob_masks"][i].to(device=log_probs.device, dtype=torch.bool)
                    if teacher_valid.shape != rollout_lp.shape:
                        raise ValueError(f"vOPD requires a complete sampled teacher log-prob mask for sample={i}")
                    topk_stats = vopd_topk_statistics(
                        topk_log_probs[i].to(device=log_probs.device),
                        batch["opd_topk_teacher_log_probs"][i].to(device=log_probs.device),
                        batch["opd_topk_masks"][i].to(device=log_probs.device),
                        validate=False,
                    )
                    if topk_stats["baseline_kl"].shape != rollout_lp.shape:
                        raise ValueError(f"vOPD requires complete finite top-k support for sample={i}")

                    sampled_kl = rollout_lp - teacher_lp
                    baseline_kl = topk_stats["baseline_kl"]
                    sampled_values.append(sampled_kl)
                    baseline_values.append(baseline_kl)
                    centered_values.append(sampled_kl - baseline_kl)
                    advantage_values.append(advantages_by_sample[i].to(device=log_probs.device, dtype=torch.float32))
                    student_mass_values.append(topk_stats["student_support_mass"])
                    teacher_mass_values.append(topk_stats["teacher_support_mass"])
                    support_coverage_values.append(topk_stats["support_coverage"])
                    teacher_coverage_values.append(teacher_valid.to(dtype=torch.float32))

                opd_vopd_sampled_kl = opd_sum_of_sample_mean(torch.cat(sampled_values, dim=0))
                opd_vopd_baseline_kl = opd_sum_of_sample_mean(torch.cat(baseline_values, dim=0))
                opd_vopd_centered_kl = opd_sum_of_sample_mean(torch.cat(centered_values, dim=0))
                opd_vopd_advantage = opd_sum_of_sample_mean(torch.cat(advantage_values, dim=0))
                opd_student_support_mass = opd_sum_of_sample_mean(torch.cat(student_mass_values, dim=0))
                opd_teacher_support_mass = opd_sum_of_sample_mean(torch.cat(teacher_mass_values, dim=0))
                opd_vopd_support_coverage = opd_sum_of_sample_mean(torch.cat(support_coverage_values, dim=0))
                opd_teacher_logprob_coverage = opd_sum_of_sample_mean(torch.cat(teacher_coverage_values, dim=0))

                # Legacy names remain populated for existing dashboards.  In
                # vOPD, opd_topk_kl is the detached control-variate baseline,
                # never a directly optimized raw truncated KL loss.
                opd_topk_kl = opd_vopd_baseline_kl
                opd_topk_mass = opd_student_support_mass
                opd_topk_teacher_coverage = opd_vopd_support_coverage
            elif batch.get("teacher_log_probs") is not None:
                teacher_log_probs = torch.cat(batch["teacher_log_probs"], dim=0).to(device=log_probs.device)
                if batch.get("teacher_logprob_masks") is not None:
                    teacher_valid = torch.cat(batch["teacher_logprob_masks"], dim=0).to(
                        device=log_probs.device, dtype=log_probs.dtype
                    )
                else:
                    teacher_valid = torch.ones_like(log_probs)
                opd_sampled_kl = opd_sum_of_sample_mean((log_probs - teacher_log_probs) * teacher_valid)
                opd_teacher_logprob_coverage = opd_sum_of_sample_mean(teacher_valid)

    loss = pg_loss + opd_loss - args.entropy_coef * entropy_loss

    if args.use_kl_loss:
        ref_log_probs = batch["ref_log_probs"]
        ref_log_probs = torch.cat(ref_log_probs, dim=0)
        importance_ratio = None
        if args.use_unbiased_kl:
            importance_ratio = torch.exp(log_probs - old_log_probs)
        kl = compute_approx_kl(
            log_probs,
            ref_log_probs,
            kl_loss_type=args.kl_loss_type,
            importance_ratio=importance_ratio,
        )
        kl_loss = rl_sum_of_sample_mean(kl)

        loss = loss + args.kl_loss_coef * kl_loss

    # make sure the gradient could backprop correctly.
    if log_probs.numel() == 0:
        loss += 0 * logits.sum()

    train_rollout_logprob_abs_diff = None
    if "rollout_log_probs" in batch and batch["rollout_log_probs"]:
        rollout_log_probs = torch.cat(batch["rollout_log_probs"], dim=0)
        train_rollout_logprob_abs_diff = rl_sum_of_sample_mean((old_log_probs - rollout_log_probs).abs())

    reported_loss = {
        "loss": loss.clone().detach(),
        "pg_loss": pg_loss.clone().detach(),
        "opd_loss": opd_loss.clone().detach(),
        "entropy_loss": entropy_loss.clone().detach(),
        "pg_clipfrac": pg_clipfrac.clone().detach(),
        "ppo_kl": ppo_kl.clone().detach(),
    }

    if train_rollout_logprob_abs_diff is not None:
        reported_loss["train_rollout_logprob_abs_diff"] = train_rollout_logprob_abs_diff.clone().detach()

    if opd_sampled_kl is not None:
        reported_loss["opd_sampled_kl"] = opd_sampled_kl.clone().detach()
    if opd_teacher_logprob_coverage is not None:
        reported_loss["opd_teacher_logprob_coverage"] = opd_teacher_logprob_coverage.clone().detach()
    if opd_vopd_sampled_kl is not None:
        reported_loss["opd_vopd_sampled_kl"] = opd_vopd_sampled_kl.clone().detach()
    if opd_vopd_baseline_kl is not None:
        reported_loss["opd_vopd_baseline_kl"] = opd_vopd_baseline_kl.clone().detach()
    if opd_vopd_centered_kl is not None:
        reported_loss["opd_vopd_centered_kl"] = opd_vopd_centered_kl.clone().detach()
    if opd_vopd_advantage is not None:
        reported_loss["opd_vopd_advantage"] = opd_vopd_advantage.clone().detach()
    if opd_student_support_mass is not None:
        reported_loss["opd_student_support_mass"] = opd_student_support_mass.clone().detach()
    if opd_teacher_support_mass is not None:
        reported_loss["opd_teacher_support_mass"] = opd_teacher_support_mass.clone().detach()
    if opd_vopd_support_coverage is not None:
        reported_loss["opd_vopd_support_coverage"] = opd_vopd_support_coverage.clone().detach()
    if opd_topk_kl is not None:
        reported_loss["opd_topk_kl"] = opd_topk_kl.clone().detach()
    if opd_topk_mass is not None:
        reported_loss["opd_topk_mass"] = opd_topk_mass.clone().detach()
    if opd_topk_teacher_coverage is not None:
        reported_loss["opd_topk_teacher_coverage"] = opd_topk_teacher_coverage.clone().detach()

    is_vopd_topk_run = (
        bool(getattr(args, "use_opd_relay", False)) and _opd_algorithm(args) == "vopd_topk"
    )
    if is_vopd_topk_run:
        # Megatron adds metric vectors from separate microbatches positionally.
        # A vOPD run can contain RL-only and mixed RL/OPD microbatches, so every
        # microbatch must expose the same zero-filled keys in the same order.
        zero_opd_metric = log_probs.new_zeros(())
        vopd_metric_keys = (
            "opd_teacher_logprob_coverage",
            "opd_vopd_sampled_kl",
            "opd_vopd_baseline_kl",
            "opd_vopd_centered_kl",
            "opd_vopd_advantage",
            "opd_student_support_mass",
            "opd_teacher_support_mass",
            "opd_vopd_support_coverage",
            "opd_topk_kl",
            "opd_topk_mass",
            "opd_topk_teacher_coverage",
        )
        ordered_vopd_metrics = {
            key: reported_loss.pop(key, zero_opd_metric) for key in vopd_metric_keys
        }
        reported_loss.update(ordered_vopd_metrics)
    elif (
        batch.get("opd_topk_token_ids") is not None
        and batch.get("opd_topk_teacher_log_probs") is not None
    ):
        # Keep the legacy top-k logging schema stable when sidecars are present
        # but no sample in this microbatch used the OPD loss.
        zero_opd_topk_metric = log_probs.new_zeros(())
        reported_loss.setdefault("opd_topk_kl", zero_opd_topk_metric)
        reported_loss.setdefault("opd_topk_mass", zero_opd_topk_metric)
        reported_loss.setdefault("opd_topk_teacher_coverage", zero_opd_topk_metric)

    if args.use_kl_loss:
        reported_loss["kl_loss"] = kl_loss.clone().detach()

    if args.get_mismatch_metrics or args.use_tis:
        # Aggregate mismatch/TIS/RS related metrics with the *pre-RS* masks.
        # See comment above where `sum_of_sample_mean_for_mismatch_metrics` is defined.
        reported_loss["ois"] = sum_of_sample_mean_for_mismatch_metrics(ois).clone().detach()
        # Assume all metrics are already cloned and detached
        for metric_key, metric_value in tis_metrics.items():
            key_name = f"{metric_key}"
            reported_loss[key_name] = sum_of_sample_mean_for_mismatch_metrics(metric_value)

    if args.use_opsm:
        reported_loss["opsm_clipfrac"] = opsm_clipfrac

    # Add OPD metrics if available
    if "opd_reverse_kl" in batch:
        opd_reverse_kl = torch.cat(batch["opd_reverse_kl"], dim=0)
        reported_loss["opd_reverse_kl"] = sum_of_sample_mean(opd_reverse_kl).clone().detach()

    return loss, reported_loss
