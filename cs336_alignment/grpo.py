from __future__ import annotations

from typing import Callable, Literal

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    all_input_ids = []
    all_response_masks = []
    all_lengths = []

    for prompt_str, output_str in zip(prompt_strs, output_strs):
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        output_ids = tokenizer.encode(output_str, add_special_tokens=False)
        combined_ids = prompt_ids + output_ids

        all_input_ids.append(combined_ids)
        all_lengths.append(len(combined_ids))
        all_response_masks.append([0] * len(prompt_ids) + [1] * len(output_ids))

    max_len = max(all_lengths)
    batch_size = len(prompt_strs)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    padded_input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long)
    padded_masks = torch.zeros((batch_size, max_len), dtype=torch.long)

    for i, (ids, mask) in enumerate(zip(all_input_ids, all_response_masks)):
        length = len(ids)
        padded_input_ids[i, :length] = torch.tensor(ids, dtype=torch.long)
        padded_masks[i, :length] = torch.tensor(mask, dtype=torch.long)

    return {
        "input_ids": padded_input_ids[:, :-1],
        "labels": padded_input_ids[:, 1:].clone(),
        "response_mask": padded_masks[:, 1:],
    }


def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    logsumexp = torch.logsumexp(logits, dim=-1)
    probs = F.softmax(logits, dim=-1)
    expected_logits = torch.sum(probs * logits, dim=-1)
    return logsumexp - expected_logits


def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False,
) -> dict[str, torch.Tensor]:
    logits = model(input_ids).logits
    log_probs_all = F.log_softmax(logits, dim=-1)
    log_probs = torch.gather(log_probs_all, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)

    result = {"log_probs": log_probs}
    if return_token_entropy:
        result["token_entropy"] = compute_entropy(logits)
    return result


def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    raw_rewards = []
    format_rewards = []
    answer_rewards = []

    for response, ground_truth in zip(rollout_responses, repeated_ground_truths):
        scores = reward_fn(response, ground_truth)
        raw_rewards.append(scores["reward"])
        format_rewards.append(scores["format_reward"])
        answer_rewards.append(scores["answer_reward"])

    raw_rewards_tensor = torch.tensor(raw_rewards, dtype=torch.float32)
    format_rewards_tensor = torch.tensor(format_rewards, dtype=torch.float32)
    answer_rewards_tensor = torch.tensor(answer_rewards, dtype=torch.float32)

    metadata = {
        "mean_reward": raw_rewards_tensor.mean().item(),
        "mean_format_reward": format_rewards_tensor.mean().item(),
        "mean_answer_reward": answer_rewards_tensor.mean().item(),
    }
    return raw_rewards_tensor, metadata


def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean", "mean_floor"] = "std",
    advantage_mean_floor: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    if baseline not in ["mean", "none"]:
        raise NotImplementedError(f"Baseline '{baseline}' is not implemented yet.")
    if advantage_normalizer not in ["std", "none", "mean", "mean_floor"]:
        raise NotImplementedError(f"Normalizer '{advantage_normalizer}' is not implemented yet.")
    if raw_rewards.numel() % group_size != 0:
        raise ValueError("raw_rewards length must be divisible by group_size.")

    grouped_rewards = raw_rewards.view(-1, group_size)
    advantages = grouped_rewards.clone()

    if baseline == "mean":
        group_means = grouped_rewards.mean(dim=1, keepdim=True)
        advantages = advantages - group_means

    if advantage_normalizer == "std":
        group_stds = grouped_rewards.std(dim=1, keepdim=True)
        advantages = advantages / (group_stds + advantage_eps)
    elif advantage_normalizer == "mean":
        group_means = grouped_rewards.mean(dim=1, keepdim=True)
        advantages = advantages / (group_means + advantage_eps)
    elif advantage_normalizer == "mean_floor":
        group_means = grouped_rewards.mean(dim=1, keepdim=True)
        floor = 1.0 / group_size if advantage_mean_floor is None else advantage_mean_floor
        advantages = advantages / (group_means.clamp_min(floor) + advantage_eps)

    advantages = advantages.view(-1)
    metadata = {
        "raw_reward_mean": raw_rewards.mean().item(),
        "raw_reward_std": raw_rewards.std().item(),
        "raw_reward_max": raw_rewards.max().item(),
        "raw_reward_min": raw_rewards.min().item(),
        "advantage_mean": advantages.mean().item(),
        "advantage_std": advantages.std().item(),
        "advantage_mean_floor": float(advantage_mean_floor or 0.0),
    }
    return advantages, metadata


def _advantages_as_column(
    raw_rewards_or_advantages: torch.Tensor,
    reference: torch.Tensor,
) -> torch.Tensor:
    advantages = raw_rewards_or_advantages.to(device=reference.device, dtype=reference.dtype)
    if advantages.ndim == 1:
        return advantages[:, None]
    if advantages.ndim == 2 and advantages.shape[1] == 1:
        return advantages
    raise ValueError("raw_rewards_or_advantages must have shape (batch_size,) or (batch_size, 1).")


def _masked_mean(value: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return value.mean()
    mask = mask.to(device=value.device, dtype=value.dtype)
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    advantages = _advantages_as_column(raw_rewards_or_advantages, policy_log_probs)

    if importance_reweighting_method == "none":
        return -advantages * policy_log_probs, {}

    if old_log_probs is None:
        raise ValueError("old_log_probs is required for off-policy importance reweighting.")
    old_log_probs = old_log_probs.to(device=policy_log_probs.device, dtype=policy_log_probs.dtype)
    log_ratio = policy_log_probs - old_log_probs

    if importance_reweighting_method == "noclip":
        ratio = torch.exp(log_ratio)
        return -advantages * ratio, {
            "mean_importance_ratio": _masked_mean(ratio.detach(), response_mask),
        }

    if cliprange is None:
        raise ValueError("cliprange is required for clipped importance reweighting.")

    if importance_reweighting_method == "grpo":
        ratio = torch.exp(log_ratio)
    elif importance_reweighting_method == "gspo":
        if response_mask is None:
            raise ValueError("response_mask is required for GSPO sequence-level reweighting.")
        mask = response_mask.to(device=policy_log_probs.device, dtype=policy_log_probs.dtype)
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        sequence_log_ratio = (log_ratio * mask).sum(dim=1, keepdim=True) / denom
        ratio = torch.exp(sequence_log_ratio).expand_as(policy_log_probs)
    else:
        raise NotImplementedError(f"Unknown importance reweighting method: {importance_reweighting_method}")

    clipped_ratio = ratio.clamp(1.0 - cliprange, 1.0 + cliprange)
    unclipped_objective = advantages * ratio
    clipped_objective = advantages * clipped_ratio
    objective = torch.minimum(unclipped_objective, clipped_objective)
    clipped = objective != unclipped_objective

    return -objective, {
        "clip_fraction": _masked_mean(clipped.to(policy_log_probs.dtype), response_mask).detach(),
        "mean_importance_ratio": _masked_mean(ratio.detach(), response_mask),
    }


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    mask = mask.to(device=per_token_policy_gradient_loss.device, dtype=per_token_policy_gradient_loss.dtype)
    masked_loss = per_token_policy_gradient_loss * mask

    if loss_normalization == "sequence":
        tokens_per_sequence = mask.sum(dim=1).clamp_min(1.0)
        return (masked_loss.sum(dim=1) / tokens_per_sequence).mean()

    if loss_normalization == "constant":
        if normalization_constant is None:
            raise ValueError("normalization_constant is required when loss_normalization='constant'.")
        return masked_loss.sum() / normalization_constant

    raise NotImplementedError(f"Unknown loss normalization: {loss_normalization}")


def grpo_train_step(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean", "mean_floor"] = "std",
    advantage_mean_floor: float | None = None,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be positive.")

    device = next(model.parameters()).device
    model.train()
    optimizer.zero_grad(set_to_none=True)

    raw_rewards, reward_metadata = compute_rollout_rewards(
        reward_fn=reward_fn,
        rollout_responses=rollout_responses,
        repeated_ground_truths=repeated_ground_truths,
    )
    advantages, advantage_metadata = compute_group_normalized_rewards(
        raw_rewards=raw_rewards,
        group_size=group_size,
        baseline=baseline,
        advantage_eps=advantage_eps,
        advantage_normalizer=advantage_normalizer,
        advantage_mean_floor=advantage_mean_floor,
    )

    tokenized = tokenize_prompt_and_output(
        prompt_strs=repeated_prompts,
        output_strs=rollout_responses,
        tokenizer=tokenizer,
    )
    input_ids = tokenized["input_ids"].to(device)
    labels = tokenized["labels"].to(device)
    response_mask = tokenized["response_mask"].to(device)
    advantages = advantages.to(device)
    if old_log_probs is not None:
        old_log_probs = old_log_probs.to(device)

    batch_size = input_ids.shape[0]
    microbatch_size = (batch_size + gradient_accumulation_steps - 1) // gradient_accumulation_steps
    total_loss = torch.zeros((), device=device)
    loss_metadata: dict[str, torch.Tensor] = {}
    token_entropy_sum = torch.zeros((), device=device)
    token_entropy_tokens = torch.zeros((), device=device)

    for start in range(0, batch_size, microbatch_size):
        end = min(start + microbatch_size, batch_size)
        model_output = get_response_log_probs(
            model=model,
            input_ids=input_ids[start:end],
            labels=labels[start:end],
            return_token_entropy=True,
        )
        microbatch_old_log_probs = old_log_probs[start:end] if old_log_probs is not None else None
        per_token_loss, loss_metadata = compute_policy_gradient_loss(
            raw_rewards_or_advantages=advantages[start:end],
            policy_log_probs=model_output["log_probs"],
            importance_reweighting_method=importance_reweighting_method,
            old_log_probs=microbatch_old_log_probs,
            cliprange=cliprange,
            response_mask=response_mask[start:end],
        )
        microbatch_loss = aggregate_loss_across_microbatch(
            per_token_policy_gradient_loss=per_token_loss,
            mask=response_mask[start:end],
            loss_normalization=loss_normalization,
            normalization_constant=normalization_constant,
        )
        if loss_normalization == "sequence":
            backward_loss = microbatch_loss * ((end - start) / batch_size)
        else:
            backward_loss = microbatch_loss
        backward_loss.backward()
        total_loss = total_loss + backward_loss.detach()

        token_entropy = model_output["token_entropy"]
        token_entropy_sum = token_entropy_sum + (token_entropy * response_mask[start:end]).sum().detach()
        token_entropy_tokens = token_entropy_tokens + response_mask[start:end].sum().detach()

    metadata: dict[str, torch.Tensor | float] = {
        **reward_metadata,
        **advantage_metadata,
        **loss_metadata,
    }
    metadata["token_entropy"] = token_entropy_sum / token_entropy_tokens.clamp_min(1)
    if max_grad_norm is not None:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        metadata["grad_norm"] = grad_norm.detach()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    return total_loss.detach().cpu(), metadata
