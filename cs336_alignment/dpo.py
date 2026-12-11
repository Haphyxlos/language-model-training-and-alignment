from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

from cs336_alignment.sft_data import DEFAULT_SFT_PROMPT_PATH, load_sft_prompt_template


def model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def format_dpo_example(
    prompt: str,
    response: str,
    prompt_path: str | Path = DEFAULT_SFT_PROMPT_PATH,
    prompt_template: str | None = None,
) -> str:
    if prompt_template is None:
        prompt_template = load_sft_prompt_template(prompt_path)
    return prompt_template.format(instruction=prompt, response=response).rstrip()


def encode_dpo_example(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    response: str,
    prompt_template: str | None = None,
    max_length: int | None = None,
) -> list[int]:
    eos_token_id = tokenizer.eos_token_id
    if eos_token_id is None:
        raise ValueError("DPO requires a tokenizer with eos_token_id.")

    text = format_dpo_example(prompt=prompt, response=response, prompt_template=prompt_template)
    token_ids = tokenizer.encode(text)
    token_ids.append(eos_token_id)
    if max_length is not None and len(token_ids) > max_length:
        token_ids = token_ids[:max_length]
        token_ids[-1] = eos_token_id
    return token_ids


def sequence_log_probability(
    model: torch.nn.Module,
    token_ids: list[int],
    device: torch.device | None = None,
) -> torch.Tensor:
    if len(token_ids) < 2:
        raise ValueError("Need at least two tokens to compute a sequence log-probability.")
    if device is None:
        device = model_device(model)

    input_ids = torch.tensor(token_ids[:-1], dtype=torch.long, device=device).unsqueeze(0)
    labels = torch.tensor(token_ids[1:], dtype=torch.long, device=device).unsqueeze(0)
    logits = model(input_ids=input_ids).logits
    log_probs = F.log_softmax(logits.float(), dim=-1)
    selected_log_probs = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    return selected_log_probs.sum()


def sequence_log_probabilities(
    model: torch.nn.Module,
    token_id_sequences: list[list[int]],
    pad_token_id: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    if not token_id_sequences:
        raise ValueError("Need at least one sequence to compute log-probabilities.")
    if any(len(token_ids) < 2 for token_ids in token_id_sequences):
        raise ValueError("Need at least two tokens per sequence to compute log-probabilities.")
    if device is None:
        device = model_device(model)

    max_input_length = max(len(token_ids) - 1 for token_ids in token_id_sequences)
    input_ids = torch.full(
        (len(token_id_sequences), max_input_length),
        fill_value=pad_token_id,
        dtype=torch.long,
        device=device,
    )
    labels = torch.full_like(input_ids, fill_value=pad_token_id)
    attention_mask = torch.zeros_like(input_ids)
    target_mask = torch.zeros_like(input_ids, dtype=torch.float32)

    for row_index, token_ids in enumerate(token_id_sequences):
        input_sequence = token_ids[:-1]
        label_sequence = token_ids[1:]
        sequence_length = len(input_sequence)
        input_ids[row_index, :sequence_length] = torch.tensor(input_sequence, dtype=torch.long, device=device)
        labels[row_index, :sequence_length] = torch.tensor(label_sequence, dtype=torch.long, device=device)
        attention_mask[row_index, :sequence_length] = 1
        target_mask[row_index, :sequence_length] = 1.0

    logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    log_probs = F.log_softmax(logits.float(), dim=-1)
    selected_log_probs = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    return (selected_log_probs * target_mask).sum(dim=-1)


def compute_dpo_stats(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
    prompt_template: str | None = None,
    max_length: int | None = None,
) -> dict[str, torch.Tensor]:
    if beta <= 0:
        raise ValueError("beta must be positive.")

    chosen_ids = encode_dpo_example(
        tokenizer=tokenizer,
        prompt=prompt,
        response=response_chosen,
        prompt_template=prompt_template,
        max_length=max_length,
    )
    rejected_ids = encode_dpo_example(
        tokenizer=tokenizer,
        prompt=prompt,
        response=response_rejected,
        prompt_template=prompt_template,
        max_length=max_length,
    )

    lm_device = model_device(lm)
    ref_device = model_device(lm_ref)

    policy_chosen_logp = sequence_log_probability(lm, chosen_ids, lm_device)
    policy_rejected_logp = sequence_log_probability(lm, rejected_ids, lm_device)

    with torch.no_grad():
        ref_chosen_logp = sequence_log_probability(lm_ref, chosen_ids, ref_device).to(lm_device)
        ref_rejected_logp = sequence_log_probability(lm_ref, rejected_ids, ref_device).to(lm_device)

    policy_log_ratio = policy_chosen_logp - policy_rejected_logp
    reference_log_ratio = ref_chosen_logp - ref_rejected_logp
    dpo_logit = beta * (policy_log_ratio - reference_log_ratio)
    loss = -F.logsigmoid(dpo_logit)

    return {
        "loss": loss,
        "dpo_logit": dpo_logit.detach(),
        "policy_chosen_logp": policy_chosen_logp.detach(),
        "policy_rejected_logp": policy_rejected_logp.detach(),
        "reference_chosen_logp": ref_chosen_logp.detach(),
        "reference_rejected_logp": ref_rejected_logp.detach(),
        "policy_log_ratio": policy_log_ratio.detach(),
        "reference_log_ratio": reference_log_ratio.detach(),
        "implicit_reward_margin": (policy_log_ratio - reference_log_ratio).detach(),
        "policy_margin": policy_log_ratio.detach(),
    }


def compute_dpo_stats_batch(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    examples: list[dict[str, Any]],
    prompt_template: str | None = None,
    max_length: int | None = None,
) -> dict[str, torch.Tensor]:
    if beta <= 0:
        raise ValueError("beta must be positive.")
    if not examples:
        raise ValueError("Need at least one DPO example.")
    if tokenizer.pad_token_id is None:
        raise ValueError("DPO batching requires a tokenizer with pad_token_id.")

    chosen_ids = [
        encode_dpo_example(
            tokenizer=tokenizer,
            prompt=str(example["instruction"]),
            response=str(example["chosen"]),
            prompt_template=prompt_template,
            max_length=max_length,
        )
        for example in examples
    ]
    rejected_ids = [
        encode_dpo_example(
            tokenizer=tokenizer,
            prompt=str(example["instruction"]),
            response=str(example["rejected"]),
            prompt_template=prompt_template,
            max_length=max_length,
        )
        for example in examples
    ]
    sequences = chosen_ids + rejected_ids
    batch_size = len(examples)

    lm_device = model_device(lm)
    ref_device = model_device(lm_ref)
    policy_logps = sequence_log_probabilities(lm, sequences, tokenizer.pad_token_id, lm_device)
    with torch.no_grad():
        reference_logps = sequence_log_probabilities(lm_ref, sequences, tokenizer.pad_token_id, ref_device).to(lm_device)

    policy_chosen_logp = policy_logps[:batch_size]
    policy_rejected_logp = policy_logps[batch_size:]
    ref_chosen_logp = reference_logps[:batch_size]
    ref_rejected_logp = reference_logps[batch_size:]

    policy_log_ratio = policy_chosen_logp - policy_rejected_logp
    reference_log_ratio = ref_chosen_logp - ref_rejected_logp
    dpo_logit = beta * (policy_log_ratio - reference_log_ratio)
    loss_per_example = -F.logsigmoid(dpo_logit)

    return {
        "loss": loss_per_example.mean(),
        "loss_per_example": loss_per_example.detach(),
        "dpo_logit": dpo_logit.detach(),
        "policy_chosen_logp": policy_chosen_logp.detach(),
        "policy_rejected_logp": policy_rejected_logp.detach(),
        "reference_chosen_logp": ref_chosen_logp.detach(),
        "reference_rejected_logp": ref_rejected_logp.detach(),
        "policy_log_ratio": policy_log_ratio.detach(),
        "reference_log_ratio": reference_log_ratio.detach(),
        "implicit_reward_margin": (policy_log_ratio - reference_log_ratio).detach(),
        "policy_margin": policy_log_ratio.detach(),
    }


def compute_per_instance_dpo_loss(
    lm: torch.nn.Module,
    lm_ref: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    beta: float,
    prompt: str,
    response_chosen: str,
    response_rejected: str,
) -> torch.Tensor:
    return compute_dpo_stats(
        lm=lm,
        lm_ref=lm_ref,
        tokenizer=tokenizer,
        beta=beta,
        prompt=prompt,
        response_chosen=response_chosen,
        response_rejected=response_rejected,
    )["loss"]


def tensor_to_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)
