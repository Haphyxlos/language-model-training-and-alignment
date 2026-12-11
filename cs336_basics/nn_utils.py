import torch
import torch.nn as nn
import math


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    x_max = x.max(dim=dim, keepdim=True)[0]
    x_exp = torch.exp(x - x_max)
    return x_exp / x_exp.sum(dim=dim, keepdim=True)


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    m = torch.max(logits, dim=-1, keepdim=True).values
    target_logits = torch.gather(logits, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    shifted_logits = logits - m
    log_sum_exp = m.squeeze(-1) + torch.log(torch.sum(torch.exp(shifted_logits), dim=-1))
    loss = log_sum_exp - target_logits
    return torch.mean(loss)


from collections.abc import Iterable


def clip_gradient_norm(parameters: Iterable[torch.nn.Parameter], max_norm: float):
    params_with_grad = [p for p in parameters if p.grad is not None]
    total_norm = 0.0
    for p in params_with_grad:
        param_norm = torch.norm(p.grad.detach(), p=2)
        total_norm += param_norm.item() ** 2
    total_norm = total_norm**0.5

    eps = 1e-6
    if total_norm > max_norm:
        clip_coef = max_norm / (total_norm + eps)
        for p in params_with_grad:
            p.grad.detach().mul_(clip_coef)
