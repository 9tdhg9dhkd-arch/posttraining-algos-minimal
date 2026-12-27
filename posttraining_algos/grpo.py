"""Group Relative Policy Optimization (GRPO) core primitives.

Implements:
1. Critic-free group-relative advantage normalization with zero-variance group detection
   (critical in RLVR when a prompt yields all-pass or all-fail rollouts).
2. PPO-style clipped policy surrogate objective.
3. Unbiased non-negative k3 KL divergence estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1.
"""

from __future__ import annotations

import numpy as np


def compute_group_advantages_numpy(
    rewards: np.ndarray,
    eps: float = 1e-8,
    zero_std_tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize outcome rewards within each prompt's sampled group.

    Args:
        rewards: Array of shape (num_prompts, group_size).
        eps: Denominator stabilizer.
        zero_std_tol: Groups with std <= zero_std_tol are marked inactive (advantage = 0).

    Returns:
        advantages: Array of shape (num_prompts, group_size).
        active_group_mask: Boolean array of shape (num_prompts,) indicating non-degenerate groups.
    """
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError(f"rewards must be 2D (num_prompts, group_size), got shape {r.shape}")
    mean = np.mean(r, axis=-1, keepdims=True)
    std = np.std(r, axis=-1, keepdims=True)
    active = (std.squeeze(-1) > zero_std_tol)
    adv = np.where(std > zero_std_tol, (r - mean) / (std + eps), 0.0)
    return adv, active


def k3_kl_numpy(logp_pi: np.ndarray, logp_ref: np.ndarray) -> np.ndarray:
    """Schulman k3 unbiased non-negative KL estimator: D_KL(pi || ref)."""
    log_ratio = np.asarray(logp_ref, dtype=np.float64) - np.asarray(logp_pi, dtype=np.float64)
    return np.exp(log_ratio) - log_ratio - 1.0


def grpo_objective_numpy(
    logp_new: np.ndarray,
    logp_old: np.ndarray,
    logp_ref: np.ndarray,
    advantages: np.ndarray,
    token_mask: np.ndarray | None = None,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> dict[str, float]:
    """Evaluate GRPO loss (negated objective) and diagnostic metrics in NumPy."""
    ratio = np.exp(np.asarray(logp_new, dtype=np.float64) - np.asarray(logp_old, dtype=np.float64))
    clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
    adv = np.asarray(advantages, dtype=np.float64)
    if adv.ndim < ratio.ndim:
        adv = np.expand_dims(adv, axis=-1)

    surrogate = np.minimum(ratio * adv, clipped * adv)
    kl = k3_kl_numpy(logp_new, logp_ref)
    per_token_loss = -surrogate + kl_beta * kl

    if token_mask is None:
        mask = np.ones_like(per_token_loss)
    else:
        mask = np.asarray(token_mask, dtype=np.float64)
    denom = max(float(np.sum(mask)), 1e-8)

    clip_frac = float(np.sum((np.abs(ratio - 1.0) > clip_eps) * mask) / denom)
    return {
        "loss": float(np.sum(per_token_loss * mask) / denom),
        "pg_loss": float(np.sum((-surrogate) * mask) / denom),
        "kl": float(np.sum(kl * mask) / denom),
        "clip_frac": clip_frac,
    }


def grpo_loss_torch(
    logp_new,
    logp_old,
    logp_ref,
    advantages,
    token_mask=None,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
):
    """Differentiable PyTorch GRPO loss returning (loss, metrics_dict)."""
    import torch

    ratio = (logp_new - logp_old).exp()
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    adv = advantages.unsqueeze(-1) if advantages.ndim < ratio.ndim else advantages
    surrogate = torch.minimum(ratio * adv, clipped * adv)

    log_ratio = logp_ref - logp_new
    kl = log_ratio.exp() - log_ratio - 1.0
    per_token = -surrogate + kl_beta * kl

    if token_mask is None:
        mask = torch.ones_like(per_token)
    else:
        mask = token_mask.float()
    denom = mask.sum().clamp(min=1e-8)
    loss = (per_token * mask).sum() / denom
    metrics = {
        "loss": float(loss.detach()),
        "kl": float((kl * mask).sum().detach() / denom),
        "clip_frac": float((((ratio - 1.0).abs() > clip_eps).float() * mask).sum().detach() / denom),
    }
    return loss, metrics
