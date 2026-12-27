"""Direct Preference Optimization (DPO) and Entropy-Regularized Multi-Turn DPO.

Standard DPO maximizes the implicit reward margin between chosen (y_w) and rejected (y_l)
trajectories relative to a frozen reference policy:

    L_DPO = -log sigmoid(beta * ((log pi(y_w|x) - log ref(y_w|x))
                               - (log pi(y_l|x) - log ref(y_l|x))))

In multi-turn agent trajectories, naive DPO can over-sharpen the policy and hurt exploration;
optional length normalization and an entropy bonus (-entropy_coef * H(pi)) help stabilize training.
"""

from __future__ import annotations

import numpy as np


def _log_sigmoid_np(x: np.ndarray) -> np.ndarray:
    # Numerically stable log(1 / (1 + exp(-x))) = -log(1 + exp(-x))
    return -np.logaddexp(0.0, -x)


def dpo_loss_numpy(
    policy_chosen_logp: np.ndarray,
    policy_rejected_logp: np.ndarray,
    ref_chosen_logp: np.ndarray,
    ref_rejected_logp: np.ndarray,
    beta: float = 0.1,
    chosen_lengths: np.ndarray | None = None,
    rejected_lengths: np.ndarray | None = None,
    policy_entropy: np.ndarray | None = None,
    entropy_coef: float = 0.0,
) -> dict[str, float]:
    """Compute DPO (or entropy-regularized DPO) loss and reward margin diagnostics."""
    pi_w = np.asarray(policy_chosen_logp, dtype=np.float64)
    pi_l = np.asarray(policy_rejected_logp, dtype=np.float64)
    ref_w = np.asarray(ref_chosen_logp, dtype=np.float64)
    ref_l = np.asarray(ref_rejected_logp, dtype=np.float64)

    if chosen_lengths is not None:
        w_len = np.maximum(np.asarray(chosen_lengths, dtype=np.float64), 1.0)
        pi_w = pi_w / w_len
        ref_w = ref_w / w_len
    if rejected_lengths is not None:
        l_len = np.maximum(np.asarray(rejected_lengths, dtype=np.float64), 1.0)
        pi_l = pi_l / l_len
        ref_l = ref_l / l_len

    chosen_rewards = beta * (pi_w - ref_w)
    rejected_rewards = beta * (pi_l - ref_l)
    margin = chosen_rewards - rejected_rewards

    dpo_term = -_log_sigmoid_np(margin)
    ent_bonus = 0.0
    if policy_entropy is not None and entropy_coef > 0.0:
        ent_bonus = float(np.mean(policy_entropy))

    total_loss = float(np.mean(dpo_term)) - entropy_coef * ent_bonus
    return {
        "loss": total_loss,
        "dpo_loss": float(np.mean(dpo_term)),
        "chosen_reward": float(np.mean(chosen_rewards)),
        "rejected_reward": float(np.mean(rejected_rewards)),
        "reward_margin": float(np.mean(margin)),
        "reward_accuracy": float(np.mean(margin > 0.0)),
    }


def dpo_loss_torch(
    policy_chosen_logp,
    policy_rejected_logp,
    ref_chosen_logp,
    ref_rejected_logp,
    beta: float = 0.1,
    policy_entropy=None,
    entropy_coef: float = 0.0,
):
    """Differentiable PyTorch DPO loss with optional entropy regularization."""
    import torch.nn.functional as F

    chosen_rewards = beta * (policy_chosen_logp - ref_chosen_logp)
    rejected_rewards = beta * (policy_rejected_logp - ref_rejected_logp)
    margin = chosen_rewards - rejected_rewards
    dpo_term = -F.logsigmoid(margin).mean()
    loss = dpo_term - (entropy_coef * policy_entropy.mean() if (policy_entropy is not None and entropy_coef > 0.0) else 0.0)
    metrics = {
        "loss": float(loss.detach()),
        "reward_margin": float(margin.mean().detach()),
        "reward_accuracy": float((margin > 0).float().mean().detach()),
    }
    return loss, metrics
