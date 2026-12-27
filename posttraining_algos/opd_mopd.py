"""Top-K Truncated Forward KL for On-Policy Distillation (OPD / MOPD).

Given student-generated trajectories, each position t receives supervision from the
task-routed teacher distribution p_t. Rather than transferring full-vocabulary logits
(e.g. 248K tokens), we retain the teacher's Top-K token probabilities S_t and merge
all remaining probability mass into a single tail bucket:

    l_t = sum_{v in S_t} p_t(v) * log(p_t(v) / q_t(v))
          + (1 - m_{T,t}) * log((1 - m_{T,t}) / (1 - m_{S,t}))

where m_{T,t} = sum_{v in S_t} p_t(v) and m_{S,t} = sum_{v in S_t} q_t(v).
Because the coarsened (K + 1)-way distributions both sum to 1, l_t >= 0 and l_t = 0
iff q_t matches p_t on all Top-K tokens (and thus on the tail mass).
"""

from __future__ import annotations

import numpy as np


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def topk_forward_kl_numpy(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    top_k: int = 32,
    mask: np.ndarray | None = None,
    eps: float = 1e-8,
) -> float:
    """Compute mean Top-K truncated forward KL divergence in NumPy.

    Args:
        teacher_logits: Array of shape (..., vocab_size).
        student_logits: Array of shape (..., vocab_size).
        top_k: Number of highest-probability teacher tokens to keep explicitly.
        mask: Optional boolean/float mask of shape (...) selecting valid tokens.
        eps: Numerical floor for tail probability clipping.
    """
    vocab = teacher_logits.shape[-1]
    k = min(top_k, vocab)

    t_logp = _log_softmax_np(teacher_logits.astype(np.float64))
    s_logp = _log_softmax_np(student_logits.astype(np.float64))
    t_prob = np.exp(t_logp)
    s_prob = np.exp(s_logp)

    # Indices of teacher's top-k tokens along the last axis
    topk_idx = np.argpartition(-t_prob, kth=k - 1, axis=-1)[..., :k]
    p_top = np.take_along_axis(t_prob, topk_idx, axis=-1)
    q_top = np.take_along_axis(s_prob, topk_idx, axis=-1)
    log_p_top = np.take_along_axis(t_logp, topk_idx, axis=-1)
    log_q_top = np.take_along_axis(s_logp, topk_idx, axis=-1)

    head_kl = np.sum(p_top * (log_p_top - log_q_top), axis=-1)

    tail_p = np.clip(1.0 - np.sum(p_top, axis=-1), 0.0, 1.0)
    tail_q = np.clip(1.0 - np.sum(q_top, axis=-1), eps, 1.0)
    tail_kl = np.where(tail_p > eps, tail_p * (np.log(np.clip(tail_p, eps, 1.0)) - np.log(tail_q)), 0.0)

    token_kl = np.maximum(head_kl + tail_kl, 0.0)
    if mask is None:
        return float(np.mean(token_kl))
    m = mask.astype(np.float64)
    denom = float(np.sum(m))
    return float(np.sum(token_kl * m) / max(denom, eps))


def topk_forward_kl_torch(teacher_logits, student_logits, top_k: int = 32, mask=None, eps: float = 1e-8):
    """Differentiable PyTorch version of Top-K truncated forward KL (gradient flows to student only)."""
    import torch
    import torch.nn.functional as F

    vocab = teacher_logits.size(-1)
    k = min(top_k, vocab)

    with torch.no_grad():
        t_logp = F.log_softmax(teacher_logits.float(), dim=-1)
        t_prob = t_logp.exp()
        p_top, topk_idx = torch.topk(t_prob, k=k, dim=-1)
        log_p_top = torch.gather(t_logp, dim=-1, index=topk_idx)
        tail_p = (1.0 - p_top.sum(dim=-1)).clamp(min=0.0, max=1.0)

    s_logp = F.log_softmax(student_logits.float(), dim=-1)
    log_q_top = torch.gather(s_logp, dim=-1, index=topk_idx)
    q_top = log_q_top.exp()
    tail_q = (1.0 - q_top.sum(dim=-1)).clamp(min=eps, max=1.0)

    head_kl = (p_top * (log_p_top - log_q_top)).sum(dim=-1)
    tail_kl = torch.where(
        tail_p > eps,
        tail_p * (tail_p.clamp(min=eps).log() - tail_q.log()),
        torch.zeros_like(tail_p),
    )
    token_kl = (head_kl + tail_kl).clamp(min=0.0)
    if mask is None:
        return token_kl.mean()
    m = mask.float()
    return (token_kl * m).sum() / m.sum().clamp(min=eps)
