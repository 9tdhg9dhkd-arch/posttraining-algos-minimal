"""Chunk-Level Evidence Retrieval & Relative Information-Gain Reward.

Combines three signals for grounded long-context / RAG post-training:
1. Recall-weighted F_beta (default beta = 2.0) between predicted and ground-truth chunk IDs.
2. Frozen-verifier relative information gain:
       r_ig = 1 - L(s | C_pred) / L(s)
   measuring how much the selected evidence C_pred reduces NLL of the reference answer s.
3. Excess-chunk redundancy penalty that penalizes only chunks *beyond* the ground-truth
   count (avoiding unfair penalties on multi-hop questions whose true evidence spans many chunks).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class EvidenceRewardConfig:
    beta: float = 2.0
    gamma_fbeta: float = 0.6
    gamma_ig: float = 0.4
    alpha_evidence: float = 0.5
    alpha_answer: float = 0.5
    max_useful_chunks: int = 5
    redundancy_lambda: float = 0.15
    eps: float = 1e-8


def f_beta_score(pred_chunks: set[str], gt_chunks: set[str], beta: float = 2.0) -> tuple[float, float, float]:
    """Return (precision, recall, f_beta) for chunk ID sets."""
    if not pred_chunks or not gt_chunks:
        return 0.0, 0.0, 0.0
    hits = len(pred_chunks & gt_chunks)
    if hits == 0:
        return 0.0, 0.0, 0.0
    precision = hits / len(pred_chunks)
    recall = hits / len(gt_chunks)
    b2 = beta * beta
    f_val = (1.0 + b2) * precision * recall / (b2 * precision + recall)
    return precision, recall, f_val


def compute_evidence_reward(
    pred_chunks: Iterable[str] | None,
    gt_chunks: Iterable[str],
    nll_baseline: float,
    nll_with_evidence: float,
    answer_correct: bool,
    config: EvidenceRewardConfig = EvidenceRewardConfig(),
) -> dict[str, float]:
    """Compute clipped composite reward and diagnostic breakdown."""
    r_ans = 1.0 if answer_correct else -1.0

    # Format invalid or empty predicted evidence -> hard penalty
    if pred_chunks is None:
        r_ev = -1.0
        return {
            "r_total": config.alpha_evidence * r_ev + config.alpha_answer * r_ans,
            "r_evidence": r_ev,
            "r_answer": r_ans,
            "f_beta": 0.0,
            "r_ig": 0.0,
            "redundancy_penalty": 0.0,
        }

    # Deduplicate while preserving order and cap to max_useful_chunks
    deduped = list(dict.fromkeys(str(c) for c in pred_chunks))[: config.max_useful_chunks]
    if not deduped:
        r_ev = -1.0
        return {
            "r_total": config.alpha_evidence * r_ev + config.alpha_answer * r_ans,
            "r_evidence": r_ev,
            "r_answer": r_ans,
            "f_beta": 0.0,
            "r_ig": 0.0,
            "redundancy_penalty": 0.0,
        }

    pred_set = set(deduped)
    gt_set = {str(c) for c in gt_chunks}
    precision, recall, f_val = f_beta_score(pred_set, gt_set, beta=config.beta)

    r_ig = 1.0 - (nll_with_evidence / max(nll_baseline, config.eps))
    r_ig_clipped = max(-1.0, min(1.0, r_ig))

    # Redundancy penalty only triggers for chunks exceeding |C_gt| (spares true multi-hop queries)
    excess = max(0, len(pred_set) - len(gt_set))
    redundancy_pen = config.redundancy_lambda * (excess / max(config.max_useful_chunks, 1))

    raw_ev = config.gamma_fbeta * f_val + config.gamma_ig * r_ig_clipped - redundancy_pen
    r_ev = max(-1.0, min(1.0, raw_ev))
    r_total = max(-1.0, min(1.0, config.alpha_evidence * r_ev + config.alpha_answer * r_ans))

    return {
        "r_total": r_total,
        "r_evidence": r_ev,
        "r_answer": r_ans,
        "precision": precision,
        "recall": recall,
        "f_beta": f_val,
        "r_ig": r_ig_clipped,
        "redundancy_penalty": redundancy_pen,
    }
