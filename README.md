# posttraining-algos-minimal

Clean, self-contained, test-verified implementations of core **LLM Post-Training, Alignment, Distillation & Data Governance** algorithms in **NumPy + PyTorch**.

Designed as a lightweight, readable reference for researchers and engineers working on coding/reasoning/agentic post-training — every module stays under ~150 lines, includes clear math docstrings, supports pure NumPy inspection with zero heavy dependencies, and exposes drop-in PyTorch autograd losses when `torch` is installed.

## Included Modules

| Module | Algorithm / Mechanism | Highlights |
|---|---|---|
| [`posttraining_algos/opd_mopd.py`](posttraining_algos/opd_mopd.py) | **Top-K Forward KL On-Policy Distillation (OPD / MOPD)** | Truncates teacher distribution to Top-K tokens + single tail bucket, drastically cutting memory/bandwidth vs. full-vocab KL while remaining a valid probability distribution divergence. |
| [`posttraining_algos/grpo.py`](posttraining_algos/grpo.py) | **Group Relative Policy Optimization (GRPO)** | Critic-free group-normalized relative advantage, zero-variance group masking (prevents NaN / noisy updates on all-pass or all-fail prompts), PPO clipped surrogate objective + unbiased `k3` KL estimator. |
| [`posttraining_algos/dpo.py`](posttraining_algos/dpo.py) | **DPO & Entropy-Regularized DPO** | Standard Bradley-Terry DPO loss, length-normalized log-prob option, implicit reward margin logging, plus entropy regularization to curb policy collapse in multi-turn agent trajectories. |
| [`posttraining_algos/evidence_reward.py`](posttraining_algos/evidence_reward.py) | **Chunk-Level Evidence & Information-Gain Reward** | Combines recall-weighted $F_\beta$ ($\beta=2$), frozen-verifier relative information gain $r_{\text{ig}} = 1 - L(s \mid C)/L(s)$, and excess-chunk redundancy penalty to prevent chunk-stuffing reward hacking. |
| [`posttraining_algos/decontamination.py`](posttraining_algos/decontamination.py) | **Two-Stage Benchmark Decontamination (n-gram + LCS)** | Fast token n-gram inverted-index recall followed by exact Longest Common Substring (LCS) verification to eliminate train-eval leakage with minimal false positives. |

## Quick Start

```bash
# 1. Run the full unit test suite (works with Python stdlib + NumPy; auto-tests PyTorch if installed)
python -m unittest discover -s tests -v

# 2. Or run with pytest
pytest -v
```

### Minimal Usage Examples

#### Top-K Forward KL Distillation (OPD / MOPD)
```python
import numpy as np
from posttraining_algos.opd_mopd import topk_forward_kl_numpy

# teacher_logits, student_logits: shape (batch, seq_len, vocab_size)
loss = topk_forward_kl_numpy(teacher_logits, student_logits, top_k=32)
```

#### Two-Stage Train-Eval Decontamination (24-gram Recall + LCS Confirmation)
```python
from posttraining_algos.decontamination import TwoStageDecontaminator

decontam = TwoStageDecontaminator(ngram_size=24, min_lcs_tokens=20)
decontam.index_eval_corpus({"bench_001": eval_text})
report = decontam.scan_training_corpus({"train_001": train_text})
print(report["contamination_rate"], report["contaminated_ids"])
```

#### GRPO Group Advantage & Clipped Objective
```python
import numpy as np
from posttraining_algos.grpo import compute_group_advantages_numpy

# rewards: shape (num_prompts, group_size)
adv, active_mask = compute_group_advantages_numpy(rewards)
```

## Project Structure

```text
posttraining-algos-minimal/
├── posttraining_algos/
│   ├── __init__.py
│   ├── opd_mopd.py          # Top-K Forward KL On-Policy Distillation (NumPy + PyTorch)
│   ├── grpo.py              # GRPO group advantage + clipped objective + k3 KL
│   ├── dpo.py               # Standard & entropy-regularized DPO
│   ├── evidence_reward.py   # F_beta + relative IG + redundancy-aware reward
│   └── decontamination.py   # n-gram fingerprint recall + LCS confirmation
├── tests/
│   └── test_all.py          # Mathematical invariants & edge-case unit tests
├── pyproject.toml
├── LICENSE
└── README.md
```

## License

MIT License. See [LICENSE](LICENSE).
