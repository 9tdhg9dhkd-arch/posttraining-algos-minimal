# posttraining-algos-minimal

面向**大模型后训练、对齐、在线蒸馏与数据治理**核心算法的极简 **NumPy + PyTorch** 实现合集，全部代码自带单元测试验证。

专为从事 Coding / Reasoning / Agent 后训练的研究者与算法工程师设计：每个核心模块控制在约 150 行以内、附带清晰的数学公式注释，支持零重依赖纯 NumPy 校验与调试，同时在安装 `torch` 后提供开箱即用的 PyTorch 可微 Loss 函数。

## 包含模块

| 模块 | 算法 / 机制 | 核心亮点 |
|---|---|---|
| [`posttraining_algos/opd_mopd.py`](posttraining_algos/opd_mopd.py) | **Top-K Forward KL 在线蒸馏（OPD / MOPD）** | 仅保留教师分布的 Top-K token 概率并将剩余词表合并为单个尾部桶，在保持合法概率分布 KL 散度的同时，大幅降低多教师在线蒸馏的显存与通信开销。 |
| [`posttraining_algos/grpo.py`](posttraining_algos/grpo.py) | **组内相对策略优化（GRPO）** | 无 Critic 的组内相对优势归一化、零方差组屏蔽（防止全对或全错题目引入 NaN / 噪声梯度）、PPO 裁剪代理目标与无偏非负 `k3` KL 估计器。 |
| [`posttraining_algos/dpo.py`](posttraining_algos/dpo.py) | **标准 DPO 与熵正则多轮 DPO** | 标准 Bradley-Terry 偏好优化损失、可选长度归一化、隐式奖励间隔（Reward Margin）与准确率监控，以及防止多轮 Agent 策略坍塌的熵正则项。 |
| [`posttraining_algos/evidence_reward.py`](posttraining_algos/evidence_reward.py) | **Chunk 级证据检索与相对信息增益奖励** | 结合召回加权 $F_\beta$（默认 $\beta=2$）、冻结验证器相对信息增益 $r_{\text{ig}} = 1 - L(s \mid C)/L(s)$，以及只针对超额片段扣分的冗余惩罚，防止模型“全塞 chunk”刷分的同时避免误伤多跳复杂题。 |
| [`posttraining_algos/decontamination.py`](posttraining_algos/decontamination.py) | **两阶段训练—评测防污染检测（n-gram + LCS）** | 第一阶段用 Token n-gram 倒排索引 $O(L)$ 快速召回可疑样本，第二阶段用精确连续 Token LCS 复核真实泄漏，有效降低样板代码误报。 |

## 快速开始

```bash
# 1. 运行全部单元测试（仅需 Python 标准库 + NumPy；若环境安装了 PyTorch 会自动加跑对齐测试）
python -m unittest discover -s tests -v

# 2. 或使用 pytest 运行
pytest -v
```

### 极简调用示例

#### Top-K Forward KL 在线蒸馏（OPD / MOPD）
```python
import numpy as np
from posttraining_algos.opd_mopd import topk_forward_kl_numpy

# teacher_logits, student_logits 形状均为 (batch, seq_len, vocab_size)
loss = topk_forward_kl_numpy(teacher_logits, student_logits, top_k=32)
```

#### 两阶段训练—评测防污染检测（24-gram 召回 + LCS 复核）
```python
from posttraining_algos.decontamination import TwoStageDecontaminator

decontam = TwoStageDecontaminator(ngram_size=24, min_lcs_tokens=20)
decontam.index_eval_corpus({"bench_001": eval_text})
report = decontam.scan_training_corpus({"train_001": train_text})
print(report["contamination_rate"], report["contaminated_ids"])
```

#### GRPO 组内相对优势计算
```python
import numpy as np
from posttraining_algos.grpo import compute_group_advantages_numpy

# rewards 形状为 (num_prompts, group_size)
adv, active_mask = compute_group_advantages_numpy(rewards)
```

## 目录结构

```text
posttraining-algos-minimal/
├── posttraining_algos/
│   ├── __init__.py
│   ├── opd_mopd.py          # Top-K Forward KL 在线蒸馏（NumPy + PyTorch）
│   ├── grpo.py              # GRPO 组内相对优势 + Clipped 目标 + k3 KL
│   ├── dpo.py               # 标准 DPO 与熵正则多轮 DPO
│   ├── evidence_reward.py   # F_beta + 相对信息增益 + 冗余感知证据奖励
│   └── decontamination.py   # n-gram 倒排召回 + 精确 LCS 复核
├── tests/
│   └── test_all.py          # 数学不变量与边界条件单元测试
├── pyproject.toml
├── LICENSE
└── README.md
```

## 开源协议

MIT License，详见 [LICENSE](LICENSE)。
