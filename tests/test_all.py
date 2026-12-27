"""Unit tests verifying mathematical invariants and edge cases across all modules."""

from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from posttraining_algos.decontamination import TwoStageDecontaminator, longest_common_contiguous_tokens
from posttraining_algos.dpo import dpo_loss_numpy
from posttraining_algos.evidence_reward import EvidenceRewardConfig, compute_evidence_reward, f_beta_score
from posttraining_algos.grpo import compute_group_advantages_numpy, grpo_objective_numpy, k3_kl_numpy
from posttraining_algos.opd_mopd import topk_forward_kl_numpy

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestOpdMopd(unittest.TestCase):
    def test_identical_distributions_zero_kl(self):
        rng = np.random.default_rng(42)
        logits = rng.normal(size=(2, 5, 128))
        kl = topk_forward_kl_numpy(logits, logits, top_k=32)
        self.assertAlmostEqual(kl, 0.0, places=7)

    def test_different_distributions_positive_kl_and_mask(self):
        rng = np.random.default_rng(7)
        t_logits = rng.normal(size=(2, 4, 64))
        s_logits = rng.normal(size=(2, 4, 64))
        kl = topk_forward_kl_numpy(t_logits, s_logits, top_k=16)
        self.assertGreater(kl, 0.0)

        # Masking out all perturbed positions should yield 0
        s_partial = t_logits.copy()
        s_partial[0, 3, :] += 5.0
        mask = np.ones((2, 4), dtype=np.float64)
        mask[0, 3] = 0.0
        self.assertAlmostEqual(topk_forward_kl_numpy(t_logits, s_partial, top_k=16, mask=mask), 0.0, places=7)


class TestGrpo(unittest.TestCase):
    def test_group_advantages_and_zero_std_mask(self):
        rewards = np.array([
            [1.0, 1.0, 1.0, 1.0],  # all-pass -> inactive, zero advantage
            [0.0, 1.0, 0.0, 1.0],  # balanced -> active, zero-mean unit-std
            [0.0, 0.0, 0.0, 0.0],  # all-fail -> inactive, zero advantage
        ])
        adv, active = compute_group_advantages_numpy(rewards)
        self.assertEqual(active.tolist(), [False, True, False])
        np.testing.assert_allclose(adv[0], 0.0)
        np.testing.assert_allclose(adv[2], 0.0)
        self.assertAlmostEqual(float(np.mean(adv[1])), 0.0, places=7)
        self.assertAlmostEqual(float(np.std(adv[1])), 1.0, places=5)

    def test_k3_kl_nonnegative(self):
        rng = np.random.default_rng(11)
        a = rng.normal(loc=-2.0, size=(3, 10))
        b = rng.normal(loc=-2.0, size=(3, 10))
        self.assertTrue(np.all(k3_kl_numpy(a, b) >= -1e-12))
        np.testing.assert_allclose(k3_kl_numpy(a, a), 0.0, atol=1e-12)

    def test_grpo_objective_clipping(self):
        logp_old = np.zeros((2, 4))
        logp_new = np.full((2, 4), 0.5)  # exp(0.5) ~ 1.65 > 1.2 -> triggers clip
        logp_ref = np.zeros((2, 4))
        adv = np.array([1.0, -1.0])
        res = grpo_objective_numpy(logp_new, logp_old, logp_ref, adv, clip_eps=0.2, kl_beta=0.05)
        self.assertAlmostEqual(res["clip_frac"], 1.0, places=6)
        self.assertGreater(res["kl"], 0.0)


class TestDpo(unittest.TestCase):
    def test_positive_margin_reduces_loss(self):
        ref_w = np.array([-10.0, -8.0])
        ref_l = np.array([-10.0, -8.0])
        # Policy favors chosen over rejected
        good = dpo_loss_numpy(ref_w + 2.0, ref_l - 2.0, ref_w, ref_l, beta=0.2)
        bad = dpo_loss_numpy(ref_w - 2.0, ref_l + 2.0, ref_w, ref_l, beta=0.2)
        self.assertLess(good["loss"], bad["loss"])
        self.assertAlmostEqual(good["reward_accuracy"], 1.0)
        self.assertAlmostEqual(bad["reward_accuracy"], 0.0)


class TestEvidenceReward(unittest.TestCase):
    def test_stuffing_chunks_gets_penalized(self):
        cfg = EvidenceRewardConfig(beta=2.0, redundancy_lambda=0.2, max_useful_chunks=5)
        exact = compute_evidence_reward(["c1"], ["c1"], nll_baseline=4.0, nll_with_evidence=1.0, answer_correct=True, config=cfg)
        stuffed = compute_evidence_reward(["c1", "c2", "c3", "c4", "c5"], ["c1"], nll_baseline=4.0, nll_with_evidence=1.0, answer_correct=True, config=cfg)
        self.assertGreater(exact["r_total"], stuffed["r_total"])
        self.assertGreater(stuffed["redundancy_penalty"], 0.0)

    def test_multihop_truth_not_unfairly_penalized(self):
        cfg = EvidenceRewardConfig(beta=2.0, redundancy_lambda=0.2, max_useful_chunks=5)
        gt = ["c1", "c2", "c3", "c4"]
        exact_multihop = compute_evidence_reward(gt, gt, nll_baseline=5.0, nll_with_evidence=1.0, answer_correct=True, config=cfg)
        self.assertEqual(exact_multihop["redundancy_penalty"], 0.0)
        _, _, f2 = f_beta_score(set(gt), set(gt), beta=2.0)
        self.assertAlmostEqual(f2, 1.0)

    def test_empty_evidence_hard_penalty(self):
        res = compute_evidence_reward([], ["c1"], nll_baseline=4.0, nll_with_evidence=4.0, answer_correct=True)
        self.assertEqual(res["r_evidence"], -1.0)


class TestDecontamination(unittest.TestCase):
    def test_two_stage_catches_leak_and_ignores_clean(self):
        eval_code = (
            "def solve_shortest_path(graph, start, goal): "
            "queue = [(0, start)] ; visited = set() ; "
            "while queue: dist, node = queue.pop(0); "
            "if node == goal: return dist"
        )
        clean_code = "def parse_json_config(path): return json.loads(open(path).read())"
        leaked_train = "# wrapper comment\n" + eval_code + "\nprint('done')"

        decontam = TwoStageDecontaminator(ngram_size=12, min_lcs_tokens=16)
        decontam.index_eval_corpus({"eval_1": eval_code})
        report = decontam.scan_training_corpus({"train_clean": clean_code, "train_leak": leaked_train})

        self.assertEqual(report["contaminated_ids"], ["train_leak"])
        self.assertAlmostEqual(report["contamination_rate"], 0.5)
        self.assertGreaterEqual(longest_common_contiguous_tokens(["a", "b", "c"], ["x", "a", "b", "c", "y"]), 3)


@unittest.skipUnless(HAS_TORCH, "torch not installed in this environment")
class TestTorchParity(unittest.TestCase):
    def test_torch_matches_numpy(self):
        import torch
        from posttraining_algos.dpo import dpo_loss_torch
        from posttraining_algos.grpo import grpo_loss_torch
        from posttraining_algos.opd_mopd import topk_forward_kl_torch

        rng = np.random.default_rng(123)
        t_np = rng.normal(size=(2, 4, 48)).astype(np.float32)
        s_np = rng.normal(size=(2, 4, 48)).astype(np.float32)
        np_kl = topk_forward_kl_numpy(t_np, s_np, top_k=16)
        th_kl = float(topk_forward_kl_torch(torch.tensor(t_np), torch.tensor(s_np), top_k=16))
        self.assertAlmostEqual(np_kl, th_kl, places=5)

        lo = torch.zeros(2, 4)
        ln = torch.full((2, 4), 0.1, requires_grad=True)
        lr = torch.zeros(2, 4)
        adv = torch.tensor([1.0, -1.0])
        loss, _ = grpo_loss_torch(ln, lo, lr, adv)
        loss.backward()
        self.assertIsNotNone(ln.grad)

        pw = torch.tensor([-5.0], requires_grad=True)
        pl = torch.tensor([-6.0], requires_grad=True)
        dloss, _ = dpo_loss_torch(pw, pl, torch.tensor([-5.5]), torch.tensor([-5.5]))
        dloss.backward()
        self.assertIsNotNone(pw.grad)


if __name__ == "__main__":
    unittest.main()
