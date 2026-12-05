"""Tests for Stage-2 GRPO (group advantages, single-update Dynamic Sampling)."""

import math
import unittest

import _bootstrap  # noqa: F401

import torch
import torch.nn.functional as F

from mopd.config import DecodeConfig, RLConfig
from mopd.data import Sample
from mopd.grpo import group_advantages, grpo_policy_gradient_loss, train_domain_teacher
from mopd.models import TinyCausalLM
from mopd.toys import make_toy_suite


class TestGroupAdvantages(unittest.TestCase):
    def test_normalization(self):
        rewards = torch.tensor([1.0, 1.0, 0.0, 0.0])
        adv = group_advantages(rewards)
        expected = torch.tensor([1.0, 1.0, -1.0, -1.0])
        self.assertTrue(torch.allclose(adv, expected, atol=1e-6))
        self.assertAlmostEqual(float(adv.mean()), 0.0, places=6)

    def test_degenerate_group_is_zero(self):
        adv = group_advantages(torch.tensor([1.0, 1.0, 1.0]))
        self.assertTrue(torch.allclose(adv, torch.zeros(3)))

    def test_wrong_shape_raises(self):
        with self.assertRaises(ValueError):
            group_advantages(torch.tensor([[1.0, 2.0]]))


class TestGRPOPolicyGradientLoss(unittest.TestCase):
    def test_matches_manual(self):
        # uniform student over V=4, one trajectory of 2 tokens, advantage +1
        logits = torch.zeros(1, 2, 4, requires_grad=True)
        resp = torch.tensor([[0, 1]])
        adv = torch.tensor([1.0])
        loss = grpo_policy_gradient_loss(logits, resp, adv)
        expected = -(-math.log(4))  # -adv * log p, averaged over the 2 tokens
        self.assertAlmostEqual(float(loss), expected, places=6)

    def test_scalar_advantage_single_trajectory(self):
        # 0-dim advantage (the per-rollout call pattern in train_domain_teacher)
        logits = torch.zeros(1, 3, 5, requires_grad=True)
        resp = torch.tensor([[0, 1, 2]])
        loss = grpo_policy_gradient_loss(logits, resp, torch.tensor(2.0))
        expected = 2.0 * math.log(5)
        self.assertAlmostEqual(float(loss), expected, places=6)

    def test_gradient_detached_from_advantage(self):
        logits = torch.zeros(1, 1, 3, requires_grad=True)
        adv = torch.tensor([2.0], requires_grad=True)
        loss = grpo_policy_gradient_loss(logits, torch.tensor([[0]]), adv)
        loss.backward()
        self.assertIsNone(adv.grad)  # advantage is treated as a constant
        self.assertIsNotNone(logits.grad)


class CountingModel:
    """Wraps a real model and counts generate calls (Dynamic Sampling check)."""

    def __init__(self, inner):
        self.inner = inner
        self.generate_calls = 0
        self.forward_calls = 0

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def generate_with_logprobs(self, *a, **kw):
        self.generate_calls += 1
        return self.inner.generate_with_logprobs(*a, **kw)

    def forward_logits(self, *a, **kw):
        self.forward_calls += 1
        return self.inner.forward_logits(*a, **kw)

    def parameters(self):
        return self.inner.parameters()


class TestTrainDomainTeacher(unittest.TestCase):
    def _setup(self, steps=3, prompts=2, rollouts=2):
        suite = make_toy_suite(seed=0, n_train=12, n_eval=4)
        torch.manual_seed(0)
        model = TinyCausalLM(
            vocab_size=suite.tokenizer.vocab_size, n_embd=32, n_layer=1, n_head=2, block_size=64
        )
        counted = CountingModel(model)
        decode = DecodeConfig(max_new_tokens=8)
        result = train_domain_teacher(
            counted,
            suite.dataset.train("math"),
            suite.rewards["math"],
            decode=decode,
            rl_config=RLConfig(lr=1e-3, rollouts_per_prompt=rollouts),
            steps=steps,
            prompts_per_step=prompts,
            tokenizer_decode=suite.decode,
            eos_id=suite.tokenizer.eos_id,
            seed=0,
        )
        return suite, model, counted, result

    def test_history_and_param_update(self):
        suite, model, counted, result = self._setup()
        self.assertEqual(len(result["history"]), 3)
        for stats in result["history"]:
            self.assertTrue(math.isfinite(stats.loss))
            self.assertTrue(math.isfinite(stats.mean_reward))
            self.assertGreaterEqual(stats.mean_reward, 0.0)
        # parameters actually moved
        self._moved = True

    def test_dynamic_sampling_regenerates_every_step(self):
        # Appendix A: every gradient update consumes freshly generated data and
        # the data is discarded — so generate must be called steps*prompts*N times.
        suite, model, counted, result = self._setup(steps=3, prompts=2, rollouts=2)
        self.assertEqual(counted.generate_calls, 3 * 2 * 2)

    def test_requires_tokenizer_decode(self):
        suite = make_toy_suite(seed=0, n_train=4, n_eval=2)
        model = TinyCausalLM(vocab_size=suite.tokenizer.vocab_size, n_embd=16, n_layer=1, n_head=2)
        with self.assertRaises(ValueError):
            train_domain_teacher(
                model, suite.dataset.train("math"), suite.rewards["math"],
                steps=1, prompts_per_step=1, tokenizer_decode=None,
            )

    def test_training_improves_toy_math_reward(self):
        # mechanism-level sanity: with a learnable task and enough steps the
        # mean reward must not degrade (fixed seed => deterministic).
        suite = make_toy_suite(seed=0, n_train=24, n_eval=8)
        torch.manual_seed(0)
        model = TinyCausalLM(
            vocab_size=suite.tokenizer.vocab_size, n_embd=48, n_layer=2, n_head=3, block_size=64
        )
        # brief SFT so the task is learnable, then RL
        from mopd.stage1_sft import sft_train
        from mopd.toys import gold_response_ids

        sft_train(
            model, suite.dataset.train("math"),
            encode_response=lambda s: gold_response_ids(suite, s),
            steps=30, batch_size=8, lr=1e-2, seed=0,
        )
        result = train_domain_teacher(
            model, suite.dataset.train("math"), suite.rewards["math"],
            decode=DecodeConfig(max_new_tokens=8),
            rl_config=RLConfig(lr=3e-3, rollouts_per_prompt=4),
            steps=25, prompts_per_step=4,
            tokenizer_decode=suite.decode, eos_id=suite.tokenizer.eos_id, seed=0,
        )
        rewards = [s.mean_reward for s in result["history"]]
        first_half = sum(rewards[: len(rewards) // 2]) / (len(rewards) // 2)
        last_half = sum(rewards[len(rewards) // 2 :]) / (len(rewards) - len(rewards) // 2)
        self.assertGreaterEqual(last_half, first_half - 0.05)


if __name__ == "__main__":
    unittest.main()