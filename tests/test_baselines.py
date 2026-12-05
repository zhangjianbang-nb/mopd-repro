"""Tests for the four capability-integration baselines."""

import unittest
from unittest import mock

import _bootstrap  # noqa: F401

import torch

import mopd.baselines as baselines
from mopd.baselines import (
    cascade_rl_train,
    load_state_into,
    merge_average,
    off_policy_collect,
    off_policy_finetune,
    task_arithmetic,
)
from mopd.config import DecodeConfig, RLConfig
from mopd.data import Sample
from mopd.models import TinyCausalLM
from mopd.toys import make_toy_suite


class TestParamMerge(unittest.TestCase):
    def test_merge_average_is_elementwise_mean(self):
        a = {"w": torch.tensor([1.0, 3.0])}
        b = {"w": torch.tensor([3.0, 7.0])}
        merged = merge_average([a, b])
        self.assertTrue(torch.allclose(merged["w"], torch.tensor([2.0, 5.0])))

    def test_task_arithmetic_formula(self):
        sft = {"w": torch.tensor([1.0, 1.0])}
        t1 = {"w": torch.tensor([2.0, 1.0])}
        t2 = {"w": torch.tensor([1.0, 4.0])}
        merged = task_arithmetic(sft, [t1, t2], alphas=[1.0, 0.5])
        # sft + 1*(t1-sft) + 0.5*(t2-sft) = [2, 1] + 0.5*[0, 3] = [2, 2.5]
        expected = torch.tensor([2.0, 2.5])
        self.assertTrue(torch.allclose(merged["w"], expected))

    def test_alpha_count_mismatch_raises(self):
        sft = {"w": torch.tensor([0.0])}
        with self.assertRaises(ValueError):
            task_arithmetic(sft, [{"w": torch.tensor([1.0])}, {"w": torch.tensor([1.0])}], alphas=[1.0])

    def test_empty_merge_raises(self):
        with self.assertRaises(ValueError):
            merge_average([])

    def test_load_state_into_roundtrip(self):
        model = TinyCausalLM(vocab_size=9, n_embd=16, n_layer=1, n_head=2)
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        other = TinyCausalLM(vocab_size=9, n_embd=16, n_layer=1, n_head=2)
        load_state_into(other, state)
        idx = torch.randint(0, 9, (1, 4))
        self.assertTrue(torch.allclose(model.forward_logits(idx), other.forward_logits(idx), atol=1e-6))


class TestCascadeRL(unittest.TestCase):
    def test_domain_order_and_model_carryover(self):
        calls = []
        model = TinyCausalLM(vocab_size=9, n_embd=16, n_layer=1, n_head=2)

        def fake_train(m, samples, reward_fn, **kw):
            calls.append((id(m), list(samples)[0].domain if hasattr(samples, "__getitem__") else None))
            return {"history": []}

        samples = {
            "if": [Sample(prompt="i", domain="if", prompt_ids=[0])],
            "math": [Sample(prompt="m", domain="math", prompt_ids=[1])],
            "swe": [Sample(prompt="s", domain="swe", prompt_ids=[2])],
        }
        with mock.patch.object(baselines, "train_domain_teacher", fake_train):
            cascade_rl_train(
                model,
                domain_order=("if", "math", "swe"),
                domain_samples=samples,
                reward_by_domain={d: (lambda s, t: 0.0) for d in samples},
                tokenizer_decode=lambda ids: "",
            )
        self.assertEqual([c[0] for c in calls], [id(model)] * 3)  # same model carried over
        # order check via the samples each call received
        got = []
        with mock.patch.object(baselines, "train_domain_teacher", lambda m, s, r, **kw: (got.append(s[0].domain), {"history": []})[1]):
            cascade_rl_train(
                model,
                domain_order=("if", "math", "swe"),
                domain_samples=samples,
                reward_by_domain={d: (lambda s, t: 0.0) for d in samples},
                tokenizer_decode=lambda ids: "",
            )
        self.assertEqual(got, ["if", "math", "swe"])


class StubTeacher:
    def __init__(self, tok=4):
        self.tok = tok

    def generate_with_logprobs(self, prompt_ids, max_new_tokens, decode=None, eos_id=None, generator=None):
        return torch.tensor([[self.tok, self.tok + 1]]), torch.tensor([-0.5, -0.7])


class TestOffPolicy(unittest.TestCase):
    def test_collect_uses_domain_teacher(self):
        suite = make_toy_suite(seed=0, n_train=4, n_eval=2)
        teachers = {"math": StubTeacher(tok=4), "if": StubTeacher(tok=6), "swe": StubTeacher(tok=8)}
        samples = suite.dataset.train("math")[:1] + suite.dataset.train("if")[:1]
        data = off_policy_collect(teachers, samples, suite.decode)
        self.assertEqual(len(data), 2)
        self.assertEqual(data[0]["domain"], "math")
        self.assertEqual(data[0]["response_ids"], [4, 5])
        self.assertEqual(data[1]["response_ids"], [6, 7])
        self.assertEqual(data[0]["text"], suite.decode([4, 5]))

    def test_finetune_runs_and_moves_params(self):
        suite = make_toy_suite(seed=0, n_train=8, n_eval=2)
        student = TinyCausalLM(
            vocab_size=suite.tokenizer.vocab_size, n_embd=32, n_layer=1, n_head=2, block_size=64
        )
        before = next(student.parameters()).clone()
        rollouts = [
            {"sample": s, "response_ids": [3, 4, suite.tokenizer.eos_id], "text": "xy", "domain": s.domain}
            for s in suite.dataset.all_train()[:8]
        ]
        off_policy_finetune(student, rollouts, steps=3, batch_size=4, lr=1e-2, seed=0)
        self.assertFalse(torch.equal(before, next(student.parameters())))


if __name__ == "__main__":
    unittest.main()