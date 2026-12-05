"""Tests for the normalised score and evaluation helpers."""

import unittest

import _bootstrap  # noqa: F401

import torch

from mopd.config import DecodeConfig
from mopd.data import Sample
from mopd.metrics import evaluate_accuracy, normalized_score, uniform_average
from mopd.toys import make_toy_suite


class StubModel:
    """Always emits the same response ids."""

    def __init__(self, ids):
        self.ids = ids

    def generate_with_logprobs(self, prompt_ids, max_new_tokens, decode=None, eos_id=None, generator=None):
        return torch.tensor([self.ids]), torch.zeros(len(self.ids))


class TestNormalizedScore(unittest.TestCase):
    def test_anchors(self):
        # 0 at the Stage-1 student, 1 at the teacher
        self.assertAlmostEqual(normalized_score(0.4, 0.4, 0.8), 0.0)
        self.assertAlmostEqual(normalized_score(0.8, 0.4, 0.8), 1.0)
        self.assertAlmostEqual(normalized_score(0.6, 0.4, 0.8), 0.5)

    def test_above_teacher_and_regression(self):
        self.assertAlmostEqual(normalized_score(0.9, 0.4, 0.8), 1.25)
        self.assertAlmostEqual(normalized_score(0.2, 0.4, 0.8), -0.5)

    def test_degenerate_headroom(self):
        self.assertAlmostEqual(normalized_score(0.5, 0.5, 0.5), 0.0)
        self.assertAlmostEqual(normalized_score(0.6, 0.5, 0.4), 0.0)

    def test_uniform_average(self):
        self.assertAlmostEqual(uniform_average({"a": 0.5, "b": 1.0}), 0.75)
        with self.assertRaises(ValueError):
            uniform_average({})


class TestEvaluateAccuracy(unittest.TestCase):
    def test_perfect_and_zero(self):
        suite = make_toy_suite(seed=0, n_train=4, n_eval=4)
        samples = suite.dataset.eval("math")
        # stub that always answers with the gold answer of the first sample
        gold = samples[0].answer
        model = StubModel(suite.tokenizer.encode(gold) + [suite.tokenizer.eos_id])
        acc = evaluate_accuracy(
            model, samples, suite.verifiers["math"], suite.decode,
            decode=DecodeConfig(max_new_tokens=8), eos_id=suite.tokenizer.eos_id,
        )
        # only samples whose answer equals gold pass
        expected = sum(1 for s in samples if s.answer == gold) / len(samples)
        self.assertAlmostEqual(acc, expected)

        wrong = StubModel(suite.tokenizer.encode("99999") + [suite.tokenizer.eos_id])
        acc0 = evaluate_accuracy(
            wrong, samples, suite.verifiers["math"], suite.decode,
            decode=DecodeConfig(max_new_tokens=8), eos_id=suite.tokenizer.eos_id,
        )
        self.assertAlmostEqual(acc0, 0.0)

    def test_empty_samples(self):
        suite = make_toy_suite(seed=0, n_train=2, n_eval=2)
        acc = evaluate_accuracy(
            StubModel([1]), [], suite.verifiers["math"], suite.decode,
        )
        self.assertAlmostEqual(acc, 0.0)  # no samples -> no crash, 0


if __name__ == "__main__":
    unittest.main()