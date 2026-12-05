"""Tests for Stage-1 general SFT."""

import unittest

import _bootstrap  # noqa: F401

import torch
import torch.nn.functional as F

from mopd.data import Sample
from mopd.models import TinyCausalLM
from mopd.stage1_sft import sft_loss, sft_train
from mopd.toys import gold_response_ids, make_toy_suite


class TestSFTLoss(unittest.TestCase):
    def test_supervises_only_response_span(self):
        torch.manual_seed(0)
        model = TinyCausalLM(vocab_size=11, n_embd=16, n_layer=1, n_head=2, block_size=16)
        seq = torch.tensor([[1, 2, 3, 4, 5]])  # prompt [1,2], response [3,4,5]
        tl = 3
        loss = sft_loss(model, [seq], [tl])
        with torch.no_grad():
            logits = model.forward_logits(seq)
            # gold = seq[1:] has 4 tokens; tl=3 => supervise the last 3 (start=1)
            manual = F.cross_entropy(logits[0, :-1][1:], seq[0, 1:][1:])
        self.assertAlmostEqual(float(loss), float(manual), places=6)

    def test_target_longer_than_seq_raises(self):
        model = TinyCausalLM(vocab_size=11, n_embd=16, n_layer=1, n_head=2)
        seq = torch.tensor([[1, 2, 3]])
        with self.assertRaises(ValueError):
            sft_loss(model, [seq], [10])


class TestSFTTrain(unittest.TestCase):
    def test_loss_decreases_on_repeated_pattern(self):
        torch.manual_seed(0)
        model = TinyCausalLM(vocab_size=11, n_embd=32, n_layer=1, n_head=2, block_size=16)
        corpus = [
            Sample(prompt="ab", domain="math", prompt_ids=[5, 6], answer="cd") for _ in range(4)
        ]
        history = sft_train(
            model,
            corpus,
            encode_response=lambda s: [3, 4],
            steps=25,
            batch_size=4,
            lr=1e-2,
            seed=0,
        )["history"]
        self.assertEqual(len(history), 25)
        self.assertLess(history[-1], history[0])

    def test_toy_suite_corpus_trains(self):
        suite = make_toy_suite(seed=0, n_train=16, n_eval=4)
        torch.manual_seed(0)
        model = TinyCausalLM(
            vocab_size=suite.tokenizer.vocab_size, n_embd=32, n_layer=1, n_head=2, block_size=64
        )
        corpus = suite.dataset.all_train()
        history = sft_train(
            model,
            corpus,
            encode_response=lambda s: gold_response_ids(suite, s),
            steps=10,
            batch_size=8,
            lr=3e-3,
            seed=0,
        )["history"]
        self.assertLess(history[-1], history[0])


if __name__ == "__main__":
    unittest.main()