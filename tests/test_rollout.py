"""Tests for on-policy rollouts and teacher-forced logits."""

import unittest

import _bootstrap  # noqa: F401

import torch
import torch.nn.functional as F

from mopd.config import DecodeConfig
from mopd.data import Sample
from mopd.models import TinyCausalLM
from mopd.rollout import encode_prompt, on_policy_rollout, teacher_force_logits


def _tiny(vocab=17, seed=0):
    torch.manual_seed(seed)
    return TinyCausalLM(vocab_size=vocab, n_embd=16, n_layer=1, n_head=2, block_size=32)


def _sample(domain="math", n_ids=3):
    return Sample(prompt="p", domain=domain, prompt_ids=list(range(1, n_ids + 1)))


class StubLM:
    """Deterministic stand-in model for rollout mechanics tests."""

    def __init__(self, vocab=8, next_tok=3):
        self.vocab = vocab
        self.next_tok = next_tok
        self.calls = 0

    def forward_logits(self, idx):
        B, T = idx.shape
        logits = torch.zeros(B, T, self.vocab)
        logits[..., self.next_tok] = 5.0
        return logits

    def generate_with_logprobs(self, prompt_ids, max_new_tokens, decode=None, eos_id=None, generator=None):
        self.calls += 1
        ids = []
        for _ in range(max_new_tokens):
            ids.append(self.next_tok)
            if eos_id is not None and self.next_tok == eos_id:
                break
        return torch.tensor([ids]), torch.full((len(ids),), -0.5)


class TestGenerate(unittest.TestCase):
    def test_shapes_and_logprob_range(self):
        model = _tiny()
        sample = _sample()
        gen = torch.Generator()
        gen.manual_seed(0)
        prompt_ids = encode_prompt(sample)
        ids, logprobs = model.generate_with_logprobs(
            prompt_ids, max_new_tokens=6, decode=DecodeConfig(max_new_tokens=6), generator=gen
        )
        self.assertEqual(ids.shape[0], 1)
        self.assertLessEqual(ids.shape[1], 6)
        self.assertEqual(ids.shape[1], logprobs.shape[0])
        self.assertTrue((logprobs <= 1e-6).all())  # log-probs are <= 0
        self.assertTrue((ids >= 0).all() and (ids < model.vocab_size).all())

    def test_recorded_logprobs_match_recomputation(self):
        model = _tiny(seed=3)
        sample = _sample()
        gen = torch.Generator()
        gen.manual_seed(7)
        prompt_ids = encode_prompt(sample)
        ids, logprobs = model.generate_with_logprobs(
            prompt_ids, max_new_tokens=5, decode=DecodeConfig(max_new_tokens=5), generator=gen
        )
        # replay: teacher-force the full sequence and re-gather at the same positions
        full = torch.cat([prompt_ids, ids], dim=1)
        with torch.no_grad():
            logits = model.forward_logits(full)
            log_probs = F.log_softmax(logits[0].float(), dim=-1)
            tp = prompt_ids.shape[1]
            replayed = log_probs[tp - 1 : tp + ids.shape[1] - 1].gather(1, ids[0].unsqueeze(-1)).squeeze(1)
        self.assertTrue(torch.allclose(replayed, logprobs, atol=1e-5))

    def test_greedy_at_near_zero_temperature(self):
        model = _tiny(seed=5)
        sample = _sample()
        prompt_ids = encode_prompt(sample)
        with torch.no_grad():
            argmax = int(model.forward_logits(prompt_ids)[0, -1].argmax())
        ids, _ = model.generate_with_logprobs(
            prompt_ids,
            max_new_tokens=3,
            decode=DecodeConfig(temperature=1e-5, max_new_tokens=3),
        )
        self.assertEqual(int(ids[0, 0]), argmax)

    def test_eos_stops_generation(self):
        model = StubLM(vocab=8, next_tok=2)
        sample = _sample()
        ids, logprobs = model.generate_with_logprobs(
            encode_prompt(sample), max_new_tokens=10, eos_id=2
        )
        self.assertEqual(ids.shape[1], 1)  # stopped right after eos
        self.assertEqual(int(ids[0, 0]), 2)

    def test_max_new_tokens_cap(self):
        model = StubLM(vocab=8, next_tok=3)
        ids, _ = model.generate_with_logprobs(
            encode_prompt(_sample()), max_new_tokens=4, eos_id=None
        )
        self.assertEqual(ids.shape[1], 4)


class TestOnPolicyRollout(unittest.TestCase):
    def test_callback_fires_per_rollout_in_order(self):
        model = _tiny()
        samples = [_sample(domain="math"), _sample(domain="if"), _sample(domain="swe")]
        seen = []
        gen = torch.Generator()
        gen.manual_seed(0)
        rollouts = on_policy_rollout(
            model, samples, decode=DecodeConfig(max_new_tokens=3),
            generator=gen, on_rollout=lambda r: seen.append(r.sample.prompt),
        )
        self.assertEqual(len(rollouts), 3)
        self.assertEqual(seen, [s.prompt for s in samples])
        for r, s in zip(rollouts, samples):
            self.assertEqual(r.domain, s.domain)
            self.assertEqual(r.token_ids.shape[0], 1)
            self.assertEqual(r.logprobs.shape[0], r.token_ids.shape[1])
            self.assertEqual(r.length, r.token_ids.shape[1])

    def test_stub_model_path(self):
        model = StubLM()
        rollouts = on_policy_rollout(model, [_sample()], decode=DecodeConfig(max_new_tokens=2))
        self.assertEqual(model.calls, 1)
        self.assertEqual(rollouts[0].length, 2)


class TestTeacherForceLogits(unittest.TestCase):
    def test_position_alignment(self):
        model = _tiny(seed=11)
        prompt_ids = torch.tensor([[1, 2, 3]])
        resp_ids = torch.tensor([[4, 5]])
        sliced = teacher_force_logits(model, prompt_ids, resp_ids)
        full = torch.cat([prompt_ids, resp_ids], dim=1)
        with torch.no_grad():
            whole = model.forward_logits(full)
        # row j of the slice must equal logits at position tp + j - 1
        self.assertTrue(torch.allclose(sliced[0, 0], whole[0, 2], atol=1e-6))
        self.assertTrue(torch.allclose(sliced[0, 1], whole[0, 3], atol=1e-6))
        self.assertEqual(sliced.shape, (1, 2, model.vocab_size))

    def test_1d_inputs_accepted(self):
        model = _tiny(seed=12)
        out = teacher_force_logits(model, torch.tensor([1, 2]), torch.tensor([3, 4]))
        self.assertEqual(out.shape[1], 2)


if __name__ == "__main__":
    unittest.main()