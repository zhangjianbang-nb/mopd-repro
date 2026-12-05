"""Tests for the HFCausalLM adapter (offline, random-init GPT-2 — no downloads)."""

import unittest

import _bootstrap  # noqa: F401

import torch

from mopd.config import DecodeConfig
from mopd.models import HFCausalLM
from mopd.rollout import on_policy_rollout, teacher_force_logits
from mopd.data import Sample

try:
    from transformers import GPT2Config, GPT2LMHeadModel  # type: ignore

    TRANSFORMERS = True
except ImportError:  # pragma: no cover
    TRANSFORMERS = False


def _random_gpt2_path(tmpdir):
    """Save a random-init tiny GPT-2 to a local directory (offline)."""
    import os

    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=61,
            n_positions=48,
            n_embd=32,
            n_layer=1,
            n_head=2,
            eos_token_id=None,
            pad_token_id=None,
            bos_token_id=None,
        )
    )
    path = os.path.join(tmpdir, "gpt2-tiny")
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    return path


class TestHFCausalLM(unittest.TestCase):
    @unittest.skipUnless(TRANSFORMERS, "transformers not installed")
    def test_adapter_interface_and_generation(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = _random_gpt2_path(tmp)
            lm = HFCausalLM(path, device="cpu")
            self.assertEqual(lm.vocab_size, 61)
            idx = torch.randint(0, 61, (1, 6))
            logits = lm.forward_logits(idx)
            self.assertEqual(logits.shape, (1, 6, 61))
            gen = torch.Generator()
            gen.manual_seed(0)
            ids, logprobs = lm.generate_with_logprobs(
                idx[:, :3], max_new_tokens=4,
                decode=DecodeConfig(max_new_tokens=4), generator=gen,
            )
            self.assertEqual(ids.shape, (1, 4))
            self.assertEqual(logprobs.shape, (4,))
            self.assertTrue((logprobs <= 1e-6).all())

    @unittest.skipUnless(TRANSFORMERS, "transformers not installed")
    def test_works_with_rollout_helpers(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = _random_gpt2_path(tmp)
            lm = HFCausalLM(path, device="cpu")
            sample = Sample(prompt="x", domain="math", prompt_ids=[5, 6, 7])
            rollouts = on_policy_rollout(
                lm, [sample], decode=DecodeConfig(max_new_tokens=3),
                generator=torch.Generator().manual_seed(1),
            )
            self.assertEqual(rollouts[0].length, 3)
            logits = teacher_force_logits(
                lm, rollouts[0].prompt_ids, rollouts[0].token_ids
            )
            self.assertEqual(logits.shape[1], 3)


if __name__ == "__main__":
    unittest.main()