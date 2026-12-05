"""Tests for the Stage-3 MOPD trainer (routing, async prefill, both losses)."""

import unittest

import _bootstrap  # noqa: F401

import torch

from mopd.config import DecodeConfig, MOPDConfig
from mopd.data import Sample
from mopd.models import TinyCausalLM
from mopd.routing import TeacherRouter
from mopd.stage3_mopd import MOPDTrainer
from mopd.teacher_service import AsyncTeacherPool, TeacherScore, TeacherScorer
from mopd.toys import make_toy_suite


def _build(loss="pg", payload=None, a_max=5.0, topk=8, monitor=True, seed=0):
    suite = make_toy_suite(seed=seed, n_train=12, n_eval=4)
    torch.manual_seed(seed)
    student = TinyCausalLM(
        vocab_size=suite.tokenizer.vocab_size, n_embd=32, n_layer=1, n_head=2, block_size=64
    )
    # fake "teachers": the same tiny model per domain (same-origin stand-in)
    teachers = {
        d: TinyCausalLM(
            vocab_size=suite.tokenizer.vocab_size, n_embd=32, n_layer=1, n_head=2, block_size=64
        )
        for d in ("math", "if", "swe")
    }
    if payload is None:
        payload = "sampled" if loss == "pg" else "topk"
    scorers = {d: TeacherScorer(teachers[d], payload=payload, topk=topk) for d in teachers}
    router = TeacherRouter(scorers)
    pool = AsyncTeacherPool(scorers)
    cfg = MOPDConfig(
        loss=loss, lr=1e-3, batch_size=6, a_max=a_max, topk=topk,
        monitor=monitor, log_every=0,
    )
    decode = DecodeConfig(max_new_tokens=6)
    trainer = MOPDTrainer(
        student, router, pool, cfg, decode=decode,
        eos_id=suite.tokenizer.eos_id,
    )
    return suite, trainer, pool


class TestMOPDTrainer(unittest.TestCase):
    def test_pg_step_runs_and_updates_student(self):
        suite, trainer, pool = _build(loss="pg")
        try:
            before = [p.clone() for p in trainer.student.parameters()]
            samples = suite.dataset.all_train()[:6]
            stats = trainer.train_step(samples)
            self.assertGreater(stats.n_tokens, 0)
            self.assertTrue(torch.isfinite(torch.tensor(stats.loss)))
            after = list(trainer.student.parameters())
            self.assertTrue(any(not torch.equal(b, a) for b, a in zip(before, after)))
            self.assertGreaterEqual(stats.clip_frac, 0.0)
            self.assertLessEqual(stats.clip_frac, 1.0)
        finally:
            pool.shutdown()

    def test_topk_step_runs(self):
        suite, trainer, pool = _build(loss="topk", topk=8)
        try:
            stats = trainer.train_step(suite.dataset.all_train()[:4])
            self.assertTrue(torch.isfinite(torch.tensor(stats.loss)))
        finally:
            pool.shutdown()

    def test_monitoring_produces_kl_and_entropy(self):
        suite, trainer, pool = _build(loss="pg", payload="full", monitor=True)
        try:
            stats = trainer.train_step(suite.dataset.all_train()[:4])
            self.assertIsNotNone(stats.mean_kl)
            self.assertIsNotNone(stats.mean_entropy)
            self.assertGreater(stats.mean_kl, 0.0)
        finally:
            pool.shutdown()

    def test_monitoring_unavailable_with_sampled_payload(self):
        suite, trainer, pool = _build(loss="pg", payload="sampled", monitor=True)
        try:
            stats = trainer.train_step(suite.dataset.all_train()[:4])
            self.assertIsNone(stats.mean_kl)  # KL needs the full distribution
        finally:
            pool.shutdown()

    def test_pg_loss_requires_sampled_payload(self):
        suite, trainer, pool = _build(loss="pg", payload="topk")
        try:
            with self.assertRaises(ValueError):
                trainer.train_step(suite.dataset.all_train()[:2])
        finally:
            pool.shutdown()

    def test_topk_loss_requires_topk_payload(self):
        suite, trainer, pool = _build(loss="topk", payload="sampled")
        try:
            with self.assertRaises(ValueError):
                trainer.train_step(suite.dataset.all_train()[:2])
        finally:
            pool.shutdown()

    def test_clip_fraction_with_tiny_a_max(self):
        suite, trainer, pool = _build(loss="pg", a_max=1e-9)
        try:
            stats = trainer.train_step(suite.dataset.all_train()[:4])
            # with a near-zero clip bound essentially every token is clipped
            self.assertGreater(stats.clip_frac, 0.5)
        finally:
            pool.shutdown()

    def test_routing_error_propagates(self):
        suite, trainer, pool = _build(loss="pg")

        class LyingPool:
            def submit(self, rollout, prompt_ids=None):
                return pool.submit(rollout)

            def wait_all(self, timeout=None):
                scores = pool.wait_all(timeout=timeout)
                # corrupt the domain of the first score
                scores[0] = TeacherScore(
                    domain="wrong-domain",
                    token_ids=scores[0].token_ids,
                    token_logprobs=scores[0].token_logprobs,
                )
                return scores

        trainer.pool = LyingPool()
        try:
            with self.assertRaises(RuntimeError):
                trainer.train_step(suite.dataset.all_train()[:2])
        finally:
            pool.shutdown()

    def test_train_loop_with_ratio_mismatch_raises(self):
        suite, trainer, pool = _build(loss="pg")
        try:
            trainer.config.domain_ratio = (0.5, 0.5)  # only 2 entries, 3 teachers
            with self.assertRaises(ValueError):
                trainer.train(suite.dataset, steps=1, verbose=False)
        finally:
            pool.shutdown()

    def test_train_loop_runs(self):
        suite, trainer, pool = _build(loss="pg")
        try:
            result = trainer.train(
                suite.dataset, steps=2,
                domain_ratio={"math": 0.35, "if": 0.35, "swe": 0.30},
                batch_size=4, seed=0, verbose=False,
            )
            self.assertEqual(len(result["history"]), 2)
            for stats in result["history"]:
                self.assertTrue(torch.isfinite(torch.tensor(stats.loss)))
        finally:
            pool.shutdown()

    def test_bad_loss_name_raises(self):
        suite, trainer, pool = _build(loss="pg")
        pool.shutdown()
        trainer.config.loss = "reverse-kl-full"
        with self.assertRaises(ValueError):
            MOPDTrainer(trainer.student, trainer.router, pool, trainer.config)


if __name__ == "__main__":
    unittest.main()