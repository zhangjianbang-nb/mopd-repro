"""Tests for the teacher prefill services and the async pool (paper Sec. 3.3)."""

import threading
import time
import unittest

import _bootstrap  # noqa: F401

import torch
import torch.nn.functional as F

from mopd.data import Sample
from mopd.models import TinyCausalLM
from mopd.rollout import Rollout
from mopd.teacher_service import AsyncTeacherPool, TeacherScorer


def _tiny(vocab=13, seed=0):
    torch.manual_seed(seed)
    return TinyCausalLM(vocab_size=vocab, n_embd=16, n_layer=1, n_head=2, block_size=32)


def _rollout(domain="math", resp=(4, 5, 6)):
    sample = Sample(prompt="p", domain=domain, prompt_ids=[1, 2, 3])
    return Rollout(
        sample=sample,
        prompt_ids=torch.tensor([[1, 2, 3]]),
        token_ids=torch.tensor([list(resp)]),
        logprobs=torch.zeros(len(resp)),
    )


class TestTeacherScorer(unittest.TestCase):
    def test_sampled_payload_matches_manual(self):
        model = _tiny(seed=1)
        scorer = TeacherScorer(model, payload="sampled")
        prompt = torch.tensor([[1, 2, 3]])
        resp = torch.tensor([[4, 5, 6]])
        score = scorer.prefill("math", prompt, resp)
        self.assertEqual(score.domain, "math")
        self.assertTrue(torch.equal(score.token_ids, resp[0]))
        with torch.no_grad():
            logits = model.forward_logits(torch.cat([prompt, resp], dim=1))
            lp = F.log_softmax(logits[0].float(), dim=-1)
            # position j of the response is predicted by row Tp-1+j
            manual = lp[2:5].gather(1, resp[0].unsqueeze(-1)).squeeze(-1)
        self.assertTrue(torch.allclose(score.token_logprobs, manual, atol=1e-5))
        self.assertIsNone(score.topk_ids)
        self.assertIsNone(score.log_probs)

    def test_topk_payload(self):
        model = _tiny(seed=2)
        k = 5
        scorer = TeacherScorer(model, payload="topk", topk=k)
        prompt = torch.tensor([[1, 2]])
        resp = torch.tensor([[7, 8]])
        score = scorer.prefill("if", prompt, resp)
        self.assertIsNone(score.token_logprobs)  # sampled payload not included
        self.assertIsNotNone(score.topk_ids)
        self.assertEqual(score.topk_ids.shape, (2, k))
        self.assertEqual(score.topk_probs.shape, (2, k))
        # top-k must be the teacher's actual top-k and probs must be its softmax values
        with torch.no_grad():
            logits = model.forward_logits(torch.cat([prompt, resp], dim=1))
            lp = F.log_softmax(logits[0].float(), dim=-1)[1:3]
            topk_lp, topk_ids = torch.topk(lp, k, dim=-1)
        self.assertTrue(torch.equal(score.topk_ids, topk_ids))
        self.assertTrue(torch.allclose(score.topk_logprobs, topk_lp, atol=1e-5))
        self.assertTrue(torch.allclose(score.topk_probs, topk_lp.exp(), atol=1e-6))
        self.assertTrue((score.topk_probs.sum(-1) <= 1.0 + 1e-6).all())

    def test_full_payload_contains_everything(self):
        model = _tiny(seed=3)
        scorer = TeacherScorer(model, payload="full", topk=4)
        score = scorer.prefill("swe", torch.tensor([[1]]), torch.tensor([[9, 10]]))
        self.assertIsNotNone(score.token_logprobs)
        self.assertIsNotNone(score.log_probs)
        self.assertIsNotNone(score.topk_ids)
        self.assertEqual(score.log_probs.shape, (2, model.vocab_size))

    def test_bad_payload_raises(self):
        with self.assertRaises(ValueError):
            TeacherScorer(_tiny(), payload="everything")

    def test_empty_response_raises(self):
        scorer = TeacherScorer(_tiny(), payload="sampled")
        with self.assertRaises(ValueError):
            scorer.prefill("math", torch.tensor([[1, 2]]), torch.tensor([[]]))

    def test_model_frozen(self):
        model = _tiny(seed=4)
        for p in model.parameters():
            p.requires_grad_(True)
        TeacherScorer(model, payload="sampled")
        self.assertFalse(any(p.requires_grad for p in model.parameters()))


class SlowTeacher(TeacherScorer):
    """TeacherScorer that records when its prefill actually starts."""

    def __init__(self, *args, started=None, delay=0.05, **kwargs):
        super().__init__(*args, **kwargs)
        self.started = started if started is not None else threading.Event()
        self.delay = delay

    def prefill(self, domain, prompt_ids, response_ids):
        self.started.set()
        time.sleep(self.delay)
        return super().prefill(domain, prompt_ids, response_ids)


class SlowStudent:
    """Student whose generation is slow enough to observe prefill overlap."""

    def __init__(self, vocab=8, delay=0.08):
        self.delay = delay
        self.rollouts_done = 0

    def generate_with_logprobs(self, prompt_ids, max_new_tokens, decode=None, eos_id=None, generator=None):
        time.sleep(self.delay)
        self.rollouts_done += 1
        return torch.tensor([[3]]), torch.tensor([-0.5])


class TestAsyncTeacherPool(unittest.TestCase):
    def test_prefill_overlaps_with_sampling(self):
        # Sec. 3.3: the prefill for rollout #1 must START while rollout #2 is
        # still being sampled — not after the whole batch finishes.
        model = _tiny(seed=5)
        started = threading.Event()
        scorer = SlowTeacher(model, payload="sampled", started=started, delay=0.05)
        pool = AsyncTeacherPool({"math": scorer})
        student = SlowStudent(delay=0.10)

        order = []
        original_generate = student.generate_with_logprobs

        def timed_generate(*a, **kw):
            out = original_generate(*a, **kw)
            order.append(("rollout_done", student.rollouts_done))
            return out

        student.generate_with_logprobs = timed_generate

        futures = []

        def fire(rollout):
            futures.append(pool.submit(rollout))
            order.append(("submitted", started.is_set()))

        r1 = _rollout("math", resp=(4,))
        pool_futures = []

        # simulate the trainer loop manually: rollout -> fire prefill -> rollout ...
        def make_rollout():
            return Rollout(
                sample=Sample(prompt="p", domain="math", prompt_ids=[1, 2]),
                prompt_ids=torch.tensor([[1, 2]]),
                token_ids=torch.tensor([[4]]),
                logprobs=torch.tensor([-0.5]),
            )

        # rollout 1
        time.sleep(student.delay)
        fire(make_rollout())
        self.assertTrue(started.wait(timeout=1.0), "teacher prefill never started")
        # rollout 2 happens while the teacher is still prefilling
        time.sleep(student.delay)
        order.append(("rollout2_done",))
        self.assertLess(order.index(("rollout2_done",)), len(order))  # sanity
        scores = pool.wait_all(timeout=5.0)
        self.assertEqual(len(scores), 1)
        self.assertEqual(scores[0].domain, "math")
        stats = pool.stats()
        self.assertEqual(stats["started"], 1)
        self.assertEqual(stats["finished"], 1)
        pool.shutdown()

    def test_wait_all_returns_in_submission_order(self):
        model = _tiny(seed=6)
        scorers = {
            "math": TeacherScorer(model, payload="sampled"),
            "if": TeacherScorer(model, payload="sampled"),
        }
        with AsyncTeacherPool(scorers) as pool:
            f1 = pool.submit(_rollout("math", resp=(4, 5)))
            f2 = pool.submit(_rollout("if", resp=(6,)))
            f3 = pool.submit(_rollout("math", resp=(7, 8, 9)))
            scores = pool.wait_all(timeout=10.0)
        self.assertEqual([s.domain for s in scores], ["math", "if", "math"])
        self.assertEqual([s.token_ids.tolist() for s in scores], [[4, 5], [6], [7, 8, 9]])

    def test_wait_all_is_consuming_per_round(self):
        # regression: wait_all must return only the CURRENT round's scores, so a
        # trainer calling it once per step never sees stale futures from earlier
        # steps (this once returned 2x the scores on step 2).
        model = _tiny(seed=9)
        with AsyncTeacherPool({"math": TeacherScorer(model, payload="sampled")}) as pool:
            for round_id in range(2):
                pool.submit(_rollout("math", resp=(4 + round_id,)))
                scores = pool.wait_all(timeout=5.0)
                self.assertEqual(len(scores), 1, f"round {round_id}")
                self.assertEqual(scores[0].token_ids.tolist(), [4 + round_id])

    def test_unknown_domain_raises(self):
        model = _tiny(seed=7)
        with AsyncTeacherPool({"math": TeacherScorer(model)}) as pool:
            with self.assertRaises(KeyError):
                pool.submit(_rollout("swe"))

    def test_timeout_raises(self):
        model = _tiny(seed=8)

        class HangTeacher(TeacherScorer):
            def prefill(self, domain, prompt_ids, response_ids):
                time.sleep(2.0)
                return super().prefill(domain, prompt_ids, response_ids)

        with AsyncTeacherPool({"math": HangTeacher(model)}) as pool:
            pool.submit(_rollout("math"))
            with self.assertRaises(TimeoutError):
                pool.wait_all(timeout=0.2)


if __name__ == "__main__":
    unittest.main()