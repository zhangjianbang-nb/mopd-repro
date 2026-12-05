"""Unit tests for the MOPD loss functions (paper Eq. 1/3/4/5).

Expected values are computed with plain-Python ``math`` (an independent
re-implementation) so the tests do not just re-run the same torch code.
"""

import math
import unittest

import _bootstrap  # noqa: F401  (puts ../src on sys.path)

import torch
import torch.nn.functional as F

from mopd.losses import (
    clip_advantage,
    naive_topk_reverse_kl,
    policy_entropy,
    policy_gradient_loss,
    reverse_kl_tokens,
    teacher_advantage,
    topk_distillation_loss,
)


class TestReverseKL(unittest.TestCase):
    def test_zero_when_student_equals_teacher(self):
        torch.manual_seed(0)
        logits = torch.randn(2, 3, 7)
        log_probs = F.log_softmax(logits, dim=-1)
        kl = reverse_kl_tokens(logits, log_probs)
        self.assertTrue(torch.allclose(kl, torch.zeros_like(kl), atol=1e-6))

    def test_matches_manual_computation(self):
        # student: uniform at t=0, softmax([1,0,0]) at t=1
        student_logits = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]])
        # teacher: uniform at t=0, [0.5, 0.25, 0.25] at t=1
        teacher_log_probs = torch.tensor(
            [[[math.log(1 / 3)] * 3, [math.log(0.5), math.log(0.25), math.log(0.25)]]]
        )
        kl = reverse_kl_tokens(student_logits, teacher_log_probs)[0]

        # t=0: both uniform -> KL = 0
        self.assertAlmostEqual(float(kl[0]), 0.0, places=6)
        # t=1: p = softmax([1,0,0])
        e = math.e
        p = [e / (e + 2), 1 / (e + 2), 1 / (e + 2)]
        q = [0.5, 0.25, 0.25]
        expected = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
        self.assertAlmostEqual(float(kl[1]), expected, places=6)

    def test_nonnegative_on_random_inputs(self):
        torch.manual_seed(1)
        for _ in range(5):
            s = torch.randn(2, 4, 9)
            t = torch.randn(2, 4, 9)
            kl = reverse_kl_tokens(s, F.log_softmax(t, dim=-1))
            self.assertTrue((kl >= -1e-6).all())

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            reverse_kl_tokens(torch.randn(1, 2, 3), torch.randn(1, 3, 3))


class TestAdvantage(unittest.TestCase):
    def test_values_and_stop_gradient(self):
        teacher = torch.tensor([[math.log(0.5), math.log(0.25)]], requires_grad=False)
        student = torch.tensor([[math.log(0.25), math.log(0.5)]], requires_grad=True)
        adv = teacher_advantage(teacher, student)
        self.assertFalse(adv.requires_grad)  # sg[.] — detached
        expected = torch.tensor([[math.log(0.5) - math.log(0.25), math.log(0.25) - math.log(0.5)]])
        self.assertTrue(torch.allclose(adv, expected, atol=1e-6))
        # advantage values: [log 2, -log 2]
        self.assertAlmostEqual(float(adv[0, 0]), math.log(2), places=6)
        self.assertAlmostEqual(float(adv[0, 1]), -math.log(2), places=6)

    def test_clip(self):
        adv = torch.tensor([-9.0, -5.0, -0.1, 0.0, 2.3, 5.0, 9.0])
        clipped = clip_advantage(adv, a_max=5.0)
        expected = torch.tensor([-5.0, -5.0, -0.1, 0.0, 2.3, 5.0, 5.0])
        self.assertTrue(torch.allclose(clipped, expected))

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            teacher_advantage(torch.randn(1, 2), torch.randn(1, 3))


class TestPolicyGradientLoss(unittest.TestCase):
    def test_matches_manual_computation(self):
        # B=1, T=2, V=3, uniform student -> log p = -log 3 everywhere
        student_logits = torch.zeros(1, 2, 3, requires_grad=True)
        response_ids = torch.tensor([[0, 1]])
        teacher_lp = torch.tensor([[math.log(0.5), math.log(0.25)]])

        adv = [math.log(0.5) + math.log(3), math.log(0.25) + math.log(3)]  # both within +-5
        expected = -(adv[0] * -math.log(3) + adv[1] * -math.log(3)) / 2

        loss = policy_gradient_loss(student_logits, response_ids, teacher_lp, a_max=5.0)
        self.assertAlmostEqual(float(loss), expected, places=6)

    def test_gradient_direction(self):
        # positive advantage (teacher likes the sampled token more) must, after a
        # gradient step, INCREASE the student log-prob of that token.
        torch.manual_seed(2)
        model = torch.nn.Embedding(5, 4)
        head = torch.nn.Linear(4, 5, bias=False)

        def logits_of(ids):
            return head(model(ids))

        prompt_ids = torch.tensor([[1, 2]])
        resp_ids = torch.tensor([[3, 4]])
        full = torch.cat([prompt_ids, resp_ids], dim=1)
        teacher_lp = torch.tensor([[math.log(0.9), math.log(0.9)]])  # strongly positive adv

        opt = torch.optim.SGD(list(model.parameters()) + list(head.parameters()), lr=1.0)

        def sampled_logprobs():
            lp = F.log_softmax(logits_of(full), -1)[0, 1:3]  # [2, V]
            return lp.gather(1, resp_ids[0].unsqueeze(-1)).squeeze(1)  # [2]

        before = sampled_logprobs()
        loss = policy_gradient_loss(logits_of(full)[0, 1:3].unsqueeze(0), resp_ids, teacher_lp)
        opt.zero_grad()
        loss.backward()
        opt.step()
        after = sampled_logprobs()
        self.assertTrue((after.detach() > before.detach()).all())

    def test_clipping_bounds_effective_advantage(self):
        # With a_max small, the loss must equal the hand-computed loss with clipped
        # advantages (i.e. clipping actually caps the coefficient).
        student_logits = torch.zeros(1, 1, 3)
        response_ids = torch.tensor([[0]])
        teacher_lp = torch.tensor([[math.log(0.9)]])  # adv = log 2.7 ~ 0.99 > a_max=0.5
        loss = policy_gradient_loss(student_logits, response_ids, teacher_lp, a_max=0.5)
        expected = -(0.5 * -math.log(3))  # clipped advantage 0.5
        self.assertAlmostEqual(float(loss), expected, places=6)

    def test_length_normalization(self):
        # per-token mean => repeating identical positions does not change the loss
        torch.manual_seed(3)
        logits1 = torch.randn(1, 1, 6)
        teacher1 = torch.randn(1, 1)
        lp1 = policy_gradient_loss(logits1, torch.tensor([[2]]), teacher1)
        logits_t = logits1.expand(1, 5, 6).contiguous()
        teacher_t = teacher1.expand(1, 5).contiguous()
        lp_t = policy_gradient_loss(logits_t, torch.tensor([[2, 2, 2, 2, 2]]), teacher_t)
        self.assertAlmostEqual(float(lp1), float(lp_t), places=6)


class TestTopKLoss(unittest.TestCase):
    def _teacher(self, V=6, k=3):
        teacher_logits = torch.tensor([2.0, 1.0, 0.5, -1.0, -2.0, -3.0])
        log_probs = F.log_softmax(teacher_logits, dim=-1)
        topk_lp, topk_ids = torch.topk(log_probs, k, dim=-1)
        return teacher_logits, log_probs, topk_ids, topk_lp.exp()

    def test_minimized_at_teacher_match(self):
        _, _, topk_ids, topk_probs = self._teacher()
        teacher_logits = torch.tensor([2.0, 1.0, 0.5, -1.0, -2.0, -3.0])
        # student == teacher -> every top-k term is 0 -> loss == 0
        loss = topk_distillation_loss(teacher_logits.view(1, 1, -1), topk_ids.view(1, 1, -1),
                                      topk_probs.view(1, 1, -1))
        self.assertAlmostEqual(float(loss), 0.0, places=6)

    def test_perturbation_increases_loss(self):
        _, _, topk_ids, topk_probs = self._teacher()
        teacher_logits = torch.tensor([2.0, 1.0, 0.5, -1.0, -2.0, -3.0])
        base = topk_distillation_loss(teacher_logits.view(1, 1, -1), topk_ids.view(1, 1, -1),
                                      topk_probs.view(1, 1, -1))
        perturbed = topk_distillation_loss((teacher_logits * 2.0).view(1, 1, -1), topk_ids.view(1, 1, -1),
                                           topk_probs.view(1, 1, -1))
        self.assertGreater(float(perturbed), float(base) + 1e-6)

    def test_correction_term_is_what_moves_the_minimum(self):
        # The paper: without the `-pi_theta + pi_phi` correction, the naive
        # truncated reverse KL is NOT minimized at pi_theta = pi_phi on the top-k
        # set (its per-term optimum sits at q/e, reachable by dumping mass off
        # the top-k). With the correction the minimum is exactly at pi_theta = pi_phi.
        V, k = 6, 3
        teacher_logits = torch.tensor([2.0, 1.0, 0.5, -1.0, -2.0, -3.0])
        teacher_probs = F.softmax(teacher_logits, dim=-1)
        topk_lp, topk_ids = torch.topk(F.log_softmax(teacher_logits, dim=-1), k, dim=-1)
        topk_probs = topk_lp.exp()

        # student that puts q/e on the top-k set and the rest of the mass elsewhere
        alpha = 1.0 / math.e
        p_top = teacher_probs[topk_ids] * alpha  # [k]
        rest = (1.0 - p_top.sum()) / (V - k)
        p_full = torch.zeros(V)
        p_full[topk_ids] = p_top
        p_full[[i for i in range(V) if i not in topk_ids.tolist()]] = rest
        student_at_alpha = p_full.log().view(1, 1, -1)  # logits = log p reproduces p

        eq_logits = teacher_logits.view(1, 1, -1)
        naive_alpha = naive_topk_reverse_kl(student_at_alpha, topk_ids.view(1, 1, -1),
                                            topk_probs.view(1, 1, -1))
        naive_eq = naive_topk_reverse_kl(eq_logits, topk_ids.view(1, 1, -1), topk_probs.view(1, 1, -1))
        corr_alpha = topk_distillation_loss(student_at_alpha, topk_ids.view(1, 1, -1),
                                            topk_probs.view(1, 1, -1))
        corr_eq = topk_distillation_loss(eq_logits, topk_ids.view(1, 1, -1), topk_probs.view(1, 1, -1))

        # naive: strictly lower away from equality (minimum is NOT at pi_theta=pi_phi)
        self.assertLess(float(naive_alpha), float(naive_eq) - 1e-6)
        # corrected: equality is the minimum (value 0); the alpha point is strictly worse
        self.assertAlmostEqual(float(corr_eq), 0.0, places=6)
        self.assertGreater(float(corr_alpha), float(corr_eq) + 1e-6)

    def test_shape_validation(self):
        ids = torch.randint(0, 6, (1, 2, 3))
        probs = torch.rand(1, 2, 3)
        probs = probs / probs.sum(-1, keepdim=True)
        logits = torch.randn(1, 2, 6)
        with self.assertRaises(ValueError):
            topk_distillation_loss(logits, ids, torch.rand(1, 2, 4))
        with self.assertRaises(ValueError):
            topk_distillation_loss(logits, ids.unsqueeze(0), probs.unsqueeze(0))


class TestEntropy(unittest.TestCase):
    def test_entropy_values(self):
        # uniform over 4 -> log 4; deterministic -> 0
        logits = torch.zeros(1, 2, 4)
        ent = policy_entropy(logits)
        self.assertTrue(torch.allclose(ent, torch.full((1, 2), math.log(4)), atol=1e-6))
        sharp = torch.tensor([[[30.0, 0.0, 0.0, 0.0]]])
        self.assertLess(float(policy_entropy(sharp).mean()), 1e-6)


if __name__ == "__main__":
    unittest.main()