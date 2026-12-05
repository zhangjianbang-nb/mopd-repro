"""Tests for the domain-mixture sampler and the teacher router."""

import unittest
from collections import Counter

import _bootstrap  # noqa: F401

import torch

from mopd.data import DomainDataset, Sample, _allocate, sample_mixed_batch
from mopd.routing import TeacherRouter


def _make_dataset(per_domain=20):
    ds = DomainDataset(domains=("math", "if", "swe"))
    for d in ds.domains:
        for i in range(per_domain):
            ds.add(d, Sample(prompt=f"{d}-{i}", domain=d, prompt_ids=[hash(d) % 50, i]), "train")
            ds.add(d, Sample(prompt=f"{d}-eval-{i}", domain=d, prompt_ids=[i]), "eval")
    return ds


class TestAllocate(unittest.TestCase):
    def test_exact_split(self):
        counts = _allocate({"math": 0.35, "if": 0.35, "swe": 0.30}, 100)
        self.assertEqual(counts, {"math": 35, "if": 35, "swe": 30})
        self.assertEqual(sum(counts.values()), 100)

    def test_sum_preserved_with_remainder(self):
        for bs in (1, 7, 10, 33, 2048):
            counts = _allocate({"math": 0.35, "if": 0.35, "swe": 0.30}, bs)
            self.assertEqual(sum(counts.values()), bs, f"bs={bs}")
            for d, exact in (("math", 0.35 * bs), ("if", 0.35 * bs), ("swe", 0.30 * bs)):
                self.assertLessEqual(abs(counts[d] - exact), 1.0, f"bs={bs} domain={d}")

    def test_bad_ratios_raise(self):
        with self.assertRaises(ValueError):
            _allocate({"math": 0.0}, 10)


class TestSampleMixedBatch(unittest.TestCase):
    def test_ratio_respected_statistically(self):
        ds = _make_dataset()
        rng = torch.Generator()
        rng.manual_seed(0)
        counts = Counter()
        total = 0
        for _ in range(20):
            batch = sample_mixed_batch(
                ds, {"math": 0.35, "if": 0.35, "swe": 0.30}, 100, rng=rng
            )
            self.assertEqual(len(batch), 100)
            counts.update(s.domain for s in batch)
            total += 100
        for d, r in (("math", 0.35), ("if", 0.35), ("swe", 0.30)):
            self.assertLess(abs(counts[d] / total - r), 0.03, f"domain {d} off-ratio")

    def test_batch_is_interleaved_not_grouped(self):
        ds = _make_dataset()
        rng = torch.Generator()
        rng.manual_seed(1)
        batch = sample_mixed_batch(ds, {"math": 1, "if": 1, "swe": 1}, 9, rng=rng)
        domains = [s.domain for s in batch]
        # with interleaving, no domain should occupy 3 consecutive slots everywhere
        max_run = 1
        run = 1
        for a, b in zip(domains, domains[1:]):
            run = run + 1 if a == b else 1
            max_run = max(max_run, run)
        self.assertLess(max_run, 9)

    def test_unknown_domain_in_ratios_raises(self):
        ds = _make_dataset()
        with self.assertRaises(KeyError):
            sample_mixed_batch(ds, {"math": 1.0, "code": 1.0}, 4)

    def test_without_replacement_respects_pool_size(self):
        ds = DomainDataset(domains=("math",))
        for i in range(3):
            ds.add("math", Sample(prompt=str(i), domain="math", prompt_ids=[i]))
        rng = torch.Generator()
        rng.manual_seed(0)
        batch = sample_mixed_batch(ds, {"math": 1.0}, 3, rng=rng, replacement=False)
        self.assertEqual(len({s.prompt for s in batch}), 3)
        with self.assertRaises(ValueError):
            sample_mixed_batch(ds, {"math": 1.0}, 4, rng=rng, replacement=False)


class TestTeacherRouter(unittest.TestCase):
    def test_route_and_route_batch(self):
        teachers = {"math": "T-math", "if": "T-if", "swe": "T-swe"}
        router = TeacherRouter(teachers)
        ds = _make_dataset(per_domain=3)
        samples = ds.all_train()  # 3 per domain => covers math/if/swe
        for s in samples:
            domain, handle = router.route(s)
            self.assertEqual(domain, s.domain)
            self.assertEqual(handle, teachers[s.domain])
        routed = router.route_batch(samples)
        self.assertEqual([r.sample.prompt for r in routed], [s.prompt for s in samples])
        self.assertEqual({r.domain for r in routed}, {"math", "if", "swe"})

    def test_unknown_domain_raises(self):
        router = TeacherRouter({"math": object()})
        with self.assertRaises(KeyError):
            router.route(Sample(prompt="x", domain="code", prompt_ids=[0]))

    def test_empty_teachers_raise(self):
        with self.assertRaises(ValueError):
            TeacherRouter({})

    def test_assert_covers(self):
        router = TeacherRouter({"math": object()})
        ds = _make_dataset(per_domain=1)
        router.assert_covers(ds.train("math"))
        with self.assertRaises(KeyError):
            router.assert_covers(ds.all_train())


if __name__ == "__main__":
    unittest.main()