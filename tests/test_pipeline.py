"""End-to-end smoke test: the full three-stage toy pipeline with baselines."""

import math
import unittest

import _bootstrap  # noqa: F401

from mopd.demo import ToyRunConfig, run_toy_pipeline


class TestToyPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = ToyRunConfig(
            seed=0,
            n_train=8,
            n_eval=4,
            n_embd=32,
            n_layer=1,
            n_head=2,
            block_size=64,
            max_new_tokens=8,
            stage1_steps=3,
            stage1_batch_size=4,
            stage2_steps=3,
            stage2_prompts_per_step=1,
            stage2_rollouts=2,
            stage3_steps=3,
            stage3_batch_size=4,
            loss="pg",
            eval_k=1,
            run_baselines=True,
            monitor=True,
            verbose=False,
        )
        cls.results = run_toy_pipeline(cls.cfg)

    def test_all_methods_present(self):
        methods = self.results["methods"]
        for name in ("MOPD", "Mix-RL", "Cascade RL", "Off-Policy FT",
                     "Param-Merge (Avg.)", "Param-Merge (Task Arith.)"):
            self.assertIn(name, methods)
            self.assertEqual(set(methods[name].keys()), {"math", "if", "swe"})

    def test_accuracies_are_valid_rates(self):
        for name, accs in self.results["methods"].items():
            for domain, acc in accs.items():
                self.assertGreaterEqual(acc, 0.0, f"{name}/{domain}")
                self.assertLessEqual(acc, 1.0, f"{name}/{domain}")

    def test_normalized_scores_finite(self):
        for name, scores in self.results["normalized"].items():
            for domain, s in scores.items():
                self.assertTrue(math.isfinite(s), f"{name}/{domain}")
        for name, h in self.results["headline"].items():
            self.assertTrue(math.isfinite(h), name)

    def test_monitoring_curves_present(self):
        mon = self.results["monitoring"]
        self.assertEqual(len(mon["stage1_sft_loss"]), 3)
        self.assertEqual(len(mon["stage3_loss"]), 3)
        self.assertEqual(len(mon["stage3_kl"]), 3)
        self.assertEqual(len(mon["stage3_entropy"]), 3)
        self.assertEqual(set(mon["stage2_mean_reward"].keys()), {"math", "if", "swe"})

    def test_topk_variant_runs(self):
        cfg = ToyRunConfig(**{**self.cfg.__dict__, "loss": "topk", "topk": 4,
                              "run_baselines": False, "stage3_steps": 2})
        results = run_toy_pipeline(cfg)
        self.assertIn("MOPD", results["methods"])
        self.assertTrue(math.isfinite(results["headline"]["MOPD"]))


if __name__ == "__main__":
    unittest.main()