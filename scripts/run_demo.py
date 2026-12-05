#!/usr/bin/env python3
"""End-to-end toy demo of the full MOPD pipeline (CPU, minutes, offline).

Examples:
    python scripts/run_demo.py --quick                 # smoke run
    python scripts/run_demo.py --loss topk             # top-k distillation form
    python scripts/run_demo.py --baselines --out runs/demo-pg   # compare all methods
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from mopd.demo import ToyRunConfig, print_table, run_toy_pipeline  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="tiny step counts (smoke run)")
    parser.add_argument("--loss", choices=["pg", "topk"], default="pg",
                        help="Stage-3 loss form: policy-gradient (Eq. 4) or top-k (Eq. 5)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--baselines", action="store_true",
                        help="also run Mix-RL / Cascade RL / Off-Policy FT / Param-Merge")
    parser.add_argument("--eval-k", type=int, default=4, help="responses per eval prompt")
    parser.add_argument("--no-monitor", action="store_true", help="skip KL/entropy monitoring")
    parser.add_argument("--out", default=None, help="output directory for results.json")
    args = parser.parse_args()

    cfg = ToyRunConfig(
        seed=args.seed,
        loss=args.loss,
        eval_k=args.eval_k,
        run_baselines=args.baselines,
        monitor=not args.no_monitor,
        out_dir=args.out,
    )
    if args.quick:
        cfg.n_train, cfg.n_eval = 16, 8
        cfg.stage1_steps, cfg.stage2_steps, cfg.stage3_steps = 6, 6, 6
        cfg.stage2_prompts_per_step, cfg.stage2_rollouts = 2, 4
        cfg.stage3_batch_size = 8
        cfg.eval_k = min(cfg.eval_k, 2)

    results = run_toy_pipeline(cfg)
    print()
    print_table(results)
    if results["monitoring"]["stage3_kl"]:
        kl = results["monitoring"]["stage3_kl"]
        ent = results["monitoring"]["stage3_entropy"]
        print(f"\nstage-3 monitoring: KL first={kl[0]:.4f} last={kl[-1]:.4f} | "
              f"entropy first={ent[0]:.4f} last={ent[-1]:.4f}")


if __name__ == "__main__":
    main()