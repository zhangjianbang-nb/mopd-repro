#!/usr/bin/env python3
"""Run the MOPD three-stage pipeline on a *local* Hugging Face causal LM.

This is the real-model entry point. It requires:

1. a local checkpoint directory (never downloads), e.g. a Qwen3 model:
   ``--model /path/to/Qwen3-30B-A3B``;
2. a JSONL data file with one prompt per line::

       {"domain": "math", "prompt": "...", "answer": "42"}
       {"domain": "if",   "prompt": "...", "answer": "..."}
       {"domain": "swe",  "prompt": "...", "answer": "..."}

   ``answer`` is used for the Stage-2 verifiable rewards and the evaluation
   verifiers; extend :mod:`mopd.toys`-style reward/verifier functions for
   richer domains (rubric RL, sandboxed agent RL, ...).

Example (defaults follow the paper where they apply):
    python scripts/run_mopd.py --model ~/models/qwen3-30b-a3b --data prompts.jsonl \
        --loss topk --topk 64 --a-max 5 --stage3-batch-size 2048

Note: with a 30B-class model you will want the teachers deployed as separate
prefill services (the paper's Sec. 3.3 infrastructure); this script runs the
same :class:`~mopd.teacher_service.AsyncTeacherPool` interface in-process,
which is only practical at small scale.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from mopd.config import DecodeConfig, MOPDConfig, RLConfig  # noqa: E402
from mopd.data import DomainDataset, Sample  # noqa: E402
from mopd.routing import TeacherRouter  # noqa: E402


def load_jsonl(path: str) -> DomainDataset:
    dataset = DomainDataset()
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            dataset.add(row["domain"], Sample(prompt=row["prompt"], domain=row["domain"],
                                              prompt_ids=[], answer=row.get("answer")))
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="local HF checkpoint directory")
    parser.add_argument("--data", required=True, help="JSONL prompts (see module docstring)")
    parser.add_argument("--loss", choices=["pg", "topk"], default="pg")
    parser.add_argument("--a-max", type=float, default=5.0)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--stage3-batch-size", type=int, default=2048)
    parser.add_argument("--stage3-steps", type=int, default=100)
    parser.add_argument("--stage2-steps", type=int, default=100)
    parser.add_argument("--stage2-lr", type=float, default=3e-6)
    parser.add_argument("--stage3-lr", type=float, default=1e-6)
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if not os.path.isdir(args.model):
        parser.error(f"--model must be a local directory (offline): {args.model}")

    from transformers import AutoTokenizer  # lazy

    from mopd.models import HFCausalLM
    from mopd.stage1_sft import sft_train
    from mopd.stage3_mopd import MOPDTrainer
    from mopd.grpo import train_domain_teacher
    from mopd.teacher_service import AsyncTeacherPool, TeacherScorer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    dataset = load_jsonl(args.data)

    # NOTE: reward/verifier wiring for real domains is deployment-specific
    # (verifiable-answer RL, rubric RL, sandboxed agent RL — Sec. 3.1). This
    # template shows the plumbing; plug in your reward functions here.
    raise SystemExit(
        "run_mopd.py is a template: wire domain reward/verifier functions and the "
        "tokenizer encode/decode into train_domain_teacher / MOPDTrainer before use. "
        "See src/mopd/toys.py for a complete (toy-scale) example of that wiring."
    )


if __name__ == "__main__":
    main()