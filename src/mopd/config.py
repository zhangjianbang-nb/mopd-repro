"""Hyperparameter configuration. Defaults mirror the paper (Appendix A / B).

Paper settings that appear here:

* Stage-2 domain RL: on-policy GRPO + Dynamic Sampling, lr ``3e-6``,
  batch size 144 (Math & IF) / 80 (SWE), ``N = 8`` rollouts per prompt.
* Stage-3 MOPD: **no** Dynamic Sampling, batch size 2048, ``N = 1`` rollout per
  prompt, per-batch domain ratio Math:IF:SWE = ``0.35 : 0.35 : 0.30``,
  advantage clip ``A_max = 5``, top-k ``k = 64``.
* Decoding (all benchmarks): temperature 1.0, **no** top-p / top-k truncation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

DEFAULT_DOMAINS: Tuple[str, ...] = ("math", "if", "swe")


@dataclass
class DecodeConfig:
    """Sampling config for student rollouts / evaluation.

    Paper (Appendix B): temperature 1.0, no top-p / top-k truncation.
    """

    temperature: float = 1.0
    top_p: Optional[float] = None  # nucleus; None => disabled (paper default)
    top_k: Optional[int] = None  # None => disabled (paper default)
    max_new_tokens: int = 512
    seed: Optional[int] = None


@dataclass
class RLConfig:
    """Stage-2 domain-specialised RL (on-policy GRPO + Dynamic Sampling)."""

    lr: float = 3e-6  # paper: 3e-6 for all per-domain RL
    batch_size: int = 144  # paper: 144 for Math & IF; use 80 for SWE
    rollouts_per_prompt: int = 8  # paper: N = 8
    max_seq_len: int = 32768  # paper: 32768 (Math/IF), 65536 (SWE)
    # Appendix A: "data generated from each rollout is used for a single gradient
    # update and then discarded" — i.e. Dynamic Sampling with a single update, so
    # the importance ratio is exactly 1 and no PPO-style clipping is needed.
    dynamic_sampling: bool = True
    advantage_eps: float = 1e-8


@dataclass
class MOPDConfig:
    """Stage-3 MOPD distillation config (paper Appendix A defaults)."""

    loss: str = "pg"  # "pg" (Eq. 4) or "topk" (Eq. 5)
    lr: float = 1e-6  # paper does not state the Stage-3 lr explicitly; configurable
    batch_size: int = 2048  # paper: BS 2048
    rollouts_per_prompt: int = 1  # paper: N = 1
    domain_ratio: Tuple[float, float, float] = (0.35, 0.35, 0.30)  # Math:IF:SWE
    dynamic_sampling: bool = False  # paper: MOPD does NOT use Dynamic Sampling
    a_max: float = 5.0  # advantage clip for the PG form
    topk: int = 64  # top-k for the top-k distillation form
    max_seq_len: int = 32768
    monitor: bool = True  # log per-token reverse KL + policy entropy (Fig. 3)
    log_every: int = 10


@dataclass
class MixRLConfig:
    """Mix-RL baseline (paper Appendix A): joint GRPO on the pooled dataset."""

    lr: float = 4e-6  # paper: 4e-6
    batch_size: int = 256  # paper: BS 256
    rollouts_per_prompt: int = 8  # paper: N = 8
    domain_ratio: Tuple[float, float, float] = (0.35, 0.35, 0.30)  # Math:IF:SWE
    advantage_eps: float = 1e-8


@dataclass
class PipelineConfig:
    """Top-level knobs for the toy demo / runners."""

    seed: int = 0
    device: str = "cpu"
    stage1_steps: int = 40
    stage1_batch_size: int = 16
    stage2_steps: int = 60  # per domain
    stage2_batch_size: int = 8  # prompts per step (x N rollouts)
    stage3_steps: int = 60
    stage3_batch_size: int = 16
    eval_samples: int = 1  # responses per eval prompt (paper math uses avg@32)
    out_dir: Optional[str] = None
    extra: dict = field(default_factory=dict)