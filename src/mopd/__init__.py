"""MOPD: Multi-Teacher On-Policy Distillation — reference implementation.

Reproduction of *"MOPD: Multi-Teacher On-Policy Distillation for Capability
Integration in LLM Post-Training"* (arXiv:2606.30406).

Module map:

* :mod:`mopd.losses` — Eq. (1)/(3)/(4)/(5): reverse KL, per-token advantage,
  clipped policy-gradient loss, top-k distillation loss.
* :mod:`mopd.config` — hyperparameters (paper Appendix A/B defaults).
* :mod:`mopd.models` — TinyCausalLM (tests/demo) + HFCausalLM (real checkpoints).
* :mod:`mopd.data` — multi-domain datasets + domain-mixture sampler.
* :mod:`mopd.routing` — prompt->teacher routing (policy-space integration).
* :mod:`mopd.rollout` — on-policy student rollouts with per-token log-probs.
* :mod:`mopd.teacher_service` — frozen teachers as (async) prefill services.
* :mod:`mopd.stage1_sft` — Stage 1: general SFT (shared init).
* :mod:`mopd.grpo` — Stage 2: per-domain GRPO + Dynamic Sampling; Mix-RL.
* :mod:`mopd.stage3_mopd` — Stage 3: the MOPD trainer.
* :mod:`mopd.baselines` — Cascade RL / Off-Policy FT / Param-Merge.
* :mod:`mopd.metrics` — normalised score (Sec. 4.1) + evaluation.
* :mod:`mopd.toys` — tiny verifiable domains for the offline demo.
* :mod:`mopd.demo` — end-to-end toy pipeline orchestration.
"""

from .config import DecodeConfig, MixRLConfig, MOPDConfig, PipelineConfig, RLConfig
from .data import DomainDataset, Sample, sample_mixed_batch
from .losses import (
    clip_advantage,
    naive_topk_reverse_kl,
    policy_entropy,
    policy_gradient_loss,
    reverse_kl_tokens,
    teacher_advantage,
    topk_distillation_loss,
)
from .metrics import evaluate_accuracy, evaluate_all_domains, normalized_score, uniform_average
from .models import HFCausalLM, ModelSpec, TinyCausalLM, count_parameters
from .routing import TeacherRouter
from .rollout import Rollout, on_policy_rollout, teacher_force_logits
from .stage3_mopd import MOPDTrainer
from .teacher_service import AsyncTeacherPool, TeacherScore, TeacherScorer

__version__ = "0.1.0"

__all__ = [
    "DecodeConfig",
    "MixRLConfig",
    "MOPDConfig",
    "PipelineConfig",
    "RLConfig",
    "DomainDataset",
    "Sample",
    "sample_mixed_batch",
    "clip_advantage",
    "naive_topk_reverse_kl",
    "policy_entropy",
    "policy_gradient_loss",
    "reverse_kl_tokens",
    "teacher_advantage",
    "topk_distillation_loss",
    "evaluate_accuracy",
    "evaluate_all_domains",
    "normalized_score",
    "uniform_average",
    "HFCausalLM",
    "ModelSpec",
    "TinyCausalLM",
    "count_parameters",
    "TeacherRouter",
    "Rollout",
    "on_policy_rollout",
    "teacher_force_logits",
    "MOPDTrainer",
    "AsyncTeacherPool",
    "TeacherScore",
    "TeacherScorer",
    "__version__",
]