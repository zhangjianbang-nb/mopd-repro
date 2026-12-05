"""The four capability-integration baselines of the paper (Sec. 4.1).

* **Mix-RL** — joint GRPO on the pooled multi-domain dataset
  (:func:`mopd.grpo.train_mixed_rl` re-exported here).
* **Cascade RL** — per-domain RL applied sequentially, each stage initialised
  from the previous (paper order: IF -> Math -> SWE).
* **Off-Policy Finetune** — SFT of the student on rollouts produced by the
  Stage-2 teachers (off-policy => exposure bias).
* **Param-Merge** — weight-space fusion: linear averaging (Model Soups) or
  task arithmetic (task vectors composed around the Stage-1 checkpoint).
"""

from __future__ import annotations

import copy
from typing import Callable, Dict, List, Optional, Sequence

import torch

from .config import DecodeConfig, RLConfig
from .data import RewardFn, Sample
from .grpo import train_domain_teacher, train_mixed_rl  # noqa: F401 (re-export)

__all__ = [
    "train_mixed_rl",
    "cascade_rl_train",
    "off_policy_collect",
    "off_policy_finetune",
    "merge_average",
    "task_arithmetic",
]


def cascade_rl_train(
    model: torch.nn.Module,
    domain_order: Sequence[str],
    domain_samples: Dict[str, Sequence[Sample]],
    reward_by_domain: Dict[str, RewardFn],
    rl_config: Optional[RLConfig] = None,
    steps_per_domain: int = 60,
    prompts_per_step: int = 8,
    decode: Optional[DecodeConfig] = None,
    tokenizer_decode: Optional[Callable[[Sequence[int]], str]] = None,
    eos_id: Optional[int] = None,
    device: str = "cpu",
    seed: int = 0,
) -> Dict:
    """Cascade RL: train domains one after another, carrying the model over.

    Paper order is IF -> Math -> SWE (Sec. 4.1); earlier-stage capabilities can
    decay as later stages progress — the interference Cascade RL suffers from.
    """
    rl_config = rl_config or RLConfig()
    history: Dict[str, Dict] = {}
    for domain in domain_order:
        result = train_domain_teacher(
            model,
            domain_samples[domain],
            reward_by_domain[domain],
            decode=decode,
            rl_config=rl_config,
            steps=steps_per_domain,
            prompts_per_step=prompts_per_step,
            tokenizer_decode=tokenizer_decode,
            eos_id=eos_id,
            device=device,
            seed=seed,
        )
        history[domain] = result["history"]
    return {"model": model, "history": history}


@torch.no_grad()
def off_policy_collect(
    teachers: Dict[str, torch.nn.Module],
    samples: Sequence[Sample],
    tokenizer_decode: Callable[[Sequence[int]], str],
    decode: Optional[DecodeConfig] = None,
    eos_id: Optional[int] = None,
    device: str = "cpu",
    seed: int = 0,
) -> List[Dict]:
    """Generate teacher rollouts (the off-policy dataset for Off-Policy FT).

    Returns a list of ``{"sample", "response_ids", "text", "domain"}`` dicts.
    """
    decode = decode or DecodeConfig()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    dataset: List[Dict] = []
    for sample in samples:
        teacher = teachers[sample.domain]
        prompt_ids = torch.tensor([sample.prompt_ids], dtype=torch.long, device=device)
        token_ids, _ = teacher.generate_with_logprobs(
            prompt_ids,
            max_new_tokens=decode.max_new_tokens,
            decode=decode,
            eos_id=eos_id,
            generator=generator,
        )
        ids = [int(t) for t in token_ids[0]]
        dataset.append(
            {
                "sample": sample,
                "response_ids": ids,
                "text": tokenizer_decode(ids),
                "domain": sample.domain,
            }
        )
    return dataset


def off_policy_finetune(
    student: torch.nn.Module,
    teacher_rollouts: Sequence[Dict],
    steps: int = 40,
    batch_size: int = 16,
    lr: float = 1e-4,
    seed: int = 0,
    device: str = "cpu",
) -> Dict:
    """Off-Policy Finetune baseline: plain SFT on teacher-generated trajectories.

    The supervision is off-policy (teacher distribution), which induces the
    canonical exposure bias the MOPD paper argues against (Sec. 1).
    """
    from dataclasses import replace

    from .stage1_sft import sft_train

    # sft_train expects Sample objects (it reads ``sample.prompt_ids``); carry the
    # teacher-generated response ids in ``meta``.
    corpus = [
        replace(
            item["sample"],
            meta={**item["sample"].meta, "off_policy_response_ids": item["response_ids"]},
        )
        for item in teacher_rollouts
    ]

    def encode_response(sample) -> List[int]:
        return sample.meta["off_policy_response_ids"]

    result = sft_train(
        student,
        corpus,
        encode_response=encode_response,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
        device=device,
    )
    return result


def merge_average(teacher_state_dicts: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Param-Merge (Model Soups): element-wise average of teacher weights."""
    if not teacher_state_dicts:
        raise ValueError("need at least one teacher state dict")
    merged: Dict[str, torch.Tensor] = {}
    for key in teacher_state_dicts[0]:
        stack = torch.stack([sd[key].float() for sd in teacher_state_dicts])
        merged[key] = stack.mean(dim=0)
    return merged


def task_arithmetic(
    sft_state: Dict[str, torch.Tensor],
    teacher_state_dicts: Sequence[Dict[str, torch.Tensor]],
    alphas: Optional[Sequence[float]] = None,
) -> Dict[str, torch.Tensor]:
    """Param-Merge (task arithmetic): ``theta_sft + sum_d alpha_d (theta_d - theta_sft)``.

    Each ``(theta_d - theta_sft)`` is a task vector; ``alpha_d`` scales it
    (paper default: compose all task vectors, ``alpha = 1``).
    """
    if alphas is None:
        alphas = [1.0] * len(teacher_state_dicts)
    if len(alphas) != len(teacher_state_dicts):
        raise ValueError("one alpha per teacher required")
    merged = {k: v.float().clone() for k, v in sft_state.items()}
    for alpha, teacher in zip(alphas, teacher_state_dicts):
        for key in merged:
            tau = teacher[key].float() - sft_state[key].float()
            merged[key] = merged[key] + alpha * tau
    return merged


def load_state_into(model: torch.nn.Module, state: Dict[str, torch.Tensor]) -> torch.nn.Module:
    """Load a merged state dict into a model built from the same architecture."""
    model.load_state_dict({k: v.to(next(model.parameters()).dtype) for k, v in state.items()})
    return model


def clone_model(model: torch.nn.Module) -> torch.nn.Module:
    return copy.deepcopy(model)