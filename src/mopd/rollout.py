"""On-policy student rollouts (paper Stage-3 step 2).

The student samples a full trajectory for every prompt of the batch and the
trainer records the per-token log-probabilities along the way. Because the
supervision lands on the student's *own* distribution, exposure bias is
eliminated by construction (Sec. 3.1).

The optional ``on_rollout`` callback mirrors the paper's infrastructure design
(Sec. 3.3): *as soon as one sequence's rollout finishes*, the trainer fires an
asynchronous teacher-prefill request, overlapping teacher prefill with the
remaining sampling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch

from .config import DecodeConfig
from .data import Sample


@dataclass
class Rollout:
    """One student trajectory."""

    sample: Sample
    prompt_ids: torch.Tensor  # [1, Tp]
    token_ids: torch.Tensor  # [1, Ty] generated tokens (the trajectory y)
    logprobs: torch.Tensor  # [Ty] log pi_theta(y_t | x, y_<t) under the sampling distribution
    domain: str = field(init=False)

    def __post_init__(self) -> None:
        self.domain = self.sample.domain

    @property
    def length(self) -> int:
        return int(self.token_ids.shape[-1])


def encode_prompt(sample: Sample, device: str = "cpu") -> torch.Tensor:
    return torch.tensor([sample.prompt_ids], dtype=torch.long, device=device)


def on_policy_rollout(
    model,
    samples: Sequence[Sample],
    decode: Optional[DecodeConfig] = None,
    eos_id: Optional[int] = None,
    device: str = "cpu",
    generator: Optional[torch.Generator] = None,
    on_rollout: Optional[Callable[[Rollout], None]] = None,
) -> List[Rollout]:
    """Generate one trajectory per sample with the student model.

    Args:
        model: anything with ``generate_with_logprobs`` (TinyCausalLM / HFCausalLM).
        samples: prompts of the batch (already domain-mixed by the caller).
        decode: sampling config; paper default temperature 1.0, no truncation.
        eos_id: stop generation at this token id (if any).
        on_rollout: invoked immediately after each rollout completes — the hook
            for firing the asynchronous teacher-prefill request (Sec. 3.3).

    Returns:
        Rollouts in the order the samples were given.
    """
    decode = decode or DecodeConfig()
    rollouts: List[Rollout] = []
    for sample in samples:
        prompt_ids = encode_prompt(sample, device=device)
        token_ids, logprobs = model.generate_with_logprobs(
            prompt_ids,
            max_new_tokens=decode.max_new_tokens,
            decode=decode,
            eos_id=eos_id,
            generator=generator,
        )
        rollout = Rollout(
            sample=sample,
            prompt_ids=prompt_ids,
            token_ids=token_ids,
            logprobs=logprobs,
        )
        rollouts.append(rollout)
        if on_rollout is not None:
            on_rollout(rollout)
    return rollouts


def teacher_force_logits(model, prompt_ids: torch.Tensor, response_ids: torch.Tensor) -> torch.Tensor:
    """Logits at the response positions of ``prompt + response``.

    Returns ``[1, Ty, V]`` where row ``j`` is the distribution used to predict
    ``response_ids[j]`` (i.e. logits of position ``Tp + j - 1``). This is the
    tensor every loss in :mod:`mopd.losses` consumes.
    """
    if prompt_ids.dim() == 1:
        prompt_ids = prompt_ids.unsqueeze(0)
    if response_ids.dim() == 1:
        response_ids = response_ids.unsqueeze(0)
    tp = prompt_ids.shape[1]
    full = torch.cat([prompt_ids, response_ids], dim=1)
    logits = model.forward_logits(full)  # [1, Tp+Ty, V]
    # position p+j-1 predicts response[j]; for j=0 that is the last prompt position.
    start = tp - 1
    return logits[:, start : start + response_ids.shape[1], :]