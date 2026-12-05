"""Multi-domain prompt datasets and the domain-mixture sampler.

Stage 3 of the paper samples each batch from a *mixture* of domains with a
fixed per-batch ratio (Math:IF:SWE = 0.35 : 0.35 : 0.30, Appendix A). Each
sample carries its domain label, which Stage 3 uses for teacher routing
(:mod:`mopd.routing`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch

from .config import DEFAULT_DOMAINS


@dataclass
class Sample:
    """One training/eval item.

    Attributes:
        prompt: raw prompt text (for logging / verifiers).
        domain: one of the dataset's domain names (e.g. ``"math"``).
        prompt_ids: tokenized prompt (list of int).
        answer: gold/verifiable answer text, when the domain has one.
        meta: extra fields (reward spec, task id, ...).
    """

    prompt: str
    domain: str
    prompt_ids: List[int]
    answer: Optional[str] = None
    meta: dict = field(default_factory=dict)


RewardFn = Callable[[Sample, str], float]
VerifierFn = Callable[[Sample, str], bool]


class DomainDataset:
    """Prompt bank keyed by domain, with train/eval splits."""

    def __init__(self, domains: Sequence[str] = DEFAULT_DOMAINS):
        self.domains: List[str] = list(domains)
        self._train: Dict[str, List[Sample]] = {d: [] for d in self.domains}
        self._eval: Dict[str, List[Sample]] = {d: [] for d in self.domains}

    def add(self, domain: str, sample: Sample, split: str = "train") -> None:
        if domain not in self._train:
            raise KeyError(f"unknown domain {domain!r}; known: {self.domains}")
        if split == "train":
            self._train[domain].append(sample)
        elif split == "eval":
            self._eval[domain].append(sample)
        else:
            raise ValueError(f"split must be 'train' or 'eval', got {split!r}")

    def train(self, domain: str) -> List[Sample]:
        return self._train[domain]

    def eval(self, domain: str) -> List[Sample]:
        return self._eval[domain]

    def all_train(self) -> List[Sample]:
        return [s for d in self.domains for s in self._train[d]]

    def __len__(self) -> int:
        return sum(len(v) for v in self._train.values())


def _allocate(ratios: Dict[str, float], batch_size: int) -> Dict[str, int]:
    """Integer per-domain allocation of ``batch_size`` following ``ratios``.

    Largest-remainder method so the counts sum exactly to ``batch_size``.
    """
    total = sum(ratios.values())
    if total <= 0:
        raise ValueError("domain ratios must sum to a positive number")
    raw = {d: batch_size * r / total for d, r in ratios.items()}
    counts = {d: int(v // 1) for d, v in raw.items()}
    remainder = batch_size - sum(counts.values())
    # hand out the leftover slots to the largest fractional parts
    fracs = sorted(raw.items(), key=lambda kv: kv[1] - int(kv[1] // 1), reverse=True)
    for d, _ in fracs[:remainder]:
        counts[d] += 1
    return counts


def sample_mixed_batch(
    dataset: DomainDataset,
    ratios: Dict[str, float],
    batch_size: int,
    rng: Optional[torch.Generator] = None,
    replacement: bool = True,
) -> List[Sample]:
    """Sample one batch of prompts from the domain mixture (paper Stage-3 step 1).

    Args:
        dataset: the multi-domain dataset.
        ratios: per-domain sampling weights, e.g. ``{"math": 0.35, "if": 0.35, "swe": 0.30}``.
        batch_size: total prompts in the batch.
        rng: optional generator for reproducibility.
        replacement: sample with replacement (datasets are small in the toy demo).

    Returns:
        List of :class:`Sample` (domain order interleaved, not grouped).
    """
    unknown = set(ratios) - set(dataset.domains)
    if unknown:
        raise KeyError(f"ratios reference unknown domains: {sorted(unknown)}")
    counts = _allocate(ratios, batch_size)
    picked: List[Sample] = []
    for domain, count in counts.items():
        pool = dataset.train(domain)
        if not pool:
            raise ValueError(f"domain {domain!r} has no training samples")
        if replacement:
            idx = torch.tensor(
                [int(torch.randint(0, len(pool), (1,), generator=rng).item()) for _ in range(count)]
            )
        else:
            if count > len(pool):
                raise ValueError(f"requested {count} > available {len(pool)} for domain {domain!r}")
            idx = torch.randperm(len(pool), generator=rng)[:count]
        picked.extend(pool[int(i)] for i in idx)
    # interleave deterministically so domains are mixed inside the batch
    order = torch.randperm(len(picked), generator=rng) if rng is not None else torch.randperm(len(picked))
    return [picked[int(i)] for i in order]