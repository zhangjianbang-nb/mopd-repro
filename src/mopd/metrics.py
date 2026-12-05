"""Evaluation metrics — the paper's normalised score (Sec. 4.1).

For each domain ``d`` with Stage-1 student accuracy ``s_d^s`` and Stage-2
teacher accuracy ``s_d^t``, a method with accuracy ``s_d`` scores::

    s~_d = (s_d - s_d^s) / (s_d^t - s_d^s)

which is 0 at the Stage-1 student and 1 at the per-domain specialist teacher;
the headline number is the uniform average over domains. Values above 1 mean
the method beat the specialist teacher.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import torch

from .config import DecodeConfig
from .data import DomainDataset, Sample, VerifierFn


def normalized_score(acc: float, sft_acc: float, teacher_acc: float) -> float:
    """Per-domain normalised score ``s~_d`` (Sec. 4.1).

    Degenerate headroom (``teacher_acc <= sft_acc``) yields 0.0: with no
    student->teacher gap there is nothing to normalise.
    """
    denom = teacher_acc - sft_acc
    if denom <= 1e-12:
        return 0.0
    return (acc - sft_acc) / denom


def uniform_average(scores: Dict[str, float]) -> float:
    """Uniform average over domains (the paper's headline metric)."""
    if not scores:
        raise ValueError("no domain scores to average")
    return sum(scores.values()) / len(scores)


@torch.no_grad()
def evaluate_accuracy(
    model,
    samples: Sequence[Sample],
    verifier: VerifierFn,
    tokenizer_decode: Callable[[Sequence[int]], str],
    decode: Optional[DecodeConfig] = None,
    eos_id: Optional[int] = None,
    device: str = "cpu",
    generator: Optional[torch.Generator] = None,
) -> float:
    """Accuracy of ``model`` on a domain's eval samples (verifier pass rate).

    One response per prompt by default; pass ``decode.max_new_tokens`` etc. as
    for training rollouts. (The paper evaluates math with avg@32; the toy demo
    uses fewer samples for speed — see scripts/run_demo.py.)
    """
    decode = decode or DecodeConfig()
    if generator is None:
        generator = torch.Generator(device="cpu")
    hits = 0
    for sample in samples:
        prompt_ids = torch.tensor([sample.prompt_ids], dtype=torch.long, device=device)
        token_ids, _ = model.generate_with_logprobs(
            prompt_ids,
            max_new_tokens=decode.max_new_tokens,
            decode=decode,
            eos_id=eos_id,
            generator=generator,
        )
        text = tokenizer_decode([int(t) for t in token_ids[0]])
        if verifier(sample, text):
            hits += 1
    return hits / max(len(samples), 1)


def evaluate_all_domains(
    model,
    dataset: DomainDataset,
    verifier_by_domain: Dict[str, VerifierFn],
    tokenizer_decode: Callable[[Sequence[int]], str],
    decode: Optional[DecodeConfig] = None,
    eos_id: Optional[int] = None,
    device: str = "cpu",
    seed: int = 0,
    split: str = "eval",
) -> Dict[str, float]:
    """Per-domain accuracy for every domain of ``dataset``."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    out: Dict[str, float] = {}
    for domain in dataset.domains:
        samples = dataset.train(domain) if split == "train" else dataset.eval(domain)
        out[domain] = evaluate_accuracy(
            model,
            samples,
            verifier_by_domain[domain],
            tokenizer_decode,
            decode=decode,
            eos_id=eos_id,
            device=device,
            generator=generator,
        )
    return out