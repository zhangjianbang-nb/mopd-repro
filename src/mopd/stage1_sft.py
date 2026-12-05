"""Stage 1 — General SFT.

The paper fine-tunes the base model on a broad corpus covering **all** target
domains, producing one SFT checkpoint that is (a) the shared initialisation of
every Stage-2 domain teacher and (b) the initialisation of the Stage-3 student
(Sec. 3.1). Same-origin is what keeps the initial student-teacher KL low
(~0.04 vs ~0.19 for an external teacher, Sec. 4.4.2) and distillation stable.

This module implements the plain next-token cross-entropy objective on the
mixed corpus; the contribution of Stage 1 in MOPD is the *shared
initialisation* contract, which the runners enforce by construction.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .data import Sample
from .rollout import encode_prompt


def sft_loss(
    model: torch.nn.Module,
    batch: Sequence[torch.Tensor],
    target_lengths: Sequence[int],
) -> torch.Tensor:
    """Next-token CE over the response span of each packed sequence.

    Args:
        batch: list of ``[1, L_i]`` id tensors (prompt + gold response + eos).
        target_lengths: ``[B]``; the last ``target_lengths[i]`` tokens of
            sequence ``i`` are the supervision span.
    """
    losses = []
    for seq, tl in zip(batch, target_lengths):
        logits = model.forward_logits(seq)  # [1, L, V]
        # predict token j from position j-1; supervise the last tl positions
        pred = logits[0, :-1]
        gold = seq[0, 1:]
        if tl >= gold.shape[0]:
            raise ValueError("target_lengths exceed sequence length")
        start = gold.shape[0] - tl
        token_losses = F.cross_entropy(pred[start:], gold[start:], reduction="mean")
        losses.append(token_losses)
    return torch.stack(losses).mean()


def sft_train(
    model: torch.nn.Module,
    corpus: Sequence[Sample],
    encode_response: Callable[[Sample], List[int]],
    steps: int = 40,
    batch_size: int = 16,
    lr: float = 1e-4,
    seed: int = 0,
    device: str = "cpu",
    log_every: int = 0,
) -> Dict:
    """Train (or continue training) the Stage-1 SFT checkpoint on the mixed corpus.

    ``encode_response`` maps a sample to its gold response token ids (the
    supervision span); the packed sequence is ``prompt_ids + response_ids``.
    """
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    history: List[float] = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        batch: List[torch.Tensor] = []
        tls: List[int] = []
        for _ in range(batch_size):
            sample = corpus[int(torch.randint(0, len(corpus), (1,), generator=generator).item())]
            resp_ids = encode_response(sample)
            seq = torch.cat(
                [encode_prompt(sample, device=device), torch.tensor([resp_ids], dtype=torch.long)],
                dim=1,
            )
            batch.append(seq)
            tls.append(len(resp_ids))
        loss = sft_loss(model, batch, tls)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append(float(loss.item()))
        if log_every and (step + 1) % log_every == 0:
            print(f"[sft] step {step + 1}/{steps} loss={history[-1]:.4f}")
    return {"model": model, "history": history}