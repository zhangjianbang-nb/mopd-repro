"""MOPD distillation losses — direct implementations of the paper's equations.

Paper: *MOPD: Multi-Teacher On-Policy Distillation for Capability Integration
in LLM Post-Training* (arXiv:2606.30406), §3.2.

Objective (Eq. 1): per-token reverse KL between student and the *routed*
domain teacher, averaged over the response length::

    L_rev-KL = E_{x, y~pi_theta} [ (1/|y|) sum_t sum_v pi_theta(v) log( pi_theta(v) / pi_phi_d(v) ) ]

Two efficient instantiations are provided:

* :func:`policy_gradient_loss` — Eq. (3)+(4): the teacher-student log-difference
  acts as a per-token advantage, two-side clipped at ``a_max`` (default 5.0).
* :func:`topk_distillation_loss` — Eq. (5): distill on the teacher's top-k
  tokens with the ``-pi_theta(v) + pi_phi_d(v)`` truncation-bias correction.

All functions take response-position tensors only (prompt positions must be
sliced off by the caller) and normalize by ``1/|y|`` per sequence, then average
over the batch — exactly the ``E_{x,y}[(1/|y|) sum_t ...]`` structure.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = [
    "reverse_kl_tokens",
    "teacher_advantage",
    "clip_advantage",
    "policy_gradient_loss",
    "topk_distillation_loss",
    "naive_topk_reverse_kl",
    "policy_entropy",
]

_EPS = 1e-12


def reverse_kl_tokens(student_logits: torch.Tensor, teacher_log_probs: torch.Tensor) -> torch.Tensor:
    """Per-token full-vocabulary reverse KL ``KL(pi_theta || pi_phi)`` (Eq. 1, inner sum).

    Args:
        student_logits: ``[B, T, V]`` student logits at response positions (grad allowed).
        teacher_log_probs: ``[B, T, V]`` *log*-softmax probabilities of the teacher.

    Returns:
        ``[B, T]`` tensor; element ``[b, t]`` is ``sum_v p_s(v) * (log p_s(v) - log p_t(v))``.
    """
    if student_logits.shape != teacher_log_probs.shape:
        raise ValueError(
            f"shape mismatch: student {tuple(student_logits.shape)} vs teacher {tuple(teacher_log_probs.shape)}"
        )
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    student_probs = student_log_probs.exp()
    return (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=-1)


def teacher_advantage(
    teacher_token_logprobs: torch.Tensor,
    student_token_logprobs: torch.Tensor,
) -> torch.Tensor:
    """Per-token MOPD advantage, Eq. (3): ``A_t = sg[ log pi_phi(y_t) - log pi_theta(y_t) ]``.

    Both inputs are log-probabilities of the *sampled* token ``y_t`` at position ``t``
    (``[B, T]``). The result is detached (stop-gradient), matching ``sg[.]``.
    """
    if teacher_token_logprobs.shape != student_token_logprobs.shape:
        raise ValueError(
            f"shape mismatch: teacher {tuple(teacher_token_logprobs.shape)} vs student "
            f"{tuple(student_token_logprobs.shape)}"
        )
    with torch.no_grad():
        adv = teacher_token_logprobs - student_token_logprobs
    return adv.detach()


def clip_advantage(adv: torch.Tensor, a_max: float = 5.0) -> torch.Tensor:
    """Two-side clip of the advantage to ``[-A_max, +A_max]`` (default ``A_max = 5``)."""
    return adv.clamp(-a_max, a_max)


def gather_token_logprobs(log_probs: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    """``log_probs`` ``[B, T, V]`` gathered at ``token_ids`` ``[B, T]`` -> ``[B, T]``."""
    return log_probs.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)


def policy_gradient_loss(
    student_logits: torch.Tensor,
    response_ids: torch.Tensor,
    teacher_token_logprobs: torch.Tensor,
    a_max: float = 5.0,
) -> torch.Tensor:
    """Policy-gradient form of MOPD, Eq. (4).

    ``L_PG = -E_{x,y} [ (1/|y|) sum_t clip(A_t, -A_max, +A_max) * log pi_theta(y_t) ]``

    with ``A_t = sg[log pi_phi(y_t) - log pi_theta(y_t)]`` (Eq. 3). Gradient flows
    only through ``log pi_theta(y_t)``; the advantage is a constant. This drops
    directly into PPO/GRPO trainers — only the advantage computation changes.

    Args:
        student_logits: ``[B, T, V]``, response positions only, with grad.
        response_ids: ``[B, T]`` the student-sampled tokens ``y_t``.
        teacher_token_logprobs: ``[B, T]`` teacher log-prob of each sampled token
            (the only payload the PG form needs from the teacher prefill).
        a_max: advantage clip bound, paper default ``5.0``.

    Returns:
        Scalar loss.
    """
    log_probs = F.log_softmax(student_logits, dim=-1)
    student_token_logprobs = gather_token_logprobs(log_probs, response_ids)
    adv = teacher_advantage(teacher_token_logprobs, student_token_logprobs)
    adv_clipped = clip_advantage(adv, a_max)
    token_losses = -adv_clipped * student_token_logprobs  # [B, T]
    per_seq = token_losses.mean(dim=1)  # 1/|y| per sequence
    return per_seq.mean()  # E_{x, y}


def topk_distillation_loss(
    student_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_probs: torch.Tensor,
) -> torch.Tensor:
    """Top-k distillation form of MOPD, Eq. (5).

    ``L_topk = E_{x,y} [ (1/|y|) sum_t sum_{v in T_t} ( pi_theta(v) log( pi_theta(v)/pi_phi(v) )
                - pi_theta(v) + pi_phi(v) ) ]``

    where ``T_t = TopK_k(pi_phi(. | x, y_<t))`` (paper default ``k = 64``). The extra
    ``pi_phi(v) - pi_theta(v)`` term corrects the truncation bias so that the loss is
    minimized at ``pi_theta = pi_phi`` on the top-k tokens (value 0); the naive
    truncated reverse KL (:func:`naive_topk_reverse_kl`) lacks this property under a
    distribution (sum-to-one) constraint.

    Args:
        student_logits: ``[B, T, V]``, response positions only, with grad.
        teacher_topk_ids: ``[B, T, k]`` teacher top-k token ids per position.
        teacher_topk_probs: ``[B, T, k]`` teacher softmax probabilities of those tokens
            (unnormalized within top-k — full-vocab softmax values).

    Returns:
        Scalar loss.
    """
    if teacher_topk_ids.shape != teacher_topk_probs.shape:
        raise ValueError("teacher_topk_ids and teacher_topk_probs must have the same shape")
    if teacher_topk_ids.dim() != 3:
        raise ValueError(f"expected [B, T, k] top-k tensors, got {tuple(teacher_topk_ids.shape)}")
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    student_probs = student_log_probs.exp()
    student_topk_probs = student_probs.gather(-1, teacher_topk_ids)  # [B, T, k]
    # p log(p/q): clamp inside the log only; the linear terms stay exact.
    log_ratio = student_topk_probs.clamp_min(_EPS).log() - teacher_topk_probs.clamp_min(_EPS).log()
    terms = student_topk_probs * log_ratio - student_topk_probs + teacher_topk_probs
    token_losses = terms.sum(dim=-1)  # [B, T] — sum over v in T_t
    return token_losses.mean()  # (1/|y|) sum_t, then E over batch


def naive_topk_reverse_kl(
    student_logits: torch.Tensor,
    teacher_topk_ids: torch.Tensor,
    teacher_topk_probs: torch.Tensor,
) -> torch.Tensor:
    """Naive truncated reverse KL *without* the bias-correction term (Eq. 5 minus
    ``-pi_theta(v) + pi_phi(v)``). Kept for the ablation-style test that shows the
    correction is what makes the loss minimized at ``pi_theta = pi_phi``."""
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    student_probs = student_log_probs.exp()
    student_topk_probs = student_probs.gather(-1, teacher_topk_ids)
    log_ratio = student_topk_probs.clamp_min(_EPS).log() - teacher_topk_probs.clamp_min(_EPS).log()
    token_losses = (student_topk_probs * log_ratio).sum(dim=-1)
    return token_losses.mean()


def policy_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Per-position policy entropy ``-sum_v p log p`` of ``softmax(logits)`` -> ``[B, T]``.

    Used to log the monitoring curves of the paper's Fig. 3 (policy entropy stays
    stable around ~0.30 under same-origin teachers).
    """
    log_probs = F.log_softmax(logits, dim=-1)
    probs = log_probs.exp()
    return -(probs * log_probs).sum(dim=-1)