"""Stage 3 — MOPD: Multi-teacher On-Policy Distillation.

One optimisation step, exactly as specified in Sec. 3.1:

1. sample a batch of prompts from the multi-domain mixture
   (:func:`mopd.data.sample_mixed_batch`, paper ratio 0.35/0.35/0.30);
2. the **student** generates a trajectory for each prompt and records its
   per-token log-probabilities (:func:`mopd.rollout.on_policy_rollout`);
3. each trajectory is **routed** to its domain teacher and the teacher
   **prefills** on it — dispatched asynchronously the moment the rollout
   finishes, overlapping with the remaining sampling
   (:class:`mopd.teacher_service.AsyncTeacherPool`, Sec. 3.3);
4. the student is updated by minimising the per-token reverse KL toward the
   routed teacher, in either the policy-gradient form (Eq. 4) or the top-k
   form (Eq. 5) (:mod:`mopd.losses`).

The Stage-2 teachers are frozen and form the teacher group; the student is
initialised from the Stage-1 SFT checkpoint (same-origin stability,
Sec. 4.4.2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .config import DecodeConfig, MOPDConfig
from .data import Sample, sample_mixed_batch
from .losses import (
    policy_entropy,
    policy_gradient_loss,
    reverse_kl_tokens,
    topk_distillation_loss,
)
from .rollout import Rollout, on_policy_rollout, teacher_force_logits
from .routing import TeacherRouter
from .teacher_service import AsyncTeacherPool, TeacherScore


@dataclass
class MOPDStepStats:
    step: int
    loss: float
    mean_kl: Optional[float]  # per-token student-teacher reverse KL (monitoring)
    mean_entropy: Optional[float]  # student policy entropy (monitoring)
    clip_frac: float = 0.0  # fraction of tokens whose advantage was clipped
    n_tokens: int = 0


class MOPDTrainer:
    """Stage-3 trainer.

    Args:
        student: trainable student model (Stage-1 init).
        router: :class:`mopd.routing.TeacherRouter` over the frozen teachers.
        pool: asynchronous teacher-prefill pool (one service per domain).
        config: MOPD hyperparameters (paper defaults in :class:`MOPDConfig`).
        decode: rollout sampling config (paper default temp 1.0, no truncation).
        eos_id: optional end-of-sequence token id.
    """

    def __init__(
        self,
        student: torch.nn.Module,
        router: TeacherRouter,
        pool: AsyncTeacherPool,
        config: Optional[MOPDConfig] = None,
        decode: Optional[DecodeConfig] = None,
        eos_id: Optional[int] = None,
        device: str = "cpu",
    ):
        if config is None:
            config = MOPDConfig()
        if config.loss not in ("pg", "topk"):
            raise ValueError(f"config.loss must be 'pg' or 'topk', got {config.loss!r}")
        self.student = student
        self.router = router
        self.pool = pool
        self.config = config
        self.decode = decode or DecodeConfig()
        self.eos_id = eos_id
        self.device = device
        self.optimizer = torch.optim.AdamW(student.parameters(), lr=config.lr)
        for p in student.parameters():
            p.requires_grad_(True)

    # ------------------------------------------------------------------ step

    def train_step(
        self,
        samples: Sequence[Sample],
        generator: Optional[torch.Generator] = None,
    ) -> MOPDStepStats:
        """One full MOPD optimisation step (the five operations of Fig. 1)."""
        self.optimizer.zero_grad(set_to_none=True)
        futures: List = []

        def _fire_teacher(rollout: Rollout) -> None:
            # Sec. 3.3: fire the prefill request as soon as the rollout finishes.
            futures.append(self.pool.submit(rollout))

        rollouts = on_policy_rollout(
            self.student,
            samples,
            decode=self.decode,
            eos_id=self.eos_id,
            device=self.device,
            generator=generator,
            on_rollout=_fire_teacher,
        )
        scores: List[TeacherScore] = self.pool.wait_all()
        if len(scores) != len(rollouts):
            raise RuntimeError(
                f"teacher prefill returned {len(scores)} scores for {len(rollouts)} rollouts"
            )

        loss = torch.zeros((), device=self.device)
        kl_sum, ent_sum, n_tok = 0.0, 0.0, 0
        clip_hits, clip_total = 0, 0
        monitor = self.config.monitor and scores and scores[0].log_probs is not None

        for rollout, score in zip(rollouts, scores):
            if score.domain != rollout.domain:
                raise RuntimeError(
                    f"routing error: rollout domain {rollout.domain!r} scored by {score.domain!r}"
                )
            logits = teacher_force_logits(
                self.student, rollout.prompt_ids, rollout.token_ids
            )  # [1, Ty, V] with grad
            if self.config.loss == "pg":
                if score.token_logprobs is None:
                    raise ValueError(
                        "PG loss needs the teacher's sampled-token log-probs; "
                        "use a TeacherScorer with payload 'sampled' or 'full'"
                    )
                step_loss = policy_gradient_loss(
                    logits,
                    rollout.token_ids,
                    score.token_logprobs.unsqueeze(0),
                    a_max=self.config.a_max,
                )
                # clipping fraction (monitoring only)
                with torch.no_grad():
                    stud_lp = F.log_softmax(logits, dim=-1).gather(
                        -1, rollout.token_ids.unsqueeze(-1)
                    ).squeeze(-1)[0]
                    adv = score.token_logprobs - stud_lp
                    clip_hits += int((adv.abs() > self.config.a_max).sum().item())
                    clip_total += adv.numel()
            else:  # topk
                if score.topk_ids is None or score.topk_probs is None:
                    raise ValueError(
                        "top-k loss needs the teacher's top-k payload; "
                        "use a TeacherScorer with payload 'topk' or 'full'"
                    )
                step_loss = topk_distillation_loss(
                    logits,
                    score.topk_ids.unsqueeze(0),
                    score.topk_probs.unsqueeze(0),
                )
            loss = loss + step_loss
            n_tok += rollout.length

            if monitor:
                with torch.no_grad():
                    kl = reverse_kl_tokens(logits, score.log_probs.unsqueeze(0))[0].mean().item()
                    ent = policy_entropy(logits)[0].mean().item()
                kl_sum += kl * rollout.length
                ent_sum += ent * rollout.length

        loss = loss / len(rollouts)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
        self.optimizer.step()

        total_tokens = max(n_tok, 1)
        return MOPDStepStats(
            step=-1,  # filled by train()
            loss=float(loss.item()),
            mean_kl=(kl_sum / total_tokens) if monitor else None,
            mean_entropy=(ent_sum / total_tokens) if monitor else None,
            clip_frac=(clip_hits / clip_total) if clip_total else 0.0,
            n_tokens=n_tok,
        )

    # ----------------------------------------------------------------- train

    def train(
        self,
        dataset,
        steps: int,
        domain_ratio: Optional[Dict[str, float]] = None,
        batch_size: Optional[int] = None,
        seed: int = 0,
        log_every: Optional[int] = None,
        on_step: Optional[Callable[[MOPDStepStats], None]] = None,
        verbose: bool = True,
    ) -> Dict:
        """Run Stage-3 distillation for ``steps`` optimisation steps.

        Batch composition follows the paper: ``batch_size`` prompts (default
        2048) drawn at the per-batch domain ratio (default 0.35/0.35/0.30),
        ``rollouts_per_prompt`` rollouts each (default 1), **no** Dynamic
        Sampling.
        """
        cfg = self.config
        batch_size = batch_size or cfg.batch_size
        if domain_ratio is None:
            domains = self.router.domains
            ratio_values = list(cfg.domain_ratio)
            if len(ratio_values) != len(domains):
                raise ValueError(
                    f"domain_ratio has {len(ratio_values)} entries but {len(domains)} "
                    f"teachers are registered ({domains})"
                )
            domain_ratio = dict(zip(domains, ratio_values))
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        log_every = cfg.log_every if log_every is None else log_every

        history: List[MOPDStepStats] = []
        for step in range(steps):
            samples: List[Sample] = []
            for _ in range(cfg.rollouts_per_prompt):
                samples.extend(
                    sample_mixed_batch(dataset, domain_ratio, batch_size, rng=generator)
                )
            stats = self.train_step(samples, generator=generator)
            stats.step = step
            history.append(stats)
            if on_step is not None:
                on_step(stats)
            if verbose and log_every and (step + 1) % log_every == 0:
                kl = f" kl={stats.mean_kl:.4f}" if stats.mean_kl is not None else ""
                ent = (
                    f" entropy={stats.mean_entropy:.4f}"
                    if stats.mean_entropy is not None
                    else ""
                )
                print(
                    f"[mopd] step {step + 1}/{steps} loss={stats.loss:.4f}{kl}{ent} "
                    f"clip_frac={stats.clip_frac:.3f}"
                )
        return {"model": self.student, "history": history}