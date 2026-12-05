"""Stage 2 — domain-specialised RL: on-policy GRPO with Dynamic Sampling.

Paper Appendix A: *"we use an on-policy GRPO algorithm with Dynamic Sampling:
data generated from each rollout is used for a single gradient update and then
discarded."* With a single update per generation the importance ratio is
exactly 1, so the GRPO objective reduces to a policy gradient with a
group-normalised outcome advantage:

    A_i = (r_i - mean(r_group)) / (std(r_group) + eps)          (per prompt group)
    L   = -E[ (1/|y_i|) sum_t A_i log pi_theta(y_it) ]

Each domain is trained **independently** from the shared Stage-1 checkpoint
with its own reward function — the parallel-teacher property of MOPD
(Sec. 3.1). The same machinery, pooled across domains with per-sample rewards,
is the Mix-RL baseline (:mod:`mopd.baselines`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .config import DecodeConfig, RLConfig
from .data import RewardFn, Sample, sample_mixed_batch
from .losses import gather_token_logprobs
from .rollout import encode_prompt, teacher_force_logits


@dataclass
class GRPOStepStats:
    step: int
    loss: float
    mean_reward: float
    n_rollouts: int
    clip_frac: float = 0.0  # kept for interface parity with PPO-style trainers


def group_advantages(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """GRPO group normalisation: ``(r - mean) / (std + eps)`` within one prompt group.

    If all rewards in the group are identical the advantage is all zeros (no
    learning signal from a degenerate group).
    """
    if rewards.dim() != 1:
        raise ValueError(f"expected 1-D group rewards, got shape {tuple(rewards.shape)}")
    mean = rewards.mean()
    std = rewards.std(unbiased=False)
    if float(std) < eps:
        return torch.zeros_like(rewards)
    return (rewards - mean) / (std + eps)


def grpo_policy_gradient_loss(
    student_logits: torch.Tensor,
    response_ids: torch.Tensor,
    advantages: torch.Tensor,
) -> torch.Tensor:
    """``-E[(1/|y|) sum_t A log pi_theta(y_t)]`` with a per-trajectory advantage.

    Args:
        student_logits: ``[B, T, V]`` at response positions (with grad).
        response_ids: ``[B, T]`` sampled tokens.
        advantages: group-normalised outcome advantages, one per trajectory —
            ``[B]`` for a batch or a 0-dim scalar for a single trajectory
            (detached / treated as a constant).
    """
    log_probs = F.log_softmax(student_logits, dim=-1)
    token_logprobs = gather_token_logprobs(log_probs, response_ids)  # [B, T]
    adv = advantages.detach().reshape(-1, 1)  # [B, 1] (or [1, 1] for a scalar)
    token_losses = -adv * token_logprobs
    return token_losses.mean(dim=1).mean()


def train_domain_teacher(
    model: torch.nn.Module,
    domain_samples: Sequence[Sample],
    reward_fn: RewardFn,
    decode: Optional[DecodeConfig] = None,
    rl_config: Optional[RLConfig] = None,
    steps: int = 60,
    prompts_per_step: int = 8,
    tokenizer_decode: Optional[Callable[[Sequence[int]], str]] = None,
    eos_id: Optional[int] = None,
    device: str = "cpu",
    seed: int = 0,
    optimizer: Optional[torch.optim.Optimizer] = None,
    log_every: int = 0,
    on_step: Optional[Callable[[GRPOStepStats], None]] = None,
) -> Dict:
    """Run Stage-2 RL for one domain; returns the trained model (in-place) + history.

    Each step: sample ``prompts_per_step`` prompts, generate ``N`` rollouts per
    prompt (on-policy), score with the domain reward, normalise within each
    prompt group, take **one** gradient update, discard the data (Dynamic
    Sampling, Appendix A).
    """
    rl_config = rl_config or RLConfig()
    decode = decode or DecodeConfig()
    if tokenizer_decode is None:
        raise ValueError("tokenizer_decode is required to turn rollouts into text for the reward")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    if optimizer is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=rl_config.lr)

    history: List[GRPOStepStats] = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        prompts = [
            domain_samples[int(torch.randint(0, len(domain_samples), (1,), generator=generator).item())]
            for _ in range(prompts_per_step)
        ]
        all_logits: List[torch.Tensor] = []
        all_resp: List[torch.Tensor] = []
        all_adv: List[torch.Tensor] = []
        rewards_all: List[float] = []
        for sample in prompts:
            group_rewards: List[float] = []
            group_logits: List[torch.Tensor] = []
            group_resp: List[torch.Tensor] = []
            prompt_ids = encode_prompt(sample, device=device)
            for _ in range(rl_config.rollouts_per_prompt):
                token_ids, _ = model.generate_with_logprobs(
                    prompt_ids,
                    max_new_tokens=decode.max_new_tokens,
                    decode=decode,
                    eos_id=eos_id,
                    generator=generator,
                )
                text = tokenizer_decode([int(t) for t in token_ids[0]])
                group_rewards.append(float(reward_fn(sample, text)))
                group_logits.append(teacher_force_logits(model, prompt_ids, token_ids))
                group_resp.append(token_ids)
            rewards_t = torch.tensor(group_rewards)
            advs = group_advantages(rewards_t, eps=rl_config.advantage_eps)
            all_logits.extend(group_logits)
            all_resp.extend(group_resp)
            all_adv.extend(advs)
            rewards_all.extend(group_rewards)
        # one optimiser step per generated batch, then discard (Dynamic Sampling)
        loss = torch.zeros((), device=device)
        for logits, resp, adv in zip(all_logits, all_resp, all_adv):
            loss = loss + grpo_policy_gradient_loss(logits, resp, adv)
        loss = loss / len(all_logits)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        stats = GRPOStepStats(
            step=step,
            loss=float(loss.item()),
            mean_reward=float(sum(rewards_all) / max(len(rewards_all), 1)),
            n_rollouts=len(rewards_all),
        )
        history.append(stats)
        if on_step is not None:
            on_step(stats)
        if log_every and (step + 1) % log_every == 0:
            print(f"[grpo] step {step + 1}/{steps} "
                  f"loss={stats.loss:.4f} mean_reward={stats.mean_reward:.3f}")
    return {"model": model, "history": history}


def train_mixed_rl(
    model: torch.nn.Module,
    dataset,
    reward_by_domain: Dict[str, RewardFn],
    domain_ratio: Dict[str, float],
    decode: Optional[DecodeConfig] = None,
    rl_config: Optional[RLConfig] = None,
    steps: int = 60,
    prompts_per_step: int = 32,
    tokenizer_decode: Optional[Callable[[Sequence[int]], str]] = None,
    eos_id: Optional[int] = None,
    device: str = "cpu",
    seed: int = 0,
    log_every: int = 0,
) -> Dict:
    """Mix-RL baseline: joint GRPO over the pooled domain mixture.

    Each sample keeps its own per-domain reward; prompts are drawn from the
    pooled dataset at the configured per-batch domain ratio (paper: 0.35/0.35/0.30).
    """
    rl_config = rl_config or RLConfig()
    decode = decode or DecodeConfig()
    if tokenizer_decode is None:
        raise ValueError("tokenizer_decode is required")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rl_config.lr)
    history: List[GRPOStepStats] = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        samples = sample_mixed_batch(dataset, domain_ratio, prompts_per_step, rng=generator)
        # group rollouts by domain for GRPO normalisation is not defined here:
        # Mix-RL pools everything, so normalise per prompt group as in domain RL.
        loss = torch.zeros((), device=device)
        n = 0
        rewards_all: List[float] = []
        for sample in samples:
            prompt_ids = encode_prompt(sample, device=device)
            group_rewards, group_logits, group_resp = [], [], []
            for _ in range(rl_config.rollouts_per_prompt):
                token_ids, _ = model.generate_with_logprobs(
                    prompt_ids,
                    max_new_tokens=decode.max_new_tokens,
                    decode=decode,
                    eos_id=eos_id,
                    generator=generator,
                )
                text = tokenizer_decode([int(t) for t in token_ids[0]])
                reward_fn = reward_by_domain[sample.domain]
                group_rewards.append(float(reward_fn(sample, text)))
                group_logits.append(teacher_force_logits(model, prompt_ids, token_ids))
                group_resp.append(token_ids)
            advs = group_advantages(torch.tensor(group_rewards), eps=rl_config.advantage_eps)
            rewards_all.extend(group_rewards)
            for logits, resp, adv in zip(group_logits, group_resp, advs):
                loss = loss + grpo_policy_gradient_loss(logits, resp, adv)
                n += 1
        loss = loss / max(n, 1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        stats = GRPOStepStats(
            step=step,
            loss=float(loss.item()),
            mean_reward=float(sum(rewards_all) / max(len(rewards_all), 1)),
            n_rollouts=len(rewards_all),
        )
        history.append(stats)
        if log_every and (step + 1) % log_every == 0:
            print(f"[mix-rl] step {step + 1}/{steps} loss={stats.loss:.4f} "
                  f"mean_reward={stats.mean_reward:.3f}")
    return {"model": model, "history": history}