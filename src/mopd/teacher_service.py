"""Teacher prefill services — the infrastructure of paper Sec. 3.3.

Every student rollout has to pass through its dispatched teacher to obtain
per-token log-probabilities. The paper deploys each domain teacher as a
stand-alone prefill service outside the trainer and fires an **asynchronous**
prefill request as soon as a rollout finishes, so teacher prefill overlaps in
time with the remaining sampling and contributes essentially no wall-clock
overhead.

This module reproduces that runtime pattern in-process:

* :class:`TeacherScorer` — a frozen teacher wrapped as a prefill service with
  three payload modes, controlling how much distribution the teacher ships
  back per token:

  - ``"sampled"``: only the teacher log-prob of each sampled token
    (the minimal payload the PG loss needs, Eq. 3/4);
  - ``"topk"``: the teacher's top-k ids + probs per token (Eq. 5, ``k=64``);
    this is what keeps the prefill payload small enough to "be transmitted
    like a lightweight reward signal";
  - ``"full"``: the full per-token log-softmax row (monitoring / KL curves).

* :class:`AsyncTeacherPool` — one worker per teacher; ``submit()`` returns a
  future immediately so the trainer can keep sampling.
"""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .rollout import Rollout

PAYLOAD_MODES = ("sampled", "topk", "full")


@dataclass
class TeacherScore:
    """Result of one teacher prefill over a single trajectory.

    Fields depend on the scorer's payload mode:

    ``sampled``  -> ``token_logprobs`` ``[Ty]``
    ``topk``     -> ``topk_ids`` ``[Ty, k]``, ``topk_probs`` ``[Ty, k]``,
                    ``topk_logprobs`` ``[Ty, k]``
    ``full``     -> ``log_probs`` ``[Ty, V]``
    """

    domain: str
    token_ids: torch.Tensor  # [Ty] the scored response tokens
    token_logprobs: Optional[torch.Tensor] = None  # [Ty]
    topk_ids: Optional[torch.Tensor] = None  # [Ty, k]
    topk_probs: Optional[torch.Tensor] = None  # [Ty, k]
    topk_logprobs: Optional[torch.Tensor] = None  # [Ty, k]
    log_probs: Optional[torch.Tensor] = None  # [Ty, V]


class TeacherScorer:
    """Frozen domain teacher exposed as a prefill service.

    Args:
        model: causal LM with ``forward_logits`` (frozen by the caller).
        payload: one of ``"sampled"`` / ``"topk"`` / ``"full"``.
        topk: ``k`` for the ``"topk"`` payload (paper default 64).
    """

    def __init__(self, model, payload: str = "sampled", topk: int = 64, device: str = "cpu"):
        if payload not in PAYLOAD_MODES:
            raise ValueError(f"payload must be one of {PAYLOAD_MODES}, got {payload!r}")
        self.model = model
        self.payload = payload
        self.topk = topk
        self.device = device
        for p in getattr(model, "parameters", lambda: [])():
            p.requires_grad_(False)
        if hasattr(model, "eval"):
            model.eval()

    @torch.no_grad()
    def prefill(self, domain: str, prompt_ids: torch.Tensor, response_ids: torch.Tensor) -> TeacherScore:
        """Score one trajectory: ``prompt`` + ``response`` in a single forward.

        Position ``Tp + j - 1`` of the concatenated sequence predicts response
        token ``j`` — the standard causal-LM shift.
        """
        if prompt_ids.dim() == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        if response_ids.dim() == 1:
            response_ids = response_ids.unsqueeze(0)
        tp, tr = prompt_ids.shape[1], response_ids.shape[1]
        if tr == 0:
            raise ValueError("response_ids is empty; nothing to prefill")
        full = torch.cat([prompt_ids.to(self.device), response_ids.to(self.device)], dim=1)
        logits = self.model.forward_logits(full)  # [1, Tp+Tr, V]
        resp_logits = logits[:, tp - 1 : tp + tr - 1, :][0]  # [Tr, V]
        log_probs = F.log_softmax(resp_logits.float(), dim=-1)

        score = TeacherScore(
            domain=domain,
            token_ids=response_ids[0].clone(),
        )
        if self.payload in ("sampled", "full"):
            # position j must gather row j at response_ids[j] — NOT row 0 for all
            flat = response_ids.to(self.device).view(-1, 1)  # [Tr, 1]
            score.token_logprobs = log_probs.gather(1, flat).squeeze(-1)  # [Tr]
        if self.payload == "full":
            score.log_probs = log_probs
        if self.payload in ("topk", "full"):
            k = min(self.topk, log_probs.shape[-1])
            topk_logprobs, topk_ids = torch.topk(log_probs, k, dim=-1)
            score.topk_ids = topk_ids
            score.topk_logprobs = topk_logprobs
            score.topk_probs = topk_logprobs.exp()
        return score


class AsyncTeacherPool:
    """Asynchronous prefill dispatch, one worker thread per domain teacher.

    Mirrors Sec. 3.3: the trainer calls :meth:`submit` the moment a rollout
    finishes; the prefill runs on a worker thread while sampling continues.
    In production the same interface maps onto stand-alone teacher services
    (HTTP/gRPC); here it is an in-process thread pool with identical semantics.
    """

    def __init__(self, scorers: Dict[str, TeacherScorer], max_workers_per_teacher: int = 1):
        self.scorers: Dict[str, TeacherScorer] = dict(scorers)
        self._executors: Dict[str, ThreadPoolExecutor] = {
            domain: ThreadPoolExecutor(
                max_workers=max_workers_per_teacher, thread_name_prefix=f"mopd-teacher-{domain}"
            )
            for domain in self.scorers
        }
        self._lock = threading.Lock()
        self._submitted: List[Future] = []
        # observability for tests / monitoring
        self.prefill_started = 0
        self.prefill_finished = 0
        self._counters_lock = threading.Lock()

    def submit(self, rollout: Rollout, prompt_ids: Optional[torch.Tensor] = None) -> Future:
        """Fire an asynchronous prefill request for one finished rollout."""
        domain = rollout.domain
        if domain not in self._executors:
            raise KeyError(f"no teacher service registered for domain {domain!r}")
        scorer = self.scorers[domain]
        prompts = prompt_ids if prompt_ids is not None else rollout.prompt_ids

        def _run() -> TeacherScore:
            with self._counters_lock:
                self.prefill_started += 1
            try:
                return scorer.prefill(domain, prompts, rollout.token_ids)
            finally:
                with self._counters_lock:
                    self.prefill_finished += 1

        future = self._executors[domain].submit(_run)
        with self._lock:
            self._submitted.append(future)
        return future

    def wait_all(self, timeout: Optional[float] = None) -> List[TeacherScore]:
        """Block until every *pending* prefill has returned (submission order).

        Consuming semantics: the futures waited on are removed from the pending
        set, so one :meth:`wait_all` per training step returns exactly that
        step's scores (the trainer submits a fresh round of prefill requests
        each step).
        """
        with self._lock:
            futures = list(self._submitted)
        if timeout is not None:
            done, not_done = _wait_with_timeout(futures, timeout)
            if not_done:
                raise TimeoutError(f"{len(not_done)} teacher prefill request(s) still pending")
        else:
            for fut in futures:
                fut.result()
        scores = [fut.result() for fut in futures]
        with self._lock:
            self._submitted = [f for f in self._submitted if not any(f is g for g in futures)]
        return scores

    def stats(self) -> Dict[str, int]:
        with self._counters_lock:
            return {"started": self.prefill_started, "finished": self.prefill_finished}

    def shutdown(self, wait: bool = True) -> None:
        for executor in self._executors.values():
            executor.shutdown(wait=wait)

    def __enter__(self) -> "AsyncTeacherPool":
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()


def _wait_with_timeout(futures: Sequence[Future], timeout: float):
    import concurrent.futures as cf

    done, not_done = cf.wait(list(futures), timeout=timeout)
    return list(done), list(not_done)


def batch_scores_by_domain(scores: Sequence[TeacherScore]) -> Dict[str, List[TeacherScore]]:
    """Group scores by domain (handy for per-domain monitoring)."""
    out: Dict[str, List[TeacherScore]] = {}
    for s in scores:
        out.setdefault(s.domain, []).append(s)
    return out