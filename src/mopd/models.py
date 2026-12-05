"""Causal language models used by the pipeline.

Two backends share one small interface:

* :class:`TinyCausalLM` — a self-contained GPT-style transformer (pure PyTorch,
  random or trained weights). Used by the unit tests and the toy demo so the
  whole repo runs offline on CPU.
* :class:`HFCausalLM` — an adapter around any *local* Hugging Face causal LM
  (``transformers`` is imported lazily; nothing is ever downloaded). This is
  the backend for real-model runs (e.g. a local Qwen3 checkpoint).

Shared interface (duck-typed):

``forward_logits(idx) -> [B, T, V]``
    Logits where ``logits[:, i]`` predicts ``idx[:, i + 1]``.
``generate_with_logprobs(prompt_ids, max_new_tokens, decode) -> (ids, logprobs)``
    Autoregressive sampling; ``logprobs[j]`` is the log-probability of the
    ``j``-th generated token under the *sampling distribution actually used*
    (with the paper-default ``temperature=1.0`` and no truncation this equals
    the raw model distribution).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DecodeConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = dropout
        self.register_buffer(
            "mask", torch.tril(torch.ones(block_size, block_size)), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        if T > self.mask.shape[0]:
            raise ValueError(f"sequence length {T} exceeds block_size {self.mask.shape[0]}")
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        att = att.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        att = att.softmax(dim=-1)
        if self.training and self.dropout > 0:
            att = F.dropout(att, self.dropout)
        out = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, n_embd: int, dropout: float = 0.0):
        super().__init__()
        self.fc = nn.Linear(n_embd, 4 * n_embd)
        self.proj = nn.Linear(4 * n_embd, n_embd)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.fc(x))
        if self.training and self.dropout > 0:
            h = F.dropout(h, self.dropout)
        return self.proj(h)


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyCausalLM(nn.Module):
    """Small GPT-style causal LM (pre-norm, learned positions, tied-free head)."""

    def __init__(
        self,
        vocab_size: int,
        n_embd: int = 64,
        n_layer: int = 2,
        n_head: int = 4,
        block_size: int = 96,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList(
            [Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward_logits(self, idx: torch.Tensor) -> torch.Tensor:
        """``idx`` ``[B, T]`` -> logits ``[B, T, V]``; ``logits[:, i]`` predicts ``idx[:, i+1]``."""
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.block_size}")
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.lm_head(x)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:  # alias
        return self.forward_logits(idx)

    @torch.no_grad()
    def generate_with_logprobs(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        decode: Optional[DecodeConfig] = None,
        eos_id: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample a continuation autoregressively.

        Returns ``(ids, token_logprobs)`` where ``ids`` is ``[1, T_new]`` and
        ``token_logprobs`` is ``[T_new]`` — the log-prob of each generated token
        under the distribution actually sampled from (temperature + optional
        truncation applied). With the paper-default decode config
        (temperature 1.0, no top-p/top-k) this is the raw model distribution.
        """
        decode = decode or DecodeConfig()
        if prompt_ids.dim() == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        if prompt_ids.shape[0] != 1:
            raise ValueError("generate_with_logprobs supports batch size 1 in this reference implementation")
        device = prompt_ids.device
        cur = prompt_ids.clone()
        out_ids: List[int] = []
        out_logprobs: List[float] = []
        for _ in range(max_new_tokens):
            ctx = cur[:, -self.block_size :]
            logits = self.forward_logits(ctx)[0, -1]  # [V]
            dist = _apply_decoding(logits, decode)
            log_probs = torch.log(dist.clamp_min(1e-12))
            prob = torch.multinomial(dist.unsqueeze(0), num_samples=1, generator=generator)[0, 0]
            tok = int(prob.item())
            out_ids.append(tok)
            out_logprobs.append(float(log_probs[tok].item()))
            cur = torch.cat([cur, torch.tensor([[tok]], device=device)], dim=1)
            if eos_id is not None and tok == eos_id:
                break
        return cur[:, prompt_ids.shape[1] :], torch.tensor(out_logprobs, device=device)


def _apply_decoding(logits: torch.Tensor, decode: DecodeConfig) -> torch.Tensor:
    """Turn raw logits into the sampling distribution (temperature, optional top-p/top-k)."""
    if decode.top_k is not None:
        k = max(1, min(int(decode.top_k), logits.shape[-1]))
        threshold = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    probs = torch.softmax(logits / max(decode.temperature, 1e-5), dim=-1)
    if decode.top_p is not None:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
        drop = cum > decode.top_p
        sorted_probs = sorted_probs.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter_(0, sorted_idx, sorted_probs)
        probs = probs / probs.sum().clamp_min(1e-12)
    return probs


class HFCausalLM:
    """Adapter for a *local* Hugging Face causal LM (offline; never downloads).

    Implements the same duck-typed interface as :class:`TinyCausalLM`.
    ``transformers`` is imported lazily so the core package stays torch-only.
    """

    def __init__(self, path_or_id: str, device: str = "cpu", dtype: torch.dtype = torch.float32):
        try:
            from transformers import AutoModelForCausalLM  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "HFCausalLM requires `transformers`; install it or use TinyCausalLM"
            ) from exc
        self.device = device
        self.model = AutoModelForCausalLM.from_pretrained(path_or_id)
        self.model.to(device=device, dtype=dtype)
        self.model.eval()
        self.config = self.model.config
        self.vocab_size = int(getattr(self.config, "vocab_size", 0) or 0)

    def forward_logits(self, idx: torch.Tensor) -> torch.Tensor:
        idx = idx.to(self.device)
        with torch.no_grad() if not any(p.requires_grad for p in self.model.parameters()) else torch.enable_grad():
            out = self.model(input_ids=idx)
        return out.logits

    @torch.no_grad()
    def generate_with_logprobs(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        decode: Optional[DecodeConfig] = None,
        eos_id: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        decode = decode or DecodeConfig()
        if prompt_ids.dim() == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        cur = prompt_ids.to(self.device)
        out_ids: List[int] = []
        out_logprobs: List[float] = []
        for _ in range(max_new_tokens):
            logits = self.model(input_ids=cur).logits[0, -1]
            dist = _apply_decoding(logits.float(), decode)
            log_probs = torch.log(dist.clamp_min(1e-12))
            tok = int(torch.multinomial(dist.unsqueeze(0), 1, generator=generator)[0, 0].item())
            out_ids.append(tok)
            out_logprobs.append(float(log_probs[tok].item()))
            cur = torch.cat([cur, torch.tensor([[tok]], device=self.device)], dim=1)
            if eos_id is not None and tok == eos_id:
                break
        return cur[:, prompt_ids.shape[1] :], torch.tensor(out_logprobs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@dataclass
class ModelSpec:
    """Declarative spec so student/teachers always share one architecture."""

    vocab_size: int
    n_embd: int = 64
    n_layer: int = 2
    n_head: int = 4
    block_size: int = 96

    def build(self) -> TinyCausalLM:
        return TinyCausalLM(
            vocab_size=self.vocab_size,
            n_embd=self.n_embd,
            n_layer=self.n_layer,
            n_head=self.n_head,
            block_size=self.block_size,
        )