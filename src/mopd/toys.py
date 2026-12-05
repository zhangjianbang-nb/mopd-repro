"""Toy domains for the end-to-end demo — a miniature stand-in for the paper's
Math / Instruction-Following / SWE trio.

Each domain is a *verifiable* task with a programmatic reward and verifier, so
the full three-stage pipeline (SFT -> per-domain GRPO teachers -> MOPD) can run
offline on CPU in minutes with a tiny transformer:

* ``math``: ``calc:<a>+<b>=`` -> the exact sum (verifiable-answer RL analogue).
* ``if``:   ``reply with the single word: pong`` -> exactly ``pong``
  (rubric-style exact-format constraint).
* ``swe``:  complete ``def add(a, b):`` with ``return a + b``
  (code-completion analogue of executable-sandbox agent RL).

The tasks are deliberately small; the point of the demo is to exercise the
*mechanism* (routing, on-policy rollouts, async prefill, both loss forms,
baselines, normalised scoring), not to reproduce the paper's benchmarks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .data import DomainDataset, Sample, VerifierFn

SPECIAL_EOS = "<eos>"


class CharTokenizer:
    """Deterministic character-level tokenizer built from a fixed alphabet.

    Vocabulary: the union of characters seen while fitting, plus a dedicated
    ``<eos>`` id (id 0) used to terminate generations.
    """

    def __init__(self, alphabet: str, eos_id: int = 0):
        self.eos_id = eos_id
        self.itos: List[str] = [SPECIAL_EOS] + sorted(set(alphabet))
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(self.itos)}
        self.vocab_size = len(self.itos)

    @classmethod
    def fit(cls, texts: Sequence[str], extra_chars: str = "") -> "CharTokenizer":
        alphabet = "".join(texts) + extra_chars
        return cls(alphabet)

    def encode(self, text: str) -> List[int]:
        unknown = sorted({ch for ch in text if ch not in self.stoi})
        if unknown:
            raise ValueError(f"characters outside vocabulary: {unknown!r}")
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: Sequence[int]) -> str:
        out = []
        for i in ids:
            if i == self.eos_id:
                break
            out.append(self.itos[int(i)])
        return "".join(out)

    def decode_with_eos(self, ids: Sequence[int]) -> str:
        out = []
        for i in ids:
            ch = self.itos[int(i)]
            if ch == SPECIAL_EOS:
                break
            out.append(ch)
        return "".join(out)


# --------------------------------------------------------------------- math

def make_math_samples(rng: torch.Generator, n: int, max_addend: int = 9) -> List[Sample]:
    # single-digit addition (answers 2..18): verifiable, and small enough that a
    # tiny transformer can genuinely improve on it within the demo's budget —
    # two-digit addition turned out to be unlearnable at toy scale.
    samples: List[Sample] = []
    for _ in range(n):
        a = int(torch.randint(1, max_addend + 1, (1,), generator=rng).item())
        b = int(torch.randint(1, max_addend + 1, (1,), generator=rng).item())
        prompt = f"calc:{a}+{b}="
        samples.append(
            Sample(
                prompt=prompt,
                domain="math",
                prompt_ids=[],  # filled by the caller once the tokenizer is fitted
                answer=str(a + b),
            )
        )
    return samples


def verify_math(sample: Sample, text: str) -> bool:
    return text.strip() == sample.answer


def math_reward(sample: Sample, text: str) -> float:
    return 1.0 if verify_math(sample, text) else 0.0


# ----------------------------------------------------------------------- if

# Echo-style exact-format constraints: each prompt demands a *different* target
# word, so the domain tests prompt-conditioned instruction following rather than
# memorisation — a single fixed response would be fully generalised by Stage-1
# SFT and leave no student->teacher headroom to normalise against.
IF_TASKS = (
    ("reply with the single word: pong", "pong"),
    ("reply with the single word: ping", "ping"),
    ("say the word: dong", "dong"),
    ("respond with: ding", "ding"),
    ("output exactly: zhong", "zhong"),
)


def make_if_samples(rng: torch.Generator, n: int) -> List[Sample]:
    samples: List[Sample] = []
    for _ in range(n):
        prompt, answer = IF_TASKS[int(torch.randint(0, len(IF_TASKS), (1,), generator=rng).item())]
        samples.append(
            Sample(prompt=prompt, domain="if", prompt_ids=[], answer=answer)
        )
    return samples


def verify_if(sample: Sample, text: str) -> bool:
    return text.strip() == sample.answer


def if_reward(sample: Sample, text: str) -> float:
    # graded: exact match 1.0; single short word 0.25; else 0
    t = text.strip()
    if t == sample.answer:
        return 1.0
    if len(t.split()) == 1 and len(t) <= 8:
        return 0.25
    return 0.0


# ---------------------------------------------------------------------- swe

# Several function-completion variants (whitespace-insensitive exact match),
# again to keep real headroom across the student->teacher gap.
SWE_VARIANTS = (
    ("def add(a, b):", "return a + b"),
    ("def sum_two(x, y):", "return x + y"),
    ("def plus(a,b):", "return a+b"),
    ("def total(u, v):", "return u + v"),
)


def _squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def make_swe_samples(rng: torch.Generator, n: int) -> List[Sample]:
    samples: List[Sample] = []
    for _ in range(n):
        prompt, target = SWE_VARIANTS[int(torch.randint(0, len(SWE_VARIANTS), (1,), generator=rng).item())]
        samples.append(
            Sample(prompt=prompt, domain="swe", prompt_ids=[], answer=target)
        )
    return samples


def verify_swe(sample: Sample, text: str) -> bool:
    return _squash(text) == _squash(sample.answer)


def swe_reward(sample: Sample, text: str) -> float:
    if _squash(text) == _squash(sample.answer):
        return 1.0
    if text.strip().startswith("return"):
        return 0.25
    return 0.0


# ------------------------------------------------------------------ wiring

VERIFIERS: Dict[str, VerifierFn] = {
    "math": verify_math,
    "if": verify_if,
    "swe": verify_swe,
}

REWARDS: Dict[str, Callable[[Sample, str], float]] = {
    "math": math_reward,
    "if": if_reward,
    "swe": swe_reward,
}

DOMAINS: Tuple[str, ...] = ("math", "if", "swe")

# characters needed by prompts + gold responses (gold includes eos implicitly)
_EXTRA_CHARS = "0123456789+=: cdfeilnopqswxyrtagumb "


@dataclass
class ToySuite:
    tokenizer: CharTokenizer
    dataset: DomainDataset
    verifiers: Dict[str, VerifierFn]
    rewards: Dict[str, Callable[[Sample, str], float]]

    def encode_all(self) -> None:
        for domain in self.dataset.domains:
            for split in ("train", "eval"):
                getter = self.dataset.train if split == "train" else self.dataset.eval
                for sample in getter(domain):
                    sample.prompt_ids = self.tokenizer.encode(sample.prompt)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(ids)


def make_toy_suite(
    seed: int = 0,
    n_train: int = 48,
    n_eval: int = 24,
) -> ToySuite:
    """Build the toy three-domain suite with a fitted tokenizer and ids filled."""
    rng = torch.Generator()
    rng.manual_seed(seed)
    raw: Dict[str, List[Sample]] = {
        "math": make_math_samples(rng, n_train) + make_math_samples(rng, n_eval),
        "if": make_if_samples(rng, n_train) + make_if_samples(rng, n_eval),
        "swe": make_swe_samples(rng, n_train) + make_swe_samples(rng, n_eval),
    }
    corpus_texts = [s.prompt for v in raw.values() for s in v]
    corpus_texts += [s.answer for v in raw.values() for s in v if s.answer]
    tokenizer = CharTokenizer.fit(corpus_texts, extra_chars=_EXTRA_CHARS)
    dataset = DomainDataset(domains=DOMAINS)
    for domain, samples in raw.items():
        for i, sample in enumerate(samples):
            split = "train" if i < n_train else "eval"
            dataset.add(domain, sample, split=split)
    suite = ToySuite(
        tokenizer=tokenizer,
        dataset=dataset,
        verifiers=dict(VERIFIERS),
        rewards=dict(REWARDS),
    )
    suite.encode_all()
    return suite


def gold_response_ids(suite: ToySuite, sample: Sample) -> List[int]:
    """Gold response token ids (with terminating eos) for SFT data."""
    return suite.tokenizer.encode(sample.answer) + [suite.tokenizer.eos_id]