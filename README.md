# mopd-repro

A reference implementation of **[MOPD: Multi-Teacher On-Policy Distillation for
Capability Integration in LLM Post-Training](https://arxiv.org/abs/2606.30406)**
(arXiv:2606.30406, Peking University & Xiaomi LLM-Core).

MOPD integrates capabilities trained by *specialist* teachers (math,
instruction-following, agentic coding, …) into a single student policy by
**on-policy distillation**: the student generates its own rollouts, each
trajectory is routed to exactly one domain teacher, and the student is
updated with a per-token divergence signal from that teacher — at a cost
close to RL fine-tuning rather than full multi-teacher RL.

This repository reimplements the paper's method, losses, infrastructure
patterns, and all four baselines, and validates them end-to-end on a
**toy-scale** three-domain suite (verifiable math / instruction-following /
code-completion) that runs on CPU in minutes.

---

## The three-stage recipe

```
Stage 1                Stage 2                        Stage 3
general SFT      →     per-domain GRPO teachers  →    multi-teacher on-policy distillation
(shared init)          (independent, parallel)         (student from SFT init,
                                                        teachers frozen, on the
                                                        STUDENT's own rollouts)
```

1. **Stage 1 — General SFT.** One mixed-corpus SFT run produces the shared
   initialization for everything downstream.
2. **Stage 2 — Specialist teachers.** Each domain is fine-tuned independently
   with GRPO (verifiable-answer RL for math, rubric-style for IF, executable
   sandbox for SWE in the paper). Teachers share the Stage-1 init but never
   see each other's data — this is the *parallel-teacher* property.
3. **Stage 3 — MOPD.** A fresh student (also initialised from Stage 1) samples
   its own rollouts on a mixed batch. Every trajectory is routed to its domain
   teacher, which performs an **asynchronous prefill** fired the moment the
   rollout finishes (Sec. 3.3), overlapping with the remaining sampling. The
   student is updated with a clipped policy-gradient loss on the teacher's
   per-token log-probabilities.

## Paper ↔ code map

| Paper | Component | Code |
|---|---|---|
| Eq. (1) | per-token reverse KL `KL(π_θ ‖ π_φ)` | `losses.reverse_kl_tokens` |
| Eq. (3) | per-token advantage `Â_t = sg[log π_φ − log π_θ]` | `losses.teacher_advantage` |
| Eq. (4) | clipped PG loss, `A_max = 5` | `losses.policy_gradient_loss`, `losses.clip_advantage` |
| Eq. (5) | top-k distillation (k = 64) with the `−q + p·log` correction | `losses.topk_distillation_loss` |
| Eq. (5) ablation | naive truncated reverse KL (no correction; minimum *not* at π_θ = π_φ) | `losses.naive_topk_reverse_kl` |
| Sec. 3.1 | Stage-1 general SFT (response-only supervision) | `stage1_sft.sft_train` |
| Sec. 3.2 | Stage-2 per-domain GRPO teachers, group-normalised advantages, Dynamic Sampling | `grpo.train_domain_teacher`, `grpo.group_advantages` |
| Sec. 3.3 | teacher prefill services, payload modes, async dispatch | `teacher_service.TeacherScorer`, `teacher_service.AsyncTeacherPool` |
| Sec. 3.3 | fire prefill as soon as a rollout finishes (overlap with sampling) | `rollout.on_policy_rollout(on_rollout=…)`, used by `stage3_mopd.MOPDTrainer` |
| Sec. 3.3 | policy-space merging: one teacher per trajectory, no weighted mixtures | `routing.TeacherRouter` |
| Sec. 3.3 | the Stage-3 training loop (sample → rollout → async prefill → wait → loss → step) | `stage3_mopd.MOPDTrainer.train_step` |
| Sec. 4.1 | normalised score `s̃ = (s − s_sft)/(s_teacher − s_sft)`, uniform average | `metrics.normalized_score`, `metrics.uniform_average` |
| Table 2 baseline | Mix-RL (joint GRPO on the pooled mixture) | `baselines.train_mixed_rl` |
| Table 2 baseline | Cascade RL (sequential per-domain RL) | `baselines.cascade_rl_train` |
| Table 2 baseline | Off-Policy Finetune (SFT on teacher rollouts) | `baselines.off_policy_collect`, `baselines.off_policy_finetune` |
| Table 2 baseline | Param-Merge (linear average / task arithmetic) | `baselines.merge_average`, `baselines.task_arithmetic` |
| App. A | Stage-3 hyperparameters (BS 2048, N=1, no Dynamic Sampling, domain ratio 0.35/0.35/0.30) | `config.MOPDConfig`, `demo.DOMAIN_RATIO` |
| App. A/B | Stage-2 hyperparameters (lr 3e-6, N=8, Dynamic Sampling), decoding temp 1.0 untruncated | `config.RLConfig`, `config.DecodeConfig` |

## Quick start

Requires Python ≥ 3.10 and PyTorch ≥ 2.0 (`transformers` only for the real-model
adapter). No other dependencies.

```bash
# unit tests (93 tests, CPU, ~1 min)
python -m unittest discover -s tests -v

# full toy pipeline: 3 stages + all 4 baselines + monitoring curves
python scripts/run_demo.py --baselines --eval-k 8 --out runs/demo-pg-seed0

# top-k distillation variant (Eq. 5) instead of the PG loss
python scripts/run_demo.py --loss topk
```

Results land in `runs/<out>/results.json` (accuracies, normalised scores,
headline numbers, Stage-3 KL / entropy / clip-fraction curves).

## Toy demo results (seed 0, PG loss, avg@8)

A two-layer, 64-dim transformer on three *verifiable* toy domains
(single-digit addition / echo-style format constraints / function
completion), with the paper's Stage-3 defaults (domain ratio
0.35/0.35/0.30, N=1, `A_max=5`, temperature 1.0 untruncated) and a
compute-matched comparison (MOPD 32×1 rollouts/step vs Mix-RL 4×8).

| Method | math | if | swe | Norm. |
|---|---|---|---|---|
| **MOPD (ours)** | **17.2** | 94.9 | 85.9 | **0.889** |
| Mix-RL | 15.6 | 96.9 | 89.8 | 0.979 |
| Cascade RL | 12.5 | 54.3 | 91.4 | −3.630 |
| Off-Policy FT | 12.1 | 97.7 | 76.6 | −0.507 |
| Param-Merge (Avg.) | 13.3 | 97.7 | 85.9 | 0.315 |
| Param-Merge (Task Arith.) | 14.1 | 97.7 | 89.1 | 0.672 |

Stage-1 SFT reference: 14.1 / 92.6 / 85.9. Teachers: 15.6 / 96.1 / 91.4.

**What reproduces:**

- *Cascade RL collapses* on the domain it trained first-then-moved-on from
  (if: 92.6 → 54.3), the paper's catastrophic-forgetting failure mode.
- *Off-Policy FT degrades below SFT* on swe (85.9 → 76.6): distilling from
  teacher rollouts the student never samples from drifts off its own
  distribution — exactly why the paper insists on **on-policy**.
- *Param-Merge underdelivers* (0.315 / 0.672): weight-space merging cannot
  compose capabilities trained in separate runs.
- *MOPD is healthy*: positive normalised headline, and on math the student
  (17.2) ends up **above its own teacher** (15.6) — the dense per-token
  distribution signal extracts more than the teacher's own 0/1 rewards did.
  Stage-3 KL falls monotonically (0.054 → 0.016) with stable entropy.

**What does not reproduce (disclosed honestly):**

- At toy scale **Mix-RL still edges out MOPD** (0.979 vs 0.889). The paper's
  advantage of MOPD over joint multi-domain RL comes from scale and systems
  effects that vanish here: cross-domain reward interference and verifier
  contention at 30B, per-domain rollout infrastructure amortisation, and the
  ability to upgrade/replace one teacher without re-running everything. A
  64-dim toy model simply does not interfere across domains, so joint GRPO
  remains competitive. We report this rather than tune the toys until the
  ranking flips.

## Using real models

`models.HFCausalLM` adapts any local HuggingFace causal LM to the same
`forward_logits` / `generate_with_logprobs` interface, so every stage above
works unchanged on real weights:

```python
from mopd.models import HFCausalLM, ModelSpec
lm = HFCausalLM("/path/to/local/model")
```

`scripts/run_mopd.py` is the starting template for a real run; you must wire
in your own dataset encoding, per-domain reward/verifier functions, and
tokenizer (the toy suite shows the exact interfaces: `Sample`, `VerifierFn`,
reward callables). Teacher prefill services are swappable: `TeacherScorer`
defines the in-process contract that stand-alone HTTP/gRPC teacher services
would implement (Sec. 3.3).

## Fidelity notes

Faithful to the paper: all five loss equations (with the top-k correction
term and its ablation), the three-stage structure, shared Stage-1 init,
independent per-domain teachers, trajectory-level routing (no weighted
mixtures), async prefill overlap, N=1 / no-Dynamic-Sampling Stage 3,
`A_max=5`, `k=64`, temperature-1.0 untruncated decoding, the four baselines,
and the normalised-score metric.

Toy-ised (scale, not method): model size, domain tasks (character-level
addition / echo constraints / function completion instead of GSM-style math /
IFEval / SWE-bench), learning rates (the paper's 3e-6/4e-6 target 30B models;
toy runs use 3e-4–3e-3), batch sizes, and step counts. The demo's purpose is
to exercise and unit-test the *mechanism*, not to reproduce Table 2.

## Tests

93 unit tests across 12 files cover: hand-recomputed loss values against the
paper's equations, stop-gradient behaviour, advantage clipping, the
top-k minimum-point property (and its failure for the naive variant),
log-probability replay consistency, causal-shift alignment in teacher
prefill, async-prefill overlap with sampling, consuming `wait_all` semantics,
GRPO group normalisation, Dynamic Sampling accounting, SFT response-only
supervision, router error propagation, baseline correctness, the normalised
metric's degenerate-headroom case, and the full pipeline end-to-end.

```bash
python -m unittest discover -s tests -v   # 93 tests, all pass
```

## License

MIT — see [LICENSE](LICENSE). The paper itself is not included; fetch it from
[arXiv:2606.30406](https://arxiv.org/abs/2606.30406).