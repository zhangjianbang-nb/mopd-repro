"""End-to-end toy pipeline: the full three-stage MOPD recipe on tiny models.

``run_toy_pipeline`` orchestrates, in order:

1. **Stage 1** — general SFT on the mixed three-domain corpus;
2. **Stage 2** — per-domain GRPO teachers, each independently initialised from
   the Stage-1 checkpoint (parallel-teacher property);
3. **Stage 3** — MOPD distillation of the frozen teachers into a fresh student
   (also initialised from Stage 1), on the student's own rollouts, with
   domain routing and asynchronous teacher prefill;
4. evaluation of everything with the paper's normalised score, and (optionally)
   the four baselines: Mix-RL, Cascade RL, Off-Policy Finetune, Param-Merge.

Learning rates here are *toy-scale* (the paper's 3e-6/4e-6 target 30B models);
everything else — domain ratio 0.35/0.35/0.30, N=1 Stage-3 rollouts, no
Dynamic Sampling in Stage 3, ``A_max=5``, ``k=64``, temperature 1.0 without
truncation — follows the paper's defaults.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch

from .baselines import (
    cascade_rl_train,
    load_state_into,
    merge_average,
    off_policy_collect,
    off_policy_finetune,
    task_arithmetic,
    train_mixed_rl,
)
from .config import DecodeConfig, MOPDConfig, RLConfig
from .data import DomainDataset, Sample
from .grpo import train_domain_teacher
from .metrics import evaluate_all_domains, normalized_score, uniform_average
from .models import ModelSpec
from .routing import TeacherRouter
from .stage1_sft import sft_train
from .stage3_mopd import MOPDTrainer
from .teacher_service import AsyncTeacherPool, TeacherScorer
from .toys import DOMAINS, ToySuite, gold_response_ids, make_toy_suite

DOMAIN_RATIO = {"math": 0.35, "if": 0.35, "swe": 0.30}  # paper: Math:IF:SWE


@dataclass
class ToyRunConfig:
    seed: int = 0
    n_train: int = 96
    n_eval: int = 32
    # model
    n_embd: int = 64
    n_layer: int = 2
    n_head: int = 4
    block_size: int = 96
    max_new_tokens: int = 20
    # stage 1
    stage1_steps: int = 80
    stage1_batch_size: int = 32
    stage1_lr: float = 3e-3
    # stage 2 (per domain)
    stage2_steps: int = 80
    stage2_prompts_per_step: int = 4
    stage2_rollouts: int = 8  # paper: N = 8
    stage2_lr: float = 3e-4  # careful RL: at 1e-3 the toy teachers drifted *below*
    # their SFT init on near-saturated tasks (the paper's 3e-6 plays the same
    # "move slowly" role at 30B scale).
    # stage 3 — batch x rollouts-per-step is kept EQUAL to the baselines'
    # (4 prompts x N=8 = 32 rollouts/step), mirroring the paper's controlled
    # comparison where MOPD (BS 2048, N=1) and Mix-RL (BS 256, N=8) both
    # consume 2048 trajectories per step (Appendix A).
    stage3_steps: int = 150
    stage3_batch_size: int = 32
    stage3_lr: float = 1e-3
    loss: str = "pg"  # "pg" | "topk"
    a_max: float = 5.0  # paper default
    topk: int = 64  # paper default
    # evaluation
    eval_k: int = 4  # responses per eval prompt (paper math uses avg@32)
    run_baselines: bool = False
    monitor: bool = True
    device: str = "cpu"
    verbose: bool = True
    out_dir: Optional[str] = None


def _log(cfg: ToyRunConfig, msg: str) -> None:
    if cfg.verbose:
        print(msg, flush=True)


def run_toy_pipeline(cfg: Optional[ToyRunConfig] = None) -> Dict:
    cfg = cfg or ToyRunConfig()
    torch.manual_seed(cfg.seed)
    suite: ToySuite = make_toy_suite(seed=cfg.seed, n_train=cfg.n_train, n_eval=cfg.n_eval)
    vocab_size = suite.tokenizer.vocab_size
    eos_id = suite.tokenizer.eos_id
    decode = DecodeConfig(
        temperature=1.0,  # paper Appendix B
        top_p=None,  # no truncation
        top_k=None,
        max_new_tokens=cfg.max_new_tokens,
    )
    spec = ModelSpec(
        vocab_size=vocab_size,
        n_embd=cfg.n_embd,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        block_size=cfg.block_size,
    )

    # eval sets repeated eval_k times (avg@k style)
    eval_k_samples: Dict[str, List[Sample]] = {}
    for domain in DOMAINS:
        eval_k_samples[domain] = list(suite.dataset.eval(domain)) * cfg.eval_k

    def evaluate(model) -> Dict[str, float]:
        accs: Dict[str, float] = {}
        generator = torch.Generator()
        generator.manual_seed(cfg.seed + 12345)
        for domain in DOMAINS:
            from .metrics import evaluate_accuracy

            accs[domain] = evaluate_accuracy(
                model,
                eval_k_samples[domain],
                suite.verifiers[domain],
                suite.decode,
                decode=decode,
                eos_id=eos_id,
                device=cfg.device,
                generator=generator,
            )
        return accs

    # ------------------------------------------------------------- Stage 1
    _log(cfg, f"[stage 1] general SFT on {len(suite.dataset.all_train())} mixed samples ...")
    student = spec.build().to(cfg.device)
    sft_history = sft_train(
        student,
        suite.dataset.all_train(),
        encode_response=lambda s: gold_response_ids(suite, s),
        steps=cfg.stage1_steps,
        batch_size=cfg.stage1_batch_size,
        lr=cfg.stage1_lr,
        seed=cfg.seed,
        device=cfg.device,
    )["history"]
    sft_acc = evaluate(student)
    _log(cfg, f"[stage 1] SFT accuracy: { {d: round(a, 3) for d, a in sft_acc.items()} }")

    # ------------------------------------------------------------- Stage 2
    teachers: Dict[str, torch.nn.Module] = {}
    teacher_acc: Dict[str, float] = {}
    teacher_histories: Dict[str, List[float]] = {}
    rl_config = RLConfig(
        lr=cfg.stage2_lr,
        rollouts_per_prompt=cfg.stage2_rollouts,
        dynamic_sampling=True,  # single update then discard (Appendix A)
    )
    for domain in DOMAINS:
        _log(cfg, f"[stage 2] training {domain!r} teacher (independent GRPO) ...")
        teacher = copy.deepcopy(student)  # shared Stage-1 init
        result = train_domain_teacher(
            teacher,
            suite.dataset.train(domain),
            suite.rewards[domain],
            decode=decode,
            rl_config=rl_config,
            steps=cfg.stage2_steps,
            prompts_per_step=cfg.stage2_prompts_per_step,
            tokenizer_decode=suite.decode,
            eos_id=eos_id,
            device=cfg.device,
            seed=cfg.seed + hash(domain) % 1000,
        )
        teachers[domain] = teacher
        teacher_histories[domain] = [s.mean_reward for s in result["history"]]
        teacher_acc[domain] = evaluate(teacher)[domain]
        _log(cfg, f"[stage 2] {domain} teacher accuracy: {teacher_acc[domain]:.3f}")

    # ------------------------------------------------------------- Stage 3
    _log(cfg, f"[stage 3] MOPD distillation (loss={cfg.loss}) ...")
    mopd_student = copy.deepcopy(student)
    scorers = {
        domain: TeacherScorer(teachers[domain], payload="full", topk=cfg.topk, device=cfg.device)
        for domain in DOMAINS
    }
    router = TeacherRouter({domain: scorers[domain] for domain in DOMAINS})
    mopd_config = MOPDConfig(
        loss=cfg.loss,
        lr=cfg.stage3_lr,
        batch_size=cfg.stage3_batch_size,
        rollouts_per_prompt=1,  # paper: N = 1
        domain_ratio=(0.35, 0.35, 0.30),
        dynamic_sampling=False,  # paper: MOPD does not use Dynamic Sampling
        a_max=cfg.a_max,
        topk=cfg.topk,
        monitor=cfg.monitor,
        log_every=max(cfg.stage3_steps // 6, 1),
    )
    pool = AsyncTeacherPool(scorers)
    trainer = MOPDTrainer(
        mopd_student, router, pool, mopd_config, decode=decode, eos_id=eos_id, device=cfg.device
    )
    stage3 = trainer.train(
        suite.dataset,
        steps=cfg.stage3_steps,
        domain_ratio=DOMAIN_RATIO,
        batch_size=cfg.stage3_batch_size,
        seed=cfg.seed,
        verbose=cfg.verbose,
    )
    pool.shutdown()
    mopd_acc = evaluate(mopd_student)
    _log(cfg, f"[stage 3] MOPD student accuracy: { {d: round(a, 3) for d, a in mopd_acc.items()} }")

    def norm_scores(accs: Dict[str, float]) -> Dict[str, float]:
        return {
            d: normalized_score(accs[d], sft_acc[d], teacher_acc[d]) for d in DOMAINS
        }

    # honest reporting: a non-positive headroom means the toy teacher failed to
    # beat the Stage-1 student on that domain; the normalised score then
    # degenerates to 0 and the comparison is uninformative there.
    for d in DOMAINS:
        if teacher_acc[d] <= sft_acc[d]:
            _log(cfg, f"[warn] domain {d!r}: teacher ({teacher_acc[d]:.3f}) <= "
                      f"SFT student ({sft_acc[d]:.3f}) — no headroom; normalised "
                      f"score on this domain is degenerate")

    results: Dict = {
        "config": {
            "seed": cfg.seed,
            "loss": cfg.loss,
            "a_max": cfg.a_max,
            "topk": cfg.topk,
            "stage1_steps": cfg.stage1_steps,
            "stage2_steps": cfg.stage2_steps,
            "stage3_steps": cfg.stage3_steps,
            "eval_k": cfg.eval_k,
            "n_train": cfg.n_train,
            "n_eval": cfg.n_eval,
        },
        "sft_accuracy": sft_acc,
        "teacher_accuracy": teacher_acc,
        "methods": {"MOPD": mopd_acc},
        "normalized": {"MOPD": norm_scores(mopd_acc)},
        "headline": {
            "MOPD": uniform_average(norm_scores(mopd_acc)),
        },
        "monitoring": {
            "stage1_sft_loss": sft_history,
            "stage2_mean_reward": teacher_histories,
            "stage3_loss": [s.loss for s in stage3["history"]],
            "stage3_kl": [s.mean_kl for s in stage3["history"] if s.mean_kl is not None],
            "stage3_entropy": [
                s.mean_entropy for s in stage3["history"] if s.mean_entropy is not None
            ],
        },
    }

    # ---------------------------------------------------------- baselines
    if cfg.run_baselines:
        _log(cfg, "[baselines] running Mix-RL / Cascade RL / Off-Policy FT / Param-Merge ...")
        baseline_seed = cfg.seed + 777

        # Mix-RL: joint GRPO on the pooled mixture. prompts_per_step x N = 32
        # rollouts/step — equal to Stage-3's batch x N (see ToyRunConfig).
        mix_model = copy.deepcopy(student)
        train_mixed_rl(
            mix_model,
            suite.dataset,
            suite.rewards,
            DOMAIN_RATIO,
            decode=decode,
            rl_config=RLConfig(lr=cfg.stage2_lr, rollouts_per_prompt=cfg.stage2_rollouts),
            steps=cfg.stage3_steps,
            prompts_per_step=cfg.stage2_prompts_per_step,
            tokenizer_decode=suite.decode,
            eos_id=eos_id,
            device=cfg.device,
            seed=baseline_seed,
        )
        results["methods"]["Mix-RL"] = evaluate(mix_model)

        # Cascade RL: IF -> Math -> SWE (paper order)
        cascade_model = copy.deepcopy(student)
        cascade_rl_train(
            cascade_model,
            domain_order=("if", "math", "swe"),
            domain_samples={d: suite.dataset.train(d) for d in DOMAINS},
            reward_by_domain=suite.rewards,
            rl_config=rl_config,
            steps_per_domain=cfg.stage2_steps,
            prompts_per_step=cfg.stage2_prompts_per_step,
            decode=decode,
            tokenizer_decode=suite.decode,
            eos_id=eos_id,
            device=cfg.device,
            seed=baseline_seed,
        )
        results["methods"]["Cascade RL"] = evaluate(cascade_model)

        # Off-Policy Finetune: SFT on teacher rollouts
        off_samples = [s for d in DOMAINS for s in suite.dataset.train(d)]
        teacher_rollouts = off_policy_collect(
            teachers,
            off_samples,
            suite.decode,
            decode=decode,
            eos_id=eos_id,
            device=cfg.device,
            seed=baseline_seed,
        )
        off_model = copy.deepcopy(student)
        off_policy_finetune(
            off_model,
            teacher_rollouts,
            steps=cfg.stage1_steps,
            batch_size=cfg.stage1_batch_size,
            lr=cfg.stage1_lr,
            seed=baseline_seed,
            device=cfg.device,
        )
        results["methods"]["Off-Policy FT"] = evaluate(off_model)

        # Param-Merge: linear average + task arithmetic
        teacher_states = [
            {k: v.detach().cpu() for k, v in teachers[d].state_dict().items()} for d in DOMAINS
        ]
        sft_state = {k: v.detach().cpu() for k, v in student.state_dict().items()}
        avg_model = load_state_into(copy.deepcopy(student), merge_average(teacher_states))
        results["methods"]["Param-Merge (Avg.)"] = evaluate(avg_model)
        ta_model = load_state_into(
            copy.deepcopy(student), task_arithmetic(sft_state, teacher_states, alphas=[0.5] * 3)
        )
        results["methods"]["Param-Merge (Task Arith.)"] = evaluate(ta_model)

        for name, accs in results["methods"].items():
            if name == "MOPD":
                continue
            results["normalized"][name] = norm_scores(accs)
            results["headline"][name] = uniform_average(results["normalized"][name])

    if cfg.out_dir:
        os.makedirs(cfg.out_dir, exist_ok=True)
        path = os.path.join(cfg.out_dir, "results.json")
        with open(path, "w") as fh:
            json.dump(results, fh, indent=2)
        _log(cfg, f"[demo] results written to {path}")
    return results


def print_table(results: Dict) -> None:
    """Pretty-print a paper-Table-2-style summary."""
    methods = list(results["methods"].keys())
    domains = DOMAINS
    width = 26
    header = f"{'Method':<{width}}" + "".join(f"{d:>8}" for d in domains) + f"{'Norm.':>9}"
    print(header)
    print("-" * len(header))
    for name in methods:
        accs = results["methods"][name]
        row = f"{name:<{width}}" + "".join(f"{accs[d] * 100:>8.1f}" for d in domains)
        row += f"{results['headline'][name]:>9.3f}"
        print(row)
    print("-" * len(header))
    print("accuracy (%) per domain; Norm. = uniform average of normalised scores (Sec. 4.1)")