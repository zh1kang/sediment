"""Development stage D3 of protocol 2.0.0: dry run of the planned 2.0.0 primary
(development splits only; nothing here registers a protocol).

    python scripts/dev2/d3.py plan                    # writes d3/plan.json and d3/plan.sha256
    python scripts/dev2/d3.py list --list-task tune   # tune | train | eval-new | eval-reuse | eval-rules
    python scripts/dev2/d3.py tune --index 0          # validation scores of one (environment, chunk)
    python scripts/dev2/d3.py select                  # d3/rule_selection.json
    python scripts/dev2/d3.py train --index 0
    python scripts/dev2/d3.py eval-learned --set new --index 0
    python scripts/dev2/d3.py eval-rules --index 0    # one environment
    python scripts/dev2/d3.py cost --jobs 1,2,3       # sacct ElapsedRaw -> d3/cost.json (on Della)

Streams. Every load environment (``id`` and the eight ``dev_load_k<K>_d<d_k>``) has
``VAL_EPISODES`` streams in ``dev_d3_validation_long`` (rule tuning, method and
hyper-parameter choice) and ``EVAL_EPISODES`` streams in ``dev_d3_eval`` (contrasts), all
16,384 events, random keys; ``ORTHOGONAL_ENVS`` are also evaluated with the orthogonal
codebook of the same streams. Learned checkpoints are the D2 ``best.pt`` rule (natural
``validation_long`` of ``configs/dev2.yaml``, final quarter). Every unit writes its own
files under ``artifacts/dev-2.0.0/d3`` and is skipped when they exist.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import d2
from common import (
    HORIZON,
    LOAD_ENVIRONMENTS,
    OUT,
    dev_config,
    environments,
    natural_episodes,
    read_jsonl,
    set_threads,
    state_bytes,
    with_orthogonal_keys,
    write_jsonl,
)
from d2 import RECIPES, SEEDS, Recipe, RecipeTrainer, git_source, recipe_config_hash

from sediment.config import canonical_json, sha256_hex
from sediment.data.events import collate_episodes
from sediment.data.schedules import generate_targeted_suite
from sediment.evaluate import SELECTION_RULE, EvalContext, evaluate_natural_episodes, evaluate_targeted_suite, rank_candidates
from sediment.io import read_json, write_json_atomic
from sediment.metrics import CORE_QUERY_METRICS
from sediment.models import GRIDS, MODEL_ROSTER, build_model_for_env, config_id
from sediment.pipeline import sha256_file
from sediment.rng import STATISTICS_SEED, development_split_name
from sediment.train import DONE_SENTINEL, evaluate_validation, final_quarter_window, learned_config_id, load_checkpoint

D3 = OUT / "d3"
MODELS = D3 / "models"
RAW = D3 / "raw"
PLAN = D3 / "plan.json"
PLAN_SHA = D3 / "plan.sha256"
RULE_SELECTION = D3 / "rule_selection.json"
RUN_ID = "dev-2.0.0-d3"

VAL_SPLIT = development_split_name("d3", "validation_long")
EVAL_SPLIT = development_split_name("d3", "eval")
NATURAL = "id"
ENVS: tuple[str, ...] = (NATURAL, *LOAD_ENVIRONMENTS)
VAL_EPISODES = 16
EVAL_EPISODES = 32
TARGETED_CASES = 128
ORTHOGONAL_ENVS = (NATURAL, "dev_load_k64_d64", "dev_load_k128_d128")
POOLED_LOADS = (0.25, 0.5, 1.0)
H1_PRIMARY = "dev_load_k64_d64"
H1_NATURAL = NATURAL
TUNE_CHUNKS = 4

# ---------------------------------------------------------------------------
# Rule pool
# ---------------------------------------------------------------------------

H_GRID: tuple[float, ...] = (2, 4, *(5 + 0.5 * i for i in range(15)), 14, 16)
COLD_GRID = (0.25, 0.35, 0.45)
SOFT_C = (0.25, 0.5, 0.75, 1)
SOFT_B = (0, 0.01, 0.03, 0.1)
NOVELTY_HI = (0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.75, 1)
NOVELTY_LO = (0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.25)
REGISTERED_RULE_FAMILIES = ("dual_fixed", "dual_surprise", "dual_evidence", "dual_threshold", "dual_novelty")
REFERENCES: tuple[tuple[str, dict[str, Any]], ...] = (
    ("table_refute", {"h": 9}), ("bayes_known_smoothed", {}), ("oracle_prev_or_current", {}), ("oracle_persistence", {}),
)


def _grid(**axes: tuple[Any, ...]) -> list[dict[str, Any]]:
    names = sorted(axes)
    return [dict(zip(names, combo)) for combo in itertools.product(*(axes[n] for n in names))]


def pool_grids() -> dict[str, list[dict[str, Any]]]:
    """Every in-memory rule family and its D3 grid (the 1.1.0 registered grids are kept
    or contained)."""
    grids = {
        "dual_challenger_rule": _grid(h=H_GRID, cold=COLD_GRID),
        "dual_challenger_nocount": _grid(cold=COLD_GRID),
        "dual_soft_challenger": _grid(h=H_GRID, c=SOFT_C, b=SOFT_B),
        "dual_twopath_rule": _grid(h=H_GRID),
        "dual_novelty": [g for g in _grid(g_hi=NOVELTY_HI, g_lo=NOVELTY_LO) if g["g_lo"] <= g["g_hi"]],
        **{f: [dict(p) for p in GRIDS[f]] for f in ("dual_fixed", "dual_surprise", "dual_evidence", "dual_threshold")},
    }
    for family in grids:
        if not MODEL_ROSTER[family].in_memory_rule:
            raise AssertionError(f"{family} is not an in-memory rule")
    registered = {**{f: GRIDS[f] for f in REGISTERED_RULE_FAMILIES}, "dual_twopath_rule": GRIDS["dual_twopath_rule"]}
    for family, grid in registered.items():
        ids = {config_id(family, p) for p in grids[family]}
        if not {config_id(family, p) for p in grid} <= ids:
            raise AssertionError(f"the D3 grid of {family} does not contain its registered grid")
    return grids


@functools.cache
def pool_configs() -> tuple[tuple[str, tuple[tuple[str, Any], ...]], ...]:
    """``(method_id, params)`` of the whole pool, one entry per distinct ``config_id``."""
    out, seen = [], set()
    for family, grid in pool_grids().items():
        for p in grid:
            cid = config_id(family, p)
            if cid not in seen:
                seen.add(cid)
                out.append((family, tuple(sorted(p.items()))))
    return tuple(out)


def pool_sha256() -> str:
    return sha256_hex(canonical_json([config_id(m, dict(p)) for m, p in pool_configs()]))


# ---------------------------------------------------------------------------
# Learned arms
# ---------------------------------------------------------------------------

LOAD_KEYS = d2.LOAD_KEYS
RECIPES3: dict[str, Recipe] = {
    "burnin_steps": RECIPES["burnin_steps"],
    # D2 ``loadmix`` key counts on the burnin_steps schedule (2,048 updates).
    "loadmix_steps": replace(RECIPES["burnin_steps"], name="loadmix_steps", keys=LOAD_KEYS),
    "tbptt": RECIPES["tbptt"],
}
FIX_MIXES = (0.75, 1.0)
GENERIC_LRS = (1e-3, 3e-3, 1e-2)


@functools.cache
def _training():
    return dev_config().training


@dataclass(frozen=True)
class Arm3:
    """One trained model. ``stage="d2"``: a D2 checkpoint reused after its config hash
    and recipe are checked against the D3 recipe of the same name."""

    recipe: str
    method_id: str
    params: tuple[tuple[str, Any], ...] = ()
    seed: int = 0
    lr: float | None = None
    stage: str = "d3"

    @property
    def config_id(self) -> str:
        return learned_config_id(self.method_id, _training(), lr=self.lr, params=dict(self.params) or None)

    @property
    def name(self) -> str:
        return f"{self.recipe}/{self.config_id}"

    @property
    def label(self) -> str:
        return f"{self.recipe}__{self.config_id}@{self.seed}"

    @property
    def dir(self) -> Path:
        root = d2.MODELS if self.stage == "d2" else MODELS
        return root / self.recipe / self.config_id / f"seed_{self.seed}"

    @property
    def lr_value(self) -> float:
        return self.lr if self.lr is not None else _training().lr


def _arms(recipe: str, models: list[tuple[str, dict[str, Any], float | None]], stage: str = "d3") -> list[Arm3]:
    return [Arm3(recipe, m, tuple(sorted(p.items())), s, lr, stage) for m, p, lr in models for s in SEEDS]


def new_arms() -> list[Arm3]:
    natural = [("sediment_denoised_notrace", {}, None), ("sediment_denoised_nofeat", {}, None),
               ("sediment_denoised_nocleanup", {}, None), ("sediment_twopath_nomix", {}, None)]
    natural += [("sediment_twopath_fixmix", {"mix": m}, None) for m in FIX_MIXES]
    natural += [("generic_twobank", {}, lr) for lr in GENERIC_LRS if lr != _training().lr]
    natural += [("dual_trainable_constant", {}, None)]
    loadmix = [(m, {}, None) for m in ("sediment_twopath", "sediment_denoised", "sediment_denoised_notrace")]
    return _arms("burnin_steps", natural) + _arms("loadmix_steps", loadmix)


def reused_arms() -> list[Arm3]:
    natural = [("sediment_twopath", {}, None), ("sediment_denoised", {}, None), ("generic_twobank", {}, None)]
    return _arms("burnin_steps", natural, "d2") + _arms("tbptt", [("sediment_twopath", {}, None)], "d2")


def all_arms() -> list[Arm3]:
    return new_arms() + reused_arms()


# Candidates for M and the choice rules (``d3_analyze.py`` applies them).
CANDIDATES = ("burnin_steps/sediment_twopath", "burnin_steps/sediment_denoised", "burnin_steps/sediment_denoised_notrace",
              "loadmix_steps/sediment_twopath", "loadmix_steps/sediment_denoised", "loadmix_steps/sediment_denoised_notrace")
TRACE_PAIRS = (("burnin_steps/sediment_denoised", "burnin_steps/sediment_denoised_notrace"),
               ("loadmix_steps/sediment_denoised", "loadmix_steps/sediment_denoised_notrace"))
HYPER_CHOICES = {
    "fixed_mix": [f"burnin_steps/sediment_twopath_fixmix__mix={m:g}" for m in FIX_MIXES],
    "generic_lr": [f"burnin_steps/{learned_config_id('generic_twobank', _training(), lr=lr)}" for lr in GENERIC_LRS],
}


def train_unit(arm: Arm3) -> dict[str, Any]:
    if arm.stage != "d3":
        raise ValueError(f"{arm.label} is a reused D2 checkpoint")
    lr = arm.lr if arm.lr is not None and arm.lr != _training().lr else None
    return d2.train_arm(arm, recipe_spec=RECIPES3[arm.recipe], lr=lr)


def load_arm(arm: Arm3, env):
    """``best.pt`` of ``arm``, checked against the D3 recipe (config hash, recipe, seed, lr)."""
    r = RECIPES3[arm.recipe]
    path = arm.dir / "checkpoints" / "best.pt"
    ckpt = load_checkpoint(path, method_id=arm.method_id, config_id=arm.config_id)
    expected = recipe_config_hash(dev_config(), r)
    problems = [k for k, ok in (("seed", ckpt["seed"] == arm.seed), ("config_hash", ckpt["config_hash"] == expected),
                                ("recipe", canonical_json(ckpt.get("recipe")) == canonical_json(r.to_dict())),
                                ("lr", ckpt["lr"] == arm.lr_value), ("done", (arm.dir / DONE_SENTINEL).exists())) if not ok]
    if problems:
        raise RuntimeError(f"{path}: checkpoint does not match {arm.label} under the D3 recipe: {problems}")
    model = build_model_for_env(arm.method_id, env, seed=arm.seed, params=dict(arm.params) or None)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, {"config_hash": ckpt["config_hash"], "best_step": ckpt.get("best_val_long_step"), "stage": arm.stage,
                   "checkpoint_sha256": sha256_file(path)}


# ---------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------


def keys_per_dim(env_name: str) -> float:
    env = environments()[env_name]
    return env.K / env.d_k


def pooled_envs() -> tuple[str, ...]:
    return tuple(e for e in LOAD_ENVIRONMENTS if keys_per_dim(e) in POOLED_LOADS)


def stream_set(env_name: str, split: str) -> list:
    n = {VAL_SPLIT: VAL_EPISODES, EVAL_SPLIT: EVAL_EPISODES}[split]
    return natural_episodes(environments()[env_name], split, n, master_seed=dev_config().master_seed)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


def plan_payload() -> dict[str, Any]:
    cfg = dev_config()
    configs = pool_configs()
    counts = {f: sum(1 for m, _ in configs if m == f) for f in pool_grids()}
    envs = environments()
    return {
        "stage": "protocol 2.0.0 development stage D3: dry run of the planned 2.0.0 primary (development splits only)",
        "registers_nothing": "D3 registers no protocol; run and freeze stay refused for 2.0.0",
        "code": {"git_commit": git_source()["git_commit"], "config": "configs/dev2.yaml", "config_hash": cfg.config_hash()},
        "master_seed": cfg.master_seed,
        "training_seeds": list(SEEDS),
        "statistics": {"bootstrap": "two-way paired bootstrap over (training seed x episode), sediment.statistics.paired_bootstrap",
                       "draws": 5000, "confidence": 0.95, "seed": STATISTICS_SEED},
        "endpoint": "final-quarter (events [12288, 16384)) episode-macro stable-query accuracy, horizon 16,384",
        "streams": {
            "validation": {"split": VAL_SPLIT, "episodes_per_environment": VAL_EPISODES, "keys": "random"},
            "evaluation": {"split": EVAL_SPLIT, "episodes_per_environment": EVAL_EPISODES, "keys": "random",
                           "orthogonal_keys": list(ORTHOGONAL_ENVS),
                           "orthogonal_codebook": "QR codebook of id_orthogonal for the same split and episode index"},
            "episode_index": "0..n-1 per environment; environment name is part of every RNG preimage",
            "environments": {e: {"K": envs[e].K, "d_k": envs[e].d_k, "keys_per_dim": keys_per_dim(e)} for e in ENVS},
            "targeted_suite": {"environment": NATURAL, "split": EVAL_SPLIT, "cases_per_cell": TARGETED_CASES},
            "never_used": "confirm_test, diagnostic_confirm, confirm_ood_*, and every 2.0.0 split",
        },
        "rule_pool": {
            "families": list(counts),
            "in_memory_rule": "every family reads only the public neural view and the shared F/S/E state (ModelSpec.in_memory_rule)",
            "grids": {"h": list(H_GRID), "cold": list(COLD_GRID), "soft_c": list(SOFT_C), "soft_b": list(SOFT_B),
                      "soft_cold": "0.35 (default)", "novelty_g_hi": list(NOVELTY_HI), "novelty_g_lo": list(NOVELTY_LO),
                      "novelty_constraint": "g_lo <= g_hi", "registered_1.1.0": {f: [config_id(f, p) for p in GRIDS[f]]
                                                                               for f in ("dual_fixed", "dual_surprise", "dual_evidence", "dual_threshold")}},
            "configurations_per_family": counts,
            "configurations": len(configs),
            "config_ids_sha256": pool_sha256(),
            "references_not_comparators": [config_id(m, p) for m, p in REFERENCES],
        },
        "rule_selection": {
            "per_load": "R*(L): best configuration of the whole pool on the validation streams of environment L",
            "load_blind": f"one configuration: best mean validation score over the environments with K/d_k in {list(POOLED_LOADS)} "
                          f"(d_k 64 and 128, equal weight): {list(pooled_envs())}",
            "rule": SELECTION_RULE,
            "privileged": "oracles are references only; rank_candidates refuses them",
        },
        "learned": {
            "recipes": {k: v.to_dict() for k, v in RECIPES3.items()},
            "checkpoint": "best.pt: maximum final-quarter stable accuracy on the natural validation_long of configs/dev2.yaml "
                          "(8 x 16,384), checked every 256 updates; ties: earliest step (the D2 trainer)",
            "new_arms": sorted({a.name for a in new_arms()}),
            "reused_d2_arms": sorted({a.name for a in reused_arms()}),
            "reuse_check": "config hash, recipe, seed and lr of every reused best.pt equal the D3 recipe of the same name",
            "candidates_for_M": list(CANDIDATES),
        },
        "method_selection": {
            "score": "seed-mean (101, 103) validation accuracy of best.pt pooled with equal weight over the environments "
                     f"{list(pooled_envs())} (K/d_k 0.25, 0.5, 1; d_k 64 and 128), random keys; ties: lower seed-mean "
                     "pooled NLL, then arm name",
            "trace_rule": "for each recipe, keep sediment_denoised (challenger trace) only if sediment_denoised minus "
                          "sediment_denoised_notrace on that pooled validation has a 95% CI lower bound > 0; otherwise the "
                          "notrace arm is the candidate of that recipe",
            "trace_pairs": [list(p) for p in TRACE_PAIRS],
            "M": "the candidate with the best score after the trace rule; one checkpoint per seed, used unchanged at every load",
            "hyper_parameters": {"rule": "same score and ties as M", **HYPER_CHOICES},
        },
        "h1_dry_run": {
            "delta": "Delta(L) = M minus R*(L) on the evaluation streams of L, random keys",
            "a": f"Delta({H1_PRIMARY}) estimate >= 2 pp and 95% CI lower bound > 0",
            "b": f"Delta({H1_NATURAL}, natural K=32, d_k=64) 95% CI lower bound > -1 pp",
            "decision": "passes iff (a) and (b); intersection-union, no multiplicity correction",
            "labels": ["passes", "fails (a)", "fails (b)", "fails (a) and (b)"],
            "descriptive_label": "rule-equivalent at L when the 95% CI of Delta(L) lies inside [-2, 2] pp",
            "secondary": ["Delta(dev_load_k128_d128) replication", "K/d_k = 2 cells, predicted Delta < 0",
                          "orthogonal-key interaction at the orthogonal environments", "natural-load superiority (CI lower > 0)",
                          "Delta against the load-blind rule", "oracle_prev_or_current minus R*(L) on validation"],
        },
        "budget": {"cap_cpu_core_hours": 50, "platform": "Della genoa CPU, 1 CPU per unit, account jordanat",
                   "measure": "sacct ElapsedRaw x AllocCPUS of every D3 job",
                   "projection_core_hours": {"train (24 units, D2 wall times of the same recipe)": 27,
                                             f"tune ({len(configs)} x {len(ENVS)} x {VAL_EPISODES} streams, about 9 s each)": 11,
                                             "evaluation (32 learned units, 9 rule units)": 4, "total": 42}},
    }


def cmd_plan(_args) -> None:
    payload = plan_payload()
    if PLAN.exists():
        if read_json(PLAN)["content"] != payload:
            raise SystemExit(f"{PLAN} exists with other content; write plan_v2.json with the reason instead")
        print(f"{PLAN} unchanged")
        return
    if RAW.exists() and any(RAW.rglob("*.json*")):
        raise SystemExit(f"{RAW} already holds results; the plan must precede them")
    utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_json_atomic(PLAN, {"written_utc": utc, "content": payload})
    digest = sha256_file(PLAN)
    PLAN_SHA.write_text(f"{digest}  plan.json\nwritten_utc {utc}\n")
    print(digest, utc, f"{payload['rule_pool']['configurations']} configurations")


def plan_sha256() -> str:
    digest = PLAN_SHA.read_text().split()[0]
    if sha256_file(PLAN) != digest:
        raise RuntimeError(f"{PLAN} does not match {PLAN_SHA}")
    if read_json(PLAN)["content"]["rule_pool"]["config_ids_sha256"] != pool_sha256():
        raise RuntimeError("the rule pool differs from the plan")
    return digest


# ---------------------------------------------------------------------------
# Tuning and selection
# ---------------------------------------------------------------------------


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def tune_units() -> list[tuple[str, int]]:
    """``(environment, chunk)``; chunk ``TUNE_CHUNKS`` scores the references."""
    return [(e, c) for e in ENVS for c in range(TUNE_CHUNKS + 1)]


def validation_row(model, col, *, env_name: str, method_id: str, cid: str, eids: list[str], reference: bool, **extra) -> dict:
    t0 = time.perf_counter()
    res = evaluate_validation(model, col, window=final_quarter_window(HORIZON), per_episode=True)
    return {"environment": env_name, "split": VAL_SPLIT, "method_id": method_id, "config_id": cid, "reference": reference,
            "episode_ids": eids, "stable_accuracy_macro": res["stable_accuracy_macro"], "stable_nll_macro": res["stable_nll_macro"],
            "stable_accuracy_episodes": res["stable_accuracy_episodes"], "stable_nll_episodes": res["stable_nll_episodes"],
            "seconds": time.perf_counter() - t0, **extra}


def cmd_tune(index: int) -> None:
    plan_sha256()
    env_name, chunk = tune_units()[index]
    path = RAW / "tune" / env_name / f"chunk_{chunk}.jsonl"
    if path.exists():
        return
    reference = chunk == TUNE_CHUNKS
    configs = [(m, tuple(sorted(p.items()))) for m, p in REFERENCES] if reference else list(pool_configs()[chunk::TUNE_CHUNKS])
    partial = path.with_suffix(".partial.jsonl")
    rows = read_jsonl(partial) if partial.exists() else []
    done = {r["config_id"] for r in rows}
    env = environments()[env_name]
    eps = stream_set(env_name, VAL_SPLIT)
    col = collate_episodes(eps)
    eids = [ep.episode_id for ep in eps]
    for m, p in configs:
        cid = config_id(m, dict(p))
        if cid in done:
            continue
        model = build_model_for_env(m, env, params=dict(p) or None)
        rows.append(validation_row(model, col, env_name=env_name, method_id=m, cid=cid, eids=eids, reference=reference,
                                   params=dict(p), **({"state": state_bytes(model)} if reference else {})))
        write_jsonl(partial, rows)
    write_jsonl(path, rows)
    partial.unlink()
    log(f"tune {env_name} chunk {chunk}: {len(rows)} configurations")


def tune_rows() -> list[dict]:
    rows = []
    for env_name, chunk in tune_units():
        path = RAW / "tune" / env_name / f"chunk_{chunk}.jsonl"
        if not path.exists():
            raise RuntimeError(f"{path} is missing")
        rows += read_jsonl(path)
    return rows


def cmd_select(_args) -> None:
    """``R*(L)`` per environment and the load-blind configuration (``SELECTION_RULE``)."""
    digest = plan_sha256()
    rows = [r for r in tune_rows() if not r["reference"]]
    expected = {config_id(m, dict(p)) for m, p in pool_configs()}
    per_env: dict[str, Any] = {}
    for env_name in ENVS:
        cand = [r for r in rows if r["environment"] == env_name]
        if {r["config_id"] for r in cand} != expected or len(cand) != len(expected):
            raise RuntimeError(f"{env_name}: the scored pool differs from the planned pool")
        if any(not MODEL_ROSTER[r["method_id"]].in_memory_rule for r in cand):
            raise RuntimeError("a non in-memory rule entered the pool")
        ranked = rank_candidates(cand, probabilistic=True)
        keep = ("method_id", "config_id", "params", "stable_accuracy_macro", "stable_nll_macro")
        family_best = {}
        for r in ranked:
            family_best.setdefault(r["method_id"], {k: r[k] for k in keep})
        per_env[env_name] = {"selected": {k: ranked[0][k] for k in keep}, "top": [{k: r[k] for k in keep} for r in ranked[:10]],
                             "family_best": family_best}
    pooled = pooled_envs()
    scores: dict[str, dict] = {}
    for r in rows:
        if r["environment"] in pooled:
            s = scores.setdefault(r["config_id"], {"method_id": r["method_id"], "config_id": r["config_id"], "params": r["params"],
                                                   "acc": [], "nll": []})
            s["acc"].append(r["stable_accuracy_macro"])
            s["nll"].append(r["stable_nll_macro"])
    blind = [{"method_id": s["method_id"], "config_id": s["config_id"], "params": s["params"],
              "stable_accuracy_macro": sum(s["acc"]) / len(s["acc"]), "stable_nll_macro": sum(s["nll"]) / len(s["nll"])}
             for s in scores.values() if len(s["acc"]) == len(pooled)]
    ranked_blind = rank_candidates(blind, probabilistic=True)
    out = {"plan_sha256": digest, "rule": SELECTION_RULE, "configurations": len(expected), "environments": per_env,
           "load_blind": {"environments": list(pooled), "selected": ranked_blind[0], "top": ranked_blind[:10]}}
    write_json_atomic(RULE_SELECTION, out)
    for env_name in ENVS:
        sel = per_env[env_name]["selected"]
        log(f"{env_name}: {sel['config_id']} {100 * sel['stable_accuracy_macro']:.2f}")
    log(f"load-blind: {ranked_blind[0]['config_id']} {100 * ranked_blind[0]['stable_accuracy_macro']:.2f}")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    method_id: str
    params: tuple[tuple[str, Any], ...] = ()

    @property
    def config_id(self) -> str:
        return config_id(self.method_id, dict(self.params) or None)

    label = config_id

    def build(self, env):
        return build_model_for_env(self.method_id, env, params=dict(self.params) or None)


def rule_units(env_name: str) -> list[Rule]:
    """Rules evaluated on ``env_name``: every per-load choice and the load-blind choice
    (all environments), the family bests of this environment, and the references."""
    sel = read_json(RULE_SELECTION)
    entries = [sel["environments"][e]["selected"] for e in ENVS] + [sel["load_blind"]["selected"]]
    entries += list(sel["environments"][env_name]["family_best"].values())
    out: dict[str, Rule] = {}
    for e in entries:
        r = Rule(e["method_id"], tuple(sorted(e["params"].items())))
        out.setdefault(r.config_id, r)
    for m, p in REFERENCES:
        r = Rule(m, tuple(sorted(p.items())))
        out.setdefault(r.config_id, r)
    return list(out.values())


def unit_fields(u: Arm3 | Rule) -> dict[str, Any]:
    if isinstance(u, Arm3):
        return {"arm": u.name, "recipe": u.recipe, "controller": u.label, "checkpoint_stage": u.stage}
    return {"arm": u.config_id, "recipe": None, "controller": u.config_id}


def build_unit(u: Arm3 | Rule, env):
    return load_arm(u, env)[0] if isinstance(u, Arm3) else u.build(env)


def natural(u: Arm3 | Rule, model, episodes, *, env, keys: str, path: Path, extra: dict) -> None:
    t0 = time.perf_counter()
    seed = u.seed if isinstance(u, Arm3) else None
    result = evaluate_natural_episodes(
        model, episodes, ctx=EvalContext(RUN_ID, D3, EVAL_SPLIT, env.name), method_id=u.method_id, config_id=u.config_id,
        seed=seed, horizons=(HORIZON,), gate_diagnostics=False, detail_horizons=(), window_metrics=CORE_QUERY_METRICS,
        strata_metrics=CORE_QUERY_METRICS,
    )
    rows = [{**r, "keys": keys, "environment": env.name, **unit_fields(u), **extra} for r in result.episode_records
            if r["horizon"] == HORIZON and r["metric_name"] in ("accuracy", "nll")]
    write_jsonl(path, rows)
    log(f"{path.relative_to(RAW)} {time.perf_counter() - t0:.0f}s")


def frontier(u: Arm3 | Rule) -> None:
    path = RAW / "frontier" / f"{u.label}.json"
    if path.exists():
        return
    t0 = time.perf_counter()
    env = environments()[NATURAL]
    cases = generate_targeted_suite(env, master_seed=dev_config().master_seed, split=EVAL_SPLIT, num_cases=TARGETED_CASES)
    seed = u.seed if isinstance(u, Arm3) else None
    result = evaluate_targeted_suite(build_unit(u, env), cases, ctx=EvalContext(RUN_ID, D3, EVAL_SPLIT, env.name),
                                     method_id=u.method_id, config_id=u.config_id, seed=seed, batch_size=128, per_case=False)
    write_json_atomic(path, {**unit_fields(u), "method_id": u.method_id, "config_id": u.config_id, "seed": seed,
                             "targeted": result.summary["targeted"], "cases_per_cell": TARGETED_CASES})
    log(f"{path.relative_to(RAW)} {time.perf_counter() - t0:.0f}s")


def evaluate_on(u: Arm3 | Rule, env_name: str, streams: dict | None = None) -> None:
    env = environments()[env_name]
    conditions = ("random", "orthogonal") if env_name in ORTHOGONAL_ENVS else ("random",)
    eps = model = None
    for keys in conditions:
        path = RAW / "eval" / env_name / keys / f"{u.label}.jsonl"
        if path.exists():
            continue
        if eps is None:
            eps = streams[env_name] if streams is not None else stream_set(env_name, EVAL_SPLIT)
            model = build_unit(u, env)
        use = eps if keys == "random" else [with_orthogonal_keys(ep) for ep in eps]
        natural(u, model, use, env=env, keys=keys, path=path, extra={"K": env.K, "d_k": env.d_k, **state_bytes(model)})


def validate_arm(arm: Arm3, env_name: str) -> None:
    path = RAW / "val" / env_name / f"{arm.label}.json"
    if path.exists():
        return
    env = environments()[env_name]
    eps = stream_set(env_name, VAL_SPLIT)
    model, ckpt = load_arm(arm, env)
    row = validation_row(model, collate_episodes(eps), env_name=env_name, method_id=arm.method_id, cid=arm.config_id,
                         eids=[ep.episode_id for ep in eps], reference=False, arm=arm.name, seed=arm.seed, checkpoint=ckpt)
    write_json_atomic(path, row)


def learned_set(name: str) -> list[Arm3]:
    return {"new": new_arms(), "reuse": reused_arms()}[name]


def cmd_eval_learned(arm: Arm3) -> None:
    plan_sha256()
    for env_name in (NATURAL, *pooled_envs()):
        validate_arm(arm, env_name)
    for env_name in ENVS:
        evaluate_on(arm, env_name)
    frontier(arm)


def cmd_eval_rules(index: int) -> None:
    plan_sha256()
    env_name = ENVS[index]
    units = rule_units(env_name)
    streams = {env_name: stream_set(env_name, EVAL_SPLIT)}
    for u in units:
        evaluate_on(u, env_name, streams)
    if env_name == NATURAL:
        for u in units:
            frontier(u)


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------


def cmd_cost(args) -> None:
    """Measured core-hours of the given Slurm jobs (``ElapsedRaw x AllocCPUS`` of every
    array task's allocation), written to ``d3/cost.json``."""
    jobs = [j for j in args.jobs.split(",") if j]
    out = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(jobs), "--format=JobID,JobName,State,ElapsedRaw,AllocCPUS,NodeList"],
                         capture_output=True, text=True, check=True).stdout
    tasks = []
    for line in out.splitlines():
        job, name, state, elapsed, cpus, node = line.split("|")
        tasks.append({"job": job, "name": name, "state": state, "elapsed_s": int(elapsed), "cpus": int(cpus), "node": node})
    by_job: dict[str, float] = {}
    for t in tasks:
        base = t["job"].split("_")[0]
        by_job[base] = by_job.get(base, 0.0) + t["elapsed_s"] * t["cpus"] / 3600
    labels = dict(kv.split("=", 1) for kv in args.labels.split(",") if kv) if args.labels else {}
    write_json_atomic(D3 / "cost.json", {"host": socket.gethostname(), "jobs": {j: {"label": labels.get(j), "core_hours": h}
                                                                               for j, h in by_job.items()},
                                         "core_hours": sum(by_job.values()), "tasks": tasks})
    print(json.dumps({j: round(h, 3) for j, h in by_job.items()}), round(sum(by_job.values()), 2))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    set_threads()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=("plan", "list", "tune", "select", "train", "eval-learned", "eval-rules", "cost"))
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument("--set", default="new", choices=("new", "reuse"))
    parser.add_argument("--list-task", default="tune", choices=("tune", "train", "eval-new", "eval-reuse", "eval-rules"))
    parser.add_argument("--jobs", default="")
    parser.add_argument("--labels", default="")
    args = parser.parse_args()
    if args.task == "plan":
        return cmd_plan(args)
    if args.task == "list":
        items = {"tune": lambda: [f"{e} chunk {c}" for e, c in tune_units()], "train": lambda: [a.label for a in new_arms()],
                 "eval-new": lambda: [a.label for a in new_arms()], "eval-reuse": lambda: [a.label for a in reused_arms()],
                 "eval-rules": lambda: list(ENVS)}[args.list_task]()
        for i, item in enumerate(items):
            print(i, item)
        return
    if args.task == "select":
        return cmd_select(args)
    if args.task == "cost":
        return cmd_cost(args)
    if args.index is None:
        raise SystemExit(f"{args.task} needs --index")
    if args.task == "tune":
        return cmd_tune(args.index)
    if args.task == "train":
        plan_sha256()
        arm = new_arms()[args.index]
        log(f"train {arm.label}")
        print(json.dumps(train_unit(arm), default=str))
        return
    if args.task == "eval-learned":
        arm = learned_set(args.set)[args.index]
        log(f"eval {arm.label}")
        return cmd_eval_learned(arm)
    return cmd_eval_rules(args.index)


if __name__ == "__main__":
    main()
