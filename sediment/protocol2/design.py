"""Registered design of protocol 2.0.0: split namespaces, the in-memory rule pool, the
learned arms, the references, the decision constants, and the cost projection.

Every value here is part of the frozen protocol (``design_record`` is sealed in
``protocol.json``); a change after the freeze makes ``protocol_problems`` report
``design``.

Rule pool (amendment 2.0.0, section 5): the D3 pool plus the grid-edge values.
Every family is an in-memory rule (``ModelSpec.in_memory_rule``): it reads only the
public neural view and the shared ``F``/``S``/``E`` state. Privileged oracles, exact-key
tables and the Bayesian filter are references and never enter the pool.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sediment.config import canonical_json, sha256_hex
from sediment.models import GRIDS, MODEL_ROSTER, config_id
from sediment.protocol2.config import Protocol2Config
from sediment.rng import PROTOCOL2_PREFIX, STATISTICS_SEED, protocol2_split_name
from sediment.statistics import CONFIDENCE, N_BOOT
from sediment.train import learned_config_id

# ---------------------------------------------------------------------------
# Split namespaces (all derived from the 2.0.0 master seed)
# ---------------------------------------------------------------------------

CHECKPOINT_VALIDATION_SPLIT = protocol2_split_name("validation_long")
RULE_VALIDATION_SPLIT = protocol2_split_name("rule_validation")
TEST_SPLIT = protocol2_split_name("confirm_test")
TARGETED_SPLIT = protocol2_split_name("confirm_targeted")
KEY_CONDITIONS = ("random", "orthogonal")


def split_namespaces(config: Protocol2Config) -> dict[str, Any]:
    return {
        "prefix": PROTOCOL2_PREFIX,
        "train": [config.train_split(s) for s in config.training.seeds],
        "checkpoint_validation": CHECKPOINT_VALIDATION_SPLIT,
        "rule_validation": RULE_VALIDATION_SPLIT,
        "test": TEST_SPLIT,
        "targeted": TARGETED_SPLIT,
        "protected": [TEST_SPLIT, TARGETED_SPLIT],
        "orthogonal_codebook": "orthogonal QR codebook drawn from (master seed, split, '<environment>_orthogonal', "
                               "episode index, 'codebook') for the same events",
    }


# ---------------------------------------------------------------------------
# Rule pool
# ---------------------------------------------------------------------------

H_GRID: tuple[float, ...] = (2, 4, *(5 + 0.5 * i for i in range(15)), 14, 16)
CHALLENGER_COLD: tuple[float, ...] = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75)
SOFT_C: tuple[float, ...] = (0.25, 0.5, 0.75, 1)
SOFT_B: tuple[float, ...] = (0, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 1)
NOVELTY_HI: tuple[float, ...] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.75, 1)
NOVELTY_LO: tuple[float, ...] = (0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.25)
# Families kept at their 1.1.0 grids.
FIXED_GRID_FAMILIES: tuple[str, ...] = ("dual_fixed", "dual_surprise", "dual_evidence", "dual_threshold")
# Grid-edge values added after D3 (amendment 2.0.0, section 9.4).
GRID_EDGE_VALUES = {"dual_soft_challenger.b": (0.2, 0.3, 0.5, 1), "dual_challenger_rule.cold": (0.55, 0.65, 0.75),
                    "dual_challenger_nocount.cold": (0.55, 0.65, 0.75)}


def _grid(**axes: tuple[Any, ...]) -> list[dict[str, Any]]:
    names = sorted(axes)
    return [dict(zip(names, combo)) for combo in itertools.product(*(axes[n] for n in names))]


def pool_grids() -> dict[str, list[dict[str, Any]]]:
    """Every in-memory rule family and its grid. Refuses any family that is not an
    in-memory rule (privileged oracles, tables, learned or eval-only methods)."""
    grids = {
        "dual_challenger_rule": _grid(h=H_GRID, cold=CHALLENGER_COLD),
        "dual_challenger_nocount": _grid(cold=CHALLENGER_COLD),
        "dual_soft_challenger": _grid(h=H_GRID, c=SOFT_C, b=SOFT_B),
        "dual_twopath_rule": _grid(h=H_GRID),
        "dual_novelty": [g for g in _grid(g_hi=NOVELTY_HI, g_lo=NOVELTY_LO) if g["g_lo"] <= g["g_hi"]],
        **{f: [dict(p) for p in GRIDS[f]] for f in FIXED_GRID_FAMILIES},
    }
    check_pool_families(grids)
    for family in (*FIXED_GRID_FAMILIES, "dual_novelty", "dual_twopath_rule"):
        ids = {config_id(family, p) for p in grids[family]}
        if not {config_id(family, p) for p in GRIDS[family]} <= ids:
            raise AssertionError(f"the 2.0.0 grid of {family} does not contain its 1.1.0 grid")
    return grids


def check_pool_families(families: Mapping[str, Any] | tuple[str, ...]) -> None:
    refused = sorted(f for f in families if not MODEL_ROSTER[f].in_memory_rule)
    if refused:
        raise ValueError(f"only in-memory rules may enter the rule pool; refused: {refused}")


@dataclass(frozen=True)
class RuleConfig:
    method_id: str
    params: tuple[tuple[str, Any], ...] = ()

    @property
    def config_id(self) -> str:
        return config_id(self.method_id, dict(self.params) or None)

    @property
    def params_dict(self) -> dict[str, Any]:
        return dict(self.params)

    @classmethod
    def of(cls, method_id: str, params: Mapping[str, Any] | None = None) -> RuleConfig:
        return cls(method_id, tuple(sorted((params or {}).items())))


@functools.cache
def pool_configs() -> tuple[RuleConfig, ...]:
    """The whole pool, one entry per distinct ``config_id``, in registered order."""
    out, seen = [], set()
    for family, grid in pool_grids().items():
        for p in grid:
            rc = RuleConfig.of(family, p)
            if rc.config_id not in seen:
                seen.add(rc.config_id)
                out.append(rc)
    return tuple(out)


def pool_sha256() -> str:
    return sha256_hex(canonical_json([rc.config_id for rc in pool_configs()]))


def pool_record() -> dict[str, Any]:
    configs = pool_configs()
    counts = {f: sum(1 for rc in configs if rc.method_id == f) for f in pool_grids()}
    return {
        "families": list(counts),
        "configurations_per_family": counts,
        "configurations": len(configs),
        "config_ids_sha256": pool_sha256(),
        "grids": {"h": list(H_GRID), "challenger_cold": list(CHALLENGER_COLD), "soft_c": list(SOFT_C), "soft_b": list(SOFT_B),
                  "soft_cold": "default (0.35)", "novelty_g_hi": list(NOVELTY_HI), "novelty_g_lo": list(NOVELTY_LO),
                  "novelty_constraint": "g_lo <= g_hi",
                  "fixed_grid_families": {f: [config_id(f, p) for p in GRIDS[f]] for f in FIXED_GRID_FAMILIES}},
        "grid_edge_values": {k: list(v) for k, v in GRID_EDGE_VALUES.items()},
        "in_memory_rule": "every family reads only the public neural view and the shared F/S/E state",
    }


# References: evaluated and reported, never comparators, never ranked.
REFERENCES: tuple[RuleConfig, ...] = (
    RuleConfig.of("table_refute", {"h": 9}),
    RuleConfig.of("bayes_known_smoothed"),
    RuleConfig.of("oracle_prev_or_current"),
    RuleConfig.of("oracle_persistence"),
)
HEADROOM_REFERENCE = "oracle_prev_or_current"
TUNE_CHUNKS = 8  # parallel units per environment; the scores do not depend on it

SELECTION_RULE = ("maximum validation final-quarter stable-query episode-macro accuracy; tie-break minimum validation "
                  "stable-query episode-macro NLL; then lexicographic config_id")

# ---------------------------------------------------------------------------
# Learned arms
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Arm:
    """One trained learned configuration: recipe, method, architecture parameters and an
    optional learning-rate override (``None``: the configured rate)."""

    recipe: str
    method_id: str
    params: tuple[tuple[str, Any], ...] = ()
    lr: float | None = None

    def config_id(self, config: Protocol2Config) -> str:
        return learned_config_id(self.method_id, config.training_config(config.recipes[self.recipe]), lr=self.lr,
                                 params=dict(self.params) or None)

    def name(self, config: Protocol2Config) -> str:
        return f"{self.recipe}/{self.config_id(config)}"


def _arm(recipe: str, method_id: str, lr: float | None = None, **params: Any) -> Arm:
    return Arm(recipe, method_id, tuple(sorted(params.items())), lr)


M_ARM = _arm("burnin_steps", "sediment_denoised_notrace")
# Roles evaluated on test streams. A role with more than one arm is a choice group: one
# arm is chosen on validation before any test access.
ROLES: dict[str, tuple[Arm, ...]] = {
    "M": (M_ARM,),
    "sediment_twopath": (_arm("burnin_steps", "sediment_twopath"),),
    "sediment_denoised": (_arm("burnin_steps", "sediment_denoised"),),
    "sediment_denoised_nofeat": (_arm("burnin_steps", "sediment_denoised_nofeat"),),
    "sediment_denoised_nocleanup": (_arm("burnin_steps", "sediment_denoised_nocleanup"),),
    "sediment_twopath_nomix": (_arm("burnin_steps", "sediment_twopath_nomix"),),
    "sediment_twopath_fixmix": (_arm("burnin_steps", "sediment_twopath_fixmix", mix=0.75),
                                _arm("burnin_steps", "sediment_twopath_fixmix", mix=1.0)),
    "generic_twobank": tuple(_arm("burnin_steps", "generic_twobank", lr=lr) for lr in (1e-3, 3e-3, 1e-2)),
    "dual_trainable_constant": (_arm("burnin_steps", "dual_trainable_constant"),),
    "loadmix": (_arm("loadmix_steps", "sediment_denoised_notrace"),),
    "tbptt": (_arm("tbptt", "sediment_twopath"),),
}
CONTROL_ROLES: tuple[str, ...] = tuple(r for r in ROLES if r != "M")
CHOICE_ROLES: tuple[str, ...] = tuple(r for r, arms in ROLES.items() if len(arms) > 1)
# Mechanism pairs (a, b), reported as a minus b at the natural environment (random and
# orthogonal keys) and at the H1 primary cell.
MECHANISM_PAIRS: tuple[tuple[str, str], ...] = (
    ("sediment_twopath", "sediment_twopath_nomix"),
    ("sediment_twopath", "sediment_twopath_fixmix"),
    ("sediment_denoised", "sediment_denoised_nofeat"),
    ("sediment_denoised", "sediment_denoised_nocleanup"),
    ("sediment_denoised", "M"),
    ("loadmix", "M"),
    ("sediment_twopath", "tbptt"),
    ("M", "sediment_twopath"),
)


def trained_arms() -> tuple[Arm, ...]:
    return tuple(a for arms in ROLES.values() for a in arms)


def train_units(config: Protocol2Config) -> list[tuple[Arm, int]]:
    """``(arm, seed)`` of every training unit, in array-index order."""
    return [(a, s) for a in trained_arms() for s in config.training.seeds]


def eval_learned_units(config: Protocol2Config) -> list[tuple[str, int]]:
    """``(role, seed)`` of every learned evaluation unit, in array-index order."""
    return [(r, s) for r in ROLES for s in config.training.seeds]


def tune_units(config: Protocol2Config) -> list[tuple[str, int]]:
    """``(environment, chunk)``; chunk ``TUNE_CHUNKS`` scores the references."""
    return [(e, c) for e in config.evaluation_environments for c in range(TUNE_CHUNKS + 1)]


def choice_rule() -> str:
    return ("seed-mean of the mean over the pooled load environments (K/d_k <= 1, equal weight) of best.pt final-quarter "
            "stable accuracy on the rule-validation streams; ties: lower mean NLL, then arm name")


# ---------------------------------------------------------------------------
# Decision constants (amendment 2.0.0, section 6)
# ---------------------------------------------------------------------------

H1_MIN_DIFFERENCE_PP = 2.0
H1_NATURAL_FLOOR_PP = -1.0
EQUIVALENCE_MARGIN_PP = 2.0
ENDPOINT = {"stratum": "final_quarter_stable", "metric_name": "accuracy"}
ENDPOINT_TEXT = "final-quarter episode-macro stable-query accuracy at the protocol horizon, random keys"


def decision_rules() -> dict[str, Any]:
    from sediment.protocol2.decision import CONTRAST_LABELS, H1_LABELS

    return {
        "endpoint": ENDPOINT_TEXT,
        "bootstrap": {"kind": "two-way paired over (training seed x episode)", "n_boot": N_BOOT, "confidence": CONFIDENCE,
                      "statistics_seed": STATISTICS_SEED},
        "H1": {
            "delta": "M minus R*(L) on the test streams of L, random keys",
            "a": {"cell": "h1_primary", "rule": f"estimate >= {H1_MIN_DIFFERENCE_PP} pp and 95% CI lower bound > 0"},
            "b": {"cell": "natural_environment", "rule": f"95% CI lower bound > {H1_NATURAL_FLOOR_PP} pp"},
            "combination": "intersection-union: supported iff (a) and (b); no multiplicity correction",
            "labels": list(H1_LABELS),
        },
        "contrast_labels": {"order": list(CONTRAST_LABELS), "equivalence_margin_pp": EQUIVALENCE_MARGIN_PP,
                            "threshold_pp": H1_MIN_DIFFERENCE_PP},
        "replication": {"cell": "h1_replication", "rule": "the two criteria of (a)"},
        "scope_limit": {"cells": "load environments with K/d_k = 2", "prediction": "M minus R*(L) < 0 (95% CI upper bound < 0)"},
        "validation_headroom": f"{HEADROOM_REFERENCE} minus R*(L) on the rule-validation streams of every L: a descriptive "
                               "column only; it changes no decision and no label",
        "headline": "any headline statement of the result also reports M minus R*(L) at the K/d_k = 2 cells",
        "natural_superiority": "M minus R*(natural) with 95% CI lower bound > 0 (descriptive)",
        "orthogonal_interaction": {"prediction": "(M minus R*(L)) on orthogonal keys minus on random keys > 0 at the K/d_k = 1 "
                                                 "cells (D3: +6.74 and +9.23 pp)", "rule": "95% CI lower bound > 0 (descriptive)"},
        "secondary": "every other contrast is descriptive: estimate and 95% CI, no decision threshold",
        "completeness": "a decision is incomplete if any expected (method, seed, episode) record of its endpoint is absent",
        "numerical_failure": ("a training unit that raises a non-finite loss, gradient or validation score fails; no retry "
                              "(training is deterministic). A failed candidate (any seed) leaves its choice group; a role is "
                              "incomplete when its only arm fails on any seed or every candidate of its group fails; an "
                              "incomplete role is not evaluated on test streams; H1 is incomplete when M fails on any seed"),
        "post_hoc": "M minus the best family best on test (the family best of L with the highest test mean) is post hoc and "
                    "descriptive",
    }


# ---------------------------------------------------------------------------
# Cost projection (rates measured in D3 on Della genoa, one CPU per unit)
# ---------------------------------------------------------------------------

D3_HORIZON = 16_384
# Core-seconds per 16,384-event stream: rule validation (D3 tune: 11.91 core-hours over
# 496 x 9 x 16 + 4 x 9 x 16 streams) and learned evaluation (D3 eval_new: 1.93 core-hours
# over 24 x 496 streams).
D3_TUNE_S_PER_STREAM = 11.913 * 3600 / (500 * 9 * 16)
D3_EVAL_S_PER_STREAM = 1.932 * 3600 / (24 * 496)
D3_GENERATE_S_PER_STREAM = 0.05
# D3 training core-hours per unit (sacct; D2 wall time for reused units) and the events
# per batch row of the D3 recipe of the same name.
D3_TRAIN_CORE_HOURS: dict[tuple[str, str], float] = {
    ("burnin_steps", "sediment_denoised_notrace"): 1.155, ("burnin_steps", "sediment_twopath"): 1.02,
    ("burnin_steps", "sediment_denoised"): 1.315, ("burnin_steps", "sediment_denoised_nofeat"): 1.225,
    ("burnin_steps", "sediment_denoised_nocleanup"): 1.35, ("burnin_steps", "sediment_twopath_nomix"): 1.035,
    ("burnin_steps", "sediment_twopath_fixmix"): 1.075, ("burnin_steps", "generic_twobank"): 0.90,
    ("burnin_steps", "dual_trainable_constant"): 0.84, ("loadmix_steps", "sediment_denoised_notrace"): 1.16,
    ("tbptt", "sediment_twopath"): 0.185,
}
D3_EVENTS_PER_ROW = {"burnin_steps": 2048 * 512 * 5.0, "loadmix_steps": 2048 * 512 * 5.0, "tbptt": 4096 * 128.0}
D3_BATCH = 16


def projected_core_hours(config: Protocol2Config) -> dict[str, float]:
    """CPU core-hours of the whole run, scaled from the D3 rates by stream length,
    stream counts and training events (one thread per unit)."""
    scale = config.horizon / D3_HORIZON
    envs = config.evaluation_environments
    val_streams = sum(config.rule_validation_episodes(e) for e in envs)
    tune = (len(pool_configs()) + len(REFERENCES)) * val_streams * D3_TUNE_S_PER_STREAM * scale / 3600
    seeds = len(config.training.seeds)
    pooled_val = sum(config.rule_validation_episodes(e) for e in config.pooled_environments)
    train = 0.0
    for arm in trained_arms():
        recipe = config.recipes[arm.recipe]
        rate = D3_TRAIN_CORE_HOURS[(arm.recipe, arm.method_id)] / (D3_EVENTS_PER_ROW[arm.recipe] * D3_BATCH)
        events = recipe.events_per_row() * config.training.batch_size
        checks = len(recipe.val_steps(config.training.checkpoint_checks))
        validation = (checks * config.streams.checkpoint_validation + pooled_val) * D3_EVAL_S_PER_STREAM * scale / 3600
        train += seeds * (rate * events + validation)
    test_streams = sum(config.test_episodes(e) * len(config.key_conditions(e)) for e in envs)
    eval_learned = len(ROLES) * seeds * test_streams * D3_EVAL_S_PER_STREAM * scale / 3600
    rules_per_env = 2 + len(pool_grids()) + len(REFERENCES)  # R*(L), load-blind, family bests, references
    eval_rules = rules_per_env * test_streams * D3_EVAL_S_PER_STREAM * scale / 3600
    generated = config.streams.checkpoint_validation + val_streams + test_streams
    streams = 2 * generated * D3_GENERATE_S_PER_STREAM * scale / 3600
    parts = {"tune": tune, "train": train, "eval_learned": eval_learned, "eval_rules": eval_rules, "manifests": streams}
    return {**parts, "total": sum(parts.values())}


def design_record(config: Protocol2Config) -> dict[str, Any]:
    """The registered design, sealed in ``protocol.json``."""
    return {
        "method": {"role": "M", "arm": M_ARM.name(config), "checkpoint": "best.pt: maximum final-quarter stable accuracy on the "
                   f"{config.streams.checkpoint_validation} checkpoint-validation streams of the natural environment, checked "
                   f"{config.training.checkpoint_checks} times; ties: earliest step; one checkpoint per seed, used at every load"},
        "roles": {r: [a.name(config) for a in arms] for r, arms in ROLES.items()},
        "choice_roles": {r: choice_rule() for r in CHOICE_ROLES},
        "mechanism_pairs": [list(p) for p in MECHANISM_PAIRS],
        "recipes": {k: r.to_dict() for k, r in sorted(config.recipes.items())},
        "seeds": list(config.training.seeds),
        "master_seed": config.master_seed,
        "environments": {e: {"K": config.env(e).K, "d_k": config.env(e).d_k, "keys_per_dim": config.keys_per_dim(e),
                             "rule_validation_episodes": config.rule_validation_episodes(e),
                             "test_episodes": config.test_episodes(e), "keys": list(config.key_conditions(e))}
                         for e in config.evaluation_environments},
        "roles_of_environments": {"natural": config.natural_environment, "h1_primary": config.h1_primary,
                                  "h1_replication": config.h1_replication,
                                  "scope_limit": list(config.scope_limit_environments),
                                  "load_blind_pool": list(config.pooled_environments)},
        "rule_pool": pool_record(),
        "rule_selection": {"per_load": "R*(L): best configuration of the whole pool on the rule-validation streams of L",
                           "load_blind": "one configuration: best mean (equal weight) over the load-blind pool environments",
                           "rule": SELECTION_RULE, "privileged": "refused (references only)",
                           "sealed": "selection.json is sealed before any test stream is generated"},
        "references": [rc.config_id for rc in REFERENCES],
        "streams": {"horizon": config.horizon, **config.streams.to_dict()},
        "split_namespaces": split_namespaces(config),
    }


__all__ = [
    "CHECKPOINT_VALIDATION_SPLIT",
    "CHOICE_ROLES",
    "CONTROL_ROLES",
    "ENDPOINT",
    "HEADROOM_REFERENCE",
    "MECHANISM_PAIRS",
    "M_ARM",
    "REFERENCES",
    "ROLES",
    "RULE_VALIDATION_SPLIT",
    "TARGETED_SPLIT",
    "TEST_SPLIT",
    "TUNE_CHUNKS",
    "Arm",
    "RuleConfig",
    "decision_rules",
    "design_record",
    "eval_learned_units",
    "pool_configs",
    "pool_grids",
    "pool_record",
    "pool_sha256",
    "projected_core_hours",
    "split_namespaces",
    "train_units",
    "trained_arms",
    "tune_units",
]
