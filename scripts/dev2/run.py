"""Evaluation units of development stage D1 (protocol 2.0.0, development splits only).

    python scripts/dev2/run.py variants
    python scripts/dev2/run.py bottleneck --shard 0 --of 4
    python scripts/dev2/run.py frontier --shard 0 --of 4
    python scripts/dev2/run.py load --shard 0 --of 4

Each unit writes one file under ``artifacts/dev-2.0.0/raw/`` and is skipped when that
file exists, so a stopped command resumes. ``bottleneck`` and ``load`` need the
``validation_long`` choice of ``dual_challenger_rule`` from ``sediment tune``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    DEV_LOAD_INDEX,
    DEV_NATURAL_INDEX,
    HORIZON,
    KEY_CONDITIONS,
    LEARNED_DUAL_METHODS,
    LEARNED_SEEDS,
    LOAD_ENVIRONMENTS,
    LOAD_EPISODES,
    NATURAL_EPISODES,
    NATURAL_SPLITS,
    OUT,
    RAW,
    TARGETED_CASES,
    Controller,
    best_challenger_h,
    build_controller,
    controller,
    dev_config,
    environments,
    guard_split,
    natural_episodes,
    pilot_config,
    set_threads,
    state_bytes,
    with_orthogonal_keys,
    write_jsonl,
)

from sediment.data.events import collate_episodes
from sediment.data.schedules import generate_targeted_suite
from sediment.evaluate import (
    EvalContext,
    evaluate_natural_episodes,
    evaluate_targeted_suite,
)
from sediment.metrics import CORE_QUERY_METRICS
from sediment.models import DEVELOPMENT_GRIDS
from sediment.models.rules import ChallengerRuleMemory, PosteriorOracleMemory
from sediment.train import evaluate_validation, final_quarter_window

RUN_ID = "dev-2.0.0-d1"
DIAGNOSTIC_SPLIT = "diagnostic_dev"


def learned(methods=("sediment_twopath", "sediment")) -> list[Controller]:
    return [controller(m, seed) for m in methods for seed in LEARNED_SEEDS]


def headline_controllers(*, oracles: bool = True) -> list[Controller]:
    out = [
        *learned(),
        controller("dual_twopath_rule", h=9),
        controller("dual_challenger_rule", h=best_challenger_h()),
        controller("dual_challenger_nocount"),
        controller("dual_novelty", g_hi=0.2, g_lo=0.03),
        controller("table_refute", h=9),
        controller("bayes_known_smoothed"),
    ]
    if oracles:
        out += [controller("oracle_prev_or_current"), controller("oracle_persistence")]
    return out


def frontier_controllers() -> list[Controller]:
    grids = [Controller(f, tuple(sorted(p.items()))) for f in ("dual_twopath_rule", "dual_challenger_rule", "dual_challenger_nocount",
                                                            "table_refute", "dual_novelty", "dual_fixed")
             for p in DEVELOPMENT_GRIDS[f]]
    refs = [controller("oracle_prev_or_current"), controller("oracle_persistence"), controller("bayes_known_smoothed")]
    return grids + learned(LEARNED_DUAL_METHODS) + refs


def shard(units: list, index: int, count: int) -> list:
    return [u for i, u in enumerate(units) if i % count == index]


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


def run_natural(c: Controller, episodes, *, split: str, env_name: str, keys: str, path: Path, env, pilot, extra=None) -> None:
    ctx = EvalContext(RUN_ID, OUT, guard_split(split), env_name)
    model = build_controller(c, env, pilot)
    t0 = time.perf_counter()
    result = evaluate_natural_episodes(
        model, episodes, ctx=ctx, method_id=c.method_id, config_id=c.config_id, seed=c.seed, horizons=(HORIZON,),
        gate_diagnostics=False, detail_horizons=(), window_metrics=CORE_QUERY_METRICS, strata_metrics=CORE_QUERY_METRICS,
    )
    rows = [{**r, "keys": keys, "controller": c.label, **(extra or {})} for r in result.episode_records
            if r["horizon"] == HORIZON and r["metric_name"] == "accuracy"]
    write_jsonl(path, rows)
    log(f"{path.relative_to(RAW)} {time.perf_counter() - t0:.0f}s")


def cmd_bottleneck(args) -> None:
    cfg, pilot = dev_config(), pilot_config()
    env = cfg.main_environment
    units = [(split, keys, c) for split in NATURAL_SPLITS for keys in KEY_CONDITIONS for c in headline_controllers()]
    cache: dict[tuple[str, str], list] = {}
    for split, keys, c in shard(units, args.shard, args.of):
        path = RAW / "bottleneck" / split / keys / f"{c.label}.jsonl"
        if path.exists():
            continue
        if (split, keys) not in cache:
            index = None if split == "pilot_eval" else DEV_NATURAL_INDEX
            eps = natural_episodes(env, split, NATURAL_EPISODES, master_seed=cfg.master_seed, index=index)
            cache[(split, keys)] = eps if keys == "random" else [with_orthogonal_keys(ep) for ep in eps]
        run_natural(c, cache[(split, keys)], split=split, env_name=env.name, keys=keys, path=path, env=env, pilot=pilot)


def cmd_load(args) -> None:
    cfg, pilot = dev_config(), pilot_config()
    envs = environments()
    units = [(name, c) for name in LOAD_ENVIRONMENTS for c in headline_controllers()]
    cache: dict[str, list] = {}
    for name, c in shard(units, args.shard, args.of):
        path = RAW / "load" / name / f"{c.label}.jsonl"
        if path.exists():
            continue
        env = envs[name]
        if name not in cache:
            cache[name] = natural_episodes(env, DIAGNOSTIC_SPLIT, LOAD_EPISODES, master_seed=cfg.master_seed, index=DEV_LOAD_INDEX)
        extra = {"K": env.K, "d_k": env.d_k, **state_bytes(build_controller(c, env, pilot))}
        run_natural(c, cache[name], split=DIAGNOSTIC_SPLIT, env_name=name, keys="random", path=path, env=env, pilot=pilot, extra=extra)


def cmd_frontier(args) -> None:
    cfg, pilot = dev_config(), pilot_config()
    env = cfg.main_environment
    cases = None
    for c in shard(frontier_controllers(), args.shard, args.of):
        path = RAW / "frontier" / f"{c.label}.json"
        if path.exists():
            continue
        if cases is None:
            cases = generate_targeted_suite(env, master_seed=cfg.master_seed, split=guard_split(DIAGNOSTIC_SPLIT), num_cases=TARGETED_CASES)
        t0 = time.perf_counter()
        ctx = EvalContext(RUN_ID, OUT, DIAGNOSTIC_SPLIT, env.name)
        model = build_controller(c, env, pilot)
        result = evaluate_targeted_suite(model, cases, ctx=ctx, method_id=c.method_id, config_id=c.config_id, seed=c.seed,
                                         batch_size=128, per_case=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"controller": c.label, "method_id": c.method_id, "config_id": c.config_id, "seed": c.seed,
                                    "params": dict(c.params), "targeted": result.summary["targeted"],
                                    "cases_per_cell": TARGETED_CASES}, indent=1, sort_keys=True))
        log(f"{path.relative_to(RAW)} {time.perf_counter() - t0:.0f}s")


def cmd_variants(args) -> None:
    """Every rule and oracle variant on the 24 ``pilot_eval`` streams (the ledger
    endpoint: final-quarter episode-macro stable accuracy), random and orthogonal keys."""
    cfg = dev_config()
    env = cfg.main_environment
    eps = natural_episodes(env, "pilot_eval", NATURAL_EPISODES, master_seed=cfg.master_seed)
    sets = {"random": collate_episodes(eps), "orthogonal": collate_episodes([with_orthogonal_keys(ep) for ep in eps])}
    dual = dict(V=env.V, d_k=env.d_k)
    variants = []
    for h in DEVELOPMENT_GRIDS["dual_challenger_rule"]:
        variants.append((f"dual_challenger_rule__h={h['h']:g}", "registered", lambda h=h: ChallengerRuleMemory("dual_challenger_rule", h=h["h"], **dual)))
    for h in (7, 11, 12):
        variants.append((f"challenger h={h} (outside grid)", "probe", lambda h=h: ChallengerRuleMemory("dual_challenger_rule", h=h, **dual)))
    variants += [
        ("dual_challenger_nocount", "registered", lambda: ChallengerRuleMemory("dual_challenger_nocount", h=None, count=False, **dual)),
        ("challenger h=8.5, deferred write of raw f_old (no one-hot cleanup)", "probe",
         lambda: ChallengerRuleMemory("dual_challenger_rule", h=8.5, cleanup=False, **dual)),
        ("challenger no-count, raw f_old", "probe", lambda: ChallengerRuleMemory("dual_challenger_nocount", h=None, count=False, cleanup=False, **dual)),
        ("oracle_prev_or_current (one-hot previous)", "registered", lambda: PosteriorOracleMemory("oracle_prev_or_current", K=env.K, **dual)),
        ("oracle_prev_or_current, raw f_old", "probe", lambda: PosteriorOracleMemory("oracle_prev_or_current", K=env.K, cleanup=False, **dual)),
    ]
    from sediment.models import build_model_for_env

    variants.append(("oracle_persistence", "registered", lambda: build_model_for_env("oracle_persistence", env)))
    variants.append(("dual_twopath_rule__h=9 (reference)", "reference", lambda: build_model_for_env("dual_twopath_rule", env, params={"h": 9})))
    rows = []
    for name, kind, make in variants:
        row = {"variant": name, "kind": kind, "endpoint": "pilot_eval 24 x 16,384, final-quarter episode-macro stable accuracy"}
        for keys, col in sets.items():
            model = make()
            s = evaluate_validation(model, col, window=final_quarter_window(HORIZON))
            row[keys] = 100 * s["stable_accuracy_macro"]
        rows.append(row)
        log(f"{name}: random {row['random']:.3f} orthogonal {row['orthogonal']:.3f}")
    write_jsonl(RAW / "variants.jsonl", rows)


def main() -> None:
    set_threads()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=("variants", "bottleneck", "frontier", "load"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--of", type=int, default=1)
    args = parser.parse_args()
    {"variants": cmd_variants, "bottleneck": cmd_bottleneck, "frontier": cmd_frontier, "load": cmd_load}[args.task](args)


if __name__ == "__main__":
    main()
