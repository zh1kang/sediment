"""Development stage D2 of protocol 2.0.0: training variants (development splits only).

    python scripts/dev2/d2.py list --stage B
    python scripts/dev2/d2.py train --stage B --index 0
    python scripts/dev2/d2.py eval --stage B --index 0
    python scripts/dev2/d2.py select --stage B          # writes d2/selection.json
    python scripts/dev2/d2.py profile --out d2/profile.json

Training streams come from the development namespace ``dev_train_seed_<seed>`` (seeds
101 and 103); checkpoints are selected on ``validation_long`` (final-quarter stable
accuracy; the 512-event NLL choice is logged and kept as ``best_nll512.pt``).
Evaluation uses the D1 development streams: ``pilot_eval`` and ``diagnostic_dev``
(random and orthogonal keys), the ``diagnostic_dev`` targeted suite and the load sweep.
Every unit writes its own files under ``artifacts/dev-2.0.0/d2`` and is skipped when
they exist.

Stages: ``B`` (training recipes on ``sediment_twopath``), ``ACE`` (mixing, denoised
inputs and the generic model, all on the recipe chosen in ``B``), ``S`` (the denoised and
generic models on ``burnin_steps``, the best recipe of ``B`` at 5x the events), ``D``
(load-mixed training), ``R`` (deterministic comparators and privileged references, eval
only).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from common import (
    DEV_LOAD_INDEX,
    DEV_NATURAL_INDEX,
    HORIZON,
    KEY_CONDITIONS,
    LOAD_ENVIRONMENTS,
    LOAD_EPISODES,
    NATURAL_EPISODES,
    NATURAL_SPLITS,
    OUT,
    TARGETED_CASES,
    dev_config,
    environments,
    guard_split,
    natural_episodes,
    set_threads,
    state_bytes,
    with_orthogonal_keys,
    write_jsonl,
)

from sediment.config import ExperimentConfig, canonical_json, sha256_hex
from sediment.data.events import EpisodeData, collate_episodes
from sediment.data.generator import generate_episode
from sediment.data.schedules import generate_targeted_suite
from sediment.evaluate import EvalContext, evaluate_natural_episodes, evaluate_targeted_suite
from sediment.io import append_jsonl_atomic, read_json, read_jsonl, save_torch_atomic, write_json_atomic
from sediment.metrics import CORE_QUERY_METRICS
from sediment.models import MODEL_ROSTER, build_model_for_env, config_id
from sediment.rng import numpy_generator, train_episode_index, train_split_name
from sediment.train import (
    DONE_SENTINEL,
    TRAIN_METRICS,
    VALIDATION_METRICS,
    Trainer,
    evaluate_validation,
    final_quarter_window,
    learned_config_id,
    load_checkpoint,
    validation_long_episodes,
)

D2 = OUT / "d2"
MODELS = D2 / "models"
RAW = D2 / "raw"
SELECTION = D2 / "selection.json"
RUN_ID = "dev-2.0.0-d2"
DIAGNOSTIC_SPLIT = "diagnostic_dev"
SEEDS = (101, 103)
BATCH_SIZE = 16
VAL_POINTS = 8
FIX_MIXES = (0.25, 0.5, 0.75, 1.0)
LOAD_KEYS = (16, 32, 64, 128)  # K / d_k in {0.25, 0.5, 1, 2} at d_k = 64
DENOISED = ("sediment_denoised", "sediment_denoised_nofeat", "sediment_denoised_nocleanup", "sediment_denoised_notrace")
# Recipes compared at matched training events (``B`` selects among them).
MATCHED_RECIPES = ("full512", "kmix", "burnin")


# ---------------------------------------------------------------------------
# Recipes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Recipe:
    """Training stream law and schedule. ``keys``: per-batch key count drawn uniformly
    (``None``: the ID environment); ``burn_in``: unscored events before the scored
    window, run without gradient."""

    name: str
    steps: int
    seg_len: int
    lengths: tuple[int, ...]
    burn_in: int = 0
    keys: tuple[int, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @property
    def val_steps(self) -> tuple[int, ...]:
        return tuple(sorted({max(1, round(self.steps * i / VAL_POINTS)) for i in range(1, VAL_POINTS + 1)}))

    def training_events_per_stream(self) -> float:
        """Events per batch row over the whole run, burn-in included (one update per
        ``seg_len`` scored events; mean scored length for a length mix)."""
        scored = self.steps * self.seg_len
        return scored + scored / (sum(self.lengths) / len(self.lengths)) * self.burn_in


RECIPES: dict[str, Recipe] = {
    # The 1.1.0 recipe (TBPTT 128 on 256/512-event streams, 4,096 updates).
    "tbptt": Recipe("tbptt", steps=4096, seg_len=128, lengths=(256, 512)),
    # Full-episode BPTT on 512-event streams; 2,048 updates = 2x the 1.1.0 training events.
    "full512": Recipe("full512", steps=2048, seg_len=512, lengths=(512,)),
    "kmix": Recipe("kmix", steps=2048, seg_len=512, lengths=(512,), keys=(4, 8, 16, 32)),
    # 2,048 unscored events before the scored 512; 410 updates match full512 in events.
    "burnin": Recipe("burnin", steps=410, seg_len=512, lengths=(512,), burn_in=2048),
    # Same updates as full512 (5x the events).
    "burnin_steps": Recipe("burnin_steps", steps=2048, seg_len=512, lengths=(512,), burn_in=2048),
}


def selection() -> dict[str, Any]:
    if not SELECTION.exists():
        raise RuntimeError(f"{SELECTION} is missing; run `d2.py select --stage B` first")
    return read_json(SELECTION)


def recipe(name: str) -> Recipe:
    if name in RECIPES:
        return RECIPES[name]
    if name == "loadmix":
        base = RECIPES[selection()["recipe"]]
        return dataclasses.replace(base, name="loadmix", keys=LOAD_KEYS)
    raise KeyError(name)


def recipe_config(base: ExperimentConfig, r: Recipe) -> ExperimentConfig:
    training = dataclasses.replace(
        base.training, batch_size=BATCH_SIZE, train_lengths=r.lengths, max_optimizer_steps=r.steps, seg_len=r.seg_len,
        seeds=SEEDS, val_eval_steps=r.val_steps,
    )
    return dataclasses.replace(base, training=training)


def recipe_config_hash(base: ExperimentConfig, r: Recipe) -> str:
    """``config_hash`` that ``RecipeTrainer`` writes into every checkpoint of recipe ``r``."""
    return sha256_hex(canonical_json({"config": recipe_config(base, r).config_hash(), "recipe": r.to_dict()}))


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Arm:
    """One trained model: recipe, method, architecture parameters, seed."""

    recipe: str
    method_id: str
    params: tuple[tuple[str, Any], ...] = ()
    seed: int = 0

    @property
    def config_id(self) -> str:
        return config_id(self.method_id, dict(self.params) or None)

    @property
    def name(self) -> str:
        return f"{self.recipe}/{self.config_id}"

    @property
    def label(self) -> str:
        return f"{self.recipe}__{self.config_id}@{self.seed}"

    @property
    def dir(self) -> Path:
        return MODELS / self.recipe / self.config_id / f"seed_{self.seed}"


def arms(recipe_name: str, models: list[tuple[str, dict[str, Any]]]) -> list[Arm]:
    return [Arm(recipe_name, m, tuple(sorted(p.items())), s) for m, p in models for s in SEEDS]


def stage_arms(stage: str) -> list[Arm]:
    if stage == "B":
        return [a for r in RECIPES for a in arms(r, [("sediment_twopath", {})])]
    if stage == "ACE":
        r = selection()["recipe"]
        models = [("sediment_twopath_nomix", {})] + [("sediment_twopath_fixmix", {"mix": m}) for m in FIX_MIXES]
        models += [(m, {}) for m in DENOISED] + [("generic_twobank", {})]
        return arms(r, models)
    if stage == "S":
        return arms("burnin_steps", [(m, {}) for m in ("sediment_denoised", "generic_twobank")])
    if stage == "D":
        best = selection()["load_model"]
        models = [(best, {})] + ([("sediment_twopath", {})] if best != "sediment_twopath" else [])
        return arms("loadmix", models)
    if stage == "R":
        return []
    raise KeyError(stage)


@dataclass(frozen=True)
class Comparator:
    method_id: str
    params: tuple[tuple[str, Any], ...] = ()

    @property
    def config_id(self) -> str:
        return config_id(self.method_id, dict(self.params) or None)

    label = config_id


def comparators() -> list[Comparator]:
    """The D1 headline controllers without learned checkpoints (``h = 9`` is the D1
    ``validation_long`` choice of ``dual_challenger_rule``)."""
    return [
        Comparator("dual_challenger_rule", (("h", 9),)),
        Comparator("dual_challenger_nocount"),
        Comparator("dual_twopath_rule", (("h", 9),)),
        Comparator("dual_novelty", (("g_hi", 0.2), ("g_lo", 0.03))),
        Comparator("table_refute", (("h", 9),)),
        Comparator("bayes_known_smoothed"),
        Comparator("oracle_prev_or_current"),
        Comparator("oracle_persistence"),
    ]


def eval_units(stage: str) -> list[Arm | Comparator]:
    return comparators() if stage == "R" else stage_arms(stage)


def git_source() -> dict[str, Any]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}
    return {"git_commit": commit, "git_dirty": dirty}


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class RecipeTrainer(Trainer):
    """``Trainer`` with a recipe stream law and ``validation_long`` checkpoint selection.

    ``best.pt``: maximum final-quarter stable accuracy on ``validation_long`` (ties:
    earliest step). ``best_nll512.pt``: the 1.1.0 rule (minimum stable NLL on the
    512-event ``validation`` streams); ``progress.best_val_nll`` keeps that rule.
    ``recipe_spec`` (default: the D2 recipe named by ``arm.recipe``) and ``lr`` (default:
    the configured rate) let later stages reuse the trainer."""

    def __init__(self, base: ExperimentConfig, arm: Arm, *, source: dict[str, Any], recipe_spec: Recipe | None = None,
                 lr: float | None = None) -> None:
        self.recipe = recipe_spec if recipe_spec is not None else recipe(arm.recipe)
        config = recipe_config(base, self.recipe)
        super().__init__(config, arm.method_id, arm.seed, arm.dir, device="cpu", lr=lr, params=dict(arm.params) or None,
                         source=source)
        if not self.development:
            raise RuntimeError("D2 trains only under the development protocol")
        self.burn_in = self.recipe.burn_in
        self.config_hash = recipe_config_hash(base, self.recipe)
        long_eps = validation_long_episodes(config)
        self.val_long = collate_episodes(long_eps)
        self.val_long_window = final_quarter_window(long_eps[0].length)
        self.best_long: tuple[float, int] | None = None

    def batch_episodes(self, batch_idx: int) -> list[EpisodeData]:
        split = train_split_name(self.seed, development=True)
        env = self.env
        if self.recipe.keys is not None:
            rng = numpy_generator(self.config.master_seed, split, "d2_key_count", str(batch_idx), "batch_length")
            K = int(self.recipe.keys[int(rng.integers(0, len(self.recipe.keys)))])
            if K != env.K:
                env = dataclasses.replace(env, name=f"{env.name}_k{K}", K=K)
        lengths = self.training.train_lengths
        rng = numpy_generator(self.config.master_seed, split, env.name, str(batch_idx), "batch_length")
        length = int(lengths[int(rng.integers(0, len(lengths)))]) + self.burn_in
        return [
            generate_episode(env, length, master_seed=self.config.master_seed, split=split, episode_index=train_episode_index(batch_idx, s))
            for s in range(self.training.batch_size)
        ]

    def _checkpoint(self, kind: str) -> dict[str, Any]:
        ckpt = super()._checkpoint(kind)
        ckpt["recipe"] = self.recipe.to_dict()
        ckpt["best_val_long_accuracy"] = None if self.best_long is None else self.best_long[0]
        ckpt["best_val_long_step"] = None if self.best_long is None else self.best_long[1]
        return ckpt

    def _resume(self, path) -> None:
        super()._resume(path)
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt.get("best_val_long_step") is not None:
            self.best_long = (ckpt["best_val_long_accuracy"], ckpt["best_val_long_step"])

    def _validate(self) -> None:
        p = self.progress
        short = evaluate_validation(self.model, self.val_collated, self.device)
        long = evaluate_validation(self.model, self.val_long, self.device, window=self.val_long_window)
        nll, acc = short["stable_nll_macro"], long["stable_accuracy_macro"]
        if nll is None or not math.isfinite(nll) or acc is None:
            raise FloatingPointError(f"non-finite validation score at step {p.step}: nll {nll}, accuracy {acc}")
        best_nll = p.best_val_nll is None or nll < p.best_val_nll
        if best_nll:
            p.best_val_nll, p.best_step = nll, p.step
        best_long = self.best_long is None or acc > self.best_long[0]
        if best_long:
            self.best_long = (acc, p.step)
        record = {
            "method_id": self.method_id, "config_id": self.config_id, "seed": self.seed, "recipe": self.recipe.name,
            "step": p.step, "batch_idx": p.batch_idx, "is_best_val_long": best_long, "is_best_nll512": best_nll,
            "val512_stable_nll_macro": nll, "val512_stable_accuracy_macro": short["stable_accuracy_macro"],
            "val_long_stable_accuracy_macro": acc, "val_long_stable_nll_macro": long["stable_nll_macro"],
            "val_long_current_accuracy_macro": long["current_accuracy_macro"],
        }
        append_jsonl_atomic(self.path(VALIDATION_METRICS), [record])
        if best_long:
            self._save("best")
        if best_nll:
            save_torch_atomic(self._checkpoint("best_nll512"), self.out_dir / "checkpoints" / "best_nll512.pt")


_PARTIAL = ("checkpoints/initial.pt", "checkpoints/best.pt", "checkpoints/best_nll512.pt", "checkpoints/final.pt",
            TRAIN_METRICS, VALIDATION_METRICS)


def train_arm(arm: Arm, *, recipe_spec: Recipe | None = None, lr: float | None = None) -> dict[str, Any]:
    """Idempotent: a finished unit is returned, an interrupted one resumes at its last
    batch boundary or restarts if it never finished a batch."""
    if (arm.dir / DONE_SENTINEL).exists() and (arm.dir / "summary.json").exists():
        return read_json(arm.dir / "summary.json")
    base = dev_config()
    trainer = RecipeTrainer(base, arm, source=git_source(), recipe_spec=recipe_spec, lr=lr)
    if (arm.dir / DONE_SENTINEL).exists():
        res = trainer.run()
    elif (arm.dir / "checkpoints" / "last.pt").exists():
        res = trainer.run(resume_from=arm.dir / "checkpoints" / "last.pt")
    else:
        for name in _PARTIAL:
            if (arm.dir / name).exists():
                (arm.dir / name).unlink()
        res = trainer.run()
    summary = {"arm": arm.name, "label": arm.label, "method_id": arm.method_id, "config_id": arm.config_id, "seed": arm.seed,
               "recipe": trainer.recipe.to_dict(), "lr": trainer.lr, "steps": res.steps, "completed": res.completed,
               "parameters": trainer.model.parameter_count(), "provenance": res.provenance,
               "training_events_per_stream": trainer.recipe.training_events_per_stream(),
               "best_val_long": trainer.best_long, "best_nll512_step": res.best_step}
    write_json_atomic(arm.dir / "summary.json", summary)
    return summary


def load_arm(arm: Arm, env, *, checkpoint: str = "best"):
    cid = learned_config_id(arm.method_id, dev_config().training, params=dict(arm.params) or None)
    ckpt = load_checkpoint(arm.dir / "checkpoints" / f"{checkpoint}.pt", method_id=arm.method_id, config_id=cid)
    if ckpt["seed"] != arm.seed or ckpt.get("recipe", {}).get("name") != arm.recipe:
        raise RuntimeError(f"{arm.dir}: checkpoint does not belong to {arm.label}")
    model = build_model_for_env(arm.method_id, env, seed=arm.seed, params=dict(arm.params) or None)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def build_unit(u: Arm | Comparator, env):
    if isinstance(u, Arm):
        return load_arm(u, env)
    return build_model_for_env(u.method_id, env, params=dict(u.params) or None)


def unit_fields(u: Arm | Comparator) -> dict[str, Any]:
    if isinstance(u, Arm):
        return {"arm": u.name, "recipe": u.recipe, "controller": u.label}
    return {"arm": u.config_id, "recipe": None, "controller": u.config_id}


def natural(u, episodes, *, split, env, keys, path: Path, extra=None) -> None:
    if path.exists():
        return
    t0 = time.perf_counter()
    model = build_unit(u, env)
    seed = u.seed if isinstance(u, Arm) else None
    result = evaluate_natural_episodes(
        model, episodes, ctx=EvalContext(RUN_ID, D2, guard_split(split), env.name), method_id=u.method_id, config_id=u.config_id,
        seed=seed, horizons=(HORIZON,), gate_diagnostics=False, detail_horizons=(), window_metrics=CORE_QUERY_METRICS,
        strata_metrics=CORE_QUERY_METRICS,
    )
    rows = [{**r, "keys": keys, **unit_fields(u), **(extra or {})} for r in result.episode_records
            if r["horizon"] == HORIZON and r["metric_name"] == "accuracy"]
    write_jsonl(path, rows)
    log(f"{path.relative_to(RAW)} {time.perf_counter() - t0:.0f}s")


def evaluate_unit(u: Arm | Comparator) -> None:
    cfg = dev_config()
    env = cfg.main_environment
    name = u.label
    for split in NATURAL_SPLITS:
        index = None if split == "pilot_eval" else DEV_NATURAL_INDEX
        eps = None
        for keys in KEY_CONDITIONS:
            path = RAW / "bottleneck" / split / keys / f"{name}.jsonl"
            if path.exists():
                continue
            if eps is None:
                eps = natural_episodes(env, split, NATURAL_EPISODES, master_seed=cfg.master_seed, index=index)
            use = eps if keys == "random" else [with_orthogonal_keys(ep) for ep in eps]
            natural(u, use, split=split, env=env, keys=keys, path=path)
    path = RAW / "frontier" / f"{name}.json"
    if not path.exists():
        t0 = time.perf_counter()
        cases = generate_targeted_suite(env, master_seed=cfg.master_seed, split=guard_split(DIAGNOSTIC_SPLIT), num_cases=TARGETED_CASES)
        model = build_unit(u, env)
        seed = u.seed if isinstance(u, Arm) else None
        result = evaluate_targeted_suite(model, cases, ctx=EvalContext(RUN_ID, D2, DIAGNOSTIC_SPLIT, env.name), method_id=u.method_id,
                                         config_id=u.config_id, seed=seed, batch_size=128, per_case=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, {**unit_fields(u), "method_id": u.method_id, "config_id": u.config_id, "seed": seed,
                                 "targeted": result.summary["targeted"], "cases_per_cell": TARGETED_CASES})
        log(f"{path.relative_to(RAW)} {time.perf_counter() - t0:.0f}s")
    envs = environments()
    for env_name in LOAD_ENVIRONMENTS:
        path = RAW / "load" / env_name / f"{name}.jsonl"
        if path.exists():
            continue
        lenv = envs[env_name]
        eps = natural_episodes(lenv, DIAGNOSTIC_SPLIT, LOAD_EPISODES, master_seed=cfg.master_seed, index=DEV_LOAD_INDEX)
        extra = {"K": lenv.K, "d_k": lenv.d_k, **state_bytes(build_unit(u, lenv))}
        natural(u, eps, split=DIAGNOSTIC_SPLIT, env=lenv, keys="random", path=path, extra=extra)


# ---------------------------------------------------------------------------
# Selection and profile
# ---------------------------------------------------------------------------


def best_val_long(arm: Arm) -> float:
    rows = read_jsonl(arm.dir / VALIDATION_METRICS)
    if not (arm.dir / DONE_SENTINEL).exists() or not rows:
        raise RuntimeError(f"{arm.label} is not trained")
    return max(r["val_long_stable_accuracy_macro"] for r in rows)


def cmd_select(args) -> None:
    """``B``: the matched-budget recipe with the highest seed-mean ``validation_long``
    accuracy of ``best.pt``. ``ACE``: the model for ``D``, ``sediment_twopath`` or
    ``sediment_denoised`` under that recipe, by the same score."""
    sel = read_json(SELECTION) if SELECTION.exists() else {}
    if args.stage == "B":
        scores = {r: sum(best_val_long(Arm(r, "sediment_twopath", (), s)) for s in SEEDS) / len(SEEDS) for r in RECIPES}
        sel = {"rule": "matched-budget recipe (full512, kmix, burnin) with the highest seed-mean validation_long accuracy",
               "scores": scores, "recipe": max(MATCHED_RECIPES, key=lambda r: (scores[r], -MATCHED_RECIPES.index(r)))}
    elif args.stage == "ACE":
        r = sel["recipe"]
        scores = {m: sum(best_val_long(Arm(r, m, (), s)) for s in SEEDS) / len(SEEDS) for m in ("sediment_twopath", "sediment_denoised")}
        sel = {**sel, "load_model_rule": "sediment_twopath or sediment_denoised under the chosen recipe, highest seed-mean validation_long accuracy",
               "load_model_scores": scores, "load_model": max(scores, key=lambda m: (scores[m], m == "sediment_twopath"))}
    else:
        raise SystemExit("select takes --stage B or ACE")
    write_json_atomic(SELECTION, sel)
    print(json.dumps(sel, indent=1))


def cmd_profile(args) -> None:
    """Wall time per optimizer step of each recipe and model family, and of one
    evaluation pass, on this machine (one thread)."""
    base = dev_config()
    out: dict[str, Any] = {"threads": torch.get_num_threads(), "host": __import__("socket").gethostname(), "steps": {}}
    probes = [("full512", "sediment_twopath"), ("tbptt", "sediment_twopath"), ("burnin_steps", "sediment_twopath"),
              ("full512", "sediment_denoised"), ("full512", "generic_twobank")]
    tmp = D2 / "profile_tmp"
    for r, m in probes:
        arm = Arm(r, m, (), 999)
        trainer = RecipeTrainer(base, arm, source={})
        trainer.out_dir = tmp / r / m
        trainer.out_dir.mkdir(parents=True, exist_ok=True)
        n = 2 if r != "tbptt" else 1
        t0 = time.perf_counter()
        for _ in range(n):
            trainer._train_batch(10**9)
        dt = (time.perf_counter() - t0) / trainer.progress.step
        t1 = time.perf_counter()
        trainer._validate()
        out["steps"][f"{r}/{m}"] = {"s_per_step": dt, "steps": trainer.progress.step, "validate_s": time.perf_counter() - t1}
        log(f"{r}/{m}: {dt:.3f} s/step")
    env = base.main_environment
    eps = natural_episodes(env, "pilot_eval", NATURAL_EPISODES, master_seed=base.master_seed)
    for m in ("sediment_twopath", "sediment_denoised", "generic_twobank"):
        model = build_model_for_env(m, env, seed=1)
        t0 = time.perf_counter()
        evaluate_validation(model, collate_episodes(eps), window=final_quarter_window(HORIZON))
        out[f"eval_24x16384/{m}"] = time.perf_counter() - t0
        log(f"eval {m}: {out[f'eval_24x16384/{m}']:.1f}s")
    write_json_atomic(Path(args.out), out)
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    set_threads()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", choices=("list", "train", "eval", "select", "profile"))
    parser.add_argument("--stage", default="B", choices=("B", "ACE", "S", "D", "R"))
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument("--out", default=str(D2 / "profile.json"))
    args = parser.parse_args()
    if args.task == "list":
        for i, u in enumerate(stage_arms(args.stage) if args.stage != "R" else comparators()):
            print(i, u.label)
        return
    if args.task == "select":
        return cmd_select(args)
    if args.task == "profile":
        return cmd_profile(args)
    if args.task == "train":
        units = stage_arms(args.stage)
        selected = units if args.index is None else [units[args.index]]
        for arm in selected:
            log(f"train {arm.label}")
            print(json.dumps(train_arm(arm), default=str))
        return
    units = eval_units(args.stage)
    selected = units if args.index is None else [units[args.index]]
    for u in selected:
        log(f"eval {u.label}")
        evaluate_unit(u)


if __name__ == "__main__":
    main()
