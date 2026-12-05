"""H1 dry run, per-load contrasts, ablations, budget and figures of development stage D3.

    python scripts/dev2/d3_analyze.py

Reads ``artifacts/dev-2.0.0/d3`` (``plan.json``, ``rule_selection.json``, ``raw/``,
``models/``, ``cost.json``, ``jobs.json``) and the reused D2 training summaries; writes
``d3/results.json``, ``d3/results.md`` and ``d3/figures/*.png``. It applies the choice
rules of ``plan.json`` (trace rule, M, fixed mix, generic learning rate) to the
validation scores before it reads any evaluation contrast.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import d3
import matplotlib.pyplot as plt
import numpy as np
from analyze import INK, MUTED, SERIES, pp, style
from d2_analyze import diff, frontier_table, matrix, mean_ci, rows_of, training_table

from sediment.io import read_json
from sediment.statistics import EpisodeMatrix, paired_bootstrap

TRACE_RULE_PASSES = "trace kept"


# ---------------------------------------------------------------------------
# Validation and the choice rules
# ---------------------------------------------------------------------------


def learned_validation() -> dict[str, dict[int, dict[str, dict]]]:
    """``arm name -> seed -> environment -> validation row``."""
    out: dict[str, dict[int, dict[str, dict]]] = {}
    for path in sorted((d3.RAW / "val").glob("*/*.json")):
        r = read_json(path)
        out.setdefault(r["arm"], {}).setdefault(r["seed"], {})[r["environment"]] = r
    return out


def pooled_matrix(val: dict, arm: str, envs: tuple[str, ...], key: str = "stable_accuracy_episodes") -> EpisodeMatrix:
    seeds = sorted(val[arm])
    eids = [f"{e}/{i}" for e in envs for i in range(len(val[arm][seeds[0]][e]["episode_ids"]))]
    values = np.array([[x for e in envs for x in val[arm][s][e][key]] for s in seeds], dtype=float)
    return EpisodeMatrix.from_values(values, seeds=seeds, episode_ids=eids, label=arm)


def pooled_score(val: dict, arm: str, envs: tuple[str, ...]) -> dict[str, float]:
    acc = pooled_matrix(val, arm, envs)
    nll = pooled_matrix(val, arm, envs, "stable_nll_episodes")
    return {"accuracy": float(np.mean(list(acc.per_seed_macro().values()))),
            "nll": float(np.mean(list(nll.per_seed_macro().values()))),
            "per_seed_accuracy": {str(s): v for s, v in acc.per_seed_macro().items()}}


def best_by_score(arms: list[str], scores: dict[str, dict]) -> str:
    return min(arms, key=lambda a: (-scores[a]["accuracy"], scores[a]["nll"], a))


def choices(val: dict) -> dict[str, Any]:
    envs = d3.pooled_envs()
    learned = sorted(val)
    scores = {a: pooled_score(val, a, envs) for a in learned}
    trace = {}
    candidates = []
    for with_trace, without in d3.TRACE_PAIRS:
        res = paired_bootstrap(pooled_matrix(val, with_trace, envs), pooled_matrix(val, without, envs))
        keep = res.ci_pp[0] > 0
        trace[with_trace.split("/")[0]] = {"a": with_trace, "b": without, "estimate_pp": res.estimate_pp, "ci_pp": list(res.ci_pp),
                                           "decision": TRACE_RULE_PASSES if keep else "trace dropped"}
        candidates.append(with_trace if keep else without)
    candidates += [a for a in d3.CANDIDATES if "sediment_denoised" not in a]
    M = best_by_score(candidates, scores)
    hyper = {k: best_by_score(v, scores) for k, v in d3.HYPER_CHOICES.items()}
    return {"pooled_environments": list(envs), "scores": scores, "trace_rule": trace, "candidates": candidates,
            "candidate_ranking": sorted(candidates, key=lambda a: (-scores[a]["accuracy"], scores[a]["nll"], a)), "M": M,
            "hyper_parameters": hyper}


# ---------------------------------------------------------------------------
# Evaluation tables
# ---------------------------------------------------------------------------


def eval_ids(rows: list[dict]) -> dict[str, list[str]]:
    return {e: sorted({r["episode_id"] for r in rows if r["environment"] == e}) for e in d3.ENVS}


def env_rows(rows: list[dict], env: str, keys: str = "random") -> list[dict]:
    return [r for r in rows if r["environment"] == env and r["keys"] == keys]


def accuracy_table(rows, ids) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for env in d3.ENVS:
        for keys in ("random", "orthogonal"):
            sub = env_rows(rows, env, keys)
            for arm in dict.fromkeys(r["arm"] for r in sub):
                out.setdefault(arm, {})[env if keys == "random" else f"{env}/orthogonal"] = pp(matrix(sub, arm, ids[env]).macro_mean())
    return out


def delta(rows, ids, a: str, b: str, env: str, keys: str = "random") -> dict:
    sub = env_rows(rows, env, keys)
    return {**diff(matrix(sub, a, ids[env]), matrix(sub, b, ids[env])), "environment": env, "keys": keys}


def interaction(rows, ids, a: str, b: str, env: str) -> dict:
    """``(a - b)`` on orthogonal keys minus ``(a - b)`` on random keys, same streams."""
    def change(arm):
        r, o = (matrix(env_rows(rows, env, k), arm, ids[env]) for k in ("random", "orthogonal"))
        return EpisodeMatrix.from_values(o.value - r.value, seeds=r.seeds, episode_ids=r.episode_ids, label=arm)
    ma, mb = change(a), change(b)
    flip = ma.seeds == (None,) and mb.seeds != (None,)
    res = paired_bootstrap(mb, ma) if flip else paired_bootstrap(ma, mb)
    est, lo, hi = res.estimate_pp, *res.ci_pp
    if flip:
        est, lo, hi = -est, -hi, -lo
    return {"a": a, "b": b, "environment": env, "estimate_pp": est, "ci_pp": [lo, hi]}


def h1(rows, ids, M: str, rstar: dict[str, str]) -> dict:
    a = delta(rows, ids, M, rstar[d3.H1_PRIMARY], d3.H1_PRIMARY)
    b = delta(rows, ids, M, rstar[d3.H1_NATURAL], d3.H1_NATURAL)
    pass_a = a["estimate_pp"] >= 2.0 and a["ci_pp"][0] > 0
    pass_b = b["ci_pp"][0] > -1.0
    label = "passes" if pass_a and pass_b else ("fails (a) and (b)" if not (pass_a or pass_b) else ("fails (a)" if not pass_a else "fails (b)"))
    return {"M": M, "a": {**a, "R_star": rstar[d3.H1_PRIMARY], "passes": pass_a, "criterion": "estimate >= 2 pp and CI lower > 0"},
            "b": {**b, "R_star": rstar[d3.H1_NATURAL], "passes": pass_b, "criterion": "CI lower > -1 pp"}, "label": label}


def rule_validation(tune: list[dict]) -> dict[str, dict[str, dict]]:
    return {(r["environment"], r["config_id"]): r for r in tune}


def headroom(tune_index, env: str, rstar: str) -> dict:
    o, r = tune_index[(env, "oracle_prev_or_current")], tune_index[(env, rstar)]
    mats = [EpisodeMatrix.from_values(np.array([x["stable_accuracy_episodes"]], dtype=float), seeds=[None],
                                      episode_ids=x["episode_ids"], label=x["config_id"]) for x in (o, r)]
    res = paired_bootstrap(*mats)
    return {"oracle_pp": pp(o["stable_accuracy_macro"]), "R_star_pp": pp(r["stable_accuracy_macro"]), "estimate_pp": res.estimate_pp,
            "ci_pp": list(res.ci_pp)}


# ---------------------------------------------------------------------------
# Budget
# ---------------------------------------------------------------------------


def budget(training: list[dict], cost: dict | None, jobs: dict | None) -> dict:
    per_unit = {}
    if cost and jobs:
        train_job = str(jobs["train"])
        arms = d3.new_arms()
        for t in cost["tasks"]:
            job, _, idx = t["job"].partition("_")
            if job == train_job and idx.isdigit():
                per_unit[arms[int(idx)].label] = t["elapsed_s"] * t["cpus"] / 3600
    rows = []
    for t in training:
        r = d3.RECIPES3[t["recipe"]]
        batch = 16
        label = f"{t['recipe']}__{t['config_id']}@{t['seed']}"
        rows.append({
            "arm": t["arm"], "seed": t["seed"], "stage": t["stage"], "optimizer_updates": t["steps"],
            "scored_events": t["steps"] * r.seg_len * batch, "warm_up_events": t["steps"] * r.burn_in * batch,
            "core_hours": per_unit.get(label), "wall_hours_summary": None if t["wall_s"] is None else t["wall_s"] / 3600,
            "best_val_long_step": t["best_val_long_step"], "best_at_last_check": t["best_val_long_step"] == t["steps"],
        })
    by_job = {}
    if cost and jobs:
        for name, ids in jobs.items():
            if name == "note":
                continue
            ids = ids if isinstance(ids, list) else [ids]
            by_job[name] = sum(cost["jobs"].get(str(j), {}).get("core_hours", 0.0) for j in ids)
    return {"units": rows, "stages_core_hours": by_job, "total_core_hours": cost["core_hours"] if cost else None}


def training_rows() -> list[dict]:
    """D3-trained arms and the reused D2 arms (D2 summaries), with the stage marked."""
    out = []
    reused = {a.name for a in d3.reused_arms()}
    for t in training_table(d3.MODELS):
        out.append({**t, "stage": "d3"})
    for t in training_table(d3.d2.MODELS):
        if t["arm"] in reused:
            out.append({**t, "stage": "d2"})
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def save(fig, name: str) -> None:
    fig_dir = d3.D3 / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fig_dir / name, facecolor="white")
    plt.close(fig)


def plot_load(acc: dict, M: str, rstar: dict[str, str], blind: str) -> None:
    envs = environments_meta()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), dpi=160, sharey=True)
    lines = [(M, f"M = {M}", SERIES[0], "o", "-")]
    lines += [(blind, f"load-blind rule {blind}", MUTED, "^", "--")]
    lines += [("table_refute__h=9", "table_refute h=9 (exact keys)", INK, "v", "--"),
              ("oracle_prev_or_current", "oracle prev-or-current (privileged)", INK, "P", ":")]
    for ax, d in zip(axes, (64, 128)):
        es = sorted((e for e in d3.LOAD_ENVIRONMENTS if envs[e]["d_k"] == d), key=lambda e: envs[e]["K"])
        xs = [envs[e]["keys_per_dim"] for e in es]
        ax.plot(xs, [acc[rstar[e]][e] for e in es], color=SERIES[1], marker="s", ms=5, lw=2, label="R*(L), re-tuned per load")
        for arm, label, color, marker, ls in lines:
            if arm in acc:
                ax.plot(xs, [acc[arm].get(e, np.nan) for e in es], color=color, ls=ls, marker=marker, ms=5,
                        lw=2 if color == SERIES[0] else 1.2, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
        ax.set_xlabel("keys per key dimension K / d_k", color=INK)
        ax.set_title(f"d_k = {d}", fontsize=9, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("final-quarter stable accuracy (%), 32 streams", color=INK)
    axes[1].legend(fontsize=6, frameon=False, loc="lower left")
    save(fig, "load_sweep.png")


def plot_delta(deltas: list[dict], blind_deltas: list[dict]) -> None:
    envs = environments_meta()
    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=160)
    for j, (rows, label, color) in enumerate(((deltas, "M - R*(L)", SERIES[0]), (blind_deltas, "M - load-blind rule", MUTED))):
        xs = np.arange(len(rows)) + (j - 0.5) * 0.25
        ax.errorbar(xs, [r["estimate_pp"] for r in rows], yerr=[[r["estimate_pp"] - r["ci_pp"][0] for r in rows],
                    [r["ci_pp"][1] - r["estimate_pp"] for r in rows]], fmt="o", color=color, ms=4, capsize=3, label=label)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(2, color=MUTED, lw=0.8, ls=":")
    ax.axhline(-1, color=MUTED, lw=0.8, ls=":")
    ax.set_xticks(np.arange(len(deltas)), [f"K{envs[r['environment']]['K']}\nd{envs[r['environment']]['d_k']}"
                                           + ("\nnatural" if r["environment"] == d3.NATURAL else "") for r in deltas], fontsize=7)
    ax.set_ylabel("difference in pp, 95% CI (2 seeds x 32 streams)", color=INK)
    ax.set_title("Learned gate M minus re-tuned rules per load (random keys)", fontsize=9.5, color=INK, loc="left")
    style(ax)
    ax.legend(fontsize=7, frameon=False)
    save(fig, "delta_per_load.png")


def plot_frontier(front: dict, arms: list[str], rules: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=160)
    for i, arm in enumerate(a for a in arms if a in front):
        f = front[arm]
        ax.scatter([f["restricted_mean_delay"]], [f["temporary_retention_pp"]], s=36, color=SERIES[i % len(SERIES)], marker="D",
                   edgecolor="white", linewidth=0.8, label=arm, zorder=3)
    for rule, marker in zip(rules, ("s", "^", "v", "*", "P")):
        if rule in front:
            f = front[rule]
            ax.scatter([f["restricted_mean_delay"]], [f["temporary_retention_pp"]], s=50, color=INK, marker=marker, label=rule, zorder=4)
    ax.set_xlabel("restricted mean adaptation delay (observations, censored at 16)", color=INK)
    ax.set_ylabel("temporary retention, 12 H2 cells (%)", color=INK)
    ax.set_title("Retention against delay, natural targeted suite (mean of seeds)", fontsize=9.5, color=INK, loc="left")
    style(ax)
    ax.legend(fontsize=5.5, frameon=False, loc="lower right", ncol=2)
    save(fig, "frontier.png")


def environments_meta() -> dict[str, dict]:
    return read_json(d3.PLAN)["content"]["streams"]["environments"]


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def f2(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def ci(d: dict) -> str:
    return f"{d['estimate_pp']:+.2f} [{d['ci_pp'][0]:+.2f}, {d['ci_pp'][1]:+.2f}]"


def env_label(e: str) -> str:
    m = environments_meta()[e]
    return f"`{e}` (K={m['K']}, d_k={m['d_k']})"


# Bounds of the allowed range (not grid choices): c <= 1 and h <= R = 16.
PARAMETER_BOUNDS = {("dual_soft_challenger", "c"): 1, ("dual_challenger_rule", "h"): 16, ("dual_soft_challenger", "h"): 16,
                    ("dual_twopath_rule", "h"): 16}


def grid_edges(sel: dict) -> list[dict]:
    """Selected configurations (R*(L), family bests, load-blind) with a parameter at the
    smallest or largest value of its D3 grid axis."""
    axes = {f: {k: sorted({p[k] for p in grid}) for k in (grid[0] if grid else {})} for f, grid in d3.pool_grids().items()}
    entries = [(e, "R*(L)" if v["config_id"] == sel["environments"][e]["selected"]["config_id"] else "family best", v)
               for e in d3.ENVS for v in sel["environments"][e]["family_best"].values()]
    entries.append(("pooled", "load-blind", sel["load_blind"]["selected"]))
    out = []
    for env, role, v in entries:
        for k, x in v["params"].items():
            ax = axes[v["method_id"]].get(k, [])
            if len(ax) > 1 and x in (ax[0], ax[-1]):
                bound = PARAMETER_BOUNDS.get((v["method_id"], k)) == x
                out.append({"environment": env, "role": role, "config_id": v["config_id"], "parameter": k, "value": x,
                            "edge": "parameter bound" if bound else ("lowest grid value" if x == ax[0] else "highest grid value")})
    return out


def write_markdown(res: dict) -> None:
    h = res["h1_dry_run"]
    ch = res["choices"]
    plan = read_json(d3.PLAN)
    L = ["# Development stage D3 of protocol 2.0.0", ""]
    L += ["Status: development only.",
          "These are development episodes, not confirmatory results.",
          f"All streams come from `{d3.VAL_SPLIT}` and `{d3.EVAL_SPLIT}` (new D3 namespaces), the natural `validation_long` "
          "of `configs/dev2.yaml` (checkpoint choice, as in D2) and the training namespace `dev_train_seed_<seed>`.",
          "No step generated, read or scored `confirm_test`, `confirm_ood_*`, `diagnostic_confirm` or any 2.0.0 split.",
          f"Plan: `plan.json` (sha256 `{res['plan_sha256']}`), written {plan['written_utc']}, before the first D3 result.",
          f"Endpoint: {res['endpoint']}.",
          "Intervals: two-way paired bootstrap over (training seed x episode), 5,000 draws, statistics seed 20260101.",
          f"Seeds 101 and 103; {d3.EVAL_EPISODES} evaluation streams and {d3.VAL_EPISODES} validation streams per environment.",
          "Raw numbers: `results.json`.", ""]
    verdict = "passes" if h["label"] == "passes" else f"does not pass ({h['label']})"
    L += ["## 1. H1 dry run", "", f"The H1 dry run {verdict}.",
          f"M = `{h['M']}`; R*(L) is the best configuration of the {res['configurations_searched']}-configuration in-memory rule pool "
          "on the validation streams of load L.", "",
          "| part | cell | R*(L) | M minus R*(L), pp [95% CI] | criterion | result |", "|---|---|---|---|---|---|"]
    for part in ("a", "b"):
        x = h[part]
        L.append(f"| ({part}) | {env_label(x['environment'])} | `{x['R_star']}` | {ci(x)} | {x['criterion']} | "
                 f"{'pass' if x['passes'] else 'fail'} |")
    sec = res["secondary"]
    L += ["", "Secondary (descriptive):", "",
          f"- Replication at {env_label('dev_load_k128_d128')}: {ci(sec['replication_k128_d128'])}.",
          *[f"- Scope limit at {env_label(d['environment'])} (predicted below 0): {ci(d)}." for d in sec["scope_limit_keys_per_dim_2"]],
          f"- Natural-load superiority (CI lower bound above 0): {ci(sec['natural_superiority'])}, "
          f"{'yes' if sec['natural_superiority']['passes'] else 'no'}.", ""]
    if h["label"] == "passes":
        L += [f"Both parts hold on these development episodes: M beats R*(L) by {h['a']['estimate_pp']:.2f} pp at K/d_k = 1 "
              f"and by {h['b']['estimate_pp']:.2f} pp at the natural load.", ""]
    L += ["## 2. Choice of M (validation only)", "",
          f"Score: seed-mean validation accuracy of `best.pt` pooled with equal weight over {', '.join(f'`{e}`' for e in ch['pooled_environments'])}.",
          "", "Trace rule (keep the challenger trace only if its 95% CI on this score is above 0):", "",
          "| recipe | with trace minus without, pp [95% CI] | decision |", "|---|---|---|"]
    for r, t in ch["trace_rule"].items():
        L.append(f"| `{r}` | {ci(t)} | {t['decision']} |")
    L += ["", "| candidate | pooled validation accuracy (%) | seed 101 | seed 103 | pooled NLL |", "|---|---|---|---|---|"]
    for a in ch["candidate_ranking"]:
        sc = ch["scores"][a]
        L.append(f"| `{a}`{' (M)' if a == ch['M'] else ''} | {100 * sc['accuracy']:.2f} | "
                 + " | ".join(f"{100 * v:.2f}" for v in sc["per_seed_accuracy"].values()) + f" | {sc['nll']:.4f} |")
    L += ["", f"Chosen by the same score: fixed mix `{ch['hyper_parameters']['fixed_mix']}`, generic learning rate "
          f"`{ch['hyper_parameters']['generic_lr']}`.", ""]
    L += ["## 3. Per load: M against the re-tuned rules", "",
          "Accuracy in %, evaluation streams, random keys. Delta in pp [95% CI]. Headroom: `oracle_prev_or_current` minus R*(L) on validation "
          "(privileged reference).", "",
          "| environment | K/d_k | M | R*(L) | R*(L) acc | M minus R*(L) | load-blind acc | M minus load-blind | headroom (val) | table_refute | Bayes |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["per_load"]:
        L.append(f"| {env_label(r['environment'])} | {r['keys_per_dim']:g} | {f2(r['M_pp'])} | `{r['R_star']}` | {f2(r['R_star_pp'])} | "
                 f"{ci(r['delta_vs_R_star'])} | {f2(r['load_blind_pp'])} | {ci(r['delta_vs_load_blind'])} | "
                 f"{ci(r['oracle_headroom_validation'])} | {f2(r['references_pp']['table_refute__h=9'])} | "
                 f"{f2(r['references_pp']['bayes_known_smoothed'])} |")
    lb = res["load_blind"]
    L += ["", f"Load-blind rule (one configuration for every load): `{lb['config_id']}`.",
          "Rule-equivalent cells (95% CI of M minus R*(L) inside [-2, 2] pp): "
          + (", ".join(f"`{r['environment']}`" for r in res["per_load"] if r["rule_equivalent"]) or "none") + ".", ""]
    L += ["All candidates for M against R*(L) (pp [95% CI]):", "",
          "| candidate | " + " | ".join(f"`{e}`" for e in d3.ENVS) + " |", "|---|" + "---|" * len(d3.ENVS)]
    for a in d3.CANDIDATES:
        cells = {d["environment"]: d for d in res["candidates_vs_R_star"] if d["a"] == a}
        if cells:
            L.append(f"| `{a}` | " + " | ".join(ci(cells[e]) if e in cells else "n/a" for e in d3.ENVS) + " |")
    fams = list(res["per_load"][0]["family_best"])
    L += ["", "## 4. Rule search", "",
          f"{res['configurations_searched']} configurations of {len(fams)} in-memory rule families per load, {res['rule_scores']} "
          "validation scores in total (references included).",
          "Best validation accuracy (%) of each family per load:", "",
          "| family | " + " | ".join(f"`{e}`" for e in d3.ENVS) + " |", "|---|" + "---|" * len(d3.ENVS)]
    for fam in fams:
        L.append(f"| `{fam}` | " + " | ".join(f2(r["family_best"][fam]["validation_pp"]) for r in res["per_load"]) + " |")
    L += ["", "Soft challenger (`dual_soft_challenger`) against the hard challenger (`dual_challenger_rule`), family bests:", "",
          "| environment | soft best | hard best | validation soft minus hard (pp) | evaluation soft minus hard, pp [95% CI] | family of R*(L) |",
          "|---|---|---|---|---|---|"]
    for r in res["soft_challenger"]:
        ev = r.get("eval_soft_minus_hard")
        L.append(f"| `{r['environment']}` | `{r['soft']}` | `{r['hard']}` | {r['validation_soft_minus_hard_pp']:+.2f} | "
                 f"{ci(ev) if ev else 'n/a'} | `{r['R_star_family']}` |")
    edges = [x for x in res["grid_edges"] if x["role"] != "family best" or x["environment"] in (d3.H1_PRIMARY, d3.H1_NATURAL)]
    L += ["", "Selected rules with a parameter at an edge of its D3 grid (R*(L), load-blind, and family bests of the two H1 cells; "
          "all edges are in `results.json`):", "", "| environment | role | configuration | parameter | value | edge |", "|---|---|---|---|---|---|"]
    L += [f"| `{x['environment']}` | {x['role']} | `{x['config_id']}` | {x['parameter']} | {x['value']:g} | {x['edge']} |" for x in edges]
    L += ["", "## 5. Orthogonal keys", "", "| environment | M minus R*(L), random | M minus R*(L), orthogonal | interaction (orthogonal minus random) |",
          "|---|---|---|---|"]
    for r in res["orthogonal"]:
        L.append(f"| {env_label(r['environment'])} | {ci(r['delta_random'])} | {ci(r['delta_orthogonal'])} | {ci(r['interaction'])} |")
    L += ["", "## 6. Delay, censoring and retention (natural targeted suite)", "",
          "| controller | temporary retention (%) | restricted mean delay | censored (%) | D16 retention (%) |", "|---|---|---|---|---|"]
    for arm, f in sorted(res["frontier"].items()):
        L.append(f"| `{arm}` | {f['temporary_retention_pp']:.2f} | {f['restricted_mean_delay']:.2f} | {f['censoring_pp']:.2f} | "
                 f"{f['D16_retention_pp']:.2f} |")
    L += ["", "## 7. Budget-matched controls (2,048 updates unless named)", "", "| a | b | environment | keys | a minus b, pp [95% CI] |",
          "|---|---|---|---|---|"]
    for d in res["controls"]:
        L.append(f"| `{d['a']}` | `{d['b']}` | `{d['environment']}` | {d['keys']} | {ci(d)} |")
    L += ["", "Generic two-bank baseline, accuracy (%) per load:", "", "| arm | " + " | ".join(f"`{e}`" for e in d3.ENVS) + " |",
          "|---|" + "---|" * len(d3.ENVS)]
    for a, row in res["generic"].items():
        L.append(f"| `{a}` | " + " | ".join(f2(row[e]) for e in d3.ENVS) + " |")
    b = res["budget"]
    L += ["", "## 8. Budget", "",
          "Events per run (batch 16): scored events = updates x segment length x 16; warm-up events = updates x unscored burn-in x 16.",
          "Core-hours: sacct `ElapsedRaw x AllocCPUS` of the D3 training task; reused D2 arms show the D2 summary wall time.", "",
          "| arm | seed | stage | updates | scored events | warm-up events | core-hours | best validation_long step | best at last check |",
          "|---|---|---|---|---|---|---|---|---|"]
    for u in sorted(b["units"], key=lambda u: (u["arm"], u["seed"])):
        hours = u["core_hours"] if u["core_hours"] is not None else u["wall_hours_summary"]
        L.append(f"| `{u['arm']}` | {u['seed']} | {u['stage']} | {u['optimizer_updates']} | {u['scored_events']:,} | {u['warm_up_events']:,} | "
                 f"{f2(hours)}{'' if u['core_hours'] is not None else ' (D2 wall)'} | {u['best_val_long_step']} | {'yes' if u['best_at_last_check'] else 'no'} |")
    if b["stages_core_hours"]:
        L += ["", "| stage | measured core-hours |", "|---|---|"]
        L += [f"| {k} | {v:.2f} |" for k, v in b["stages_core_hours"].items()]
        L += [f"| total | {b['total_core_hours']:.2f} |"]
    m_last = [u for u in b["units"] if u["arm"] == h["M"] and u["best_at_last_check"]]
    L += ["", "## 9. Limits", "",
          "- Two training seeds (101, 103); the intervals do not cover seed-to-seed spread beyond these two.",
          f"- M was chosen among {len(ch['candidates'])} candidates and R*(L) among {res['configurations_searched']} configurations on "
          "validation streams; the evaluation streams were not used for any choice, but they are development streams of one master seed.",
          f"- The best `validation_long` step of M was the last check (2,048 updates) for {len(m_last)} of 2 seeds, so M may still "
          "gain with more updates; the budget-matched controls share this limit (section 8).",
          "- Learned checkpoints were chosen on the natural `validation_long` of `configs/dev2.yaml` (8 streams), as in D2. "
          "These streams are the first 8 of the 16 `validation_long` streams of the 1.1.0 confirm configuration (same master seed). "
          "The code does not class them as protected, and the pilot, D1 and D2 used them in the same way; the 2.0.0 confirm needs "
          "new validation streams.",
          "- Some selected rules sit at a grid edge (section 4); a wider grid could raise R*(L), mainly the soft-challenger "
          "background gain b and the challenger cold cut.",
          "- At K/d_k = 2 every natural-trained gate is far below the re-tuned `dual_novelty`; the load-mixed arms close most of "
          "that gap but lose about 0.5 to 1 pp at the natural load.", ""]
    L += ["## 10. Reproduction", "", "```",
          "python scripts/dev2/d3.py plan",
          "bash scripts/dev2/d3_submit.sh            # on Della: tune, train, select, eval-rules, eval-learned",
          "python scripts/dev2/d3.py cost --jobs <ids>  # on Della",
          "python scripts/dev2/d3_analyze.py", "```", ""]
    (d3.D3 / "results.md").write_text("\n".join(L))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    plan_sha = d3.plan_sha256()
    sel = read_json(d3.RULE_SELECTION)
    if sel["plan_sha256"] != plan_sha:
        raise RuntimeError("rule_selection.json was made under another plan")
    val = learned_validation()
    chosen = choices(val)
    M = chosen["M"]
    rows = rows_of("eval", d3.RAW)
    ids = eval_ids(rows)
    acc = accuracy_table(rows, ids)
    rstar = {e: sel["environments"][e]["selected"]["config_id"] for e in d3.ENVS}
    blind = sel["load_blind"]["selected"]["config_id"]
    tune = d3.tune_rows()
    tune_index = rule_validation(tune)

    deltas = [delta(rows, ids, M, rstar[e], e) for e in d3.ENVS]
    blind_deltas = [delta(rows, ids, M, blind, e) for e in d3.ENVS]
    candidates_vs_rstar = [delta(rows, ids, a, rstar[e], e) for a in d3.CANDIDATES for e in d3.ENVS if a in acc]
    per_load = []
    for e, dl, db in zip(d3.ENVS, deltas, blind_deltas):
        fam = sel["environments"][e]["family_best"]
        per_load.append({
            "environment": e, **environments_meta()[e], "M_pp": acc[M][e], "R_star": rstar[e], "R_star_pp": acc[rstar[e]][e],
            "R_star_validation_pp": pp(sel["environments"][e]["selected"]["stable_accuracy_macro"]),
            "load_blind_pp": acc[blind][e], "delta_vs_R_star": dl, "delta_vs_load_blind": db,
            "family_best": {f: {"config_id": v["config_id"], "validation_pp": pp(v["stable_accuracy_macro"]),
                                "eval_pp": acc.get(v["config_id"], {}).get(e)} for f, v in fam.items()},
            "references_pp": {r: acc.get(r, {}).get(e) for r in ("table_refute__h=9", "bayes_known_smoothed", "oracle_prev_or_current",
                                                                 "oracle_persistence")},
            "oracle_headroom_validation": headroom(tune_index, e, rstar[e]),
            "rule_equivalent": -2.0 <= dl["ci_pp"][0] and dl["ci_pp"][1] <= 2.0,
        })
    orth = []
    for e in d3.ORTHOGONAL_ENVS:
        orth.append({"environment": e, "delta_orthogonal": delta(rows, ids, M, rstar[e], e, "orthogonal"),
                     "delta_random": delta(rows, ids, M, rstar[e], e), "interaction": interaction(rows, ids, M, rstar[e], e)})
    # Soft challenger against the hard challenger: family bests per load.
    soft = []
    for e in d3.ENVS:
        fam = sel["environments"][e]["family_best"]
        s, h = fam["dual_soft_challenger"], fam["dual_challenger_rule"]
        entry = {"environment": e, "soft": s["config_id"], "hard": h["config_id"],
                 "validation_soft_minus_hard_pp": pp(s["stable_accuracy_macro"] - h["stable_accuracy_macro"]),
                 "R_star_family": sel["environments"][e]["selected"]["method_id"]}
        if s["config_id"] in acc and h["config_id"] in acc:
            entry["eval_soft_minus_hard"] = delta(rows, ids, s["config_id"], h["config_id"], e)
        soft.append(entry)
    # Budget-matched controls (natural and the H1 primary cell).
    bs = "burnin_steps"
    hyper = chosen["hyper_parameters"]
    control_pairs = [
        (f"{bs}/sediment_denoised", f"{bs}/sediment_denoised_nofeat"), (f"{bs}/sediment_denoised", f"{bs}/sediment_denoised_nocleanup"),
        (f"{bs}/sediment_denoised", f"{bs}/sediment_denoised_notrace"), (f"{bs}/sediment_twopath", f"{bs}/sediment_twopath_nomix"),
        *[(f"{bs}/sediment_twopath", a) for a in d3.HYPER_CHOICES["fixed_mix"]],
        (f"{bs}/sediment_denoised", f"{bs}/sediment_twopath"), (f"{bs}/sediment_twopath", "tbptt/sediment_twopath"),
        (M, hyper["generic_lr"]), (M, f"{bs}/dual_trainable_constant"),
        *[(f"loadmix_steps/{m}", f"{bs}/{m}") for m in ("sediment_twopath", "sediment_denoised", "sediment_denoised_notrace")],
    ]
    controls = []
    for a, b in control_pairs:
        if a in acc and b in acc and a != b:
            for e, keys in ((d3.NATURAL, "random"), (d3.NATURAL, "orthogonal"), (d3.H1_PRIMARY, "random")):
                controls.append(delta(rows, ids, a, b, e, keys))
    generic = {a: {e: acc[a].get(e) for e in d3.ENVS} for a in d3.HYPER_CHOICES["generic_lr"] if a in acc}
    front = frontier_table(d3.RAW)
    training = training_rows()
    cost = read_json(d3.D3 / "cost.json") if (d3.D3 / "cost.json").exists() else None
    jobs = read_json(d3.D3 / "jobs.json") if (d3.D3 / "jobs.json").exists() else None
    results = {
        "stage": "protocol 2.0.0 development stage D3 (development episodes only; not a confirmatory result)",
        "plan_sha256": plan_sha, "endpoint": read_json(d3.PLAN)["content"]["endpoint"],
        "configurations_searched": sel["configurations"], "rule_scores": len(tune),
        "choices": chosen, "h1_dry_run": h1(rows, ids, M, rstar),
        "secondary": {"replication_k128_d128": deltas[d3.ENVS.index("dev_load_k128_d128")],
                      "scope_limit_keys_per_dim_2": [d for d in deltas if environments_meta()[d["environment"]]["keys_per_dim"] == 2],
                      "natural_superiority": {**deltas[0], "passes": deltas[0]["ci_pp"][0] > 0}},
        "per_load": per_load, "candidates_vs_R_star": candidates_vs_rstar, "orthogonal": orth, "soft_challenger": soft,
        "load_blind": sel["load_blind"]["selected"], "accuracy_pp": acc, "controls": controls, "generic": generic,
        "frontier": front, "training": training, "budget": budget(training, cost, jobs),
        "episodes": {e: len(v) for e, v in ids.items()}, "grid_edges": grid_edges(sel),
    }
    (d3.D3 / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True))
    write_markdown(results)
    plot_load(acc, M, rstar, blind)
    plot_delta(deltas, blind_deltas)
    plot_frontier(front, [a for a in d3.CANDIDATES if a in front] + [M] * (M not in d3.CANDIDATES),
                  [rstar[d3.NATURAL], blind, "table_refute__h=9", "bayes_known_smoothed"])
    print(json.dumps({"M": M, "h1": results["h1_dry_run"]["label"], "a": results["h1_dry_run"]["a"]["estimate_pp"],
                      "b": results["h1_dry_run"]["b"]["estimate_pp"]}))


if __name__ == "__main__":
    main()
