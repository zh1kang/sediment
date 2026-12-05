"""Tables, bootstrap contrasts and figures of development stage D2 from its raw units.

    python scripts/dev2/d2_analyze.py

Reads ``artifacts/dev-2.0.0/d2`` (``raw/``, ``models/``, ``selection.json``,
``profile.json``, ``cost.json``); writes ``d2/results.json``, ``d2/variants.json`` and
``d2/figures/*.png``, and merges the D2 rows into ``artifacts/dev-2.0.0/variants.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze import INK, MUTED, SERIES, pp, style
from common import KEY_CONDITIONS, LOAD_ENVIRONMENTS, NATURAL_SPLITS, OUT, read_jsonl
from d2 import D2, DENOISED, FIX_MIXES, MODELS, RAW, SEEDS, SELECTION

from sediment.statistics import EpisodeMatrix, paired_bootstrap

FIG = D2 / "figures"
ENDPOINT = dict(stratum="final_quarter_stable", metric_name="accuracy", horizon=16_384)
CHALLENGER = "dual_challenger_rule__h=9"
NOVELTY = "dual_novelty__g_hi=0.2__g_lo=0.03"
LOAD_RULES = (CHALLENGER, NOVELTY, "dual_twopath_rule__h=9", "dual_challenger_nocount")


def rows_of(task: str, raw: Path = RAW) -> list[dict]:
    out = []
    for path in sorted((raw / task).rglob("*.jsonl")):
        out += read_jsonl(path)
    return out


def matrix(rows, arm: str, eids, **match) -> EpisodeMatrix:
    sel = [r for r in rows if r["arm"] == arm and all(r.get(k) == v for k, v in match.items())]
    seeds = sorted({r["seed"] for r in sel}, key=lambda s: (s is not None, s or 0))
    return EpisodeMatrix.from_records(sel, episode_ids=eids, seeds=seeds or [None], label=arm, **ENDPOINT)


def diff(a: EpisodeMatrix, b: EpisodeMatrix) -> dict:
    """``a - b`` in pp, two-way paired bootstrap (a deterministic ``a`` against a learned
    ``b`` is computed as ``-(b - a)``)."""
    flip = a.seeds == (None,) and b.seeds != (None,)
    res = paired_bootstrap(b, a) if flip else paired_bootstrap(a, b)
    est, lo, hi = res.estimate_pp, *res.ci_pp
    if flip:
        est, lo, hi = -est, -hi, -lo
    return {"a": a.label, "b": b.label, "estimate_pp": est, "ci_pp": [lo, hi], "pairing": res.pairing,
            "valid_episodes": res.valid_episodes}


def mean_ci(m: EpisodeMatrix) -> dict:
    res = paired_bootstrap(m)
    return {"mean_pp": res.estimate_pp, "ci_pp": list(res.ci_pp)}


# ---------------------------------------------------------------------------
# Training records
# ---------------------------------------------------------------------------


def training_table(models: Path = MODELS) -> list[dict]:
    out = []
    for summary in sorted(models.glob("*/*/seed_*/summary.json")):
        s = json.loads(summary.read_text())
        val = read_jsonl(summary.parent / "validation_metrics.jsonl")
        best = max(val, key=lambda r: (r["val_long_stable_accuracy_macro"], -r["step"]))
        nll = min(val, key=lambda r: (r["val512_stable_nll_macro"], r["step"]))
        out.append({
            "arm": s["arm"], "seed": s["seed"], "method_id": s["method_id"], "config_id": s["config_id"], "recipe": s["recipe"]["name"],
            "parameters": s["parameters"], "steps": s["steps"], "training_events_per_stream": s["training_events_per_stream"],
            "wall_s": (s.get("provenance") or {}).get("wall_s"),
            "best_val_long_step": best["step"], "best_val_long_accuracy_pp": pp(best["val_long_stable_accuracy_macro"]),
            "nll512_step": nll["step"], "nll512_val_long_accuracy_pp": pp(nll["val_long_stable_accuracy_macro"]),
            "final_val_long_accuracy_pp": pp(val[-1]["val_long_stable_accuracy_macro"]),
            "val_long_curve_pp": [[r["step"], pp(r["val_long_stable_accuracy_macro"])] for r in val],
        })
    return out


# ---------------------------------------------------------------------------
# Natural streams, frontier, load
# ---------------------------------------------------------------------------


def natural_table(rows) -> tuple[dict, dict]:
    ids = {split: sorted({r["episode_id"] for r in rows if r["split"] == split}) for split in NATURAL_SPLITS}
    ids["pooled"] = ids["pilot_eval"] + ids["diagnostic_dev"]
    table = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        entry = {}
        for scope, eids in ids.items():
            for keys in KEY_CONDITIONS:
                m = matrix(rows, arm, eids, keys=keys)
                entry[f"{scope}/{keys}"] = pp(m.macro_mean())
                entry[f"{scope}/{keys}/per_seed"] = {str(s): pp(v) for s, v in m.per_seed_macro().items()}
        table[arm] = entry
    return table, ids


def frontier_table(raw: Path = RAW) -> dict:
    per_arm: dict[str, list[dict]] = {}
    for path in sorted((raw / "frontier").glob("*.json")):
        u = json.loads(path.read_text())
        t = u["targeted"]
        per_arm.setdefault(u["arm"], []).append({
            "seed": u["seed"], "temporary_retention_pp": pp(t["h2_temporary_retention"]),
            "restricted_mean_delay": t["delay_pooled"]["restricted_mean_delay"],
            "censoring_pp": pp(t["delay_pooled"]["censoring_fraction"]), "D16_retention_pp": pp(t["out_of_range_D16"]),
        })
    out = {}
    for arm, rs in per_arm.items():
        keys = ("temporary_retention_pp", "restricted_mean_delay", "censoring_pp", "D16_retention_pp")
        out[arm] = {**{k: sum(r[k] for r in rs) / len(rs) for k in keys}, "per_seed": rs}
    return out


def load_table(rows) -> tuple[dict, dict]:
    ids = {env: sorted({r["episode_id"] for r in rows if r["environment"] == env}) for env in LOAD_ENVIRONMENTS}
    table: dict[str, dict] = {}
    meta = {}
    for env in LOAD_ENVIRONMENTS:
        sub = [r for r in rows if r["environment"] == env]
        if not sub:
            continue
        meta[env] = {"K": sub[0]["K"], "d_k": sub[0]["d_k"], "keys_per_dim": sub[0]["K"] / sub[0]["d_k"]}
        for arm in dict.fromkeys(r["arm"] for r in sub):
            m = matrix(sub, arm, ids[env])
            table.setdefault(arm, {})[env] = pp(m.macro_mean())
    return table, {"ids": ids, "meta": meta}


# ---------------------------------------------------------------------------
# Contrasts
# ---------------------------------------------------------------------------


def contrasts(rows, ids, load_rows, load_info, load_acc, selected: dict) -> dict:
    arms = set(r["arm"] for r in rows)
    learned = sorted({r["arm"] for r in rows if r.get("recipe")})
    out: dict[str, list] = {}

    def add(group: str, a: str, b: str, scopes=("pooled",)) -> None:
        if a not in arms or b not in arms:
            return
        for scope in scopes:
            for keys in KEY_CONDITIONS:
                d = diff(matrix(rows, a, ids[scope], keys=keys), matrix(rows, b, ids[scope], keys=keys))
                out.setdefault(group, []).append({**d, "scope": f"{scope}/{keys}"})

    for a in learned:
        add("learned_minus_challenger", a, CHALLENGER, scopes=("pooled", "pilot_eval", "diagnostic_dev"))
    for r in ("tbptt", "full512", "kmix", "burnin", "burnin_steps"):
        add("B_recipe_minus_tbptt", f"{r}/sediment_twopath", "tbptt/sediment_twopath")
        add("B_recipe_minus_full512", f"{r}/sediment_twopath", "full512/sediment_twopath")
    R = selected.get("recipe")
    if R:
        twopath = f"{R}/sediment_twopath"
        for name in ["sediment_twopath_nomix"] + [f"sediment_twopath_fixmix__mix={m:g}" for m in FIX_MIXES]:
            add("A_fixed_mix_minus_learned_mix", f"{R}/{name}", twopath)
        add("C_denoised_minus_twopath", f"{R}/sediment_denoised", twopath)
        for abl in DENOISED[1:]:
            add("C_denoised_minus_ablation", f"{R}/sediment_denoised", f"{R}/{abl}")
        add("E_generic_minus_twopath", f"{R}/generic_twobank", twopath)
        add("E_generic_minus_denoised", f"{R}/generic_twobank", f"{R}/sediment_denoised")
    for a in [x for x in learned if x.startswith("loadmix/")]:
        base = a.replace("loadmix/", f"{R}/")
        add("D_loadmix_minus_selected_recipe_ID", a, base)
    # Per load: learned minus the best non-privileged rule of that load (chosen in hindsight).
    per_load = []
    load_learned = sorted({r["arm"] for r in load_rows if r.get("recipe")})
    for env, eids in load_info["ids"].items():
        sub = [r for r in load_rows if r["environment"] == env]
        if not sub:
            continue
        rules = [x for x in LOAD_RULES if x in load_acc and env in load_acc[x]]
        best_rule = max(rules, key=lambda x: load_acc[x][env])
        for a in load_learned:
            for b in sorted({best_rule, CHALLENGER, NOVELTY}):
                d = diff(matrix(sub, a, eids), matrix(sub, b, eids))
                per_load.append({**d, "environment": env, **load_info["meta"][env], "b_is_best_rule": b == best_rule})
    out["D_per_load_learned_minus_rule"] = per_load
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)


def plot_lambda(rows, ids, R: str) -> None:
    pts = [(0.0, f"{R}/sediment_twopath_nomix")] + [(m, f"{R}/sediment_twopath_fixmix__mix={m:g}") for m in FIX_MIXES]
    present = {r["arm"] for r in rows}
    pts = [(x, a) for x, a in pts if a in present]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=160)
    for i, keys in enumerate(KEY_CONDITIONS):
        stats = [mean_ci(matrix(rows, a, ids["pooled"], keys=keys)) for _, a in pts]
        xs = [x for x, _ in pts]
        ax.errorbar(xs, [s["mean_pp"] for s in stats], yerr=[[s["mean_pp"] - s["ci_pp"][0] for s in stats],
                    [s["ci_pp"][1] - s["mean_pp"] for s in stats]], color=SERIES[i], lw=2, marker="o", ms=5, capsize=3,
                    label=f"fixed mix, {keys} keys")
        learned = f"{R}/sediment_twopath"
        if learned in present:
            ax.axhline(pp(matrix(rows, learned, ids["pooled"], keys=keys).macro_mean()), color=SERIES[i], lw=1, ls="--",
                       label=f"learned mix a, {keys} keys")
        ax.axhline(pp(matrix(rows, CHALLENGER, ids["pooled"], keys=keys).macro_mean()), color=INK if i else MUTED, lw=1, ls=":",
                   label=f"dual_challenger_rule h=9, {keys} keys")
    ax.set_xlabel("fixed source mix lambda (0 = nomix)", color=INK)
    ax.set_ylabel("final-quarter stable accuracy (%), 48 streams", color=INK)
    ax.set_title(f"Arm A: learned g with fixed mix ({R} recipe, seeds 101, 103)", fontsize=9.5, color=INK, loc="left")
    style(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    save(fig, "lambda_curve.png")


def plot_load(load_acc, load_info, learned_arms: list[str]) -> None:
    refs = [(CHALLENGER, "dual_challenger_rule h=9", MUTED, "s", "-"), (NOVELTY, "dual_novelty (0.2, 0.03)", MUTED, "^", "-"),
            ("table_refute__h=9", "table_refute h=9 (exact keys)", INK, "v", "--"), ("bayes_known_smoothed", "Bayes (known model)", INK, "*", "--"),
            ("oracle_prev_or_current", "oracle prev-or-current (privileged)", INK, "P", ":")]
    lines = [(a, a, SERIES[i % len(SERIES)], "o", "-") for i, a in enumerate(learned_arms)] + refs
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), dpi=160, sharey=True)
    for ax, d in zip(axes, (64, 128)):
        envs = sorted((e for e, m in load_info["meta"].items() if m["d_k"] == d), key=lambda e: load_info["meta"][e]["K"])
        for arm, label, color, marker, ls in lines:
            if arm not in load_acc:
                continue
            xs = [load_info["meta"][e]["keys_per_dim"] for e in envs if e in load_acc[arm]]
            ys = [load_acc[arm][e] for e in envs if e in load_acc[arm]]
            ax.plot(xs, ys, color=color, ls=ls, marker=marker, ms=5, lw=2 if ls == "-" and color not in (INK, MUTED) else 1.2, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
        ax.set_xlabel("keys per key dimension K / d_k", color=INK)
        ax.set_title(f"d_k = {d}", fontsize=9, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("final-quarter stable accuracy (%)", color=INK)
    axes[1].legend(fontsize=6, frameon=False, loc="lower left")
    save(fig, "load_sweep.png")


def plot_frontier(front: dict, learned_arms: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=160)
    for i, arm in enumerate(learned_arms):
        if arm in front:
            f = front[arm]
            ax.scatter([f["restricted_mean_delay"]], [f["temporary_retention_pp"]], s=36, color=SERIES[i % len(SERIES)], marker="D",
                       edgecolor="white", linewidth=0.8, label=arm, zorder=3)
    for arm, marker in ((CHALLENGER, "s"), (NOVELTY, "^"), ("table_refute__h=9", "v"), ("bayes_known_smoothed", "*")):
        if arm in front:
            f = front[arm]
            ax.scatter([f["restricted_mean_delay"]], [f["temporary_retention_pp"]], s=50, color=INK, marker=marker, label=arm, zorder=4)
    ax.set_xlabel("restricted mean adaptation delay (observations, censored at 16)", color=INK)
    ax.set_ylabel("temporary retention, 12 H2 cells (%)", color=INK)
    ax.set_title("Retention against delay, diagnostic_dev targeted suite (mean of seeds)", fontsize=9.5, color=INK, loc="left")
    style(ax)
    ax.legend(fontsize=5.5, frameon=False, loc="lower right", ncol=2)
    save(fig, "frontier.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def variant_rows(nat, front, load_acc, training) -> list[dict]:
    out = []
    for arm in sorted(a for a in nat if "/" in a):
        recipe, cid = arm.split("/", 1)
        tr = [t for t in training if t["arm"] == arm]
        out.append({
            "variant": arm, "kind": "D2 trained arm", "recipe": recipe, "config_id": cid, "seeds": sorted(t["seed"] for t in tr),
            "endpoint": "pooled pilot_eval + diagnostic_dev (48 x 16,384), final-quarter episode-macro stable accuracy",
            "random": nat[arm]["pooled/random"], "orthogonal": nat[arm]["pooled/orthogonal"],
            "validation_long_best_pp": [t["best_val_long_accuracy_pp"] for t in tr],
            "temporary_retention_pp": front.get(arm, {}).get("temporary_retention_pp"),
            "restricted_mean_delay": front.get(arm, {}).get("restricted_mean_delay"),
            "censoring_pp": front.get(arm, {}).get("censoring_pp"), "load_pp": load_acc.get(arm, {}),
            "parameters": tr[0]["parameters"] if tr else None,
        })
    return out


def main() -> None:
    selected = json.loads(SELECTION.read_text()) if SELECTION.exists() else {}
    nat_rows, load_rows = rows_of("bottleneck"), rows_of("load")
    nat, ids = natural_table(nat_rows)
    front = frontier_table()
    load_acc, load_info = load_table(load_rows)
    training = training_table()
    learned_arms = sorted(a for a in nat if "/" in a)
    results = {
        "stage": "protocol 2.0.0 development stage D2 (development splits only)",
        "endpoint": "final-quarter (events [12288, 16384)) episode-macro stable-query accuracy, horizon 16,384",
        "bootstrap": "two-way paired bootstrap over (training seed x episode), 5,000 draws, statistics seed 20260101",
        "seeds": list(SEEDS), "selection": selected,
        "profile": json.loads((D2 / "profile.json").read_text()) if (D2 / "profile.json").exists() else None,
        "cost": json.loads((D2 / "cost.json").read_text()) if (D2 / "cost.json").exists() else None,
        "training": training, "natural": nat, "episodes": {k: len(v) for k, v in ids.items()}, "frontier": front,
        "load": {"accuracy_pp": load_acc, "environments": load_info["meta"]},
        "contrasts": contrasts(nat_rows, ids, load_rows, load_info, load_acc, selected),
    }
    (D2 / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True))
    rows = variant_rows(nat, front, load_acc, training)
    (D2 / "variants.json").write_text(json.dumps(rows, indent=1))
    merged = [r for r in json.loads((OUT / "variants.json").read_text()) if not str(r.get("kind", "")).startswith("D2")] + rows
    (OUT / "variants.json").write_text(json.dumps(merged, indent=1))
    if selected.get("recipe"):
        plot_lambda(nat_rows, ids, selected["recipe"])
    load_arms = [a for a in learned_arms if a.startswith("loadmix/") or a in
                 (f"{selected.get('recipe')}/sediment_twopath", f"{selected.get('recipe')}/sediment_denoised", f"{selected.get('recipe')}/generic_twobank")]
    plot_load(load_acc, load_info, load_arms)
    plot_frontier(front, learned_arms)
    print("wrote", D2 / "results.json")


if __name__ == "__main__":
    main()
