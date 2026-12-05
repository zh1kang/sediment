"""Tables, bootstrap differences and figures of development stage D1 from the raw units.

    python scripts/dev2/analyze.py

Reads ``artifacts/dev-2.0.0/raw`` and ``baselines/tuning.json``; writes ``results.json``,
``variants.json`` (with the D2 rows of ``d2/variants.json``, if present) and
``figures/*.png``. ``results.md`` is written by hand from ``results.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import (
    KEY_CONDITIONS,
    LOAD_ENVIRONMENTS,
    NATURAL_SPLITS,
    OUT,
    RAW,
    TUNING,
    read_jsonl,
)

from sediment.models import MODEL_ROSTER
from sediment.statistics import EpisodeMatrix, paired_bootstrap

FIG = OUT / "figures"
ENDPOINT = dict(stratum="final_quarter_stable", metric_name="accuracy", horizon=16_384)
# Categorical slots of the reference palette (fixed order) and neutral references.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def pp(x):
    return None if x is None else 100.0 * x


# ---------------------------------------------------------------------------
# Natural-stream matrices
# ---------------------------------------------------------------------------


def group_of(record) -> str:
    return record["config_id"]


def load_natural(task: str) -> list[dict]:
    rows = []
    for path in sorted((RAW / task).rglob("*.jsonl")):
        rows += read_jsonl(path)
    return rows


def matrix(rows, cid: str, *, episode_ids, **match) -> EpisodeMatrix:
    sel = [r for r in rows if r["config_id"] == cid and all(r.get(k) == v for k, v in match.items())]
    seeds = sorted({r["seed"] for r in sel}, key=lambda s: (s is not None, s or 0))
    return EpisodeMatrix.from_records(sel, episode_ids=episode_ids, seeds=seeds, label=cid, **ENDPOINT)


def diff(a: EpisodeMatrix, b: EpisodeMatrix) -> dict:
    """``a - b`` in pp with the two-way paired bootstrap. A deterministic minus a learned
    matrix is computed as ``-(b - a)`` (the bootstrap is symmetric in the pair)."""
    flip = a.seeds == (None,) and b.seeds != (None,)
    res = paired_bootstrap(b, a) if flip else paired_bootstrap(a, b)
    est, lo, hi = res.estimate_pp, *res.ci_pp
    if flip:
        est, lo, hi = -est, -hi, -lo
    return {"a": a.label, "b": b.label, "estimate_pp": est, "ci_pp": [lo, hi], "pairing": res.pairing,
            "valid_episodes": res.valid_episodes, "seeds": [s for s in (b if flip else a).seeds]}


def bottleneck(challenger: str) -> dict:
    rows = load_natural("bottleneck")
    ids = {split: sorted({r["episode_id"] for r in rows if r["split"] == split}) for split in NATURAL_SPLITS}
    ids["pooled"] = ids["pilot_eval"] + ids["diagnostic_dev"]
    controllers = list(dict.fromkeys(r["config_id"] for r in rows))
    table = {}
    for cid in controllers:
        entry = {}
        for scope, eids in ids.items():
            for keys in KEY_CONDITIONS:
                m = matrix(rows, cid, episode_ids=eids, keys=keys)
                entry[f"{scope}/{keys}"] = pp(m.macro_mean())
                entry[f"{scope}/{keys}/per_seed"] = {s: pp(v) for s, v in m.per_seed_macro().items()}
            orth = matrix(rows, cid, episode_ids=eids, keys="orthogonal")
            rand = matrix(rows, cid, episode_ids=eids, keys="random")
            entry[f"{scope}/orthogonal_minus_random"] = diff(orth, rand)
        table[cid] = entry
    learned = "sediment_twopath"
    pairs = [
        (learned, challenger), (learned, "dual_challenger_nocount"), (learned, "dual_twopath_rule__h=9"),
        (learned, "dual_novelty__g_hi=0.2__g_lo=0.03"), (challenger, "dual_twopath_rule__h=9"),
        ("oracle_prev_or_current", learned), ("oracle_persistence", learned), ("oracle_prev_or_current", challenger),
        ("bayes_known_smoothed", challenger), ("table_refute__h=9", challenger), ("oracle_prev_or_current", "bayes_known_smoothed"),
    ]
    differences = {}
    for scope, eids in ids.items():
        for keys in KEY_CONDITIONS:
            differences[f"{scope}/{keys}"] = [
                diff(matrix(rows, a, episode_ids=eids, keys=keys), matrix(rows, b, episode_ids=eids, keys=keys)) for a, b in pairs
            ]
    return {"episodes": {k: len(v) for k, v in ids.items()}, "controllers": controllers, "accuracy_pp": table,
            "differences": differences}


# ---------------------------------------------------------------------------
# Frontier
# ---------------------------------------------------------------------------

FRONTIER_FAMILIES = [
    ("dual_fixed", "dual_fixed grid"),
    ("dual_novelty", "dual_novelty grid"),
    ("dual_twopath_rule", "dual_twopath_rule h"),
    ("dual_challenger", "dual_challenger_rule h"),
    ("table_refute", "table_refute h"),
    ("learned", "learned checkpoints"),
]


def frontier_family(row) -> str:
    m = row["method_id"]
    if MODEL_ROSTER[m].learned:
        return "learned"
    if m.startswith("dual_challenger"):
        return "dual_challenger"
    return m


def pareto(points: list[tuple[float, float]]) -> list[bool]:
    """Non-dominated points: lower delay and higher retention are better."""
    return [not any((d2 <= d and r2 >= r) and (d2 < d or r2 > r) for d2, r2 in points) for d, r in points]


def frontier() -> dict:
    rows = []
    for path in sorted((RAW / "frontier").glob("*.json")):
        u = json.loads(path.read_text())
        t = u["targeted"]
        rows.append({
            "controller": u["controller"], "method_id": u["method_id"], "config_id": u["config_id"], "seed": u["seed"],
            "family": None, "temporary_retention_pp": pp(t["h2_temporary_retention"]),
            "restricted_mean_delay": t["delay_pooled"]["restricted_mean_delay"],
            "censoring_fraction": t["delay_pooled"]["censoring_fraction"],
            "out_of_range_D16_retention_pp": pp(t["out_of_range_D16"]),
            "delay_by_distractor_count": {k: v["restricted_mean_delay"] for k, v in t["delay_by_distractor_count"].items()},
            "censoring_by_distractor_count": {k: v["censoring_fraction"] for k, v in t["delay_by_distractor_count"].items()},
            "privileged": MODEL_ROSTER[u["method_id"]].privileged,
        })
        rows[-1]["family"] = frontier_family(rows[-1])
    public = [r for r in rows if not r["privileged"] and r["method_id"] != "bayes_known_smoothed"]
    flags = pareto([(r["restricted_mean_delay"], r["temporary_retention_pp"]) for r in public])
    for r, f in zip(public, flags):
        r["pareto_public"] = f
    plot_frontier(rows)
    return {"rows": rows, "cells": "H2 retention: mean over D in {1, 2, 4, 8} x distractors {0, 8, 32}; delay pooled over all 15 cells",
            "cases_per_cell": 128}


def plot_frontier(rows) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=160)
    for i, (fam, label) in enumerate(FRONTIER_FAMILIES):
        pts = sorted((r for r in rows if r["family"] == fam), key=lambda r: r["restricted_mean_delay"])
        if not pts:
            continue
        marker = "o" if fam != "learned" else "D"
        ax.scatter([r["restricted_mean_delay"] for r in pts], [r["temporary_retention_pp"] for r in pts], s=26, marker=marker,
                   color=SERIES[i], edgecolor="white", linewidth=0.8, label=label, zorder=3)
    refs = {"bayes_known_smoothed": ("Bayes (known model)", "*"), "oracle_prev_or_current": ("oracle prev-or-current (privileged)", "P"),
            "oracle_persistence": ("oracle persistence (privileged)", "X")}
    for r in rows:
        if r["method_id"] in refs:
            name, marker = refs[r["method_id"]]
            ax.scatter([r["restricted_mean_delay"]], [r["temporary_retention_pp"]], s=70, marker=marker, color=INK, zorder=4, label=name)
    front = sorted((r for r in rows if r.get("pareto_public")), key=lambda r: r["restricted_mean_delay"])
    ax.plot([r["restricted_mean_delay"] for r in front], [r["temporary_retention_pp"] for r in front], color=MUTED, lw=1, ls="--",
            zorder=2, label="public Pareto front")
    notes = {  # controller -> (label, text offset in points)
        "dual_challenger_rule__h=9": ("challenger h=9", (-14, -22)),
        "dual_twopath_rule__h=9": ("twopath rule h=9", (2, 10)),
        "sediment_twopath@11": ("sediment_twopath (seeds 11, 23)", (-60, -24)),
        "dual_novelty__g_hi=0.2__g_lo=0.03": ("novelty (0.2, 0.03)", (6, -4)),
        "bayes_known_smoothed": ("Bayes = oracle prev-or-current = table h=9", (-150, 10)),
    }
    for r in rows:
        if r["controller"] in notes:
            text, offset = notes[r["controller"]]
            ax.annotate(text, (r["restricted_mean_delay"], r["temporary_retention_pp"]), xytext=offset, textcoords="offset points",
                        fontsize=6.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    ax.set_xlabel("restricted mean adaptation delay (observations, censored at 16)", color=INK)
    ax.set_ylabel("temporary retention, 12 H2 cells (%)", color=INK)
    ax.set_title("Retention against adaptation delay, diagnostic_dev targeted suite", fontsize=10, color=INK, loc="left")
    style(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right", ncol=2)
    save(fig, "frontier.png")


def style(ax) -> None:
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Load sweep
# ---------------------------------------------------------------------------

LOAD_LINES = [  # (config id prefix, label, color or None for a neutral reference, marker)
    ("sediment_twopath", "sediment_twopath (learned)", SERIES[0], "o"),
    ("sediment", "sediment (learned)", SERIES[1], "o"),
    ("dual_twopath_rule__h=9", "dual_twopath_rule h=9", SERIES[2], "s"),
    ("dual_challenger_rule", "dual_challenger_rule (val-long h)", SERIES[3], "s"),
    ("dual_novelty__g_hi=0.2__g_lo=0.03", "dual_novelty (0.2, 0.03)", SERIES[4], "s"),
    ("table_refute__h=9", "table_refute h=9 (exact keys)", MUTED, "^"),
    ("bayes_known_smoothed", "Bayes (known model)", INK, "*"),
    ("oracle_prev_or_current", "oracle prev-or-current (privileged)", INK, "P"),
]


def load_sweep(challenger: str) -> dict:
    rows = load_natural("load")
    out = []
    for env in LOAD_ENVIRONMENTS:
        sub = [r for r in rows if r["environment"] == env]
        if not sub:
            continue
        eids = sorted({r["episode_id"] for r in sub})
        for cid in dict.fromkeys(r["config_id"] for r in sub):
            m = matrix(sub, cid, episode_ids=eids)
            r0 = next(r for r in sub if r["config_id"] == cid)
            out.append({"environment": env, "K": r0["K"], "d_k": r0["d_k"], "keys_per_dim": r0["K"] / r0["d_k"], "config_id": cid,
                        "accuracy_pp": pp(m.macro_mean()), "per_seed_pp": {s: pp(v) for s, v in m.per_seed_macro().items()},
                        "allocated_bytes_per_stream": r0["allocated_bytes_per_stream"],
                        "logical_used_bytes_per_stream": r0["logical_used_bytes_per_stream"], "episodes": len(eids)})
    plot_load(out, challenger)
    return {"rows": out, "episodes_per_environment": 12, "split": "diagnostic_dev", "keys": "random_unit"}


def plot_load(rows, challenger: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), dpi=160, sharey=True)
    for ax, d in zip(axes, (64, 128)):
        for prefix, label, color, marker in LOAD_LINES:
            cid = challenger if prefix == "dual_challenger_rule" else prefix
            pts = sorted((r for r in rows if r["d_k"] == d and r["config_id"] == cid), key=lambda r: r["K"])
            if not pts:
                continue
            ax.plot([r["keys_per_dim"] for r in pts], [r["accuracy_pp"] for r in pts], color=color, lw=2 if color not in (INK, MUTED) else 1.2,
                    ls="-" if color not in (INK, MUTED) else "--", marker=marker, ms=5, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.25, 0.5, 1, 2], ["0.25", "0.5", "1", "2"])
        ax.set_xlabel("keys per key dimension K / d_k", color=INK)
        ax.set_title(f"d_k = {d}", fontsize=9, color=INK, loc="left")
        style(ax)
    axes[0].set_ylabel("final-quarter stable accuracy (%)", color=INK)
    axes[1].legend(fontsize=6.5, frameon=False, loc="lower left")
    save(fig, "load_sweep.png")

    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=160)
    for prefix, label, color, marker in LOAD_LINES:
        cid = challenger if prefix == "dual_challenger_rule" else prefix
        pts = [r for r in rows if r["config_id"] == cid]
        if pts:
            ax.scatter([r["logical_used_bytes_per_stream"] for r in pts], [r["accuracy_pp"] for r in pts], color=color, marker=marker,
                       s=30, edgecolor="white", linewidth=0.6, label=label, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("logical state bytes per stream (log scale)", color=INK)
    ax.set_ylabel("final-quarter stable accuracy (%)", color=INK)
    ax.set_title("Load sweep: accuracy against state bytes (8 environments)", fontsize=10, color=INK, loc="left")
    style(ax)
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    save(fig, "load_bytes.png")


# ---------------------------------------------------------------------------
# Tuning and variants
# ---------------------------------------------------------------------------


def tuning_summary() -> dict:
    tuning = json.loads(TUNING.read_text())
    out = {"family_best": tuning["family_best"], "new_families": {}}
    for c in tuning["candidates"]:
        if c["method_id"] in ("dual_challenger_rule", "dual_challenger_nocount", "dual_twopath_rule", "table_refute"):
            out["new_families"].setdefault(c["split"], []).append(
                {"config_id": c["config_id"], "stable_accuracy_pp": pp(c["stable_accuracy_macro"]), "stable_nll": c["stable_nll_macro"]})
    return out


def variants(tuning: dict) -> list[dict]:
    rows = read_jsonl(RAW / "reproduction.jsonl") + read_jsonl(RAW / "variants.jsonl")
    for split, cands in tuning["new_families"].items():
        for c in cands:
            if c["config_id"].startswith("dual_challenger"):
                rows.append({"variant": c["config_id"], "kind": "registered (tuning)", "endpoint": f"{split} stable accuracy",
                             "accuracy": c["stable_accuracy_pp"]})
    return rows


def main() -> None:
    tuning = tuning_summary()
    challenger = tuning["family_best"]["validation_long"]["dual_challenger_rule"]
    results = {
        "stage": "protocol 2.0.0 development stage D1 (development splits only)",
        "endpoint": "final-quarter (events [12288, 16384)) episode-macro stable-query accuracy, horizon 16,384",
        "bootstrap": "two-way paired bootstrap over (training seed x episode), 5,000 draws, statistics seed 20260101",
        "tuning": tuning,
        "challenger_selected_on_validation_long": challenger,
        "bottleneck": bottleneck(challenger),
        "frontier": frontier(),
        "load_sweep": load_sweep(challenger),
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True))
    d2_rows = OUT / "d2" / "variants.json"  # D2 arms, written by d2_analyze.py
    extra = json.loads(d2_rows.read_text()) if d2_rows.exists() else []
    (OUT / "variants.json").write_text(json.dumps(variants(tuning) + extra, indent=1))
    print("wrote", OUT / "results.json")


if __name__ == "__main__":
    main()
