"""Measured throughput, memory, and the cost projection checked against the cap (M15).

Measurements (research.md 8.4, 11):

* ``generator``: CPU stream generation;
* ``forward/dual_bank`` (``sediment``), ``forward/two_path`` (``sediment_twopath``) and
  ``forward/bayes`` (``bayes_known_smoothed``): frozen forward passes under
  ``torch.no_grad()`` at two batch sizes, after a warm-up chunk, with
  ``torch.cuda.synchronize()`` around every timed region on GPU;
* ``bptt``: truncated-BPTT optimizer steps of ``sediment`` and ``bptt_two_path`` of
  ``sediment_twopath`` at the training batch size;
* ``scoring``: metric-record construction of a detailed natural evaluation.

Throughput is reported as observed, query, and total events per second (summed over
the batch). Memory is ``torch.cuda.max_memory_allocated`` on GPU and the process
peak RSS (``resource.getrusage``) on CPU.

The projection counts the sequential steps of every stage of the full configuration
(tuning on ``validation`` and ``validation_long``, every learned seed, the learned
selection candidates, every evaluation unit across ID, orthogonal, OOD and diagnostic
suites, and stream generation) and prices them with the measured per-step cost
``t(B) = a + b B`` interpolated between the two measured batch sizes. Two-path methods
use the two-path measurements; neural single-bank models and the exact tables are
priced at the dual-bank cost, an upper bound for those cheaper recurrences. Grid
configurations chosen by the selections get the full evaluation plan; the projection
assumes the most expensive case, in which every selected configuration is a distinct
grid configuration. It is a projection from measured counters, not a measured runtime.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sediment import SCHEMA_VERSION
from sediment.config import EnvironmentConfig, ExperimentConfig
from sediment.data.events import EventKind, collate_episodes
from sediment.data.generator import generate_episode
from sediment.data.schedules import (
    IDLE_GAP_KEY_MODES,
    IDLE_GAP_OVERRIDE,
    IDLE_GAP_WRITE_COUNTS,
    PAIRED_PREFIX_M,
    TARGETED_BURSTS,
    TARGETED_DISTRACTOR_COUNTS,
    IdleGapSpec,
    idle_gap_episode,
    paired_prefix_branch,
    targeted_branch,
)
from sediment.evaluate import EvalContext, evaluate_natural_episodes
from sediment.io import write_json_atomic
from sediment.metrics import CORE_QUERY_METRICS
from sediment.models import (
    LONG_REPORTED_FAMILIES,
    MODEL_ROSTER,
    TWO_PATH_METHODS,
    build_model_for_env,
    config_id,
    select_view,
)
from sediment.pipeline import (
    SUITE_BATCH,
    build_eval_plan,
    device_info,
    peak_memory,
    roster_for,
    section_horizons,
    utc_now,
)
from sediment.train import query_loss, resolve_device

PROFILE_SPLIT = "diagnostic_dev"  # development namespace; never a protected split
MEASURE_STEPS = 256
WARMUP_STEPS = 32
BATCH_POINTS = (8, 64)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed(fn: Callable[[], Any], device: torch.device) -> float:
    _sync(device)
    t0 = time.perf_counter()
    fn()
    _sync(device)
    return time.perf_counter() - t0


def _episodes(env: EnvironmentConfig, batch: int, length: int, master_seed: int) -> list:
    return [generate_episode(env, length, master_seed=master_seed, split=PROFILE_SPLIT, episode_index=f"profile/{i}") for i in range(batch)]


def _throughput(seconds: float, kind: np.ndarray) -> dict[str, float]:
    obs = int(np.sum(kind == int(EventKind.OBSERVE)))
    queries = int(np.sum((kind == int(EventKind.QUERY_CURRENT)) | (kind == int(EventKind.QUERY_STABLE))))
    total = int(kind.size)
    s = max(seconds, 1e-12)
    return {"seconds": seconds, "observed_events_per_s": obs / s, "query_events_per_s": queries / s, "total_events_per_s": total / s}


def measure_generator(config: ExperimentConfig, *, length: int = 2048, episodes: int = 4) -> dict[str, Any]:
    env = config.main_environment
    length = max(length, env.warmup_length + 2)
    t0 = time.perf_counter()
    eps = _episodes(env, episodes, length, config.master_seed)
    seconds = time.perf_counter() - t0
    kind = np.stack([ep.kind for ep in eps])
    return {"device": "cpu", "batch": episodes, "length": length, **_throughput(seconds, kind)}


def measure_forward(config: ExperimentConfig, method_id: str, device: torch.device, batch: int) -> dict[str, Any]:
    """Frozen forward throughput of one method at one batch size (after a warm-up chunk)."""
    env = config.main_environment
    dev = torch.device("cpu") if MODEL_ROSTER[method_id].family == "symbolic" else device
    length = env.warmup_length + WARMUP_STEPS + MEASURE_STEPS
    col = collate_episodes(_episodes(env, batch, length, config.master_seed))
    model = build_model_for_env(method_id, env, seed=0 if MODEL_ROSTER[method_id].learned else None).to(dev).eval()
    view = select_view(col, method_id).to(dev)
    split = env.warmup_length + WARMUP_STEPS
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    with torch.no_grad():
        _, state, _ = model(view.window(0, split))
        seconds = _timed(lambda: model(view.window(split, length), state), dev)
    steps = length - split
    out = {"method_id": method_id, "device": str(dev), "batch": batch, "steps": steps, "seconds_per_step": seconds / steps,
           **_throughput(seconds, col.kind[:, split:].numpy()), **peak_memory(dev)}
    return out


def measure_bptt(config: ExperimentConfig, device: torch.device, *, method_id: str = "sediment", segments: int = 3) -> dict[str, Any]:
    """Truncated-BPTT optimizer steps of a learned method (forward, backward, AdamW)."""
    tr = config.training
    env = config.main_environment
    length = max(tr.train_lengths)
    seg = tr.seg_len
    col = collate_episodes(_episodes(env, tr.batch_size, length, config.master_seed))
    model = build_model_for_env(method_id, env, seed=0).to(device).train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tr.lr, betas=tr.betas, eps=tr.eps, weight_decay=tr.weight_decay)
    view = select_view(col, method_id).to(device)
    kind, target = col.kind.to(device), col.private.target.to(device)
    bounds = [(a, min(a + seg, length)) for a in range(0, length, seg)]
    order: list[tuple[int, int]] = []
    while len(order) < segments + 1:  # repeat the batch if it has fewer segments
        order += bounds
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    state = model.initial_state(tr.batch_size, device)
    times: list[float] = []
    events = []
    for i, (a, b) in enumerate(order[: segments + 1]):
        if a == 0:
            state = model.initial_state(tr.batch_size, device)

        def step(a=a, b=b):
            nonlocal state
            logits, new_state, _ = model(view.window(a, b), state)
            q = query_loss(logits, kind[:, a:b], target[:, a:b])
            if q.loss is not None:
                opt.zero_grad(set_to_none=True)
                q.loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], tr.grad_clip)
                opt.step()
            state = new_state.detach()

        t = _timed(step, device)
        if i > 0:  # the first segment is a warm-up
            times.append(t)
            events.append(col.kind[:, a:b].numpy())
    seconds = float(sum(times))
    steps = sum(e.shape[1] for e in events)
    return {"method_id": method_id, "device": str(device), "batch": tr.batch_size, "seg_len": seg, "steps": steps,
            "seconds_per_step": seconds / steps, **_throughput(seconds, np.concatenate(events, axis=1)), **peak_memory(device)}


def measure_scoring(config: ExperimentConfig, device: torch.device, *, batch: int = 4) -> dict[str, Any]:
    """Seconds per evaluated event spent outside the recurrence (scoring and records),
    with the record settings of a detailed run unit."""
    import tempfile

    env = config.main_environment
    length = max(env.warmup_length + 2, 2048)
    eps = _episodes(env, batch, length, config.master_seed)
    model = build_model_for_env("sediment", env, seed=0).to(device).eval()
    col = collate_episodes(eps)
    with torch.no_grad():
        fwd = _timed(lambda: model(select_view(col, "sediment").to(device)), device)
    with tempfile.TemporaryDirectory() as tmp:
        ctx = EvalContext("profile", Path(tmp), PROFILE_SPLIT, env.name, device)
        total = _timed(lambda: evaluate_natural_episodes(
            model, eps, ctx=ctx, method_id="sediment", config_id="sediment", seed=0, horizons=(length // 4, length),
            detail_horizons=(length,), strata_metrics=CORE_QUERY_METRICS), device)
    return {"seconds_per_event": max(total - fwd, 0.0) / (batch * length), "batch": batch, "length": length}


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------


def _step_cost(points: list[dict[str, Any]]) -> Callable[[int], float]:
    """``t(B) = a + b B`` through the measured batch sizes (``b >= 0``)."""
    pts = sorted((p["batch"], p["seconds_per_step"]) for p in points)
    (b0, t0), (b1, t1) = pts[0], pts[-1]
    slope = max((t1 - t0) / (b1 - b0), 0.0) if b1 != b0 else 0.0
    intercept = max(t0 - slope * b0, 0.0)
    return lambda B: intercept + slope * B


def _suite_lengths(config: ExperimentConfig) -> dict[str, list[tuple[int, int]]]:
    """``(episodes, length)`` groups of each diagnostic suite, from one generated
    representative per group (suite lengths do not depend on the case index)."""
    ev = config.evaluation
    env = config.env(ev.diagnostic_environment)
    kw = dict(master_seed=config.master_seed, split=PROFILE_SPLIT)
    paired = [(2 * ev.paired_prefix_cases, paired_prefix_branch(env, m=m, case_index=0, branch="permanent", **kw).length) for m in PAIRED_PREFIX_M]
    targeted = [
        (2 * len(TARGETED_BURSTS) * ev.targeted_cases,
         targeted_branch(env, burst_length=1, distractor_count=dc, case_index=0, branch="permanent", **kw).length)
        for dc in TARGETED_DISTRACTOR_COUNTS
    ]
    idle = []
    for W in IDLE_GAP_WRITE_COUNTS:
        for ov in IDLE_GAP_OVERRIDE:
            spec = IdleGapSpec(IDLE_GAP_KEY_MODES[0], W, ov, 0)
            n = len(IDLE_GAP_KEY_MODES) * ev.idle_gap_cases
            idle.append((n, idle_gap_episode(env, spec, probe_gaps=ev.idle_gap_lengths, **kw).length))
    standalone = 0
    for W in IDLE_GAP_WRITE_COUNTS:
        for ov in IDLE_GAP_OVERRIDE:
            spec = IdleGapSpec(IDLE_GAP_KEY_MODES[0], W, ov, 0)
            n = len(IDLE_GAP_KEY_MODES) * ev.idle_gap_cases
            standalone += n * sum(idle_gap_episode(env, spec, probe_gaps=(G,), **kw).length for G in ev.idle_gap_lengths)
    return {"paired_prefix": paired, "targeted": targeted, "idle_gap": idle, "idle_gap_standalone_events": standalone}


def _most_expensive_selection(config: ExperimentConfig) -> list[str]:
    """Distinct grid configurations for every selected slot (the ``original`` and
    ``long`` principal and per-family winners): the largest evaluation plan."""
    grids = roster_for(config).grids
    slots = ["dual_fixed", "dual_fixed", "table_threshold", *LONG_REPORTED_FAMILIES]
    used: dict[str, int] = {}
    out = []
    for family in slots:
        i = used.get(family, 0)
        used[family] = i + 1
        out.append(config_id(family, grids[family][i]))
    return out


def project_cost(config: ExperimentConfig, measurements: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Projected wall and device hours of the full configuration from measured costs."""
    ev, tr = config.evaluation, config.training
    roster = roster_for(config)
    dual = _step_cost(measurements["forward"]["dual_bank"])
    two_path = _step_cost(measurements["forward"]["two_path"])
    bayes = _step_cost(measurements["forward"]["bayes"])
    gen_per_event = 1.0 / measurements["generator"]["total_events_per_s"]
    score_per_event = measurements["scoring"]["seconds_per_event"]

    def forward_cost(method_id: str, B: int, steps: int) -> float:
        if method_id in ("oracle", "chance"):
            return 0.0
        if method_id.startswith("bayes_known"):
            return steps * bayes(B)
        return steps * (two_path(B) if method_id in TWO_PATH_METHODS else dual(B))

    def bptt_step(method_id: str) -> float:
        return measurements["bptt_two_path" if method_id in TWO_PATH_METHODS else "bptt"]["seconds_per_step"]

    stages: dict[str, float] = {"tune": 0.0, "train": 0.0, "evaluate": 0.0, "generate": 0.0, "score": 0.0}
    n_val, L_val = ev.validation_episodes, ev.validation_length
    n_long, L_long = ev.validation_long_episodes, ev.validation_long_length or 0
    for family in roster.tuned_families:
        n_configs = len(roster.grids[family])
        stages["tune"] += n_configs * (forward_cost(family, n_val, L_val) + forward_cost(family, n_long, L_long))
    for method in roster.learned:
        stages["train"] += len(tr.seeds) * tr.max_optimizer_steps * tr.seg_len * bptt_step(method)
        stages["train"] += len(tr.seeds) * len(tr.val_eval_steps) * forward_cost(method, n_val, L_val)
    # Selection candidates (dual_trainable_constant best.pt on both validation sets) and
    # the sediment validation mean gate.
    stages["train"] += len(tr.seeds) * (2 * forward_cost("sediment", n_val, L_val) + forward_cost("sediment", n_long, L_long))

    suites = _suite_lengths(config)
    plan = build_eval_plan(config, _most_expensive_selection(config))
    n_units = {"natural": 0, "paired_prefix": 0, "targeted": 0, "idle_gap": 0}
    eval_events = 0
    for u in plan:
        n_units[u.suite] += 1
        if u.suite == "natural":
            n = ev.episodes if u.section == "test" else (ev.ood_episodes if u.section.startswith("ood/") else ev.orthogonal_episodes)
            H = max(section_horizons(config, u.section))
            stages["evaluate"] += forward_cost(u.method_id, n, H)
            eval_events += n * H
        else:
            batch = SUITE_BATCH[u.suite]
            for n, L in suites[u.suite]:
                full, rest = divmod(n, batch)
                stages["evaluate"] += full * forward_cost(u.method_id, batch, L) + (forward_cost(u.method_id, rest, L) if rest else 0.0)
                eval_events += n * L
    stages["score"] = eval_events * score_per_event
    gen_events = n_val * L_val + ev.episodes * max(ev.horizons)
    gen_events += sum(ev.ood_episodes * max(ev.ood_horizons) for _ in ev.ood_environments)
    if ev.orthogonal_environment is not None:
        gen_events += ev.orthogonal_episodes * max(ev.orthogonal_horizons)
    gen_events += sum(n * L for key in ("paired_prefix", "targeted", "idle_gap") for n, L in suites[key])
    gen_events += suites["idle_gap_standalone_events"]
    gen_events *= 2  # manifest build + evaluation regeneration
    gen_events += 3 * n_long * L_long  # validation_long: manifest build, tuning, learned candidates
    stages["generate"] = gen_events * gen_per_event

    wall_s = sum(stages.values())
    wall_h = wall_s / 3600.0
    threads = torch.get_num_threads()
    gpu = device.type == "cuda"
    projection = {
        "stage_seconds": stages,
        "wall_hours": wall_h,
        "gpu_device_hours": wall_h if gpu else 0.0,
        "cpu_core_hours": wall_h * threads,
        "torch_threads": threads,
        "cap_kind": "gpu_device_hours" if gpu else "cpu_core_hours",
        "cap_hours": config.budget.gpu_hours_cap if gpu else config.budget.cpu_core_hours_cap,
        "evaluation_units": n_units,
        "evaluated_events": eval_events,
        "generated_events": gen_events,
        "sequential": True,
        "note": "projection from measured per-step costs; single-bank and table models priced at the dual-bank cost; "
                "two-path methods priced at the measured two-path cost; every selected configuration assumed distinct",
    }
    projection["compared_hours"] = projection["gpu_device_hours"] if gpu else projection["cpu_core_hours"]
    return projection


def run_profile(config: ExperimentConfig, device: str = "auto", out_path: str | Path | None = None) -> dict[str, Any]:
    """Measure throughput and memory, project the full-configuration cost, and compare it
    with the cap. Writes ``resources.json`` atomically when ``out_path`` is given (a
    ``.json`` file path, or a directory that receives ``resources.json``)."""
    dev = resolve_device(device)
    t0 = time.perf_counter()
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        measurements = {
            "generator": measure_generator(config),
            "forward": {
                "dual_bank": [measure_forward(config, "sediment", dev, b) for b in BATCH_POINTS],
                "two_path": [measure_forward(config, "sediment_twopath", dev, b) for b in BATCH_POINTS],
                "bayes": [measure_forward(config, "bayes_known_smoothed", dev, b) for b in BATCH_POINTS],
            },
            "bptt": measure_bptt(config, dev),
            "bptt_two_path": measure_bptt(config, dev, method_id="sediment_twopath"),
            "scoring": measure_scoring(config, dev),
        }
    projection = project_cost(config, measurements, dev)
    result = {
        "schema_version": SCHEMA_VERSION,
        "measured_utc": utc_now(),
        "config_name": config.name,
        "config_hash": config.config_hash(),
        "device": str(dev),
        "hardware": device_info(dev),
        "precision": {"recurrent_state": "float32", "bayes_known": "float64"},
        "measurements": measurements,
        "projection": projection,
        "within_budget": bool(projection["compared_hours"] <= projection["cap_hours"]),
        "profile_wall_s": time.perf_counter() - t0,
    }
    if out_path is not None:
        path = Path(out_path)
        if path.suffix != ".json":
            path = path / "resources.json"
        write_json_atomic(path, {"schema_version": SCHEMA_VERSION, "profile": result})
    return result


def summarize_profile(result: dict[str, Any]) -> str:
    p = result["projection"]
    m = result["measurements"]
    lines = [
        f"config {result['config_name']} on {result['device']} (torch threads {p['torch_threads']})",
        f"generator: {m['generator']['total_events_per_s']:.0f} events/s",
    ]
    for name in ("dual_bank", "two_path", "bayes"):
        for row in m["forward"][name]:
            lines.append(f"forward {row['method_id']} B={row['batch']}: {row['total_events_per_s']:.0f} events/s "
                         f"({row['observed_events_per_s']:.0f} observed, {row['query_events_per_s']:.0f} query)")
    for key in ("bptt", "bptt_two_path"):
        b = m[key]
        lines.append(f"bptt {b['method_id']} B={b['batch']}: {b['total_events_per_s']:.0f} events/s")
    stages = ", ".join(f"{k} {v / 3600.0:.3f} h" for k, v in p["stage_seconds"].items())
    lines.append(f"projected stages (wall): {stages}")
    lines.append(f"projected wall {p['wall_hours']:.3f} h; {p['cap_kind']} {p['compared_hours']:.3f} vs cap {p['cap_hours']}")
    lines.append(f"within budget: {result['within_budget']}")
    return "\n".join(lines)


__all__ = ["measure_bptt", "measure_forward", "measure_generator", "project_cost", "run_profile", "summarize_profile"]
