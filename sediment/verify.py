"""``verify``: deterministic analytical checks and a tiny training/evaluation cycle.

Each check is independent and returns ``(name, passed, detail)``. The analytical
checks use float64 and exact references (research.md 10): delta-rule recall and
identity, orthogonal non-interference and analytical cross-talk, the evidence-trace
count and reset, the Bayesian filter against brute-force trajectory enumeration,
generator prefix consistency, and causality (queries leave state unchanged; paired
public prefixes give identical predictions). The cycle trains ``sediment`` for the
configured steps in a temporary directory and evaluates it on development streams.
"""

from __future__ import annotations

import itertools
import math
import tempfile
import traceback
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sediment.config import ExperimentConfig
from sediment.data.events import EventKind, PublicEventBatch, collate_episodes
from sediment.data.generator import generate_episode, orthogonal_qr_codebook
from sediment.data.schedules import paired_prefix_branch
from sediment.evaluate import EvalContext, evaluate_natural_episodes
from sediment.models import build_model_for_env, select_view
from sediment.models.bayes import BayesPrior, CausalBayesianFilter
from sediment.models.delta import delta_write, read
from sediment.models.memory import EventStep
from sediment.train import load_trained_model, resolve_device, train_model

OBS, QC, QS = int(EventKind.OBSERVE), int(EventKind.QUERY_CURRENT), int(EventKind.QUERY_STABLE)
VERIFY_SPLIT = "diagnostic_dev"


def _rng() -> torch.Generator:
    return torch.Generator().manual_seed(20261203)


def check_delta_exactness() -> str:
    g = _rng()
    V, d = 8, 16
    M = torch.randn(1, V, d, generator=g, dtype=torch.float64)
    k = torch.randn(1, d, generator=g, dtype=torch.float64)
    k = k / k.norm()
    v = torch.zeros(1, V, dtype=torch.float64)
    v[0, 3] = 1.0
    one = torch.ones(1, 1, dtype=torch.float64)
    err = float((read(delta_write(M, k, v, one), k) - v).abs().max())
    assert err < 1e-12, f"alpha=1, beta=1 recall error {err}"
    assert torch.equal(delta_write(M, k, v, torch.zeros_like(one)), M), "beta=0 must be the identity"
    return f"recall error {err:.1e}; beta=0 identity exact"


def check_orthogonal_interference() -> str:
    V, d = 8, 16
    C = torch.from_numpy(orthogonal_qr_codebook(np.random.default_rng(7), 4, d)).to(torch.float64)
    g = _rng()
    M = torch.randn(1, V, d, generator=g, dtype=torch.float64)
    v = torch.zeros(1, V, dtype=torch.float64)
    v[0, 1] = 1.0
    beta = torch.full((1, 1), 0.7, dtype=torch.float64)
    M2 = delta_write(M, C[0:1], v, beta)
    worst = max(float((read(M2, C[j : j + 1]) - read(M, C[j : j + 1])).abs().max()) for j in range(1, 4))
    assert worst < 1e-6, f"orthogonal write changed another key by {worst}"  # float32 codebook rounding
    k1 = torch.randn(1, d, generator=g, dtype=torch.float64)
    k1 = k1 / k1.norm()
    k2 = torch.randn(1, d, generator=g, dtype=torch.float64)
    k2 = k2 / k2.norm()
    expected = beta * (v - read(M, k1)) * float(k1 @ k2.T)
    got = read(delta_write(M, k1, v, beta), k2) - read(M, k2)
    err = float((got - expected).abs().max())
    assert err < 1e-12, f"cross-talk error {err}"
    return f"orthogonal change {worst:.1e}; cross-talk error {err:.1e}"


def check_evidence_trace(config: ExperimentConfig) -> str:
    env = config.main_environment
    model = build_model_for_env("dual_fixed", env, params={"c": 0.25}).eval()
    R = model.R
    key = torch.zeros(1, env.d_k)
    key[0, 0] = 1.0
    values = [2] * (R + 3) + [5, 5]
    T = len(values)
    batch = PublicEventBatch(kind=torch.full((1, T), OBS), key_vector=key[:, None, :].expand(1, T, env.d_k).contiguous(),
                             value=torch.tensor([values]))
    with torch.no_grad():
        _, _, diag = model(batch, diagnostics="full")
    r = diag["r_new"][0].double().numpy()
    expected = np.array([min(i + 1, R) for i in range(R + 3)] + [1, 2], dtype=np.float64)
    err = float(np.abs(r - expected).max())
    assert err < 1e-4, f"evidence counts {r.tolist()} != {expected.tolist()}"
    return f"repeated values count to R={R}; a change resets to 1 (max error {err:.1e})"


def _brute_force(y0: int, obs: list[int], V: int, prior: BayesPrior) -> list[dict[tuple, float]]:
    def transitions(state):
        stable, current, temp, remaining = state
        if temp:
            yield (1.0, current, (stable, current, True, remaining - 1)) if remaining > 0 else (1.0, stable, (stable, stable, False, 0))
            return
        yield 1.0 - prior.p_perm - prior.p_temp, stable, state
        for u in range(V):
            if u != stable:
                yield prior.p_perm / (V - 1), u, (u, u, False, 0)
                for d in range(prior.duration_min, prior.duration_max + 1):
                    yield prior.p_temp / ((V - 1) * prior.num_durations), u, (stable, u, True, d - 1)

    joint = [defaultdict(float) for _ in obs]

    def recurse(t, state, w):
        if t == len(obs):
            return
        for p, emitted, nxt in transitions(state):
            if emitted == obs[t]:
                joint[t][nxt] += w * p
                recurse(t + 1, nxt, w * p)

    recurse(0, (y0, y0, False, 0), 1.0)
    return [{s: w / sum(d.values()) for s, w in d.items()} for d in joint]


def check_bayes_brute_force() -> str:
    worst = 0.0
    for V, D in ((2, 2), (3, 2)):
        prior = BayesPrior(p_perm=0.04, p_temp=0.12, duration_min=1, duration_max=D)
        filt = CausalBayesianFilter(K=1, V=V, prior=prior, eps=0.0)
        for seq in itertools.islice(itertools.product(range(V), repeat=6), 0, None, 7):
            seq = list(seq)
            state = filt.initial_state(1)
            for y in (seq[0], seq[0]):
                _, state, _ = filt.step(_obs(y), state)
            for t, post in enumerate(_brute_force(seq[0], seq[1:], V, prior)):
                _, state, _ = filt.step(_obs(seq[t + 1]), state)
                N, T = filt.posterior(state, 0, 0)
                N_ref = torch.zeros(V, dtype=torch.float64)
                T_ref = torch.zeros(V, V, D, dtype=torch.float64)
                for (s, c, temp, r), p in post.items():
                    if temp:
                        T_ref[s, c, r] += p
                    else:
                        N_ref[s] += p
                worst = max(worst, float((N - N_ref).abs().max()), float((T - T_ref).abs().max()))
    assert worst < 1e-12, f"posterior differs from enumeration by {worst}"
    return f"V=2,D=2 and V=3,D=2 posteriors match enumeration (max error {worst:.1e})"


def _obs(y: int) -> EventStep:
    return EventStep(kind=torch.tensor([OBS]), key_vector=torch.zeros(1, 1), value=torch.tensor([y]), opaque_key_id=torch.tensor([0]))


def check_prefix_consistency(config: ExperimentConfig) -> str:
    env = config.main_environment
    H = max(env.eval_horizons)
    h = env.warmup_length + max(2, (H - env.warmup_length) // 2)
    kw = dict(master_seed=config.master_seed, split=VERIFY_SPLIT, episode_index="verify/prefix")
    long, short = generate_episode(env, H, **kw), generate_episode(env, h, **kw)
    for name in ("kind", "key_id", "value"):
        assert np.array_equal(getattr(long, name)[:h], getattr(short, name)), f"{name} differs"
    for name, arr in short.private.items():
        assert np.array_equal(long.private[name][:h], arr), f"private {name} differs"
    assert np.array_equal(long.codebook, short.codebook)
    return f"length-{h} stream equals the prefix of the length-{H} stream"


def check_causality(config: ExperimentConfig) -> str:
    env = config.main_environment
    model = build_model_for_env("sediment", env, seed=11).eval()
    ep = generate_episode(env, max(env.eval_horizons), master_seed=config.master_seed, split=VERIFY_SPLIT, episode_index="verify/causal")
    col = collate_episodes([ep])
    view = select_view(col, "sediment")
    assert view.opaque_key_id is None and view.key_vector_wide is None, "neural view must hold public fields only"
    with torch.no_grad():
        state = model.initial_state(1)
        for t in range(view.length):
            ev = EventStep(kind=view.kind[:, t], key_vector=view.key_vector[:, t], value=view.value[:, t])
            _, nxt, _ = model.step(ev, state)
            if int(ev.kind[0]) in (QC, QS):
                assert nxt.equal(state), f"query at {t} changed the state"
            state = nxt
    env_diag = config.env(config.evaluation.diagnostic_environment)
    kw = dict(master_seed=config.master_seed, split=VERIFY_SPLIT, m=2, case_index=0)
    perm = paired_prefix_branch(env_diag, branch="permanent", **kw)
    temp = paired_prefix_branch(env_diag, branch="temporary", **kw)
    div = perm.metadata["divergence_event_index"]
    model_d = build_model_for_env("sediment", env_diag, seed=11).eval()
    with torch.no_grad():
        a, _, ga = model_d(select_view(collate_episodes([perm]), "sediment"), diagnostics="full")
        b, _, gb = model_d(select_view(collate_episodes([temp]), "sediment"), diagnostics="full")
    assert torch.equal(a[:, :div], b[:, :div]) and torch.equal(ga["gate"][:, :div], gb["gate"][:, :div]), "paired prefixes diverge early"
    assert not np.array_equal(perm.private_array("stable_value"), temp.private_array("stable_value")), "branches must differ privately"
    return f"queries never change state; paired branches identical for {div} events before divergence"


def check_training_cycle(config: ExperimentConfig, device: torch.device) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        res = train_model(config, "sediment", config.training.seeds[0], Path(tmp) / "sediment", device=device)
        assert res.completed and res.steps == config.training.max_optimizer_steps, "training did not complete"
        assert res.best_val_nll is not None and math.isfinite(res.best_val_nll)
        model = load_trained_model(Path(tmp) / "sediment/checkpoints/best.pt", method_id="sediment", config_id="sediment",
                                   seed=config.training.seeds[0], config=config, device=device)
        env = config.main_environment
        H = max(env.eval_horizons)
        eps = [generate_episode(env, H, master_seed=config.master_seed, split=VERIFY_SPLIT, episode_index=f"verify/eval/{i}") for i in range(2)]
        ctx = EvalContext("verify", Path(tmp), VERIFY_SPLIT, env.name, device)
        out = evaluate_natural_episodes(model, eps, ctx=ctx, method_id="sediment", config_id="sediment",
                                        seed=config.training.seeds[0], horizons=env.eval_horizons)
        values = [r["value"] for r in out.episode_records + out.stratum_records + out.gate_records if r["value"] is not None]
        assert values and all(math.isfinite(v) for v in values), "non-finite evaluation metric"
    return f"{res.steps} optimizer steps, best validation stable NLL {res.best_val_nll:.4f}; {len(values)} finite metrics"


def run_verify(config: ExperimentConfig, device: str = "auto") -> dict[str, Any]:
    dev = resolve_device(device)
    checks: list[tuple[str, Callable[[], str]]] = [
        ("delta_exactness", check_delta_exactness),
        ("orthogonal_interference", check_orthogonal_interference),
        ("evidence_trace", lambda: check_evidence_trace(config)),
        ("bayes_brute_force", check_bayes_brute_force),
        ("prefix_consistency", lambda: check_prefix_consistency(config)),
        ("causality", lambda: check_causality(config)),
        ("training_cycle", lambda: check_training_cycle(config, dev)),
    ]
    results = []
    for name, fn in checks:
        try:
            results.append({"check": name, "passed": True, "detail": fn()})
        except Exception as exc:  # every check reports; verify exits non-zero on any failure
            results.append({"check": name, "passed": False, "detail": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(limit=3)})
    return {"config": config.name, "device": str(dev), "passed": all(r["passed"] for r in results), "checks": results}


__all__ = ["run_verify"]
