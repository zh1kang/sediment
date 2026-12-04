"""Model registry: roster metadata, tuning grids, config ids, and ``build_model``.

Every method receives exactly one public view (``MODEL_ROSTER[m].input_view``):
``neural`` (kind, key vector, value), ``wide`` (adds the wide key for
``delta_wide``), or ``symbolic`` (adds the opaque key id for symbolic comparators).
``oracle`` reads private targets and ``chance`` is analytical; neither is an
online memory.

``MODEL_ROSTER``, ``GRIDS`` and ``PRINCIPAL_BASELINE_FAMILIES`` describe the current
protocol (amendment 1.1.0). ``protocol_roster`` gives the methods, grids and principal
families registered under a given protocol version; ``ORIGINAL_GRIDS`` and
``ORIGINAL_PRINCIPAL_FAMILIES`` are those of protocol 1.0.0, which the ``original``
selection uses.
"""

from __future__ import annotations

import copy
import itertools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from sediment import ORIGINAL_PROTOCOL_VERSION, PROTOCOL_VERSION
from sediment.config import EnvironmentConfig
from sediment.data.events import CollatedEpisodes, PublicEventBatch
from sediment.models.baselines import (
    TABLE_REFUTE_GRID,
    TABLE_THRESHOLD_GRID,
    ChanceReference,
    GatedDeltaSingleMemory,
    OracleBaseline,
    SingleBankMemory,
    TableRefuteBaseline,
    TableThresholdBaseline,
)
from sediment.models.bayes import (
    ID_PRIOR,
    SMOOTHED_EPS,
    BayesPrior,
    CausalBayesianFilter,
)
from sediment.models.evidence import R_DEFAULT
from sediment.models.gates import (
    DUAL_INSTANT_MASK,
    NO_SLOW_FEATURES_MASK,
    EvidenceSigmoidGate,
    FixedGate,
    LearnedGateMLP,
    TWO_PATH_NO_EVIDENCE_MASK,
    TWO_PATH_NO_FEATURE_MASK,
    MeanWriteMatchedGate,
    NoveltyGate,
    ShuffleEvidenceContext,
    SurpriseGate,
    ThresholdGate,
    TrainableConstantGate,
    TwoPathMLP,
    TwoPathRuleGate,
)
from sediment.models.memory import TAU, DualBankMemory, EventStep, OnlineMemory, TwoPathMemory
from sediment.models.state import MemoryState

ORIGINAL_PRINCIPAL_FAMILIES: tuple[str, ...] = (
    "dual_fixed",
    "dual_surprise",
    "dual_evidence",
    "dual_threshold",
    "dual_trainable_constant",
)
PRINCIPAL_BASELINE_FAMILIES: tuple[str, ...] = (*ORIGINAL_PRINCIPAL_FAMILIES, "dual_novelty")
# Families selected per family on validation_long and reported (amendment 1.1.0, section 4).
LONG_REPORTED_FAMILIES: tuple[str, ...] = ("table_threshold", "table_refute", "dual_twopath_rule")


def _grid(**axes: tuple[Any, ...]) -> tuple[dict[str, Any], ...]:
    names = sorted(axes)
    return tuple(dict(zip(names, combo)) for combo in itertools.product(*(axes[n] for n in names)))


ORIGINAL_GRIDS: dict[str, tuple[dict[str, Any], ...]] = {
    "dual_fixed": _grid(c=(0.03, 0.1, 0.25, 0.5, 1.0)),
    "dual_surprise": _grid(c0=(0.1, 0.25, 0.5), b=(-8, -2, 2, 8)),
    "dual_evidence": _grid(h=(1.5, 2.5, 4.5, 8.5), a=(1, 4)),
    "dual_threshold": _grid(h=(1, 2, 4, 8)),
    "table_threshold": _grid(h=TABLE_THRESHOLD_GRID),
}

GRIDS: dict[str, tuple[dict[str, Any], ...]] = {
    "dual_fixed": _grid(c=(0.03, 0.05, 0.07, 0.1, 0.25, 0.5, 1.0)),
    "dual_surprise": ORIGINAL_GRIDS["dual_surprise"],
    "dual_evidence": ORIGINAL_GRIDS["dual_evidence"],
    "dual_threshold": ORIGINAL_GRIDS["dual_threshold"],
    "dual_novelty": _grid(g_hi=(0.1, 0.15, 0.2, 0.25, 0.35, 0.5), g_lo=(0.01, 0.02, 0.03, 0.05, 0.08)),
    "table_threshold": ORIGINAL_GRIDS["table_threshold"],
    "table_refute": _grid(h=TABLE_REFUTE_GRID),
    "dual_twopath_rule": _grid(h=(7, 8, 9, 10)),
}


@dataclass(frozen=True)
class ModelSpec:
    method_id: str
    family: str  # dual_bank | single_bank | symbolic | reference
    learned: bool  # trained with TBPTT
    eval_only: bool  # intervention applied to a trained ``sediment`` checkpoint
    input_view: str  # neural | wide | symbolic | private | none
    probabilistic: bool  # NLL/Brier/ECE apply
    state_matched: bool  # allocates the shared F/S/E state
    params: tuple[str, ...]  # required ``params`` keys
    description: str

    @property
    def grid(self) -> tuple[dict[str, Any], ...]:
        """Tuning grid under the current protocol (empty for untuned methods)."""
        return GRIDS.get(self.method_id, ())


def _spec(method_id, family, *, learned=False, eval_only=False, view="neural", prob=True, matched=False, params=(), desc=""):
    return ModelSpec(method_id, family, learned, eval_only, view, prob, matched, tuple(params), desc)


MODEL_ROSTER: dict[str, ModelSpec] = {
    s.method_id: s
    for s in (
        _spec("sediment", "dual_bank", learned=True, matched=True, desc="learned 7->32->1 gate on all features"),
        _spec("dual_instant", "dual_bank", learned=True, matched=True, desc="learned gate with z[4] (evidence) zeroed"),
        _spec("sediment_no_slow_features", "dual_bank", learned=True, matched=True, desc="learned gate with z[1], z[3], z[6] zeroed"),
        _spec("sediment_reset_trace", "dual_bank", learned=True, matched=True, desc="learned gate with r_old = 0"),
        _spec("dual_trainable_constant", "dual_bank", learned=True, matched=True, desc="g = sigmoid(a), one learned scalar"),
        _spec("sediment_twopath", "dual_bank", learned=True, matched=True, desc="two-path memory, learned 8->32->2 gate (g, a)"),
        _spec("sediment_twopath_nomix", "dual_bank", learned=True, matched=True, desc="two-path gate with a = 0 (8->32->1)"),
        _spec("sediment_twopath_nofeat", "dual_bank", learned=True, matched=True, desc="two-path gate with z[7] zeroed"),
        _spec("sediment_twopath_noevid", "dual_bank", learned=True, matched=True, desc="two-path gate with z[4] (evidence) zeroed"),
        _spec("dual_fixed", "dual_bank", matched=True, params=("c",), desc="g = c"),
        _spec("dual_surprise", "dual_bank", matched=True, params=("b", "c0"), desc="g = sigmoid(logit(c0) + b z[3])"),
        _spec("dual_evidence", "dual_bank", matched=True, params=("a", "h"), desc="g = sigmoid(a (r_new - h))"),
        _spec("dual_threshold", "dual_bank", matched=True, params=("h",), desc="g = 1[r_new >= h - 1e-3]"),
        _spec("dual_novelty", "dual_bank", matched=True, params=("g_hi", "g_lo"), desc="g = g_hi if z[0] < 0.5 else g_lo"),
        _spec("dual_twopath_rule", "dual_bank", matched=True, params=("h",), desc="two-path memory, three-rule hand policy"),
        _spec("sediment_shuffle_evidence", "dual_bank", eval_only=True, matched=True, desc="frozen sediment gate with z[4] permuted across observing rows"),
        _spec("sediment_mean_write_matched", "dual_bank", eval_only=True, matched=True, params=("mean_g",), desc="g = validation mean gate of frozen sediment"),
        _spec("delta_single", "single_bank", desc="one [V, d_k] bank, alpha = beta = 1"),
        _spec("gated_delta_single", "single_bank", learned=True, desc="one [V, d_k] bank, learned (alpha, beta)"),
        _spec("delta_wide", "single_bank", view="wide", desc="one [V, 2 d_k] bank, alpha = beta = 1"),
        _spec("table_threshold", "symbolic", view="symbolic", prob=False, params=("h",), desc="exact key table, commit when run >= h"),
        _spec("table_refute", "symbolic", view="symbolic", prob=False, params=("h",), desc="exact key table, three-rule policy"),
        _spec("bayes_known_exact", "symbolic", view="symbolic", desc="causal Bayesian filter, ID prior, eps = 0"),
        _spec("bayes_known_smoothed", "symbolic", view="symbolic", desc="causal Bayesian filter, ID prior, eps = 1e-6"),
        _spec("oracle", "reference", view="private", desc="private targets; plumbing and ceiling only"),
        _spec("chance", "reference", view="none", desc="analytical 1/V, log V, 1 - 1/V"),
    )
}

LEARNED_METHODS: tuple[str, ...] = tuple(m for m, s in MODEL_ROSTER.items() if s.learned)
EVAL_INTERVENTIONS: tuple[str, ...] = tuple(m for m, s in MODEL_ROSTER.items() if s.eval_only)
ONLINE_METHODS: tuple[str, ...] = tuple(m for m, s in MODEL_ROSTER.items() if s.input_view in ("neural", "wide", "symbolic"))
# Methods that run the two-path memory (priced separately by the cost profile).
TWO_PATH_METHODS: tuple[str, ...] = (
    "sediment_twopath", "sediment_twopath_nomix", "sediment_twopath_nofeat", "sediment_twopath_noevid", "dual_twopath_rule",
)
# Methods registered by amendment 1.1.0 (absent from protocol 1.0.0).
AMENDMENT_METHODS: tuple[str, ...] = (*TWO_PATH_METHODS, "dual_novelty", "table_refute")


@dataclass(frozen=True)
class ProtocolRoster:
    """Methods, tuning grids and principal families registered under one protocol."""

    version: str
    methods: tuple[str, ...]
    grids: Mapping[str, tuple[dict[str, Any], ...]]
    principal_families: tuple[str, ...]

    @property
    def learned(self) -> tuple[str, ...]:
        return tuple(m for m in self.methods if MODEL_ROSTER[m].learned)

    @property
    def eval_interventions(self) -> tuple[str, ...]:
        return tuple(m for m in self.methods if MODEL_ROSTER[m].eval_only)

    @property
    def tuned_families(self) -> tuple[str, ...]:
        return tuple(self.grids)


def protocol_roster(version: str) -> ProtocolRoster:
    if version == PROTOCOL_VERSION:
        return ProtocolRoster(version, tuple(MODEL_ROSTER), GRIDS, PRINCIPAL_BASELINE_FAMILIES)
    if version == ORIGINAL_PROTOCOL_VERSION:
        methods = tuple(m for m in MODEL_ROSTER if m not in AMENDMENT_METHODS)
        return ProtocolRoster(version, methods, ORIGINAL_GRIDS, ORIGINAL_PRINCIPAL_FAMILIES)
    raise KeyError(f"no method roster for protocol {version!r}")


def _format(value: Any) -> str:
    if isinstance(value, bool):
        raise TypeError("boolean config values are not supported")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return format(value, "g")
    raise TypeError(f"unsupported config value {value!r}")


def config_id(method_id: str, params: Mapping[str, Any] | None = None) -> str:
    """Stable id: ``method_id`` or ``method_id__k1=v1__k2=v2`` (keys sorted)."""
    if method_id not in MODEL_ROSTER:
        raise KeyError(f"unknown method {method_id!r}")
    if not params:
        return method_id
    return method_id + "".join(f"__{k}={_format(params[k])}" for k in sorted(params))


def _check_params(spec: ModelSpec, params: Mapping[str, Any]) -> None:
    if set(params) != set(spec.params):
        raise ValueError(f"{spec.method_id} needs params {sorted(spec.params)}, got {sorted(params)}")


def _dual(method_id: str, gate, *, V: int, d_k: int, R: int, tau: float, **kw) -> DualBankMemory:
    return DualBankMemory(method_id, gate, V=V, d_k=d_k, R=R, tau=tau, **kw)


def build_model(
    method_id: str,
    *,
    V: int,
    d_k: int,
    K: int | None = None,
    params: Mapping[str, Any] | None = None,
    seed: int | None = None,
    tau: float = TAU,
    R: int = R_DEFAULT,
    bayes_prior: BayesPrior = ID_PRIOR,
) -> OnlineMemory | OracleBaseline | ChanceReference:
    """Construct a method. Learned methods (and the shuffled-evidence intervention,
    whose permutations are keyed by the training seed) require ``seed``; their
    parameters are initialized under that seed without touching the global RNG."""
    if method_id not in MODEL_ROSTER:
        raise KeyError(f"unknown method {method_id!r}; known: {sorted(MODEL_ROSTER)}")
    spec = MODEL_ROSTER[method_id]
    params = dict(params or {})
    _check_params(spec, params)
    needs_seed = spec.learned or method_id == "sediment_shuffle_evidence"
    if needs_seed and seed is None:
        raise ValueError(f"{method_id} needs a seed")
    if spec.family == "symbolic" and K is None:
        raise ValueError(f"{method_id} needs K")

    def construct():
        dual = dict(V=V, d_k=d_k, R=R, tau=tau)
        if method_id == "sediment":
            return _dual(method_id, LearnedGateMLP(), **dual)
        if method_id == "dual_instant":
            return _dual(method_id, LearnedGateMLP(DUAL_INSTANT_MASK), **dual)
        if method_id == "sediment_no_slow_features":
            return _dual(method_id, LearnedGateMLP(NO_SLOW_FEATURES_MASK), **dual)
        if method_id == "sediment_reset_trace":
            return _dual(method_id, LearnedGateMLP(), reset_trace=True, **dual)
        if method_id == "dual_trainable_constant":
            return _dual(method_id, TrainableConstantGate(), **dual)
        if method_id == "dual_fixed":
            return _dual(method_id, FixedGate(params["c"]), **dual)
        if method_id == "dual_surprise":
            return _dual(method_id, SurpriseGate(params["c0"], params["b"]), **dual)
        if method_id == "dual_evidence":
            return _dual(method_id, EvidenceSigmoidGate(params["h"], params["a"]), **dual)
        if method_id == "dual_threshold":
            return _dual(method_id, ThresholdGate(params["h"]), **dual)
        if method_id == "dual_novelty":
            return _dual(method_id, NoveltyGate(params["g_hi"], params["g_lo"]), **dual)
        if method_id == "sediment_twopath":
            return TwoPathMemory(method_id, TwoPathMLP(), **dual)
        if method_id == "sediment_twopath_nomix":
            return TwoPathMemory(method_id, TwoPathMLP(mix=False), **dual)
        if method_id == "sediment_twopath_nofeat":
            return TwoPathMemory(method_id, TwoPathMLP(zero_features=TWO_PATH_NO_FEATURE_MASK), **dual)
        if method_id == "sediment_twopath_noevid":
            return TwoPathMemory(method_id, TwoPathMLP(zero_features=TWO_PATH_NO_EVIDENCE_MASK), **dual)
        if method_id == "dual_twopath_rule":
            return TwoPathMemory(method_id, TwoPathRuleGate(params["h"]), **dual)
        if method_id == "sediment_shuffle_evidence":
            return _dual(method_id, LearnedGateMLP(), shuffle=ShuffleEvidenceContext(method_id, seed), **dual)
        if method_id == "sediment_mean_write_matched":
            return _dual(method_id, MeanWriteMatchedGate(params["mean_g"]), **dual)
        if method_id in ("delta_single", "delta_wide"):
            return SingleBankMemory(method_id, V=V, d_k=d_k, wide=method_id == "delta_wide", tau=tau)
        if method_id == "gated_delta_single":
            return GatedDeltaSingleMemory(V=V, d_k=d_k, tau=tau)
        if method_id == "table_threshold":
            return TableThresholdBaseline(K=K, V=V, h=params["h"], R=R)
        if method_id == "table_refute":
            return TableRefuteBaseline(K=K, V=V, h=params["h"], R=R)
        if method_id == "bayes_known_exact":
            return CausalBayesianFilter(K=K, V=V, prior=bayes_prior, eps=0.0, method_id=method_id)
        if method_id == "bayes_known_smoothed":
            return CausalBayesianFilter(K=K, V=V, prior=bayes_prior, eps=SMOOTHED_EPS, method_id=method_id)
        if method_id == "oracle":
            return OracleBaseline(V)
        if method_id == "chance":
            return ChanceReference(V)
        raise AssertionError(method_id)  # pragma: no cover - roster and builder agree

    if seed is None:
        return construct()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return construct()


def build_model_for_env(method_id: str, env: EnvironmentConfig, **kwargs) -> OnlineMemory | OracleBaseline | ChanceReference:
    return build_model(method_id, V=env.V, d_k=env.d_k, K=env.K, **kwargs)


def select_view(collated: CollatedEpisodes, method_id: str) -> PublicEventBatch:
    """The single public view ``method_id`` may receive (causality firewall)."""
    view = MODEL_ROSTER[method_id].input_view
    if view == "neural":
        return collated.public_neural
    if view == "wide":
        return collated.public_wide
    if view == "symbolic":
        return collated.public_symbolic
    raise ValueError(f"{method_id} is not an online memory and takes no public view")


def make_intervention(method_id: str, trained: DualBankMemory, *, seed: int | None = None, mean_g: float | None = None) -> DualBankMemory:
    """Eval-only intervention on a trained ``sediment`` model (its gate is copied)."""
    if trained.method_id != "sediment" or not isinstance(trained.gate, LearnedGateMLP):
        raise ValueError("interventions apply to a trained sediment model")
    common = dict(V=trained.num_values, d_k=trained.d_k, R=trained.R, tau=trained.tau, state_dtype=trained.state_dtype)
    if method_id == "sediment_shuffle_evidence":
        if seed is None:
            raise ValueError("sediment_shuffle_evidence needs the training seed")
        gate = copy.deepcopy(trained.gate)
        return DualBankMemory(method_id, gate, shuffle=ShuffleEvidenceContext(method_id, seed), **common)
    if method_id == "sediment_mean_write_matched":
        if mean_g is None:
            raise ValueError("sediment_mean_write_matched needs mean_g")
        return DualBankMemory(method_id, MeanWriteMatchedGate(mean_g), **common)
    raise KeyError(f"{method_id!r} is not an eval-only intervention")


__all__ = [
    "AMENDMENT_METHODS",
    "EVAL_INTERVENTIONS",
    "GRIDS",
    "LEARNED_METHODS",
    "LONG_REPORTED_FAMILIES",
    "MODEL_ROSTER",
    "ONLINE_METHODS",
    "ORIGINAL_GRIDS",
    "ORIGINAL_PRINCIPAL_FAMILIES",
    "PRINCIPAL_BASELINE_FAMILIES",
    "TWO_PATH_METHODS",
    "ChanceReference",
    "CausalBayesianFilter",
    "DualBankMemory",
    "EventStep",
    "MemoryState",
    "ModelSpec",
    "OnlineMemory",
    "OracleBaseline",
    "ProtocolRoster",
    "TwoPathMemory",
    "build_model",
    "build_model_for_env",
    "config_id",
    "make_intervention",
    "protocol_roster",
    "select_view",
]
