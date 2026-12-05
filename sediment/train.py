"""Truncated-BPTT training of learned methods, validation, and checkpoints.

Schedule (research.md 6, FINAL_PLAN.md 6.1): each batch draws its episode length from
``train_lengths`` with the seed-specific ``batch_length`` substream and generates
``batch_size`` episodes ``f"{batch_idx}:{slot_idx}"`` in split ``train_seed_<seed>``.
The batch is processed in sequential segments of ``seg_len`` events with the
recurrent state carried across segments and detached after each one. Each segment
with at least one query performs one AdamW update on
``0.5 * CE(current) + 0.5 * CE(stable)`` (the available type alone if only one is
present); a segment without queries is skipped and counted. Training stops when
``max_optimizer_steps`` updates are done; the rest of that batch is discarded.

Under a development configuration (``config.development``, protocol 2.0.0 without an
amendment) the batches come from the development training namespace
``dev_train_seed_<seed>`` instead (``sediment.rng.train_split_name``), so a development
run never trains on the streams of a registered seed. ``config`` is an
``ExperimentConfig`` or any object with the same ``training``, ``main_environment``,
``master_seed``, ``protocol_version``, ``development`` and ``config_hash()`` members
(the protocol 2.0.0 trainer passes such a view).

Validation (at ``val_eval_steps``) runs on the fixed validation episodes from zero
state in eval mode under ``torch.no_grad()`` and asserts that the parameter checksum
is unchanged. ``best.pt`` holds the minimum episode-macro stable-query NLL (ties:
earliest step).

Checkpoints hold only tensors and plain Python values, so they load with
``torch.load(..., weights_only=True)``. Resume is supported only at batch
boundaries: ``last.pt`` is written after every completed batch, and a checkpoint
taken inside a batch (``segment_offset > 0``) is rejected for resume.

A completed unit writes ``.done``: its identity (configuration and validation hashes,
method, config id, seed) and its ``provenance`` (git commit and dirty flag given by the
caller, torch thread count, device, training wall time summed over resumed
invocations, finish time). Only the identity decides whether a ``.done`` matches.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import logging
import math
import time
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from sediment import SCHEMA_VERSION
from sediment.config import ExperimentConfig, TrainingConfig, canonical_json, sha256_hex
from sediment.data.events import (
    CollatedEpisodes,
    EpisodeData,
    EventKind,
    collate_episodes,
)
from sediment.data.generator import (
    generate_episode,
    generate_train_batch,
    public_stream_hash,
    target_stream_hash,
)
from sediment.io import (
    append_jsonl_atomic,
    read_json,
    read_jsonl,
    rewrite_jsonl_atomic,
    save_torch_atomic,
    write_json_atomic,
)
from sediment.metrics import exact_sum, score_logits
from sediment.models import MODEL_ROSTER, build_model_for_env, select_view
from sediment.models import config_id as make_config_id
from sediment.models.memory import OnlineMemory

logger = logging.getLogger(__name__)

QUERY_CURRENT = int(EventKind.QUERY_CURRENT)
QUERY_STABLE = int(EventKind.QUERY_STABLE)
OBSERVE = int(EventKind.OBSERVE)

CHECKPOINT_NAMES = ("initial", "best", "final", "last")
DONE_SENTINEL = ".done"
TRAIN_METRICS = "train_metrics.jsonl"
VALIDATION_METRICS = "validation_metrics.jsonl"
VALIDATION_SPLIT = "validation"
VALIDATION_LONG_SPLIT = "validation_long"
DEVICE_CHOICES = ("auto", "cpu", "cuda", "mps")


class CheckpointError(RuntimeError):
    """A checkpoint does not match the requested method/config or cannot resume."""


# ---------------------------------------------------------------------------
# Device and determinism
# ---------------------------------------------------------------------------


def resolve_device(device_arg: str | torch.device = "auto") -> torch.device:
    """``auto`` -> ``cuda`` if available, else ``cpu``. ``auto`` never selects ``mps``
    (no float64, high small-kernel overhead); ``mps`` must be requested explicitly."""
    name = str(device_arg)
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.split(":")[0] not in DEVICE_CHOICES:
        raise ValueError(f"device must be one of {DEVICE_CHOICES}, got {name!r}")
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    if name == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
        logger.warning("device 'mps' selected explicitly: float32 only; symbolic comparators still run on CPU")
    return torch.device(name)


@contextlib.contextmanager
def deterministic_algorithms() -> Iterator[dict[str, Any]]:
    """Enable ``torch.use_deterministic_algorithms(True, warn_only=True)`` for the
    block and restore the previous setting afterwards. Non-determinism warnings and
    any exception raised while enabling are recorded in the yielded dict."""
    record: dict[str, Any] = {"enabled": False, "warn_only": True, "exceptions": [], "warnings": []}
    prev = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            record["enabled"] = True
        except Exception as exc:  # recorded; training proceeds without the flag
            record["exceptions"].append(f"{type(exc).__name__}: {exc}")
            logger.warning("could not enable deterministic algorithms: %s", exc)
        try:
            yield record
        finally:
            torch.use_deterministic_algorithms(prev[0], warn_only=prev[1])
            for w in caught:
                record["warnings"].append(f"{w.category.__name__}: {w.message}")
                logger.warning("%s: %s", w.category.__name__, w.message)


# ---------------------------------------------------------------------------
# Hashing and checksums
# ---------------------------------------------------------------------------


def parameter_checksum(model: nn.Module) -> str:
    """SHA-256 over every state-dict tensor (parameters and persistent buffers)."""
    h = hashlib.sha256()
    for name, t in model.state_dict().items():
        a = t.detach().cpu().contiguous()
        h.update(f"{name}|{a.dtype}|{tuple(a.shape)}|".encode("utf-8"))
        h.update(a.reshape(-1).view(torch.uint8).numpy().tobytes() if a.numel() else b"")
    return h.hexdigest()


def episodes_hash(episodes: Sequence[EpisodeData]) -> str:
    """Hash of episode ids with their public and private stream hashes."""
    rows = [[ep.episode_id, public_stream_hash(ep), target_stream_hash(ep)] for ep in episodes]
    return sha256_hex(canonical_json(rows))


def validation_episodes(config: ExperimentConfig) -> list[EpisodeData]:
    """The fixed validation episodes (split ``validation``, main environment)."""
    ev = config.evaluation
    env = config.main_environment
    return [
        generate_episode(env, ev.validation_length, master_seed=config.master_seed, split=VALIDATION_SPLIT, episode_index=i)
        for i in range(ev.validation_episodes)
    ]


def validation_long_episodes(config: ExperimentConfig) -> list[EpisodeData]:
    """The fixed long validation episodes (split ``validation_long``, main environment;
    amendment 1.1.0, section 4). Used only for deterministic-baseline selection."""
    ev = config.evaluation
    if not ev.has_validation_long:
        raise ValueError(f"protocol {config.protocol_version} has no validation_long episodes")
    env = config.main_environment
    return [
        generate_episode(env, ev.validation_long_length, master_seed=config.master_seed, split=VALIDATION_LONG_SPLIT, episode_index=i)
        for i in range(ev.validation_long_episodes)
    ]


def final_quarter_window(length: int) -> tuple[int, int]:
    """``[3L/4, L)``: the window scored on ``validation_long`` streams."""
    if length % 4:
        raise ValueError(f"length {length} is not divisible by 4")
    return 3 * length // 4, length


def full_episode_bptt(training: TrainingConfig, length: int = 256) -> TrainingConfig:
    """Full-episode BPTT variant: one segment spans the whole training episode."""
    return dataclasses.replace(training, train_lengths=(length,), seg_len=length)


def learned_config_id(
    method_id: str, training: TrainingConfig, *, lr: float | None = None, params: Mapping[str, Any] | None = None
) -> str:
    """``method_id`` with its architecture ``params`` and, for a learning-rate override,
    ``__lr=<lr>`` (keys sorted)."""
    parts = dict(params or {})
    if "lr" in parts:
        raise ValueError("'lr' is not an architecture parameter")
    if lr is not None and lr != training.lr:
        parts["lr"] = float(lr)
    return make_config_id(method_id, parts or None)


# ---------------------------------------------------------------------------
# Loss and validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QueryLoss:
    loss: Tensor | None
    ce_current: float | None
    ce_stable: float | None
    n_current: int
    n_stable: int


def query_loss(logits: Tensor, kind: Tensor, target: Tensor) -> QueryLoss:
    """``0.5 * CE(current) + 0.5 * CE(stable)``; the available type alone if only one
    is present; ``loss=None`` if the segment has no queries. Targets are private
    labels used only here, after the forward pass."""
    cur = kind == QUERY_CURRENT
    stab = kind == QUERY_STABLE
    n_c, n_s = int(cur.sum()), int(stab.sum())
    ce_c = nn.functional.cross_entropy(logits[cur], target[cur]) if n_c else None
    ce_s = nn.functional.cross_entropy(logits[stab], target[stab]) if n_s else None
    if ce_c is not None and ce_s is not None:
        loss = 0.5 * ce_c + 0.5 * ce_s
    else:
        loss = ce_c if ce_c is not None else ce_s
    return QueryLoss(
        loss=loss,
        ce_current=None if ce_c is None else float(ce_c.detach()),
        ce_stable=None if ce_s is None else float(ce_s.detach()),
        n_current=n_c,
        n_stable=n_s,
    )


def _run_device(model: nn.Module, method_id: str, device: torch.device) -> torch.device:
    return torch.device("cpu") if MODEL_ROSTER[method_id].family == "symbolic" else device


def assert_warmup(collated: CollatedEpisodes, K: int) -> None:
    """Symbolic comparators rely on the shared ``event_index < 2K`` warm-up
    convention: every stream must begin with ``2K`` observations."""
    head = collated.kind[:, : 2 * K]
    if head.shape[1] < 2 * K or not bool((head == OBSERVE).all()):
        raise AssertionError(f"every stream must start with 2K = {2 * K} OBSERVE events")


def evaluate_validation(
    model: OnlineMemory,
    collated: CollatedEpisodes,
    device: torch.device | str = "cpu",
    *,
    window: tuple[int, int] | None = None,
    per_episode: bool = False,
) -> dict[str, Any]:
    """Validation scores from zero state in eval mode under ``torch.no_grad()``.

    Returns episode-macro and query-weighted micro accuracy and NLL for stable and
    current queries. The model always runs over the whole stream; ``window = (start,
    end)`` scores only queries at event indices in ``[start, end)`` (default: every
    query). ``per_episode`` adds ``<query>_accuracy_episodes`` and
    ``<query>_nll_episodes``: one score per batch row, ``None`` for a row without such a
    query in the window. The parameter checksum must be unchanged by the pass.
    """
    if window is not None and not 0 <= window[0] < window[1] <= collated.length:
        raise ValueError(f"window {window} is not inside [0, {collated.length}]")
    method_id = model.method_id
    run_device = _run_device(model, method_id, torch.device(device))
    if MODEL_ROSTER[method_id].family == "symbolic":
        assert_warmup(collated, model.K)
    was_training = model.training
    before = parameter_checksum(model)
    model.eval()
    model.to(run_device)
    with torch.no_grad():
        logits, _, _ = model(select_view(collated, method_id).to(run_device))
    after = parameter_checksum(model)
    model.train(was_training)
    if before != after:
        raise AssertionError(f"{method_id}: parameters changed during validation")
    probabilistic = MODEL_ROSTER[method_id].probabilistic
    logits_np = logits.detach().to(torch.float64).cpu().numpy()
    kind = collated.kind.numpy()
    target = collated.private.target.numpy()
    start, end = window if window is not None else (0, collated.length)
    out: dict[str, Any] = {"parameter_checksum": after, "episodes": collated.batch_size, "window": [start, end]}
    for qname, qkind in (("stable", QUERY_STABLE), ("current", QUERY_CURRENT)):
        acc_eps, nll_eps = [], []
        acc_rows: list[float | None] = [None] * collated.batch_size
        nll_rows: list[float | None] = [None] * collated.batch_size
        acc_num = nll_num = 0.0
        count = 0
        for b in range(collated.batch_size):
            rows = np.flatnonzero(kind[b, start:end] == qkind) + start
            if rows.size == 0:
                continue
            s = score_logits(logits_np[b, rows], target[b, rows], probabilistic=probabilistic)
            acc_eps.append(exact_sum(s.correct) / rows.size)
            acc_rows[b] = acc_eps[-1]
            acc_num += exact_sum(s.correct)
            count += rows.size
            if s.nll is not None:
                nll_eps.append(exact_sum(s.nll) / rows.size)
                nll_rows[b] = nll_eps[-1]
                nll_num += exact_sum(s.nll)
        if per_episode:
            out[f"{qname}_accuracy_episodes"] = acc_rows
            out[f"{qname}_nll_episodes"] = nll_rows
        out[f"{qname}_accuracy_macro"] = math.fsum(acc_eps) / len(acc_eps) if acc_eps else None
        out[f"{qname}_nll_macro"] = math.fsum(nll_eps) / len(nll_eps) if nll_eps else None
        out[f"{qname}_accuracy_micro"] = acc_num / count if count else None
        out[f"{qname}_nll_micro"] = nll_num / count if count and nll_eps else None
        out[f"{qname}_episodes"] = len(acc_eps)
        out[f"{qname}_queries"] = count
    return out


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {"torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["torch_cuda"] = list(torch.cuda.get_rng_state_all())
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def load_checkpoint(path: str | Path, *, method_id: str, config_id: str, map_location: torch.device | str = "cpu") -> dict[str, Any]:
    """Load with ``weights_only=True`` and require matching ``method_id``/``config_id``."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=True)
    if ckpt.get("schema_version") != SCHEMA_VERSION:
        raise CheckpointError(f"{path}: schema_version {ckpt.get('schema_version')!r} != {SCHEMA_VERSION!r}")
    if ckpt.get("method_id") != method_id or ckpt.get("config_id") != config_id:
        raise CheckpointError(
            f"{path}: checkpoint is ({ckpt.get('method_id')!r}, {ckpt.get('config_id')!r}), "
            f"expected ({method_id!r}, {config_id!r})"
        )
    return ckpt


def load_trained_model(
    path: str | Path,
    *,
    method_id: str,
    config_id: str,
    seed: int,
    config: ExperimentConfig,
    device: torch.device | str = "cpu",
    params: Mapping[str, Any] | None = None,
) -> OnlineMemory:
    """Rebuild a learned method and load checkpoint weights (frozen, eval mode)."""
    ckpt = load_checkpoint(path, method_id=method_id, config_id=config_id, map_location=device)
    if ckpt["seed"] != seed:
        raise CheckpointError(f"{path}: checkpoint seed {ckpt['seed']} != {seed}")
    if ckpt["config_hash"] != config.config_hash():
        raise CheckpointError(f"{path}: checkpoint config_hash does not match the configuration")
    model = build_model_for_env(method_id, config.main_environment, seed=seed, params=params)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


@dataclass
class _Progress:
    step: int = 0
    batch_idx: int = 0
    episode_counter: int = 0
    segment_offset: int = 0
    skipped_steps: int = 0
    current_only_steps: int = 0
    stable_only_steps: int = 0
    observed_events: int = 0
    queried_events: int = 0
    best_val_nll: float | None = None
    best_step: int | None = None

    def counters(self) -> dict[str, int]:
        return {
            "skipped_steps": self.skipped_steps,
            "current_only_steps": self.current_only_steps,
            "stable_only_steps": self.stable_only_steps,
            "observed_events": self.observed_events,
            "queried_events": self.queried_events,
        }


@dataclass(frozen=True)
class TrainResult:
    method_id: str
    config_id: str
    seed: int
    out_dir: Path
    steps: int
    batches: int
    best_step: int | None
    best_val_nll: float | None
    completed: bool
    counters: dict[str, int]
    determinism: dict[str, Any]
    lr: float
    # ``.done`` provenance of a completed unit (``{}`` while incomplete or for a
    # ``.done`` written before provenance was recorded).
    provenance: dict[str, Any] = dataclasses.field(default_factory=dict)


class Trainer:
    """One learned method, one training seed, one output directory.

    Subclasses may change the training stream law (``batch_episodes``) and run an
    unscored prefix of ``burn_in`` events without gradient before the first segment.
    """

    burn_in: int = 0

    def __init__(
        self,
        config: ExperimentConfig,
        method_id: str,
        seed: int,
        out_dir: str | Path,
        *,
        device: torch.device | str = "cpu",
        lr: float | None = None,
        val_episodes: Sequence[EpisodeData] | None = None,
        source: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        spec = MODEL_ROSTER.get(method_id)
        if spec is None or not spec.learned:
            raise ValueError(f"{method_id!r} is not a learned method")
        if seed not in config.training.seeds:
            logger.info("training seed %s is not in the configured seeds %s", seed, config.training.seeds)
        self.config = config
        self.training = config.training
        self.method_id = method_id
        self.seed = int(seed)
        self.out_dir = Path(out_dir)
        self.device = resolve_device(device)
        self.lr = float(lr) if lr is not None else self.training.lr
        self.params = dict(params or {})
        self.config_id = learned_config_id(method_id, self.training, lr=lr, params=self.params)
        self.development = config.development
        self.env = config.main_environment
        episodes = list(val_episodes) if val_episodes is not None else validation_episodes(config)
        self.val_collated = collate_episodes(episodes)
        self.val_manifest_hash = episodes_hash(episodes)
        self.config_hash = config.config_hash()
        self.model = build_model_for_env(method_id, self.env, seed=self.seed, params=self.params or None).to(self.device)
        params = [p for p in self.model.parameters() if p.requires_grad]
        t = self.training
        self.optimizer = torch.optim.AdamW(params, lr=self.lr, betas=t.betas, eps=t.eps, weight_decay=t.weight_decay)
        self.progress = _Progress()
        # Code state of the training (``git_commit``, ``git_dirty``), given by the caller.
        self.source = {"git_commit": None, "git_dirty": None, **dict(source or {})}
        # Wall time of earlier invocations (from ``last.pt``); ``None`` if a resumed
        # checkpoint did not record it, so the total is unknown.
        self._wall_before: float | None = 0.0
        self._t_start = time.perf_counter()

    # -- paths -------------------------------------------------------------

    def path(self, name: str) -> Path:
        if name in CHECKPOINT_NAMES:
            return self.out_dir / "checkpoints" / f"{name}.pt"
        return self.out_dir / name

    def _done_payload(self) -> dict[str, Any]:
        """Identity of a completed unit; ``.done`` holds it and the ``provenance``."""
        return {
            "config_hash": self.config_hash,
            "manifest_hash": self.val_manifest_hash,
            "schema_version": SCHEMA_VERSION,
            "method_id": self.method_id,
            "config_id": self.config_id,
            "seed": self.seed,
        }

    def _wall_s(self) -> float | None:
        """Training wall time over every invocation (``None`` if an earlier one is unknown)."""
        return None if self._wall_before is None else self._wall_before + (time.perf_counter() - self._t_start)

    def _provenance(self) -> dict[str, Any]:
        return {
            **self.source,
            "torch_threads": torch.get_num_threads(),
            "device": str(self.device),
            "wall_s": self._wall_s(),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    # -- checkpoints -------------------------------------------------------

    def _checkpoint(self, kind: str) -> dict[str, Any]:
        p = self.progress
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": kind,
            "method_id": self.method_id,
            "config_id": self.config_id,
            "seed": self.seed,
            "lr": self.lr,
            "step": p.step,
            "batch_idx": p.batch_idx,
            "episode_counter": p.episode_counter,
            "segment_offset": p.segment_offset,
            "model_state_dict": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config_hash": self.config_hash,
            "val_manifest_hash": self.val_manifest_hash,
            "best_val_nll": p.best_val_nll,
            "best_step": p.best_step,
            "counters": p.counters(),
            "rng_state": _rng_state(),
            "train_wall_s": self._wall_s(),
        }

    def _save(self, kind: str) -> None:
        save_torch_atomic(self._checkpoint(kind), self.path(kind))

    def _resume(self, path: str | Path) -> None:
        ckpt = load_checkpoint(path, method_id=self.method_id, config_id=self.config_id, map_location=self.device)
        if ckpt["seed"] != self.seed:
            raise CheckpointError(f"{path}: seed {ckpt['seed']} != {self.seed}")
        if ckpt["config_hash"] != self.config_hash or ckpt["val_manifest_hash"] != self.val_manifest_hash:
            raise CheckpointError(f"{path}: config or validation manifest hash mismatch")
        if ckpt["segment_offset"] != 0:
            raise CheckpointError(f"{path}: checkpoint is inside a batch (segment_offset={ckpt['segment_offset']}); resume only at batch boundaries")
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        _restore_rng_state(ckpt["rng_state"])
        p = self.progress
        p.step, p.batch_idx, p.episode_counter = ckpt["step"], ckpt["batch_idx"], ckpt["episode_counter"]
        p.best_val_nll, p.best_step = ckpt["best_val_nll"], ckpt["best_step"]
        for k, v in ckpt["counters"].items():
            setattr(p, k, v)
        self._wall_before = ckpt.get("train_wall_s")  # absent in checkpoints written before it was recorded
        # Reconcile logs: drop records of batches the checkpoint has not completed.
        for name in (TRAIN_METRICS, VALIDATION_METRICS):
            rows = read_jsonl(self.path(name))
            rewrite_jsonl_atomic(self.path(name), [r for r in rows if r["batch_idx"] < p.batch_idx])

    # -- loop --------------------------------------------------------------

    def _validate(self) -> None:
        p = self.progress
        scores = evaluate_validation(self.model, self.val_collated, self.device)
        nll = scores["stable_nll_macro"]
        if nll is None or not math.isfinite(nll):
            raise FloatingPointError(f"non-finite validation stable NLL at step {p.step}: {nll}")
        is_best = p.best_val_nll is None or nll < p.best_val_nll
        if is_best:
            p.best_val_nll, p.best_step = nll, p.step
        record = {
            "schema_version": SCHEMA_VERSION,
            "method_id": self.method_id,
            "config_id": self.config_id,
            "seed": self.seed,
            "step": p.step,
            "batch_idx": p.batch_idx,
            "val_manifest_hash": self.val_manifest_hash,
            "is_best": is_best,
            **{k: v for k, v in scores.items()},
        }
        append_jsonl_atomic(self.path(VALIDATION_METRICS), [record])
        if is_best:
            self._save("best")

    def batch_episodes(self, batch_idx: int) -> list[EpisodeData]:
        """Training batch ``batch_idx``."""
        t = self.training
        return generate_train_batch(
            self.env,
            master_seed=self.config.master_seed,
            train_seed=self.seed,
            batch_idx=batch_idx,
            batch_size=t.batch_size,
            lengths=t.train_lengths,
            development=self.development,
        )

    def _train_batch(self, max_steps: int) -> None:
        p = self.progress
        t = self.training
        collated = collate_episodes(self.batch_episodes(p.batch_idx))
        view = select_view(collated, self.method_id).to(self.device)
        kind = collated.kind.to(self.device)
        target = collated.private.target.to(self.device)
        T = collated.length
        state = self.model.initial_state(collated.batch_size, self.device)
        self.model.train()
        if self.burn_in:
            if self.burn_in >= T:
                raise ValueError(f"burn-in {self.burn_in} leaves no scored events in a stream of {T}")
            with torch.no_grad():
                _, state, _ = self.model(view.window(0, self.burn_in), state)
        for start in range(self.burn_in, T, t.seg_len):
            if p.step >= max_steps:
                break
            end = min(start + t.seg_len, T)
            p.segment_offset = end
            logits, state, _ = self.model(view.window(start, end), state)
            seg_kind, seg_target = kind[:, start:end], target[:, start:end]
            p.observed_events += int((seg_kind == OBSERVE).sum())
            q = query_loss(logits, seg_kind, seg_target)
            p.queried_events += q.n_current + q.n_stable
            if q.loss is None:
                p.skipped_steps += 1
                state = state.detach()
                append_jsonl_atomic(self.path(TRAIN_METRICS), [self._train_record(start, end, T, q, None, skipped=True)])
                continue
            self.optimizer.zero_grad(set_to_none=True)
            q.loss.backward()
            grad_norm = nn.utils.clip_grad_norm_([x for x in self.model.parameters() if x.requires_grad], t.grad_clip)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"non-finite gradient norm at step {p.step + 1}")
            self.optimizer.step()
            state = state.detach()
            p.step += 1
            if q.n_stable == 0:
                p.current_only_steps += 1
            if q.n_current == 0:
                p.stable_only_steps += 1
            append_jsonl_atomic(self.path(TRAIN_METRICS), [self._train_record(start, end, T, q, float(grad_norm), skipped=False)])
            if p.step in t.val_eval_steps:
                self._validate()
        p.batch_idx += 1
        p.episode_counter += collated.batch_size
        p.segment_offset = 0

    def _train_record(self, start: int, end: int, T: int, q: QueryLoss, grad_norm: float | None, *, skipped: bool) -> dict[str, Any]:
        p = self.progress
        return {
            "schema_version": SCHEMA_VERSION,
            "method_id": self.method_id,
            "config_id": self.config_id,
            "seed": self.seed,
            "step": p.step,
            "batch_idx": p.batch_idx,
            "segment_start": start,
            "segment_end": end,
            "episode_length": T,
            "skipped": skipped,
            "loss": None if q.loss is None else float(q.loss.detach()),
            "ce_current": q.ce_current,
            "ce_stable": q.ce_stable,
            "n_current": q.n_current,
            "n_stable": q.n_stable,
            "grad_norm": grad_norm,
            "lr": self.lr,
        }

    def run(self, *, resume_from: str | Path | None = None, max_batches: int | None = None) -> TrainResult:
        """Train to ``max_optimizer_steps`` (or stop after ``max_batches`` batches at a
        batch boundary, leaving a resumable ``last.pt``)."""
        done = self.path(DONE_SENTINEL)
        if done.exists():
            recorded = read_json(done)
            if {k: recorded.get(k) for k in self._done_payload()} != self._done_payload():
                raise CheckpointError(f"{done} belongs to a different configuration")
            final = load_checkpoint(self.path("final"), method_id=self.method_id, config_id=self.config_id)
            return self._result(final["step"], final["batch_idx"], final["best_step"], final["best_val_nll"], True, final["counters"], {},
                                recorded.get("provenance", {}))
        self._t_start = time.perf_counter()
        with deterministic_algorithms() as det:
            if resume_from is not None:
                self._resume(resume_from)
            else:
                existing = [n for n in ("initial", "last", "final") if self.path(n).exists()]
                if existing or self.path(TRAIN_METRICS).exists():
                    raise CheckpointError(f"{self.out_dir} already holds training artifacts; pass resume_from")
                self._save("initial")
            batches = 0
            max_steps = self.training.max_optimizer_steps
            while self.progress.step < max_steps:
                if max_batches is not None and batches >= max_batches:
                    break
                self._train_batch(max_steps)
                batches += 1
                if self.progress.step < max_steps:
                    self._save("last")
            completed = self.progress.step >= max_steps
            provenance: dict[str, Any] = {}
            if completed:
                self._save("final")
                provenance = self._provenance()
                write_json_atomic(done, {**self._done_payload(), "provenance": provenance})
        p = self.progress
        return self._result(p.step, p.batch_idx, p.best_step, p.best_val_nll, completed, p.counters(), det, provenance)

    def _result(self, step, batches, best_step, best_nll, completed, counters, det, provenance) -> TrainResult:
        return TrainResult(
            method_id=self.method_id,
            config_id=self.config_id,
            seed=self.seed,
            out_dir=self.out_dir,
            steps=step,
            batches=batches,
            best_step=best_step,
            best_val_nll=best_nll,
            completed=completed,
            counters=dict(counters),
            determinism=dict(det),
            lr=self.lr,
            provenance=dict(provenance),
        )


def train_model(
    config: ExperimentConfig,
    method_id: str,
    seed: int,
    out_dir: str | Path,
    *,
    device: torch.device | str = "cpu",
    lr: float | None = None,
    resume_from: str | Path | None = None,
    max_batches: int | None = None,
    val_episodes: Sequence[EpisodeData] | None = None,
    source: Mapping[str, Any] | None = None,
    params: Mapping[str, Any] | None = None,
) -> TrainResult:
    """Train one learned method for one seed (see module docstring). ``source`` is the
    code state (``git_commit``, ``git_dirty``) recorded in the ``.done`` provenance;
    ``params`` are the architecture parameters of a parameterized learned method."""
    trainer = Trainer(config, method_id, seed, out_dir, device=device, lr=lr, val_episodes=val_episodes, source=source,
                      params=params)
    return trainer.run(resume_from=resume_from, max_batches=max_batches)
